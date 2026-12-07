# methods/llm/rag.py
"""The LLM walk with retrieved training documents and node descriptions in every prompt (few-shot).

``fit`` indexes the training documents with bge-m3 (the first 512 tokens), and the LLM writes one
sentence per node from its name, its path and up to three training documents (the description).
Every prompt of a document then starts with its five most similar training documents and their
most specific label paths, and every option carries its description. The walk, the answer grammar,
the scoring and the tuning are those of the zero-shot walk, as in ``hmc/methods/llm/rag.py``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.backbones.embedder import BGE_M3
from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.methods.llm import prompts
from shelver.methods.llm.traversal import LLMConfig, LLMTraversal, Traversal
from shelver.registry import method_info

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class RAGConfig(LLMConfig):
    """Settings of the retrieval-augmented walk."""

    max_model_len: int = 16384
    """The context length of the engine."""
    neighbours: int = 5
    """Training documents shown in every prompt."""
    example_tokens: int = 256
    """Tokens of a shown training document."""
    descriptions: bool = True
    """Write a description for every node with the LLM."""
    description_snippets: int = 3
    """Training documents per node shown when its description is written."""
    snippet_words: int = 50
    """Words of such a training document."""
    description_tokens: int = 80
    """The token budget of a description."""
    desc_chars: int = 300
    """The most characters of a description in an option."""
    embedder: str = BGE_M3[0]
    """The encoder of the retrieval index."""
    embedder_revision: str | None = BGE_M3[1]
    """Its revision."""
    embedder_max_tokens: int = 512
    """Document tokens the encoder reads."""


# =============================================================================
# LLMRetrievalTraversal
# =============================================================================


class LLMRetrievalTraversal(LLMTraversal):
    """The LLM walk with similar training documents and node descriptions in every prompt.

    Args:
        taxonomy: The taxonomy.
        config: A ``RAGConfig``.
        backend: An engine to use instead of building one.
        encoder: A dense encoder to use instead of loading bge-m3.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("llm-rag")
    config_class: ClassVar[type[Config]] = RAGConfig
    config: RAGConfig

    def __init__(
        self,
        taxonomy: Any,
        config: RAGConfig | None = None,
        *,
        backend: Any = None,
        encoder: Any = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, backend=backend, **kwargs)
        self._encoder = encoder
        self.train_ids: list[str] = []
        self.train_texts: list[str] = []
        self.train_labels: list[list[str]] = []
        self.train_vectors: np.ndarray | None = None
        self.descriptions: dict[str, str] = {}
        self._examples: dict[str, str] = {}

    @property
    def encoder(self) -> Any:
        """The dense encoder, loaded on first use."""
        if self._encoder is None:
            from shelver.backbones.embedder import DenseEncoder

            c = self.config
            self._encoder = DenseEncoder(
                c.embedder,
                c.embedder_revision,
                device=self.runtime.resolved_device(),
                batch_size=64,
                max_tokens=c.embedder_max_tokens,
            )
        return self._encoder

    # ---------- Index and descriptions ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        self.train_ids = list(train.ids)
        self.train_texts = list(train.texts)
        self.train_labels = [sorted(d.labels) for d in train if isinstance(d, LabelledDocument)]
        self.train_vectors = _fp16(self.encoder.encode(self.train_texts))
        if self.config.descriptions:
            self.descriptions = self.describe(train)

    def snippets(self, train: Corpus) -> dict[str, list[str]]:
        """Up to ``description_snippets`` training texts per node (first words), drawn with seed 13."""
        c = self.config
        docs: dict[str, list[int]] = {}
        for j, d in enumerate(train):
            if isinstance(d, LabelledDocument):
                for n in self.taxonomy.close(d.labels):
                    docs.setdefault(n, []).append(j)
        rng = random.Random(13)
        out = {}
        for n, rows in sorted(docs.items()):
            pick = rng.sample(rows, min(c.description_snippets, len(rows)))
            out[n] = [" ".join(train[j].text.split()[: c.snippet_words]) for j in pick]
        return out

    def describe(self, train: Corpus) -> dict[str, str]:
        """One sentence per node, written by the LLM (``wave4_prep.py describe``)."""
        snippets = self.snippets(train)
        nodes = list(self.taxonomy.nodes)
        messages = [
            prompts.description_messages(self.taxonomy, n, snippets.get(n, [])) for n in nodes
        ]
        texts = self.backend.chat(messages, self.config.description_tokens)
        return {n: prompts.clean_description(t) for n, t in zip(nodes, texts)}

    def neighbours(
        self, keys: Sequence[str], texts: Sequence[str]
    ) -> dict[str, list[tuple[int, float]]]:
        """The most similar training documents of every query, the query itself left out."""
        if self.train_vectors is None or not len(self.train_ids):
            return {k: [] for k in keys}
        sims = _fp16(self.encoder.encode(list(texts))) @ self.train_vectors.T
        k = self.config.neighbours
        out = {}
        for key, row in zip(keys, sims):
            order = np.argsort(-row, kind="stable")[: k + 1]
            out[key] = [(int(j), float(row[j])) for j in order if self.train_ids[j] != key][:k]
        return out

    def examples_block(self, neighbours: Sequence[tuple[int, float]]) -> str:
        """The shown training documents of a prompt, cut to ``example_tokens`` tokens."""
        tok = self.backend.tokenizer
        parts = []
        for i, (j, _) in enumerate(neighbours, 1):
            text = self.train_texts[j]
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) > self.config.example_tokens:
                text = tok.decode(ids[: self.config.example_tokens]).strip() + " …"
            labels = prompts.leaf_paths(self.taxonomy, self.train_labels[j])
            parts.append(prompts.EXAMPLE_TEMPLATE.format(i=i, text=text, labels=labels))
        return "\n\n".join(parts) if parts else "(none)"

    # ---------- Walk ----------

    def truncate(self, texts: Mapping[str, str]) -> dict[str, str]:
        nb = self.neighbours(list(texts), list(texts.values()))
        self._examples = {key: self.examples_block(nb[key]) for key in texts}
        return super().truncate(texts)

    def traversal(self) -> Traversal:
        c = self.config

        def messages(key: str, text: str, node: str, chunk: Sequence[str], allow_none: bool) -> Any:
            return prompts.build_messages(
                self.taxonomy,
                text,
                node,
                chunk,
                allow_none=allow_none,
                option_chars=c.option_chars,
                examples=self._examples.get(key, "(none)"),
                descriptions=self.descriptions,
                desc_chars=c.desc_chars,
            )

        def length(node: str) -> int:
            return (
                len(
                    prompts.option_line(
                        self.taxonomy, node, c.option_chars, self.descriptions, c.desc_chars
                    )
                )
                + 5
            )

        walk = Traversal(self.taxonomy, c, messages, option_length=length)
        return walk

    # ---------- Persistence ----------

    def _save_state(self, folder: Path) -> None:
        records = [
            {"id": i, "text": t, "labels": ls}
            for i, t, ls in zip(self.train_ids, self.train_texts, self.train_labels)
        ]
        (folder / "examples.json").write_text(json.dumps(records, ensure_ascii=False))
        (folder / "descriptions.json").write_text(json.dumps(self.descriptions, ensure_ascii=False))
        if self.train_vectors is not None:
            np.save(folder / "train_vectors.npy", self.train_vectors.astype(np.float16))

    def _load_state(self, folder: Path) -> None:
        if (folder / "examples.json").exists():
            records = json.loads((folder / "examples.json").read_text())
            self.train_ids = [r["id"] for r in records]
            self.train_texts = [r["text"] for r in records]
            self.train_labels = [r["labels"] for r in records]
        if (folder / "descriptions.json").exists():
            self.descriptions = json.loads((folder / "descriptions.json").read_text())
        if (folder / "train_vectors.npy").exists():
            self.train_vectors = np.load(folder / "train_vectors.npy").astype(np.float32)


def _fp16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)
