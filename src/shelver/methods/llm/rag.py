# methods/llm/rag.py
"""The LLM walk with retrieved training documents and node descriptions in every prompt (few-shot).

``fit`` indexes the training documents with bge-m3 (the first 512 tokens), and the LLM writes one
sentence per node from its name, its path and up to three training documents (the description).
Every prompt of a document then starts with its five most similar training documents and their
most specific label paths, and every option carries its description. The walk, the answer grammar,
the scoring and the tuning are those of the zero-shot walk, as in ``hmc/methods/llm/rag.py``.

``RetrievalIndex`` holds the training index and the descriptions; the agent uses it too.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.backbones.embedder import BGE_M3, fp16_rounded
from shelver.config import Config, Runtime
from shelver.corpus import Corpus
from shelver.io import read_json, write_json
from shelver.methods.llm import prompts
from shelver.methods.llm.backends import LLMBackend
from shelver.methods.llm.traversal import LLMConfig, LLMTraversal, Traversal
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

ENCODER_BATCH = 64
"""Documents per batch of the retrieval encoder."""
RESEARCH_SEED = 13
"""The seed of the research scripts for the training texts shown when descriptions are written."""

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class RetrievalConfig(Config):
    """Settings of the training index and the node descriptions."""

    neighbours: int = 5
    """Training documents shown with a document."""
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


@dataclass(frozen=True, kw_only=True)
class RAGConfig(LLMConfig, RetrievalConfig):
    """Settings of the retrieval-augmented walk."""

    seed: int = RESEARCH_SEED
    """Seed of the training texts shown when descriptions are written (13 in the research
    scripts), of a held-out development set and of the engine."""
    max_model_len: int = 16384
    """The context length of the engine."""


# =============================================================================
# RetrievalIndex
# =============================================================================


class RetrievalIndex:
    """The training documents indexed by bge-m3, and a description of every node (a mixin).

    The class that mixes it in provides ``taxonomy``, ``config`` (with the fields of
    ``RetrievalConfig``), ``runtime`` and ``backend``.
    """

    taxonomy: Taxonomy
    config: Any
    runtime: Runtime
    backend: LLMBackend

    def _init_index(self, encoder: Any) -> None:
        self._encoder = encoder
        self.train_ids: list[str] = []
        self.train_texts: list[str] = []
        self.train_labels: list[list[str]] = []
        self.train_vectors: np.ndarray | None = None
        self.descriptions: dict[str, str] = {}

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
                precision=self.runtime.precision_for("fp16"),
                batch_size=ENCODER_BATCH,
                max_tokens=c.embedder_max_tokens,
            )
        return self._encoder

    def _index(self, train: Corpus) -> None:
        """Index the training documents and, if asked, describe every node."""
        self.train_ids = list(train.ids)
        self.train_texts = list(train.texts)
        self.train_labels = [sorted(labels) for labels in train.labels]
        self.train_vectors = fp16_rounded(self.encoder.encode(self.train_texts))
        if self.config.descriptions:
            self.descriptions = self._describe(train)

    def _snippets(self, train: Corpus) -> dict[str, list[str]]:
        """Up to ``description_snippets`` training texts per node (first words), drawn with the
        config's seed."""
        c = self.config
        docs: dict[str, list[int]] = {}
        for j, labels in enumerate(train.labels):
            for n in self.taxonomy.close(labels):
                docs.setdefault(n, []).append(j)
        rng = random.Random(c.seed)
        out = {}
        for n, rows in sorted(docs.items()):
            pick = rng.sample(rows, min(c.description_snippets, len(rows)))
            out[n] = [" ".join(train[j].text.split()[: c.snippet_words]) for j in pick]
        return out

    def _describe(self, train: Corpus) -> dict[str, str]:
        """One sentence per node, written by the LLM (``wave4_prep.py describe``)."""
        snippets = self._snippets(train)
        nodes = list(self.taxonomy.nodes)
        messages = [
            prompts.description_messages(self.taxonomy, n, snippets.get(n, [])) for n in nodes
        ]
        texts = self.backend.chat(messages, self.config.description_tokens)
        return {n: prompts.clean_description(t) for n, t in zip(nodes, texts)}

    def _neighbours(
        self, keys: Sequence[str], texts: Sequence[str]
    ) -> dict[str, list[tuple[int, float]]]:
        """The most similar training documents of every query, the query itself left out."""
        if self.train_vectors is None or not len(self.train_ids):
            return {k: [] for k in keys}
        sims = fp16_rounded(self.encoder.encode(list(texts))) @ self.train_vectors.T
        k = self.config.neighbours
        out = {}
        for key, row in zip(keys, sims):
            order = np.argsort(-row, kind="stable")[: k + 1]
            out[key] = [(int(j), float(row[j])) for j in order if self.train_ids[j] != key][:k]
        return out

    def _example_text(self, j: int, tokens: int) -> str:
        """Training document ``j`` cut to ``tokens`` tokens."""
        tok = self.backend.tokenizer
        text = self.train_texts[j]
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) > tokens:
            text = tok.decode(ids[:tokens]).strip() + " …"
        return text

    def _save_index(self, folder: Path) -> None:
        records = [
            {"id": i, "text": t, "labels": ls}
            for i, t, ls in zip(self.train_ids, self.train_texts, self.train_labels)
        ]
        write_json(folder / "examples.json", records)
        write_json(folder / "descriptions.json", self.descriptions)
        if self.train_vectors is not None:
            np.save(folder / "train_vectors.npy", self.train_vectors.astype(np.float16))

    def _load_index(self, folder: Path) -> None:
        if (folder / "examples.json").exists():
            records = read_json(folder / "examples.json")
            self.train_ids = [r["id"] for r in records]
            self.train_texts = [r["text"] for r in records]
            self.train_labels = [r["labels"] for r in records]
        if (folder / "descriptions.json").exists():
            self.descriptions = read_json(folder / "descriptions.json")
        if (folder / "train_vectors.npy").exists():
            self.train_vectors = np.load(folder / "train_vectors.npy").astype(np.float32)


# =============================================================================
# LLMRetrievalTraversal
# =============================================================================


class LLMRetrievalTraversal(RetrievalIndex, LLMTraversal):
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
        taxonomy: Taxonomy,
        config: RAGConfig | None = None,
        *,
        backend: LLMBackend | None = None,
        encoder: Any = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, backend=backend, **kwargs)
        self._init_index(encoder)

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        self._index(train)

    def _examples_block(self, neighbours: Sequence[tuple[int, float]]) -> str:
        """The shown training documents of a prompt, cut to ``example_tokens`` tokens."""
        parts = []
        for i, (j, _) in enumerate(neighbours, 1):
            text = self._example_text(j, self.config.example_tokens)
            labels = prompts.most_specific_paths(self.taxonomy, self.train_labels[j])
            parts.append(prompts.EXAMPLE_TEMPLATE.format(i=i, text=text, labels=labels))
        return "\n\n".join(parts) if parts else "(none)"

    def _traversal(self, texts: Mapping[str, str]) -> Traversal:
        c = self.config
        neighbours = self._neighbours(list(texts), list(texts.values()))
        examples = {key: self._examples_block(neighbours[key]) for key in texts}

        def messages(key: str, text: str, node: str, chunk: Sequence[str], allow_none: bool) -> Any:
            return prompts.build_messages(
                self.taxonomy,
                text,
                node,
                chunk,
                allow_none=allow_none,
                option_chars=c.option_chars,
                examples=examples.get(key, "(none)"),
                descriptions=self.descriptions,
                desc_chars=c.desc_chars,
            )

        def length(node: str) -> int:
            line = prompts.option_line(
                self.taxonomy, node, c.option_chars, self.descriptions, c.desc_chars
            )
            return len(line) + prompts.OPTION_OVERHEAD

        return Traversal(self.taxonomy, c, messages, option_length=length)

    def _save_state(self, folder: Path) -> None:
        self._save_index(folder)

    def _load_state(self, folder: Path) -> None:
        self._load_index(folder)
