# methods/zeroshot/embedding.py
"""The embedding baseline: cosine similarity of the document and the path of each node.

Documents and node paths (``"Science > Physics > Astrophysics"``) are encoded with bge-m3. A node
scores its cosine similarity to the document, passed up the taxonomy so that a parent scores at
least as high as its best descendant (Paletto et al. 2024). Similarities become scores in [0, 1]
by a global min-max over the development documents or a min-max per document, whichever reaches
the better development hF1. A port of ``hmc/methods/emb/emb.py``.

Example:
    ```python
    from shelver import EmbeddingSimilarity

    model = EmbeddingSimilarity(taxonomy).tune(dev)
    model.predict(["Black holes bend the light of the stars behind them."])
    ```
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shelver.backbones.embedder import BGE_M3, NodeVectors
from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.methods.base import Classifier
from shelver.predictions import TOP_NODES, top_columns
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

INFERENCE_BATCH = 32
"""Texts per batch of the encoder; ``inference_batch_size`` changes it."""

# =============================================================================
# EmbeddingSimilarity
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class EmbeddingConfig(Config):
    """Settings of the embedding baseline."""

    model: str = BGE_M3[0]
    """The encoder."""
    revision: str | None = BGE_M3[1]
    """Its revision; the default is that of the paper's runs."""
    max_tokens: int = 8192
    """Tokens per document (the bge-m3 limit)."""
    max_batch_tokens: int = 65536
    """Tokens per batch."""
    mapping: str = "minmax"
    """``"minmax"``: a global min-max over the development scores; ``"affine"``: (cos + 1) / 2.
    A min-max per document is tried against either."""
    dev_max: int | None = 1000
    """The most development documents used for tuning; ``None`` uses all."""

    def validate(self) -> None:
        """Check the mapping."""
        super().validate()
        if self.mapping not in ("minmax", "affine"):
            raise ConfigError(
                f"EmbeddingConfig: mapping must be 'minmax' or 'affine', not {self.mapping!r}."
            )


class EmbeddingSimilarity(Classifier):
    """Zero-shot: cosine similarity of bge-m3 embeddings, passed up the taxonomy.

    Args:
        taxonomy: The taxonomy.
        config: An ``EmbeddingConfig``.
        encoder: A dense encoder to use instead of loading bge-m3.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("embedding-similarity")
    config_class = EmbeddingConfig
    summary_fields = ("model",)
    config: EmbeddingConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: EmbeddingConfig | None = None,
        *,
        encoder: Any = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self._encoder = encoder
        self._node_vectors = NodeVectors()

    @property
    def encoder(self) -> Any:
        """The dense encoder, loaded on first use."""
        if self._encoder is None:
            from shelver.backbones.embedder import DenseEncoder

            c = self.config
            self._encoder = DenseEncoder(
                c.model,
                c.revision,
                device=self.runtime.resolved_device(),
                precision=self.runtime.precision_for("fp16"),
                batch_size=self.runtime.batch_size_for(INFERENCE_BATCH),
                max_tokens=c.max_tokens,
                max_batch_tokens=c.max_batch_tokens,
            )
        return self._encoder

    # ---------- Scores ----------

    def _similarities(self, texts: Sequence[str]) -> np.ndarray:
        """Cosine similarities (documents x nodes), passed up the taxonomy, deepest level first,
        so that a parent scores at least its best descendant."""
        tax = self.taxonomy
        nodes = list(tax.nodes)
        s: np.ndarray = (
            self.encoder.encode(list(texts)) @ self._node_vectors.matrix(tax, self.encoder).T
        )
        index = {n: i for i, n in enumerate(nodes)}
        by_node = s.T  # a view: node rows
        for level in range(tax.depth, 1, -1):
            kids = [i for i, n in enumerate(nodes) if tax.level(n) == level]
            parents = [index[tax.parent(nodes[i])] for i in kids]
            np.maximum.at(by_node, parents, by_node[kids])
        return s

    def _mapped(self, s: np.ndarray, setting: Mapping[str, Any]) -> np.ndarray:
        if setting["per_doc"]:
            lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
        else:
            lo, hi = setting["lo"], setting["hi"]
        mapped: np.ndarray = np.clip((s - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)
        return mapped

    # ---------- Hooks ----------

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        s = self._similarities(dev.texts)
        if self.config.mapping == "minmax":
            lo, hi = float(s.min()), float(s.max())
        else:
            lo, hi = -1.0, 1.0
        best: dict[str, Any] = {"dev_hf1": float("-inf")}
        nodes = list(self.taxonomy.nodes)
        for per_doc in (False, True):
            setting = {"lo": lo, "hi": hi, "per_doc": per_doc}
            scores = top_columns(self._mapped(s, setting), nodes, TOP_NODES)
            tuned = self._threshold_for(dev, scores)
            if tuned["dev_hf1"] > best["dev_hf1"]:
                best = {**setting, **tuned}
        return best

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        setting = (
            self.settings if self.threshold_tuned else {"lo": -1.0, "hi": 1.0, "per_doc": False}
        )
        mapped = self._mapped(self._similarities(corpus.texts), setting)
        return top_columns(mapped, list(self.taxonomy.nodes), top)

    def _save_state(self, folder: Path) -> None:
        self._node_vectors.save(folder)

    def _load_state(self, folder: Path) -> None:
        self._node_vectors = NodeVectors.load(folder)
