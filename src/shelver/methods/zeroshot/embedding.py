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

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shelver.backbones.embedder import BGE_M3
from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ConfigError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.base import Classifier
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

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
    batch_size: int = 32
    """Texts per batch."""
    max_batch_tokens: int = 65536
    """Tokens per batch."""
    mapping: str = "minmax"
    """``"minmax"``: a global min-max over the development scores; ``"affine"``: (cos + 1) / 2.
    A min-max per document is tried against either."""
    dev_max: int = 1000
    """The most development documents used for tuning."""

    def validate(self) -> None:
        if self.mapping not in ("minmax", "affine"):
            raise ConfigError("EmbeddingConfig: mapping must be 'minmax' or 'affine'.")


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
        self._node_vectors: dict[str, np.ndarray] = {}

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
                batch_size=c.batch_size,
                max_tokens=c.max_tokens,
                max_batch_tokens=c.max_batch_tokens,
            )
        return self._encoder

    # ---------- Scores ----------

    def raw(self, texts: Sequence[str]) -> np.ndarray:
        """Cosine similarities (documents x nodes), passed up the taxonomy, deepest level first."""
        tax = self.taxonomy
        missing = [n for n in tax.nodes if n not in self._node_vectors]
        if missing:
            self._node_vectors.update(
                zip(missing, self.encoder.encode([tax.path_text(n) for n in missing]))
            )
        nodes = list(tax.nodes)
        matrix = np.stack([self._node_vectors[n] for n in nodes])
        s = self.encoder.encode(list(texts)) @ matrix.T
        index = {n: i for i, n in enumerate(nodes)}
        for level in range(tax.depth, 1, -1):
            kids = [i for i, n in enumerate(nodes) if tax.level(n) == level]
            parents = [index[tax.parent(nodes[i])] for i in kids if tax.parent(nodes[i]) != ROOT]
            for kid, par in zip(kids, parents):
                np.maximum(s[:, par], s[:, kid], out=s[:, par])
        return s

    def _mapped(self, s: np.ndarray, setting: Mapping[str, Any]) -> np.ndarray:
        if setting["per_doc"]:
            lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
            return np.clip((s - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)
        return np.clip((s - setting["lo"]) / (setting["hi"] - setting["lo"]), 0.0, 1.0)

    def _top(self, s: np.ndarray, top: int) -> list[dict[str, float]]:
        nodes = list(self.taxonomy.nodes)
        k = min(top, s.shape[1])
        out = []
        for row in s:
            idx = np.argsort(-row, kind="stable")[:k]
            out.append({nodes[i]: float(row[i]) for i in idx})
        return out

    # ---------- Hooks ----------

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        dev = dev[: self.config.dev_max]
        s = self.raw(dev.texts)
        if self.config.mapping == "minmax":
            lo, hi = float(s.min()), float(s.max())
        else:
            lo, hi = -1.0, 1.0
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        best: dict[str, Any] | None = None
        for per_doc in (False, True):
            setting = {"lo": lo, "hi": hi, "per_doc": per_doc}
            scores = self._top(self._mapped(s.copy(), setting), 200)
            preds = {i: sorted(sc.items(), key=lambda x: -x[1]) for i, sc in zip(dev.ids, scores)}
            threshold, hf1 = best_threshold(preds, gold, self.taxonomy.parent_map())
            if best is None or hf1 > best["dev_hf1"]:
                best = {**setting, "threshold": threshold, "dev_hf1": hf1}
        if best is None:  # pragma: no cover - the loop runs twice
            raise ValueError("no mapping was tried.")
        return best

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        setting = (
            self.settings if self.threshold_tuned else {"lo": -1.0, "hi": 1.0, "per_doc": False}
        )
        return self._top(self._mapped(self.raw(corpus.texts), setting), top)

    def _save_state(self, folder: Path) -> None:
        if self._node_vectors:
            nodes = sorted(self._node_vectors)
            np.save(folder / "node_vectors.npy", np.stack([self._node_vectors[n] for n in nodes]))
            (folder / "node_vectors.json").write_text(json.dumps(nodes))

    def _load_state(self, folder: Path) -> None:
        if (folder / "node_vectors.npy").exists():
            nodes = json.loads((folder / "node_vectors.json").read_text())
            self._node_vectors = dict(zip(nodes, np.load(folder / "node_vectors.npy")))
