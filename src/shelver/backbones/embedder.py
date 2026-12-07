# backbones/embedder.py
"""The bge-m3 dense encoder: a document or a node path becomes one L2-normalised vector.

A port of the ``Encoder`` of ``hmc/methods/emb/emb.py``: truncation at ``max_tokens``, length-sorted
batches with dynamic padding, the [CLS] vector of the last layer, L2 normalisation, fp16 on a GPU.
The embedding method encodes up to 8,192 tokens; the children chosen by relevance, the entry points
and the direct score use the first 512 tokens, as the research caches did.

``NodeVectors`` keeps the embeddings of the node paths, so that a node is encoded once and a grown
taxonomy encodes only its new nodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from shelver.io import read_json, write_json

if TYPE_CHECKING:
    from shelver.taxonomy import Taxonomy

BGE_M3 = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")
"""The Hub id and the revision of the paper's runs (MIT licence)."""

# =============================================================================
# DenseEncoder
# =============================================================================


class Encoder(Protocol):
    """What the methods need from a dense encoder; ``DenseEncoder`` is one, and tests pass a fake."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One L2-normalised float32 row per text."""


class DenseEncoder:
    """Encode texts into L2-normalised [CLS] vectors.

    Args:
        model: A Hub id or a local folder.
        revision: The revision of a Hub model.
        device: ``"cpu"`` or ``"cuda"``.
        precision: ``"fp16"`` (the paper's runs on a GPU), ``"bf16"`` or ``"fp32"``; ``"auto"``
            gives fp16 on a GPU and fp32 elsewhere.
        batch_size: Texts per batch.
        max_tokens: Tokens per text.
        max_batch_tokens: Tokens per batch (long texts make smaller batches).
    """

    def __init__(
        self,
        model: str = BGE_M3[0],
        revision: str | None = BGE_M3[1],
        *,
        device: str = "cpu",
        precision: str = "auto",
        batch_size: int = 32,
        max_tokens: int = 8192,
        max_batch_tokens: int = 65536,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        from shelver.utils.device import torch_dtype

        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        net = AutoModel.from_pretrained(model, revision=revision, attn_implementation="sdpa")
        if precision == "auto":
            precision = "fp16" if self.device.type == "cuda" else "fp32"
        self.precision = precision
        self.model = net.to(dtype=torch_dtype(precision)).to(self.device).eval()
        self.batch_size, self.max_tokens, self.max_batch_tokens = (
            batch_size,
            max_tokens,
            max_batch_tokens,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One float32 row per text."""
        import torch

        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        enc = self.tok(
            list(texts), truncation=True, max_length=self.max_tokens, add_special_tokens=True
        )
        ids = enc["input_ids"]
        lens = [len(x) for x in ids]
        order = sorted(range(len(ids)), key=lambda i: -lens[i])
        out = torch.empty((len(ids), self.model.config.hidden_size), dtype=torch.float32)
        i = 0
        with torch.inference_mode():
            while i < len(order):
                n = max(1, min(self.batch_size, self.max_batch_tokens // max(1, lens[order[i]])))
                idx = order[i : i + n]
                batch = self.tok.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt")
                h = self.model(
                    input_ids=batch["input_ids"].to(self.device),
                    attention_mask=batch["attention_mask"].to(self.device),
                ).last_hidden_state[:, 0]
                out[torch.tensor(idx)] = torch.nn.functional.normalize(h.float(), dim=-1).cpu()
                i += n
        return out.numpy()


def fp16_rounded(x: Any) -> np.ndarray:
    """Float32 values rounded to fp16, as the research caches stored embeddings."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


# =============================================================================
# NodeVectors
# =============================================================================


class NodeVectors:
    """The embeddings of node paths, each computed once; saved with a model."""

    FILES = ("node_vectors.npy", "node_vectors.json")

    def __init__(self, vectors: dict[str, np.ndarray] | None = None):
        self._vectors: dict[str, np.ndarray] = dict(vectors or {})

    def __len__(self) -> int:
        return len(self._vectors)

    def matrix(self, taxonomy: Taxonomy, encoder: Encoder) -> np.ndarray:
        """The embeddings of every node, rows in the order of ``taxonomy.nodes``; nodes not seen
        before are encoded first."""
        missing = [n for n in taxonomy.nodes if n not in self._vectors]
        if missing:
            self._vectors.update(
                zip(missing, encoder.encode([taxonomy.path_text(n) for n in missing]))
            )
        return np.stack([self._vectors[n] for n in taxonomy.nodes])

    def save(self, folder: Path) -> None:
        """Write the embeddings, if any."""
        if self._vectors:
            nodes = sorted(self._vectors)
            np.save(folder / self.FILES[0], np.stack([self._vectors[n] for n in nodes]))
            write_json(folder / self.FILES[1], nodes)

    @classmethod
    def load(cls, folder: Path) -> NodeVectors:
        """The embeddings ``save`` wrote, or none."""
        if not (folder / cls.FILES[0]).exists():
            return cls()
        nodes = read_json(folder / cls.FILES[1])
        return cls(dict(zip(nodes, np.load(folder / cls.FILES[0]))))
