# backbones/embedder.py
"""The bge-m3 dense encoder: a document or a node path becomes one L2-normalised vector.

A port of the ``Encoder`` of ``hmc/methods/emb/emb.py``: truncation at ``max_tokens``, length-sorted
batches with dynamic padding, the [CLS] vector of the last layer, L2 normalisation, fp16 on a GPU.
The embedding method encodes up to 8,192 tokens; the children chosen by relevance, the entry points
and the direct score use the first 512 tokens, as the research caches did.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BGE_M3 = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")
"""The Hub id and the revision of the paper's runs (MIT licence)."""

# =============================================================================
# DenseEncoder
# =============================================================================


class DenseEncoder:
    """Encode texts into L2-normalised [CLS] vectors.

    Args:
        model: A Hub id or a local folder.
        revision: The revision of a Hub model.
        device: ``"cpu"`` or ``"cuda"``.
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
        batch_size: int = 32,
        max_tokens: int = 8192,
        max_batch_tokens: int = 65536,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        net = AutoModel.from_pretrained(model, revision=revision, attn_implementation="sdpa")
        self.precision = "fp16" if self.device.type == "cuda" else "fp32"
        if self.precision == "fp16":
            net = net.half()
        self.model = net.to(self.device).eval()
        self.batch_size, self.max_tokens, self.max_batch_tokens = (
            batch_size,
            max_tokens,
            max_batch_tokens,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One float32 row per text."""
        torch = self.torch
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
