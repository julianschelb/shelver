# methods/flat/flat.py
"""The flat baseline: a BERT encoder with one sigmoid output per node.

The head reads the pooled output of the encoder (dropout 0.1, a hidden layer of 792 units with ReLU,
one logit per node) and trains with binary cross-entropy, as the vanilla BERT model of Plaud et al.
(2024) that the paper uses as its reference. Written from the paper; no code of the original is
included.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shelver.methods.encoder import EncoderConfig, EncoderMethod
from shelver.registry import method_info

# =============================================================================
# FlatBert
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class FlatConfig(EncoderConfig):
    """Settings of the flat baseline."""

    hidden: int = 792
    """Units of the hidden layer of the head."""
    dropout: float = 0.1
    """Dropout on the pooled output."""


def pooled_output(output: Any) -> Any:
    """The pooled output of a BERT encoder, or the [CLS] vector of an encoder without a pooler."""
    pooled = getattr(output, "pooler_output", None)
    return pooled if pooled is not None else output.last_hidden_state[:, 0]


def two_layer_head(hidden_size: int, hidden: int, outputs: int, dropout: float) -> Any:
    """Dropout, a hidden layer with ReLU, and one logit per output."""
    import torch

    return torch.nn.Sequential(
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden_size, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, outputs),
    )


class FlatBert(EncoderMethod):
    """One sigmoid per node on a BERT encoder; the reference of the paper's experiments."""

    info = method_info("flat")
    config_class = FlatConfig
    config: FlatConfig

    def build_head(self, hidden: int) -> Any:
        return two_layer_head(hidden, self.config.hidden, len(self.nodes), self.config.dropout)

    def pooled(self, output: Any) -> Any:
        return pooled_output(output)

    def loss(self, logits: Any, targets: Any) -> Any:
        import torch

        return torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

    def scores(self, logits: Any) -> Any:
        return logits.sigmoid()
