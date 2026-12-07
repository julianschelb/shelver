# methods/levelwise/hydra.py
"""HYDRA: one shared encoder with one multilabel head per taxonomy level (Karl and Scherp 2025).

Level ``k`` of the taxonomy becomes head ``k``. A head reads the [CLS] vector (a layer of twice the
hidden size, LayerNorm, ReLU, dropout 0.2, one logit per node of the level); the loss is the sum of
the binary cross-entropy of the levels, and a node scores its sigmoid. The settings are those of the
paper's runs: learning rate 3.5e-5 for the encoder and 1e-3 for the heads (the heads did not
converge with one learning rate), batches of 32, a warmup of at most 500 steps. Written after the
original code (MIT licence, https://github.com/FKarl/HYDRA); no code of it is included.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shelver.methods.encoder import EncoderConfig, EncoderMethod
from shelver.registry import method_info

# =============================================================================
# Hydra
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class HydraConfig(EncoderConfig):
    """Settings of HYDRA, as in the paper's runs."""

    batch_size: int = 32
    """Documents per batch."""
    lr: float = 3.5e-5
    """Learning rate of the encoder."""
    head_lr: float = 1e-3
    """Learning rate of the level heads."""
    warmup_max_steps: int | None = 500
    """The most warmup steps."""
    dropout: float = 0.2
    """Dropout inside the level heads."""


class Hydra(EncoderMethod):
    """HYDRA: a shared encoder with one sigmoid head per taxonomy level."""

    info = method_info("hydra")
    config_class = HydraConfig
    config: HydraConfig

    def node_order(self) -> list[str]:
        return [n.id for n in self.taxonomy.rows()]

    def _level_sizes(self) -> list[int]:
        sizes: dict[int, int] = {}
        for n in self.nodes:
            level = self.taxonomy.level(n)
            sizes[level] = sizes.get(level, 0) + 1
        return [sizes[k] for k in sorted(sizes)]

    def build_head(self, hidden: int) -> Any:
        import torch

        sizes = self._level_sizes()
        dropout = self.config.dropout

        class LevelHeads(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.heads = torch.nn.ModuleList(
                    torch.nn.Sequential(
                        torch.nn.Linear(hidden, 2 * hidden),
                        torch.nn.LayerNorm(2 * hidden),
                        torch.nn.ReLU(),
                        torch.nn.Dropout(dropout),
                        torch.nn.Linear(2 * hidden, size),
                    )
                    for size in sizes
                )

            def forward(self, x: Any) -> Any:
                return torch.cat([head(x) for head in self.heads], dim=1)

        return LevelHeads()

    def loss(self, logits: Any, targets: Any) -> Any:
        import torch

        total = logits.new_zeros(())
        start = 0
        for size in self._level_sizes():
            part = slice(start, start + size)
            total = total + torch.nn.functional.binary_cross_entropy_with_logits(
                logits[:, part], targets[:, part]
            )
            start += size
        return total

    def scores(self, logits: Any) -> Any:
        return logits.sigmoid()
