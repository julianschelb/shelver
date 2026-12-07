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

from collections import Counter
from dataclasses import dataclass
from typing import Any

from shelver.methods.encoder import EncoderConfig, EncoderMethod
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

# =============================================================================
# Hydra
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class HydraConfig(EncoderConfig):
    """Settings of HYDRA, as in the paper's runs."""

    batch_size: int = 32
    """Documents per training batch."""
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

    def __init__(self, taxonomy: Taxonomy, config: HydraConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self._sizes: list[int] = []

    def _node_order(self) -> list[str]:
        # Level by level, so that the outputs of a level head are contiguous; a stable sort keeps
        # the order of the taxonomy within a level.
        return sorted(self.taxonomy.nodes, key=self.taxonomy.level)

    def _build_head(self, hidden: int) -> Any:
        import torch

        levels = Counter(self.taxonomy.level(n) for n in self.nodes)
        self._sizes = [levels[k] for k in sorted(levels)]
        sizes, dropout = self._sizes, self.config.dropout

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

    def _loss(self, logits: Any, targets: Any) -> Any:
        import torch

        bce = torch.nn.functional.binary_cross_entropy_with_logits
        per_level = zip(logits.split(self._sizes, dim=1), targets.split(self._sizes, dim=1))
        return sum((bce(z, y) for z, y in per_level), logits.new_zeros(()))

    def _node_scores(self, logits: Any) -> Any:
        return logits.sigmoid()
