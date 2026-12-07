# methods/flat/conditional.py
"""Hierarchy-consistent decoding: the probability of each node given its parent.

The model of Plaud et al. (2024) predicts a conditional probability per node. The score of a node is
the product of the conditional probabilities along its path, so a child never scores above its
parent and every thresholded prediction is consistent. Two outputs:

- ``"sigmoid"``: an independent sigmoid per node, trained with binary cross-entropy on the top level
  and on the children of gold nodes only;
- ``"softmax"``: a softmax over the children of every node, for taxonomies where every document
  follows a single path, trained with logit adjustment (``tau`` times the log of the training prior
  of a node given its parent, added in training only).

``"auto"`` picks the softmax when every training document has a single path, as the paper's runs
did. Written from the paper; no code of the original is included. The prior of the logit
adjustment is the share of the parent's training documents with the node, with add-one smoothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.methods.encoder import EncoderConfig, EncoderMethod, pooled_output, two_layer_head
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

# =============================================================================
# ConditionalBert
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class ConditionalConfig(EncoderConfig):
    """Settings of the conditional baseline."""

    output: str = "auto"
    """``"sigmoid"``, ``"softmax"`` or ``"auto"`` (softmax for single-path training data)."""
    tau: float = 1.0
    """Weight of the logit adjustment of the softmax output."""
    hidden: int = 792
    """Units of the hidden layer of the head."""
    dropout: float = 0.1
    """Dropout on the pooled output."""

    def validate(self) -> None:
        """Check the output."""
        super().validate()
        if self.output not in ("auto", "sigmoid", "softmax"):
            raise ConfigError(
                f"ConditionalConfig: output must be auto, sigmoid or softmax, not {self.output!r}."
            )


class ConditionalBert(EncoderMethod):
    """Conditional probabilities on a BERT encoder; consistent predictions by construction."""

    info = method_info("conditional")
    config_class = ConditionalConfig
    config: ConditionalConfig

    def __init__(self, taxonomy: Taxonomy, config: ConditionalConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.output = "sigmoid"
        """The output the training data chose: ``"sigmoid"`` or ``"softmax"``."""
        self._structure: dict[str, Any] = {}
        self._log_prior: Any = None

    # ---------- Structure ----------

    def _index(self) -> dict[str, Any]:
        """Parent positions, sibling groups and levels of the output nodes, as tensors."""
        import torch

        if self._structure.get("nodes") == self.nodes:
            return self._structure
        pos = {n: i for i, n in enumerate(self.nodes)}
        parent = [
            pos.get(self.taxonomy.parent(n), -1) if self.taxonomy.parent(n) != ROOT else -1
            for n in self.nodes
        ]
        groups: dict[int, int] = {}
        group = [groups.setdefault(p, len(groups)) for p in parent]
        by_level: dict[int, list[int]] = {}
        for i, n in enumerate(self.nodes):
            by_level.setdefault(self.taxonomy.level(n), []).append(i)
        device = self._device()
        self._structure = {
            "nodes": list(self.nodes),
            "parent": torch.tensor(parent, device=device),
            "group": torch.tensor(group, device=device),
            "groups": len(groups),
            "levels": [torch.tensor(by_level[k], device=device) for k in sorted(by_level)],
        }
        return self._structure

    def _log_softmax_groups(self, z: Any) -> Any:
        """A log-softmax within every group of siblings, computed for all groups at once.

        The maximum and the sum of every group are gathered with scatter operations over the
        group index of each output, the usual stable log-sum-exp per group.
        """
        import torch

        s = self._index()
        g = s["group"].unsqueeze(0).expand_as(z)
        top = torch.full((z.shape[0], s["groups"]), float("-inf"), device=z.device).scatter_reduce(
            1, g, z, "amax"
        )
        exp = torch.exp(z - top.gather(1, g))
        total = torch.zeros((z.shape[0], s["groups"]), device=z.device).scatter_add(1, g, exp)
        return z - (top + torch.log(total)).gather(1, g)

    def _along_paths(self, values: Any, combine: str) -> Any:
        s = self._index()
        out = values.clone()
        for level in s["levels"][1:]:
            parents = s["parent"][level]
            out[:, level] = (
                out[:, level] * out[:, parents]
                if combine == "product"
                else out[:, level] + out[:, parents]
            )
        return out

    # ---------- Hooks ----------

    def _prepare(self, train: Corpus) -> None:
        import torch

        single = all(len(self.taxonomy.most_specific(g)) <= 1 for g in train.labels)
        self.output = (
            self.config.output
            if self.config.output != "auto"
            else ("softmax" if single else "sigmoid")
        )
        counts = train.label_counts()
        siblings = {n: len(self.taxonomy.children(self.taxonomy.parent(n))) for n in self.nodes}
        prior = []
        for n in self.nodes:
            p = self.taxonomy.parent(n)
            parent_count = len(train) if p == ROOT else counts.get(p, 0)
            prior.append((counts.get(n, 0) + 1) / (parent_count + siblings[n]))
        self._log_prior = torch.log(torch.tensor(prior, device=self._device()))
        self._index()

    def _build_head(self, hidden: int) -> Any:
        return two_layer_head(hidden, self.config.hidden, len(self.nodes), self.config.dropout)

    def _pooled(self, output: Any) -> Any:
        return pooled_output(output)

    def _loss(self, logits: Any, targets: Any) -> Any:
        import torch

        if self.output == "softmax":
            logp = self._log_softmax_groups(logits + self.config.tau * self._log_prior)
            return -(logp * targets).sum(dim=1).mean()
        # Binary cross-entropy on the top level and on the children of gold nodes: the weight of
        # a node is whether its parent is gold. Labels are ancestor-closed, so every positive
        # node has weight 1.
        parent = self._index()["parent"]
        weight = torch.where(parent < 0, torch.ones_like(targets), targets[:, parent.clamp(min=0)])
        return (
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, targets, weight=weight, reduction="none"
            )
            .sum(dim=1)
            .mean()
        )

    def _node_scores(self, logits: Any) -> Any:
        import torch

        if self.output == "softmax":
            return torch.exp(self._along_paths(self._log_softmax_groups(logits), "sum"))
        return self._along_paths(logits.sigmoid(), "product")

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "output": self.output}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        super()._set_state(state)
        self.output = str(state.get("output", "sigmoid"))
