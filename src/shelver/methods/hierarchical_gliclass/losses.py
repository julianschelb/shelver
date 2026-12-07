# methods/hierarchical_gliclass/losses.py
"""The training losses: binary cross-entropy over the children of an item, and two options.

- Binary cross-entropy, masked to the children of each item (the recipe of the paper).
- A pairwise logistic loss that ranks the gold children of an item above their non-gold siblings
  (pilot variant C).
- Logit adjustment: ``logit + tau * log prior(node | parent)`` in training only (variant D, after
  Menon et al. 2021), with the prior smoothed from the training documents.

A loss is a callable ``(logits, targets, mask) -> loss``; pass another one to
``HierarchicalGLiClass(loss=...)`` to experiment.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from shelver.taxonomy import ROOT

Loss = Callable[[Any, Any, Any], Any]

# =============================================================================
# Losses
# =============================================================================


def bce(logits: Any, targets: Any, mask: Any) -> Any:
    """Binary cross-entropy averaged over the children of the items (padding masked out)."""
    import torch

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (loss * mask).sum() / mask.sum()


def rank_loss(logits: Any, targets: Any, mask: Any) -> Any:
    """softplus(non-gold logit - gold logit), averaged over the pairs of an item, then the items."""
    import torch

    terms = []
    for j in range(logits.shape[0]):
        gold = (targets[j] == 1) & (mask[j] == 1)
        other = (targets[j] == 0) & (mask[j] == 1)
        if gold.any() and other.any():
            diff = logits[j][other][:, None] - logits[j][gold][None, :]
            terms.append(torch.nn.functional.softplus(diff).mean())
    if not terms:
        return torch.zeros((), device=logits.device)
    return torch.stack(terms).mean()


def bce_with_rank(weight: float = 1.0) -> Loss:
    """Binary cross-entropy plus ``weight`` times the rank loss (pilot variant C)."""

    def loss(logits: Any, targets: Any, mask: Any) -> Any:
        return bce(logits, targets, mask) + weight * rank_loss(logits, targets, mask)

    return loss


def prior_logits(
    parents: Mapping[str, str], gold_sets: Sequence[frozenset[str]]
) -> dict[str, float]:
    """log prior(node | parent): the smoothed share of the parent's training documents with the node."""
    freq: dict[str, int] = {}
    for labels in gold_sets:
        for n in labels:
            freq[n] = freq.get(n, 0) + 1
    out = {}
    for n, p in parents.items():
        fp = len(gold_sets) if p == ROOT else freq.get(p, 0)
        out[n] = math.log((freq.get(n, 0) + 0.5) / (max(fp, freq.get(n, 0)) + 1.0))
    return out
