# evaluation/bands.py
"""Scores per training-frequency band: how a method does on nodes with many, few and no examples.

A node falls into a band by the number of training documents that carry it: 0, 1 to 9, 10 to 99, or
100 and more (``explore/i30_errors.py`` of the research repository). Every (document, node) pair
counts in the band of its node:

- precision and recall count the pairs of the ancestor-closed prediction at the threshold;
- average precision ranks the scored pairs of a band by their propagated score (the largest score
  in the node's subtree, which is the score at which the node enters the closed prediction), so it
  needs no threshold. Gold pairs that were never scored count as missed.

The research scripts take the threshold from cross-fitting over two halves of the development set;
a report takes its own threshold. The definitions are otherwise the same.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

BANDS: tuple[tuple[int, int, str], ...] = (
    (0, 0, "0"),
    (1, 9, "1-9"),
    (10, 99, "10-99"),
    (100, 10**12, ">=100"),
)
"""The bands as (lowest count, highest count, name)."""

BAND_TITLES = {"0": "0 documents", "1-9": "1 to 9", "10-99": "10 to 99", ">=100": "100 or more"}
"""Names of the bands for printed reports."""

# =============================================================================
# Band scores
# =============================================================================


@dataclass(frozen=True)
class BandScores:
    """Precision, recall, F1 and average precision of the pairs of one band.

    Attributes:
        band: The band name, such as ``"1-9"``.
        gold: Gold (document, node) pairs in the band.
        predicted: Predicted pairs in the band.
        precision: Precision, or ``None`` if nothing in the band was predicted.
        recall: Recall.
        f1: F1; 0 where precision or recall is 0 or ``None``.
        ap: Average precision over the scored pairs of the band.
    """

    band: str
    gold: int
    predicted: int
    precision: float | None
    recall: float
    f1: float
    ap: float


def band_of(count: int) -> int:
    """The index of the band of a node with ``count`` training documents."""
    return next(i for i, (lo, hi, _) in enumerate(BANDS) if lo <= count <= hi)


def band_scores(
    documents: Sequence[tuple[Mapping[str, float], set[str]]],
    threshold: float,
    counts: Mapping[str, int],
) -> dict[str, BandScores]:
    """The scores of every band that has gold pairs.

    Args:
        documents: Per document, the propagated scores (see
            ``shelver.evaluation.thresholds.propagate``) and the gold set.
        threshold: The decision threshold.
        counts: Training documents per node; nodes not in it have 0.
    """
    ngold = np.zeros(len(BANDS), dtype=np.int64)
    scores: list[list[float]] = [[] for _ in BANDS]
    hits: list[list[bool]] = [[] for _ in BANDS]
    for prop, gold in documents:
        for node in gold:
            ngold[band_of(counts.get(node, 0))] += 1
        for node, score in prop.items():
            b = band_of(counts.get(node, 0))
            scores[b].append(score)
            hits[b].append(node in gold)
    out = {}
    for b, (_, _, name) in enumerate(BANDS):
        if ngold[b] == 0:
            continue
        s = np.asarray(scores[b], dtype=np.float64)
        y = np.asarray(hits[b], dtype=bool)
        pred = s >= threshold
        tp, npred = int((pred & y).sum()), int(pred.sum())
        p = tp / npred if npred else None
        r = tp / int(ngold[b])
        order = np.argsort(-s, kind="stable")
        g = y[order]
        ap = (
            float((np.cumsum(g) / np.arange(1, len(g) + 1))[g].sum() / ngold[b]) if g.any() else 0.0
        )
        f1 = (2 * p * r / (p + r)) if p and r else 0.0
        out[name] = BandScores(name, int(ngold[b]), npred, p, r, f1, ap)
    return out
