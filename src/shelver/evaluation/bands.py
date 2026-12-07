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

import bisect
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

BANDS: tuple[tuple[int, float, str], ...] = (
    (0, 0, "0"),
    (1, 9, "1-9"),
    (10, 99, "10-99"),
    (100, math.inf, ">=100"),
)
"""The bands as (lowest count, highest count, name)."""

_LOWER = [lo for lo, _, _ in BANDS[1:]]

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
    return bisect.bisect_right(_LOWER, count)


def band_scores(
    documents: Sequence[tuple[Mapping[str, float], Collection[str]]],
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
    band: dict[str, int] = {}  # node to band index, computed once per node

    def band_index(node: str) -> int:
        b = band.get(node)
        if b is None:
            b = band[node] = band_of(counts.get(node, 0))
        return b

    n_gold = np.zeros(len(BANDS), dtype=np.int64)
    scores: list[list[float]] = [[] for _ in BANDS]
    hits: list[list[bool]] = [[] for _ in BANDS]
    for propagated, gold in documents:
        for node in gold:
            n_gold[band_index(node)] += 1
        for node, score in propagated.items():
            b = band_index(node)
            scores[b].append(score)
            hits[b].append(node in gold)
    out = {}
    for b, (_, _, name) in enumerate(BANDS):
        if n_gold[b] == 0:
            continue
        values = np.asarray(scores[b], dtype=np.float64)
        is_gold = np.asarray(hits[b], dtype=bool)
        predicted = values >= threshold
        tp, n_predicted = int((predicted & is_gold).sum()), int(predicted.sum())
        precision = tp / n_predicted if n_predicted else None
        recall = tp / int(n_gold[b])
        # Average precision: the precision at every gold pair, in the order of the scores.
        ranked = is_gold[np.argsort(-values, kind="stable")]
        if ranked.any():
            precision_at = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
            ap = float(precision_at[ranked].sum() / n_gold[b])
        else:
            ap = 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0
        out[name] = BandScores(name, int(n_gold[b]), n_predicted, precision, recall, f1, ap)
    return out
