# evaluation/thresholds.py
"""The threshold grid of the paper and an exact, fast search over it.

One global score threshold is tuned on the development documents for hierarchical F1 and applied
to new documents. The grid is that of ``hmc/evaluate.py``: 0.01 to 0.99 in steps of 0.01, plus
small values for methods whose scores are not calibrated probabilities.

``best_threshold`` gives exactly the result of the research loop
(``shelver.evaluation.metrics.tune_threshold``) in one sorted pass. A node is in the
ancestor-closed prediction at threshold ``t`` if and only if the largest score in its subtree
reaches ``t``. With these propagated scores, the counts of every threshold come from one sort, and
the F1 arithmetic is the research code's, so the floats are identical.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

ROOT = "ROOT"

THRESHOLDS: tuple[float, ...] = tuple(
    sorted(
        set(
            [round(0.01 * i, 2) for i in range(1, 100)]
            + [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3]
        )
    )
)
"""The threshold grid of the research evaluator, in ascending order."""

# =============================================================================
# Propagation
# =============================================================================


def propagate(scores: Iterable[tuple[str, float]], parent: Mapping[str, str]) -> dict[str, float]:
    """For every node on a path of a scored node, the largest score in its subtree.

    Nodes outside ``parent`` are ignored, as by the research evaluator.
    """
    prop: dict[str, float] = {}
    for node, score in scores:
        if node not in parent:
            continue
        n = node
        while n != ROOT:
            if prop.get(n, float("-inf")) >= score:
                break  # this node and its ancestors already have at least this score
            prop[n] = score
            n = parent[n]
    return prop


# =============================================================================
# Search
# =============================================================================


def hf1_by_threshold(
    preds: Mapping[str, Sequence[tuple[str, float]]],
    gold: Mapping[str, set[str]],
    parent: Mapping[str, str],
    thresholds: Sequence[float] = THRESHOLDS,
) -> list[float]:
    """The hF1 of the documents of ``gold`` at every threshold of the grid."""
    from shelver.evaluation.metrics import f1

    values: list[float] = []
    hits: list[bool] = []
    n_gold = 0
    for i, g in gold.items():
        n_gold += len(g)
        for node, value in propagate(preds.get(i, ()), parent).items():
            values.append(value)
            hits.append(node in g)
    v = np.asarray(values, dtype=np.float64)
    h = np.asarray(hits, dtype=bool)
    order = np.argsort(v, kind="stable")
    v, h = v[order], h[order]
    # hits_from[k] = number of hits at positions k, k + 1, ...
    hits_from = np.concatenate([np.cumsum(h[::-1])[::-1], [0]])
    out = []
    for t in thresholds:
        k = int(np.searchsorted(v, t, side="left"))  # first position with a value >= t
        out.append(f1(int(hits_from[k]), len(v) - k, n_gold)[0])
    return out


def best_threshold(
    preds: Mapping[str, Sequence[tuple[str, float]]],
    gold: Mapping[str, set[str]],
    parent: Mapping[str, str],
    thresholds: Sequence[float] = THRESHOLDS,
) -> tuple[float, float]:
    """The threshold with the best hF1 and that hF1; the first in ascending order wins a tie.

    Identical to the research ``tune_threshold`` on its grid.
    """
    best = (-1.0, 0.5)
    for t, score in zip(thresholds, hf1_by_threshold(preds, gold, parent, thresholds)):
        if score > best[0]:
            best = (score, t)
    return best[1], best[0]
