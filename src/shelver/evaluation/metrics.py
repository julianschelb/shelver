# evaluation/metrics.py
"""The evaluation protocol of the paper: a line-by-line port of ``hmc/evaluate.py``.

The functions keep the names, the arguments and the arithmetic of the research evaluator, so that
both give the same numbers to the last digit; a parity test checks this on fixture predictions.
They work on plain dicts:

- ``preds``: document id to a list of ``(node, score)`` pairs;
- ``gold``: document id to the set of gold nodes, ancestors included;
- ``parent``: node to parent, with ``"ROOT"`` for the top level;
- ``level``: node to level.

Metrics:

- ``hf1``, ``h_precision``, ``h_recall``: micro F1, precision and recall over the ancestor-closed
  predicted and gold sets (hierarchical F1);
- ``macro_f1``: mean F1 over the nodes that occur in the gold labels, and per level;
- ``inconsistency``: share of documents whose thresholded prediction misses a parent *before*
  ancestors are added;
- per-node true positives, false positives and false negatives.

``shelver.evaluation.evaluate`` wraps these functions for ``Corpus`` and
``Predictions`` objects.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from shelver.taxonomy.validation import ROOT

THRESHOLDS: tuple[float, ...] = tuple(
    sorted(
        set(
            [round(0.01 * i, 2) for i in range(1, 100)]
            + [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3]
        )
    )
)
"""The threshold grid of the research evaluator, in ascending order."""

Scores = Mapping[str, Sequence[tuple[str, float]]]
Gold = Mapping[str, set[str]]

# =============================================================================
# Closure and thresholding
# =============================================================================


def close(nodes: Iterable[str], parent: Mapping[str, str]) -> set[str]:
    """The nodes with all their ancestors; nodes outside ``parent`` are dropped."""
    out: set[str] = set()
    for n in nodes:
        while n != ROOT and n not in out and n in parent:
            out.add(n)
            n = parent[n]
    return out


def predicted_sets(
    preds: Scores, threshold: float, parent: Mapping[str, str], ids: Iterable[str]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """The thresholded sets per document, before (raw) and after (closed) adding ancestors."""
    raw = {i: {n for n, s in preds.get(i, []) if s >= threshold and n in parent} for i in ids}
    return raw, {i: close(r, parent) for i, r in raw.items()}


# =============================================================================
# Scores
# =============================================================================


def hf1_counts(closed: Mapping[str, set[str]], gold: Gold) -> tuple[int, int, int]:
    """True positives, predicted nodes and gold nodes, summed over the documents of ``gold``."""
    tp = sum(len(closed[i] & gold[i]) for i in gold)
    return tp, sum(len(closed[i]) for i in gold), sum(len(gold[i]) for i in gold)


def f1(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    """F1, precision and recall from counts; 0 where a denominator is 0."""
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def tune_threshold(preds: Scores, gold: Gold, parent: Mapping[str, str]) -> tuple[float, float]:
    """The threshold of the grid with the best hF1, and that hF1.

    This is the literal loop of the research evaluator: the first threshold in ascending order
    wins a tie. ``shelver.evaluation.thresholds.best_threshold`` gives the same result much
    faster, and the library uses it.
    """
    best = (-1.0, 0.5)
    for t in THRESHOLDS:
        _, closed = predicted_sets(preds, t, parent, gold)
        score = f1(*hf1_counts(closed, gold))[0]
        if score > best[0]:
            best = (score, t)
    return best[1], best[0]


def evaluate(
    preds: Scores,
    gold: Gold,
    parent: Mapping[str, str],
    level: Mapping[str, int],
    threshold: float,
) -> dict[str, Any]:
    """All metrics of the research evaluator at one threshold.

    Returns:
        The dict of ``hmc/evaluate.py``: ``hf1``, ``h_precision``, ``h_recall``, ``macro_f1``,
        ``inconsistency``, ``macro_f1_per_level``, ``nodes_per_level_test``,
        ``avg_predicted_nodes``, ``docs_without_prediction`` and ``per_node_tp_fp_fn``.
    """
    raw, closed = predicted_sets(preds, threshold, parent, gold)
    tp, n_pred, n_gold = hf1_counts(closed, gold)
    hf1, hp, hr = f1(tp, n_pred, n_gold)
    node_tp: Counter[str] = Counter()
    node_pred: Counter[str] = Counter()
    node_gold: Counter[str] = Counter()
    inconsistent = 0
    for i, g in gold.items():
        c = closed[i]
        node_gold.update(g)
        node_pred.update(c)
        node_tp.update(c & g)
        if any(parent[n] != ROOT and parent[n] not in raw[i] for n in raw[i]):
            inconsistent += 1
    per_node = {
        n: [node_tp[n], node_pred[n] - node_tp[n], node_gold[n] - node_tp[n]] for n in node_gold
    }
    node_f1 = {n: f1(tp_, tp_ + fp, tp_ + fn)[0] for n, (tp_, fp, fn) in per_node.items()}
    by_level: dict[int, list[float]] = {}
    for n, v in node_f1.items():
        by_level.setdefault(level[n], []).append(v)
    n_docs = len(gold)
    return {
        "hf1": hf1,
        "h_precision": hp,
        "h_recall": hr,
        # The research evaluator divides by the number of gold nodes and documents without a
        # guard; an empty gold set gives 0 here instead of an error.
        "macro_f1": sum(node_f1.values()) / len(node_f1) if node_f1 else 0.0,
        "inconsistency": inconsistent / n_docs if n_docs else 0.0,
        "macro_f1_per_level": {str(k): sum(v) / len(v) for k, v in sorted(by_level.items())},
        "nodes_per_level_test": {str(k): len(v) for k, v in sorted(by_level.items())},
        "avg_predicted_nodes": n_pred / n_docs if n_docs else 0.0,
        "docs_without_prediction": sum(1 for i in gold if not closed[i]),
        "per_node_tp_fp_fn": per_node,
    }
