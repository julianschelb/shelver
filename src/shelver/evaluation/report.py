# evaluation/report.py
"""Reports of an evaluation, and comparisons of two or more of them.

A ``Report`` holds every metric of the research evaluator, the scores per training-frequency
band, and per document the predicted and gold sets, which the paired bootstrap of
``Report.compare`` needs. Values are fractions in the object and percentages in print.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from shelver.errors import CorpusError, MethodNotAvailableError, did_you_mean
from shelver.evaluation.bands import BAND_TITLES, BANDS, BandScores
from shelver.evaluation.bootstrap import paired_bootstrap
from shelver.taxonomy import Taxonomy

if TYPE_CHECKING:
    import pandas as pd

METRIC_TITLES = {
    "hf1": "hF1",
    "macro_f1": "macro F1",
    **{k: f"band {v}" for k, v in BAND_TITLES.items()},
}

# =============================================================================
# Report
# =============================================================================


@dataclass(frozen=True, repr=False)
class Report:
    """The evaluation of one method on one set of labelled documents.

    Attributes:
        name: The method, or ``"predictions"``.
        n_docs: The number of documents.
        threshold: The decision threshold.
        threshold_source: Where the threshold came from, such as ``"tuned on dev"``.
        hf1: Hierarchical F1.
        h_precision: Hierarchical precision.
        h_recall: Hierarchical recall.
        macro_f1: Mean F1 over the nodes in the gold labels.
        macro_f1_per_level: Macro F1 per level.
        nodes_per_level: Gold nodes per level.
        inconsistency: Share of documents whose prediction misses a parent before closure.
        avg_predicted_nodes: Predicted nodes per document, ancestors included.
        docs_without_prediction: Documents without any predicted node.
        per_node: Node to (true positives, false positives, false negatives).
        bands: Scores per training-frequency band, or ``None`` without training counts.
        taxonomy: The taxonomy of the nodes.
        train_counts: Training documents per node, if known.
        documents: Per document, its id, the closed prediction and the gold set.
    """

    name: str
    n_docs: int
    threshold: float
    threshold_source: str
    hf1: float
    h_precision: float
    h_recall: float
    macro_f1: float
    macro_f1_per_level: Mapping[int, float]
    nodes_per_level: Mapping[int, int]
    inconsistency: float
    avg_predicted_nodes: float
    docs_without_prediction: int
    per_node: Mapping[str, tuple[int, int, int]]
    bands: Mapping[str, BandScores] | None
    taxonomy: Taxonomy = field(compare=False)
    train_counts: Mapping[str, int] | None = field(default=None, compare=False)
    documents: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = field(
        default=(), compare=False
    )

    # ---------- Views ----------

    @property
    def nodes(self) -> pd.DataFrame:
        """One row per gold node: name, level, training documents, tp, fp, fn, P, R and F1."""
        import pandas as pd

        rows = []
        for node, (tp, fp, fn) in self.per_node.items():
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            rows.append(
                {
                    "node": node,
                    "name": self.taxonomy.name(node) if node in self.taxonomy else node,
                    "level": self.taxonomy.level(node) if node in self.taxonomy else None,
                    "train_documents": (self.train_counts or {}).get(node, 0)
                    if self.train_counts is not None
                    else None,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": p,
                    "recall": r,
                    "f1": 2 * p * r / (p + r) if p + r else 0.0,
                }
            )
        return pd.DataFrame(rows).sort_values(["level", "node"]).reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        """The metrics under the keys of the research ``metrics.json``, plus the bands."""
        out: dict[str, Any] = {
            "threshold": self.threshold,
            "test_docs": self.n_docs,
            "hf1": self.hf1,
            "h_precision": self.h_precision,
            "h_recall": self.h_recall,
            "macro_f1": self.macro_f1,
            "inconsistency": self.inconsistency,
            "macro_f1_per_level": {str(k): v for k, v in self.macro_f1_per_level.items()},
            "nodes_per_level_test": {str(k): v for k, v in self.nodes_per_level.items()},
            "avg_predicted_nodes": self.avg_predicted_nodes,
            "docs_without_prediction": self.docs_without_prediction,
            "per_node_tp_fp_fn": {n: list(v) for n, v in self.per_node.items()},
        }
        if self.bands is not None:
            out["bands"] = {
                k: {
                    "gold": b.gold,
                    "pred": b.predicted,
                    "precision": b.precision,
                    "recall": b.recall,
                    "f1": b.f1,
                    "ap": b.ap,
                }
                for k, b in self.bands.items()
            }
        return out

    # ---------- Comparison ----------

    def compare(
        self,
        other: Report,
        *,
        resamples: int = 1000,
        seed: int = 13,
        confidence: float = 0.95,
    ) -> Comparison:
        """Compare with another report on the same documents by a paired bootstrap.

        Args:
            other: The report of the other method.
            resamples: The number of resamples.
            seed: The seed of the resampling.
            confidence: The coverage of the intervals.

        Returns:
            The differences (this report minus the other) with their intervals.

        Raises:
            CorpusError: If the two reports cover different documents.
        """
        mine = {i: (p, g) for i, p, g in self.documents}
        theirs = {i: (p, g) for i, p, g in other.documents}
        if set(mine) != set(theirs):
            only = len(set(mine) ^ set(theirs))
            raise CorpusError(
                f"the reports cover different documents ({only} documents are in only one of "
                "them). A paired comparison needs the same documents."
            )
        ids = [i for i, _, _ in self.documents]
        rows = paired_bootstrap(
            [mine[i] for i in ids],
            [theirs[i] for i in ids],
            self.train_counts,
            resamples=resamples,
            seed=seed,
            confidence=confidence,
        )
        return Comparison(self.name, other.name, len(ids), resamples, confidence, rows)

    # ---------- Printing ----------

    def __repr__(self) -> str:
        return (
            f"Report({self.name} on {self.n_docs:,} documents: hF1 {_pct(self.hf1)}, "
            f"macro F1 {_pct(self.macro_f1)})"
        )

    def __str__(self) -> str:
        lines = [
            f"Report: {self.name} on {self.n_docs:,} documents, threshold {self.threshold:.3g} "
            f"({self.threshold_source})",
            "",
            f"{'':10}{'hP':>7}{'hR':>7}{'hF1':>7}{'macro F1':>11}",
            f"{'overall':10}{_pct(self.h_precision):>7}{_pct(self.h_recall):>7}"
            f"{_pct(self.hf1):>7}{_pct(self.macro_f1):>11}",
            "",
            "macro F1 per level",
        ]
        for level, value in self.macro_f1_per_level.items():
            n = self.nodes_per_level.get(level, 0)
            lines.append(
                f"  level {level:<4}{_pct(value):>7}   ({n:,} {'node' if n == 1 else 'nodes'})"
            )
        if self.bands is not None:
            lines += ["", "F1 per training-frequency band"]
            for _, _, key in BANDS:
                b = self.bands.get(key)
                if b is None:
                    continue
                precision = "n.a." if b.precision is None else _pct(b.precision)
                lines.append(
                    f"  {BAND_TITLES[key]:<13}{_pct(b.f1):>7}   (precision {precision}, recall "
                    f"{_pct(b.recall)}, AP {_pct(b.ap)}; {b.gold:,} gold pairs)"
                )
        without = self.docs_without_prediction / self.n_docs if self.n_docs else 0.0
        lines += [
            "",
            f"inconsistency {_pct(self.inconsistency)}%, {self.avg_predicted_nodes:.1f} predicted "
            f"nodes per document, {_pct(without)}% of documents without a prediction",
        ]
        return "\n".join(lines)


# =============================================================================
# Comparison
# =============================================================================


@dataclass(frozen=True, repr=False)
class Comparison:
    """The differences between two methods on the same documents, with bootstrap intervals.

    Attributes:
        first: The first method (the minuend).
        second: The second method.
        n_docs: The number of documents.
        resamples: The number of bootstrap resamples.
        confidence: The coverage of the intervals.
        rows: Metric to (difference, lower bound, upper bound), as fractions.
    """

    first: str
    second: str
    n_docs: int
    resamples: int
    confidence: float
    rows: Mapping[str, tuple[float, float, float]]

    def __getitem__(self, metric: str) -> tuple[float, float, float]:
        return self.rows[metric]

    def significant(self, metric: str = "hf1") -> bool:
        """Whether the interval of a metric excludes 0."""
        _, lo, hi = self.rows[metric]
        return lo > 0 or hi < 0

    def __repr__(self) -> str:
        diff, lo, hi = self.rows["hf1"]
        return (
            f"Comparison({self.first} minus {self.second}: hF1 {_signed(diff)} "
            f"[{_signed(lo)}, {_signed(hi)}])"
        )

    def __str__(self) -> str:
        lines = [
            f"{self.first} minus {self.second} on {self.n_docs:,} documents",
            f"paired bootstrap over documents, {self.resamples:,} resamples, "
            f"{round(100 * self.confidence)}% intervals, in points",
            "",
            f"{'':22}{'difference':>11}   interval",
        ]
        for key, (diff, lo, hi) in self.rows.items():
            title = METRIC_TITLES.get(key, key)
            lines.append(f"{title:22}{_signed(diff):>11}   [{_signed(lo)}, {_signed(hi)}]")
        return "\n".join(lines)


# =============================================================================
# ComparisonTable
# =============================================================================


@dataclass(frozen=True, repr=False)
class ComparisonTable:
    """Several methods evaluated on the same documents, each compared with a baseline.

    Attributes:
        names: The method names, in order.
        reports: The report of each method.
        baseline: The position of the baseline.
        comparisons: Method name to its comparison with the baseline.
    """

    names: tuple[str, ...]
    reports: tuple[Report, ...]
    baseline: int
    comparisons: Mapping[str, Comparison]

    def __getitem__(self, name: str) -> Report:
        if name not in self.names:
            raise MethodNotAvailableError(
                f"no method {name!r} in the table.{did_you_mean(name, self.names)} The methods "
                f"are: {', '.join(self.names)}."
            )
        return self.reports[self.names.index(name)]

    def to_frame(self) -> pd.DataFrame:
        """One row per method with hP, hR, hF1, macro F1 and, with bands, F1 per band."""
        import pandas as pd

        rows = []
        for name, r in zip(self.names, self.reports):
            row: dict[str, Any] = {
                "method": name,
                "hP": r.h_precision,
                "hR": r.h_recall,
                "hF1": r.hf1,
                "macro F1": r.macro_f1,
            }
            for key, b in (r.bands or {}).items():
                row[f"F1 band {key}"] = b.f1
            rows.append(row)
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        return f"ComparisonTable({len(self.names)} methods, baseline {self.names[self.baseline]})"

    def __str__(self) -> str:
        base = self.names[self.baseline]
        n = self.reports[0].n_docs if self.reports else 0
        width = max([len(x) for x in self.names] + [6]) + 2
        confidence = next(iter(self.comparisons.values())).confidence if self.comparisons else 0.95
        lines = [
            f"{n:,} documents; arrows: the {100 * confidence:.0f}% interval of the paired bootstrap "
            f"against {base} excludes 0 (no correction for multiple comparisons)",
            "",
            f"{'method':<{width}}{'hP':>7}{'hR':>7}{'hF1':>9}{'macro F1':>11}",
        ]
        for name, r in zip(self.names, self.reports):
            c = self.comparisons.get(name)
            lines.append(
                f"{name:<{width}}{_pct(r.h_precision):>7}{_pct(r.h_recall):>7}"
                f"{_pct(r.hf1) + _arrow(c, 'hf1'):>9}{_pct(r.macro_f1) + _arrow(c, 'macro_f1'):>11}"
            )
        return "\n".join(lines)


# =============================================================================
# Helpers
# =============================================================================


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _signed(x: float) -> str:
    return f"{100 * x:+.1f}"


def _arrow(comparison: Comparison | None, metric: str) -> str:
    if comparison is None or metric not in comparison.rows:
        return "  "
    diff, lo, hi = comparison.rows[metric]
    if lo > 0:
        return " ↑"
    if hi < 0:
        return " ↓"
    return "  "
