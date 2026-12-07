# evaluation/__init__.py
"""Evaluation: the protocol of the paper, reports, and comparisons by a paired bootstrap.

Exports:

- ``evaluate``: a model or its predictions on labelled documents, as a ``Report``;
- ``tune_threshold``: the threshold with the best hF1 on development predictions;
- ``compare``: several methods in one ``ComparisonTable``;
- ``Report``, ``Comparison``, ``ComparisonTable``, ``BandScores``: the result objects;
- ``THRESHOLDS``, ``BANDS``: the threshold grid and the training-frequency bands.

The submodule ``shelver.evaluation.metrics`` is the line-by-line port of the research
evaluator and works on plain dicts.
"""

from shelver.evaluation.bands import BANDS, BandScores
from shelver.evaluation.evaluate import compare, evaluate, tune_threshold
from shelver.evaluation.report import Comparison, ComparisonTable, Report
from shelver.evaluation.thresholds import THRESHOLDS

__all__ = [
    "BANDS",
    "THRESHOLDS",
    "BandScores",
    "Comparison",
    "ComparisonTable",
    "Report",
    "compare",
    "evaluate",
    "tune_threshold",
]
