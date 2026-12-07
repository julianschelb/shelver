# methods/hierarchical_gliclass/tuning.py
"""Tuning by replay: every setting of the grid evaluated exactly on recorded decisions.

A setting is an expand threshold, a number of children, the bottom-up weight, the parameter of a
decoder or view, and whether scores are divided by each document's best score. For every setting
the decision threshold is tuned for hF1, and the setting with the best development hF1 wins; the
first in the order of the grid wins a tie. The order follows the research scripts: the parameter
of a view or of the bottom-up weight outermost for the walk (``hmc/methods/hgli/pilot.py``), and the
decoder's parameter outermost with the weight inside for decoders E and G
(``explore/i31_decode.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from shelver.evaluation.thresholds import best_threshold
from shelver.methods.hierarchical_gliclass.decoding import per_doc_norm, top_list

Make = Callable[[int, dict[str, Any]], Mapping[str, float]]
"""Scores of document ``j`` under a setting."""

# =============================================================================
# Grid
# =============================================================================


@dataclass(frozen=True)
class Tuned:
    """The best setting, its development hF1 and the development predictions it gives."""

    dev_hf1: float
    setting: dict[str, Any]
    predictions: dict[str, list[tuple[str, float]]]


def settings(
    expand_thresholds: Sequence[float],
    max_children: Sequence[int],
    bottom_up: Sequence[float],
    extra: tuple[str, Sequence[Any]] | None = None,
    lam_inside: bool = False,
) -> Iterator[dict[str, Any]]:
    """The settings of a grid in the research order (without per-document normalisation)."""
    name, values = extra if extra is not None else ("", [None])
    for x in values:
        outer = [None] if lam_inside else list(bottom_up)
        for lam_outer in outer:
            for t in sorted(expand_thresholds):
                for k in sorted(max_children):
                    for lam in list(bottom_up) if lam_inside else [lam_outer]:
                        setting = {"expand_threshold": t, "max_children": k, "bottom_up": lam}
                        if name:
                            setting[name] = x
                        yield setting


def tune(
    ids: Sequence[str],
    gold: Mapping[str, set[str]],
    parent: Mapping[str, str],
    make: Make,
    grid: Iterator[dict[str, Any]],
    per_doc: Sequence[bool] = (False, True),
    top: int = 200,
) -> Tuned:
    """The best setting of the grid on development documents."""
    best: Tuned | None = None
    for setting in grid:
        raw = {i: top_list(make(j, setting), top) for j, i in enumerate(ids)}
        for norm in per_doc:
            preds = {i: per_doc_norm(items) if norm else items for i, items in raw.items()}
            threshold, hf1 = best_threshold(preds, gold, parent)
            if best is None or hf1 > best.dev_hf1:
                best = Tuned(hf1, {**setting, "per_doc_norm": norm, "threshold": threshold}, preds)
    if best is None:
        raise ValueError("the tuning grid is empty.")
    return best
