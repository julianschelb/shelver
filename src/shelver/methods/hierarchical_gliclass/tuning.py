# methods/hierarchical_gliclass/tuning.py
"""Tuning by replay: every setting of the grid evaluated exactly on recorded decisions.

A setting is a dict with these keys:

- ``expand_threshold`` (``t`` in the paper) and ``max_children`` (``k``): the walk;
- ``bottom_up``: the weight lambda of the bottom-up flow;
- ``beta`` (the weight of the direct score), ``rho`` (decoder E) or ``alpha`` (decoder G): the
  parameter of a view or a decoder, with the names of the research scripts;
- ``per_doc_norm``: whether the scores of a document are divided by its best score.

For every setting the decision threshold is tuned for hF1, and the setting with the best
development hF1 wins; the first in the order of the grid wins a tie. The order follows the research
scripts: the parameter of a view or of the bottom-up weight outermost for the walk
(``hmc/methods/hgli/pilot.py``), and the decoder's parameter outermost with the weight innermost for
decoders E and G (``explore/i31_decode.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from shelver.errors import ConfigError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.hierarchical_gliclass.decoding import per_doc_norm, top_list
from shelver.predictions import TOP_NODES

Make = Callable[[int, dict[str, Any]], Mapping[str, float]]
"""Scores of document ``j`` under a setting."""

Rank = Callable[[float, dict[str, Any]], tuple[float, ...]]
"""The rank of a setting from its development hF1; larger is better."""

# =============================================================================
# Grid
# =============================================================================


@dataclass(frozen=True)
class Tuned:
    """The best setting, with its threshold, and its development hF1."""

    dev_hf1: float
    setting: dict[str, Any]


def setting_grid(
    expand_thresholds: Sequence[float],
    max_children: Sequence[int],
    bottom_up: Sequence[float],
    extra: tuple[str, Sequence[Any]] | None = None,
    bottom_up_innermost: bool = False,
) -> Iterator[dict[str, Any]]:
    """The settings of a grid in the research order, without per-document normalisation.

    Args:
        expand_thresholds: The grid of ``t``.
        max_children: The grid of ``k``.
        bottom_up: The grid of lambda.
        extra: The name and the grid of a view's or a decoder's parameter, such as
            ``("beta", (0.5, 0.8, 1.0))``.
        bottom_up_innermost: Vary lambda innermost (decoders E and G), not outermost.
    """
    name, values = extra if extra is not None else ("", [None])
    for x in values:
        outer = [None] if bottom_up_innermost else list(bottom_up)
        for lam_outer in outer:
            for t in sorted(expand_thresholds):
                for k in sorted(max_children):
                    for lam in list(bottom_up) if bottom_up_innermost else [lam_outer]:
                        setting = {"expand_threshold": t, "max_children": k, "bottom_up": lam}
                        if name:
                            setting[name] = x
                        yield setting


def tune(
    ids: Sequence[str],
    gold: Mapping[str, Collection[str]],
    parent: Mapping[str, str],
    make: Make,
    grid: Iterable[dict[str, Any]],
    per_doc: Sequence[bool] = (False, True),
    top: int = TOP_NODES,
    rank: Rank | None = None,
) -> Tuned:
    """The best setting of the grid on development documents.

    Args:
        ids: The development document ids.
        gold: Their labels.
        parent: Node to parent.
        make: The scores of a document under a setting.
        grid: The settings, in the order that decides ties.
        per_doc: Whether to try the per-document normalisation, for every setting.
        top: Nodes kept per document.
        rank: The rank of a setting; the dev hF1 by default.

    Raises:
        ConfigError: For an empty grid.
    """
    best: tuple[tuple[float, ...], Tuned] | None = None
    for setting in grid:
        raw = {i: top_list(make(j, setting), top) for j, i in enumerate(ids)}
        for norm in per_doc:
            preds = {i: per_doc_norm(items) if norm else items for i, items in raw.items()}
            threshold, hf1 = best_threshold(preds, gold, parent)
            tried = {**setting, "per_doc_norm": norm, "threshold": threshold}
            key = rank(hf1, tried) if rank is not None else (hf1,)
            if best is None or key > best[0]:
                best = (key, Tuned(hf1, tried))
    if best is None:
        raise ConfigError("the tuning grid is empty: give every grid of the config a value.")
    return best[1]
