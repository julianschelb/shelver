# methods/combination/hybrid.py
"""The hybrid: a trained method for nodes with enough training documents, a zero-shot one for the rest.

A node takes the trained method's score if at least ``min_train_docs`` training documents carry it
(tau in the paper), and the zero-shot method's score otherwise, since trained methods rarely
predict nodes they saw few times (Section 4.2 of the paper). The trained method keeps its
threshold; ``min_train_docs`` and the zero-shot threshold are tuned on the development documents,
the threshold by an exact sweep, a tie going to the smaller ``min_train_docs``. The output scores are mapped so that the tuned decision is kept by any threshold
between 5e-5 and 0.99: below a source's threshold into [0, 5e-5), at or above it into [0.99, 1]. A
port of ``hmc/hybrid.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.evaluation.metrics import THRESHOLDS, close, f1
from shelver.methods.base import Classifier
from shelver.methods.members import fit_members, load_members, save_members
from shelver.predictions import top_scores
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

THRESHOLDS_DESCENDING = sorted(THRESHOLDS, reverse=True)
"""The research threshold grid, highest first, as the sweep lowers the threshold."""
BELOW = 5e-5
"""Scores below a source's threshold map into [0, BELOW)."""
ABOVE = 0.99
"""Scores at or above a source's threshold map into [ABOVE, 1]."""
ABOVE_WIDTH = 0.01
"""1 - ABOVE, written out so that the map gives the research code's values to the last bit."""
OUTPUT_THRESHOLD = 0.5
"""The hybrid's own threshold; any value in [BELOW, ABOVE) keeps the tuned decisions."""
DEFAULT_MIN_TRAIN_DOCS = 10
"""The cut before tuning, in the middle of the grid."""

# =============================================================================
# Hybrid
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class HybridConfig(Config):
    """Settings of the hybrid."""

    min_train_docs: tuple[int | None, ...] = (0, 1, 2, 5, 10, 20, 50, 100, None)
    """The grid of the training documents a node needs to take the trained method's score (tau
    in the paper); ``None``: no node takes it."""

    def validate(self) -> None:
        """Check that the grid has a value."""
        super().validate()
        if not self.min_train_docs:
            raise ConfigError("HybridConfig: the min_train_docs grid needs a value.")


def takes_trained(count: int, min_train_docs: int | None) -> bool:
    """Whether a node with ``count`` training documents takes the trained method's score."""
    return min_train_docs is not None and count >= min_train_docs


def mapped(score: float, threshold: float) -> float:
    """The monotone map that pins a source's decision at its threshold."""
    score = min(max(score, 0.0), 1.0)
    if score < threshold:
        return BELOW * score / threshold
    if threshold >= 1:
        return 1.0
    return ABOVE + ABOVE_WIDTH * min(1.0, (score - threshold) / (1.0 - threshold))


def sweep(
    ids: Sequence[str],
    fixed: Mapping[str, set[str]],
    variable: Mapping[str, list[tuple[float, str]]],
    gold: Mapping[str, frozenset[str]],
    parent: Mapping[str, str],
) -> np.ndarray:
    """hF1 at every threshold (descending) of the variable source, added to the closed sets of the
    fixed source."""
    tp_at, pred_at = np.zeros(len(THRESHOLDS_DESCENDING)), np.zeros(len(THRESHOLDS_DESCENDING))
    n_gold = sum(len(gold[i]) for i in ids)
    for i in ids:
        closed, g = set(fixed[i]), gold[i]
        tp, n_pred = len(closed & g), len(closed)
        v, k = variable[i], 0
        for j, t in enumerate(THRESHOLDS_DESCENDING):
            while k < len(v) and v[k][0] >= t:
                n = v[k][1]
                k += 1
                while n != ROOT and n in parent and n not in closed:
                    closed.add(n)
                    n_pred += 1
                    tp += n in g
                    n = parent[n]
            tp_at[j] += tp
            pred_at[j] += n_pred
    return np.array(
        [f1(int(tp_at[j]), int(pred_at[j]), n_gold)[0] for j in range(len(THRESHOLDS_DESCENDING))]
    )


class Hybrid(Classifier):
    """A trained method for frequent nodes, a zero-shot method for rare and unseen ones.

    Args:
        taxonomy: The taxonomy.
        config: A ``HybridConfig``.
        trained: The trained method, such as ``Hydra``.
        zero_shot: The zero-shot method, such as ``LLMTraversal``.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.

    Example:
        ```python
        model = Hybrid(taxonomy, trained=Hydra(taxonomy), zero_shot=ZeroShotGLiClass(taxonomy))
        model.fit(train, dev=dev)
        ```
    """

    info = method_info("hybrid")
    config_class: ClassVar[type[Config]] = HybridConfig
    uses_callbacks = True
    config: HybridConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: HybridConfig | None = None,
        *,
        trained: Classifier | None = None,
        zero_shot: Classifier | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self.members = [m for m in (trained, zero_shot) if m is not None]

    def _sources(self) -> tuple[Any, Any]:
        if len(self.members) != 2:
            raise ConfigError(
                "Hybrid needs a trained method and a zero-shot method: "
                "Hybrid(taxonomy, trained=..., zero_shot=...)."
            )
        return self.members[0], self.members[1]

    def _train_counts(self) -> dict[str, int]:
        trained, _ = self._sources()
        counts = trained.label_counts or self.label_counts or {}
        return {n: int(c) for n, c in counts.items()}

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        fit_members(self.members, train, dev, callbacks=callbacks)

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        trained, zero_shot = self._sources()
        if not trained.is_fitted or not zero_shot.is_fitted:
            fit_members(self.members, None, dev)
        ids = list(dev.ids)
        trained_scores = dict(zip(ids, trained.predict_scores(dev)))
        zero_shot_scores = dict(zip(ids, zero_shot.predict_scores(dev)))
        counts = self._train_counts()
        gold = dev.gold()
        parent = self.taxonomy.parent_map()
        trained_threshold = trained.threshold
        best: dict[str, Any] = {"dev_hf1": float("-inf")}
        for cut in self.config.min_train_docs:
            fixed = {
                i: close(
                    {
                        n
                        for n, s in trained_scores[i].items()
                        if s >= trained_threshold and takes_trained(counts.get(n, 0), cut)
                    },
                    parent,
                )
                for i in ids
            }
            variable = {
                i: sorted(
                    (
                        (s, n)
                        for n, s in zero_shot_scores[i].items()
                        if not takes_trained(counts.get(n, 0), cut)
                    ),
                    reverse=True,
                )
                for i in ids
            }
            if any(variable[i] for i in ids):
                scores = sweep(ids, fixed, variable, gold, parent)
                j = int(np.flatnonzero(scores == scores.max())[-1])  # a tie: the lowest threshold
                hf1, zero_shot_threshold = float(scores[j]), THRESHOLDS_DESCENDING[j]
            else:
                hf1 = f1(
                    sum(len(fixed[i] & gold[i]) for i in ids),
                    sum(len(fixed[i]) for i in ids),
                    sum(len(gold[i]) for i in ids),
                )[0]
                zero_shot_threshold = zero_shot.threshold
            if hf1 > best["dev_hf1"]:
                best = {
                    "min_train_docs": cut,
                    "t_trained": trained_threshold,
                    "t_zero_shot": zero_shot_threshold,
                    "dev_hf1": hf1,
                }
        return {**best, "threshold": OUTPUT_THRESHOLD}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        trained, zero_shot = self._sources()
        s: Mapping[str, Any] = (
            self.settings
            if self.threshold_tuned
            else {
                "min_train_docs": DEFAULT_MIN_TRAIN_DOCS,
                "t_trained": trained.threshold,
                "t_zero_shot": zero_shot.threshold,
            }
        )
        counts = self._train_counts()
        cut = s["min_train_docs"]
        out = []
        for from_trained, from_zero_shot in zip(
            trained.predict_scores(corpus), zero_shot.predict_scores(corpus)
        ):
            scores = {
                n: mapped(v, s["t_trained"])
                for n, v in from_trained.items()
                if takes_trained(counts.get(n, 0), cut)
            }
            scores.update(
                {
                    n: mapped(v, s["t_zero_shot"])
                    for n, v in from_zero_shot.items()
                    if not takes_trained(counts.get(n, 0), cut)
                }
            )
            out.append(top_scores(scores, top))
        return out

    def _save_state(self, folder: Path) -> None:
        save_members(self.members, folder)

    def _load_state(self, folder: Path) -> None:
        self.members = load_members(folder, self.runtime)
