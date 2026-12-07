# methods/combination/hybrid.py
"""The hybrid: a trained method for nodes with enough training documents, a zero-shot one for the rest.

A node takes the trained method's score if at least ``tau`` training documents carry it, and the
zero-shot method's score otherwise, since trained methods rarely predict nodes they saw few times
(Section 4.2 of the paper). The trained method keeps its threshold; ``tau`` and the zero-shot
threshold are tuned on the development documents, the threshold by an exact sweep, a tie going to
the smaller ``tau``. The output scores are mapped so that the tuned decision is kept by any threshold
between 5e-5 and 0.99: below a source's threshold into [0, 5e-5), at or above it into [0.99, 1]. A
port of ``hmc/hybrid.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ShelverError
from shelver.evaluation.metrics import close, f1
from shelver.evaluation.thresholds import THRESHOLDS
from shelver.methods.base import Classifier
from shelver.methods.combination._members import fit_members, load_members, save_members
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

T_DESC = sorted(THRESHOLDS, reverse=True)

# =============================================================================
# Hybrid
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class HybridConfig(Config):
    """Settings of the hybrid."""

    taus: tuple[float, ...] = (0, 1, 2, 5, 10, 20, 50, 100, math.inf)
    """The grid of the training documents a node needs to take the trained method's score."""


def mapped(s: float, t: float) -> float:
    """The monotone map that pins a source's decision at its threshold ``t``."""
    s = min(max(s, 0.0), 1.0)
    return 5e-5 * s / t if s < t else 0.99 + 0.01 * min(1.0, (s - t) / (1.0 - t)) if t < 1 else 1.0


def sweep(
    ids: Sequence[str],
    fixed: Mapping[str, set[str]],
    var: Mapping[str, list[tuple[float, str]]],
    gold: Mapping[str, set[str]],
    parent: Mapping[str, str],
) -> np.ndarray:
    """hF1 at every threshold (descending) of the variable source, with the fixed source's closed sets."""
    tp_at, pred_at = np.zeros(len(T_DESC)), np.zeros(len(T_DESC))
    n_gold = sum(len(gold[i]) for i in ids)
    for i in ids:
        closed, g = set(fixed[i]), gold[i]
        tp, n_pred = len(closed & g), len(closed)
        v, k = var[i], 0
        for j, t in enumerate(T_DESC):
            while k < len(v) and v[k][0] >= t:
                n = v[k][1]
                k += 1
                while n != "ROOT" and n in parent and n not in closed:
                    closed.add(n)
                    n_pred += 1
                    tp += n in g
                    n = parent[n]
            tp_at[j] += tp
            pred_at[j] += n_pred
    return np.array([f1(int(tp_at[j]), int(pred_at[j]), n_gold)[0] for j in range(len(T_DESC))])


class Hybrid(Classifier):
    """A trained method for frequent nodes, a zero-shot method for rare and unseen ones.

    Args:
        taxonomy: The taxonomy.
        trained: The trained method, such as ``Hydra``.
        zero_shot: The zero-shot method, such as ``LLMTraversal``.
        config: A ``HybridConfig``.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("hybrid")
    config_class: ClassVar[type[Config]] = HybridConfig
    config: HybridConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        trained: Any = None,
        zero_shot: Any = None,
        config: HybridConfig | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self.members = [m for m in (trained, zero_shot) if m is not None]

    def _check(self) -> tuple[Any, Any]:
        if len(self.members) != 2:
            raise ShelverError(
                "Hybrid needs a trained method and a zero-shot method: Hybrid(taxonomy, trained, zero_shot)."
            )
        return self.members[0], self.members[1]

    def _counts(self) -> dict[str, int]:
        trained, _ = self._check()
        counts = trained.label_counts or self.label_counts or {}
        return {n: int(c) for n, c in counts.items()}

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        fit_members(self.members, train, dev)

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        trained, zero_shot = self._check()
        if not trained.is_fitted or not zero_shot.is_fitted:
            fit_members(self.members, None, dev)
        ids = list(dev.ids)
        sup = dict(zip(ids, trained.predict_scores(dev)))
        zs = dict(zip(ids, zero_shot.predict_scores(dev)))
        ntr = self._counts()
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        parent = self.taxonomy.parent_map()
        t_sup = trained.threshold
        best: dict[str, Any] | None = None
        for tau in self.config.taus:
            fixed = {
                i: close(
                    {n for n, s in sup[i].items() if s >= t_sup and ntr.get(n, 0) >= tau}, parent
                )
                for i in ids
            }
            var = {
                i: sorted(((s, n) for n, s in zs[i].items() if ntr.get(n, 0) < tau), reverse=True)
                for i in ids
            }
            if any(var[i] for i in ids):
                scores = sweep(ids, fixed, var, gold, parent)
                j = max(
                    k for k in range(len(scores)) if scores[k] == scores.max()
                )  # the lowest threshold of a tie
                hf1, t_zs = float(scores[j]), T_DESC[j]
            else:
                hf1 = f1(
                    sum(len(fixed[i] & gold[i]) for i in ids),
                    sum(len(fixed[i]) for i in ids),
                    sum(len(gold[i]) for i in ids),
                )[0]
                t_zs = zero_shot.threshold
            if best is None or hf1 > best["dev_hf1"]:
                best = {"tau": tau, "t_trained": t_sup, "t_zero_shot": t_zs, "dev_hf1": hf1}
        if best is None:
            raise ShelverError("the grid of taus is empty.")
        return {**best, "threshold": 0.5}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        trained, zero_shot = self._check()
        s = self.settings or {
            "tau": 10,
            "t_trained": trained.threshold,
            "t_zero_shot": zero_shot.threshold,
        }
        ntr = self._counts()
        out = []
        for sup, zs in zip(trained.predict_scores(corpus), zero_shot.predict_scores(corpus)):
            scores = {
                n: mapped(v, s["t_trained"]) for n, v in sup.items() if ntr.get(n, 0) >= s["tau"]
            }
            scores.update(
                {n: mapped(v, s["t_zero_shot"]) for n, v in zs.items() if ntr.get(n, 0) < s["tau"]}
            )
            out.append(dict(sorted(scores.items(), key=lambda x: -x[1])[:top]))
        return out

    def _save_state(self, folder: Path) -> None:
        save_members(self.members, folder)

    def _load_state(self, folder: Path) -> None:
        self.members = load_members(folder, self.runtime.device)
