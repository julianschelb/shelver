# methods/hierarchical_gliclass/zero_shot.py
"""Zero-shot GLiClass: the pretrained model walks down the taxonomy with the paths as label texts.

The walk is that of the hierarchical GLiClass without training, children in the label texts or
extra views (Stepanov et al. 2025; ``hmc/methods/gliclass/gliclass_zs.py``). Tuning chooses the
expand threshold, the number of children, the normalisation and the threshold on development
documents; a tie goes to the setting with fewer passes, as in the research script.

Example:
    ```python
    from shelver import ZeroShotGLiClass

    model = ZeroShotGLiClass(taxonomy, model="edge").tune(dev)
    model.predict(["Black holes bend the light of the stars behind them."])
    ```
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from shelver.corpus import Corpus
from shelver.methods.hierarchical_gliclass.decoding import count_passes, per_doc_norm, top_list
from shelver.methods.hierarchical_gliclass.tuning import setting_grid, tune
from shelver.methods.hierarchical_gliclass.walk import replay
from shelver.methods.hierarchical_gliclass.walker import GLiClassWalker, WalkConfig
from shelver.registry import method_info

PASS_DIGITS = 2
"""Passes per document are compared at this precision for the tie-break, as the research script."""
HF1_DIGITS = 5
"""The dev hF1 is compared at this precision, so that near ties go to fewer passes."""

# =============================================================================
# ZeroShotGLiClass
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class ZeroShotGLiClassConfig(WalkConfig):
    """Settings of zero-shot GLiClass: the backbone, the walk and its tuning grid."""


class ZeroShotGLiClass(GLiClassWalker):
    """GLiClass without training: it walks down the taxonomy and decides which children apply.

    Args:
        taxonomy: The taxonomy.
        config: A ``ZeroShotGLiClassConfig``.
        scorer: A decision model to use instead of loading GLiClass (for tests and research).
        **kwargs: A ``preset`` (``"default"``, ``"base"`` or ``"edge"``), runtime choices and
            settings, as for every ``Classifier``.
    """

    info = method_info("zero-shot-gliclass")
    config_class = ZeroShotGLiClassConfig
    presets: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "default": {},
        "base": {"model": "base"},
        "edge": {"model": "edge"},
    }
    tunable: ClassVar[frozenset[str]] = frozenset(
        {"expand_thresholds", "max_children", "per_doc_norm", "dev_max"}
    )
    summary_fields: ClassVar[tuple[str, ...]] = ("model",)
    config: ZeroShotGLiClassConfig

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        c = self.config
        _, tree, labels = self._structures()
        decisions, _ = self._walk(
            labels, dev.ids, dev.texts, min(c.expand_thresholds), max(c.max_children)
        )
        passes = {
            (t, k): round(
                sum(count_passes(tree, d, t, k) for d in decisions) / max(1, len(decisions)),
                PASS_DIGITS,
            )
            for t in c.expand_thresholds
            for k in c.max_children
        }

        def rank(hf1: float, setting: dict[str, Any]) -> tuple[float, ...]:
            return (
                round(hf1, HF1_DIGITS),
                -passes[(setting["expand_threshold"], setting["max_children"])],
            )

        tuned = tune(
            dev.ids,
            dev.gold(),
            tree.parent,
            lambda j, s: replay(tree, decisions[j], s["expand_threshold"], s["max_children"]),
            setting_grid(c.expand_thresholds, c.max_children, (0.0,)),
            per_doc=c.per_doc_norm,
            rank=rank,
        )
        setting = tuned.setting
        return {
            **setting,
            "dev_hf1": round(tuned.dev_hf1, HF1_DIGITS),
            "passes_per_doc": passes[(setting["expand_threshold"], setting["max_children"])],
        }

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        c = self.config
        if self.threshold_tuned:
            t, k, norm = (
                self.settings["expand_threshold"],
                self.settings["max_children"],
                self.settings["per_doc_norm"],
            )
        else:
            grid = sorted(c.expand_thresholds)
            t, k, norm = (0.1 if 0.1 in grid else grid[0]), max(c.max_children), False
        _, tree, labels = self._structures()
        decisions, _ = self._walk(labels, corpus.ids, corpus.texts, t, k)
        out = []
        for d in decisions:
            items = top_list(replay(tree, d, t, k), top)
            out.append(dict(per_doc_norm(items) if norm else items))
        return out
