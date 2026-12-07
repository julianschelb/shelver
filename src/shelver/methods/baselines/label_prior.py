# methods/baselines/label_prior.py
"""The label prior: the score a method reaches without reading the document.

Every document gets the same score per node, namely the share of training documents labelled with
the node, and the nodes above a threshold tuned on the development set are predicted (Section 4.2
of the paper). Its predictions are consistent, since a node is never more frequent than its parent.

Example:
    ```python
    import shelver

    data = shelver.load_example()
    prior = shelver.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    print(shelver.evaluate(prior, data.test))
    ```
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.methods.base import Classifier
from shelver.predictions import top_scores
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

# =============================================================================
# LabelPrior
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class LabelPriorConfig(Config):
    """The label prior has no settings besides the seed, which picks a held-out development set."""


class LabelPrior(Classifier):
    """Scores every node by its share of the training documents, whatever the text.

    Args:
        taxonomy: The taxonomy.
        config: A ``LabelPriorConfig``.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("label-prior")
    config_class = LabelPriorConfig

    def __init__(self, taxonomy: Taxonomy, config: LabelPriorConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self._prior: dict[str, float] = {}

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        counts = train.label_counts()
        self._prior = {n: c / len(train) for n, c in counts.items()}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        best = top_scores(self._prior, top)
        return [dict(best) for _ in corpus]

    def _set_state(self, state: Mapping[str, Any]) -> None:
        # The prior is the training counts divided by the number of training documents, both of
        # which shelver.json holds already; they are restored before this hook runs.
        if self.label_counts is not None and self.trained_on:
            self._prior = {n: c / self.trained_on for n, c in self.label_counts.items()}
