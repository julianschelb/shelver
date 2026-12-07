# methods/combination/fusion.py
"""The fusion: a monotone gradient-boosted model over the scores of several methods and the name match.

Every (document, node) candidate gets features (``explore/i01_stacking.py`` of the research repo):

- per member method: the propagated score (the best in the node's subtree), the raw score, the rank
  as 1 / (1 + rank), the sum of the children's scores, the scored nodes in the subtree, and the
  nodes the member predicts for the document;
- per node: log training documents, level, log children, whether it is a leaf;
- lexical: whether the node's name, a child's name, or how many descendants' names occur in the text;
- per document: log words.

The model (``HistGradientBoostingClassifier``, 200 iterations, learning rate 0.06, 15 leaves, at
least 80 samples per leaf, L2 2.0) is monotone in the scores, the ranks and the own name match. It is
fitted on the development documents, bagged over two halves: each half's model scores the other
half, which tunes the threshold out of fold, and both models, averaged, score new documents. Scores
are passed up the taxonomy so that predictions stay consistent (Appendix F.7 of the paper).
"""

from __future__ import annotations

import math
import pickle
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError, NotFittedError
from shelver.evaluation.thresholds import propagate
from shelver.methods.base import Classifier
from shelver.methods.lexical.name_match import NameMatcher
from shelver.methods.members import fit_members, load_members, save_members
from shelver.predictions import top_scores
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

RESEARCH_SEED = 13
"""The seed of ``explore/i01_stacking.py``: the negatives' subsample, the model and the halves."""

MEMBER_FEATURES: tuple[tuple[str, int], ...] = (
    ("propagated", 1),
    ("raw", 1),
    ("rank", 1),
    ("child_sum", 0),
    ("subtree_scored", 0),
    ("predicted_nodes", 0),
)
"""The features of every member, with the monotonicity constraint of each (1: increasing)."""

NODE_FEATURES: tuple[tuple[str, int], ...] = (
    ("log_train_docs", 0),
    ("level", 0),
    ("log_children", 0),
    ("leaf", 0),
    ("name_match", 1),
    ("child_name_match", 0),
    ("descendant_name_matches", 0),
    ("log_words", 0),
)
"""The features of the node, the name match and the document, with their constraints."""

# =============================================================================
# Fusion
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class FusionConfig(Config):
    """Settings of the fusion (``gbdt_mono`` of the research code)."""

    seed: int = RESEARCH_SEED
    """Seed of the negatives' subsample, the model and the two halves (13 in the research code),
    and of a held-out development set."""
    max_iter: int = 200
    """Boosting iterations."""
    learning_rate: float = 0.06
    """Learning rate of the boosting."""
    max_leaf_nodes: int = 15
    """Leaves per tree."""
    min_samples_leaf: int = 80
    """Samples per leaf at least."""
    l2_regularization: float = 2.0
    """L2 regularisation of the leaves."""
    min_negatives: int = 200_000
    """Negatives kept at least; above five times the positives, negatives are subsampled and weighted."""


class Fusion(Classifier):
    """A monotone boosted model over the scores of several methods and the name match.

    Args:
        taxonomy: The taxonomy.
        config: A ``FusionConfig``.
        members: The methods to combine, such as ``[HierarchicalGLiClass(...), Annif(...)]``.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.

    Example:
        ```python
        model = Fusion(taxonomy, members=[HierarchicalGLiClass(taxonomy), Annif(taxonomy)])
        model.fit(train, dev=dev)
        ```
    """

    info = method_info("fusion")
    config_class: ClassVar[type[Config]] = FusionConfig
    uses_callbacks = True
    config: FusionConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: FusionConfig | None = None,
        *,
        members: Sequence[Classifier] = (),
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self.members = list(members)
        self.models: list[Any] = []

    @property
    def monotone(self) -> list[int]:
        """The monotonicity constraint of every feature, in the order of the feature matrix."""
        per_member = [c for _, c in MEMBER_FEATURES] * len(self.members)
        return per_member + [c for _, c in NODE_FEATURES]

    # ---------- Features ----------

    def _member_features(
        self, raw: Mapping[str, float], threshold: float
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], int]:
        """Of one member and document: the propagated scores, the reciprocal ranks, the sums of
        the children's scores, the scored nodes in each subtree, and the predicted nodes."""
        tax, parent = self.taxonomy, self.taxonomy.parent_map()
        prop = propagate(raw.items(), parent)
        order = sorted(prop, key=lambda n: (-prop[n], tax.level(n), n))
        rank = {n: 1.0 / (1 + r) for r, n in enumerate(order)}
        child_sum: dict[str, float] = {}
        for n, s in prop.items():
            if parent[n] != ROOT:
                child_sum[parent[n]] = child_sum.get(parent[n], 0.0) + s
        subtree: Counter[str] = Counter()
        for n in raw:
            a = n
            while a in parent and a != ROOT:
                subtree[a] += 1
                a = parent[a]
        predicted = sum(1 for s in prop.values() if s >= threshold)
        return prop, rank, child_sum, dict(subtree), predicted

    def _features(self, corpus: Corpus) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """The candidate features of a corpus: (matrix, document index of each row, node of each
        row); the columns follow ``MEMBER_FEATURES`` per member, then ``NODE_FEATURES``."""
        if not self.members:
            raise ConfigError(
                "Fusion needs member methods: Fusion(taxonomy, members=[method, ...])."
            )
        tax = self.taxonomy
        parent = tax.parent_map()
        counts: dict[str, int] = dict(self.label_counts or {})
        matcher = NameMatcher({n: tax.name(n) for n in tax.nodes})
        member_scores = [m.predict_scores(corpus) for m in self.members]
        rows, docs, nodes = [], [], []
        for j, d in enumerate(corpus):
            matched = matcher.match(d.text)
            child_match: set[str] = set()
            descendant_matches: Counter[str] = Counter()
            for n in matched:
                p = parent[n]
                if p != ROOT:
                    child_match.add(p)
                while p != ROOT:
                    descendant_matches[p] += 1
                    p = parent[p]
            per_member = []
            candidates: set[str] = set()
            for m, scores in zip(self.members, member_scores):
                raw = scores[j]
                features = self._member_features(raw, m.threshold)
                candidates |= set(features[0])
                per_member.append((raw, *features))
            for n in matched:
                candidates |= {n, *tax.ancestors(n)}
            words = math.log1p(len(d.text.split()))
            for n in sorted(candidates):
                row: list[float] = []
                for raw, prop, rank, child_sum, subtree, predicted in per_member:
                    row += [
                        prop.get(n, 0.0),
                        raw.get(n, 0.0),
                        rank.get(n, 0.0),
                        child_sum.get(n, 0.0),
                        subtree.get(n, 0),
                        predicted,
                    ]
                kids = len(tax.children(n))
                row += [
                    math.log1p(counts.get(n, 0)),
                    tax.level(n),
                    math.log1p(kids),
                    float(not kids),
                    float(n in matched),
                    float(n in child_match),
                    descendant_matches.get(n, 0),
                    words,
                ]
                rows.append(row)
                docs.append(j)
                nodes.append(n)
        width = len(self.monotone)
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), width), np.asarray(docs), nodes

    def _fit_model(self, x: np.ndarray, y: np.ndarray) -> Any:
        from sklearn.ensemble import HistGradientBoostingClassifier

        c = self.config
        rng = np.random.default_rng(c.seed)
        pos, neg = np.where(y)[0], np.where(~y)[0]
        keep = max(5 * len(pos), c.min_negatives)
        w_neg = 1.0
        if len(neg) > keep:
            w_neg = len(neg) / keep
            neg = rng.choice(neg, keep, replace=False)
        idx = np.concatenate([pos, neg])
        weights = np.concatenate([np.ones(len(pos)), np.full(len(neg), w_neg)])
        model = HistGradientBoostingClassifier(
            max_iter=c.max_iter,
            learning_rate=c.learning_rate,
            max_leaf_nodes=c.max_leaf_nodes,
            min_samples_leaf=c.min_samples_leaf,
            l2_regularization=c.l2_regularization,
            monotonic_cst=self.monotone,
            early_stopping=False,
            random_state=c.seed,
        )
        return model.fit(x[idx], y[idx], sample_weight=weights)

    def _consistent(
        self, scores: np.ndarray, docs: np.ndarray, nodes: Sequence[str], n_docs: int
    ) -> list[dict[str, float]]:
        """The scores of every document, a parent raised to its best child where both are scored."""
        out: list[dict[str, float]] = [{} for _ in range(n_docs)]
        for s, j, n in zip(scores, docs, nodes):
            out[j][n] = float(s)
        tax = self.taxonomy
        for d in out:
            for n in sorted(d, key=lambda n: -tax.level(n)):
                p = tax.parent(n)
                if p != ROOT and p in d and d[n] > d[p]:
                    d[p] = d[n]
        return out

    # ---------- Hooks ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        fit_members(self.members, train, dev, callbacks=callbacks)

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        fit_members(self.members, None, dev)
        x, docs, nodes = self._features(dev)
        gold = list(dev.gold().values())
        y = np.array([n in gold[j] for j, n in zip(docs, nodes)])
        half = np.random.default_rng(self.config.seed).permutation(len(dev)) % 2 == 0
        out_of_fold = np.zeros(len(y))
        self.models = []
        for side in (half, ~half):
            rows = side[docs]
            model = self._fit_model(x[rows], y[rows])
            out_of_fold[~rows] = model.predict_proba(x[~rows])[:, 1]
            self.models.append(model)
        scores = self._consistent(out_of_fold, docs, nodes, len(dev))
        return {**self._threshold_for(dev, scores), "candidates": len(y)}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        if not self.models:
            raise NotFittedError("Fusion is not tuned yet: call fit(train, dev=...) or tune(dev).")
        x, docs, nodes = self._features(corpus)
        mean = (
            np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)
            if len(x)
            else np.zeros(0)
        )
        return [top_scores(s, top) for s in self._consistent(mean, docs, nodes, len(corpus))]

    def _save_state(self, folder: Path) -> None:
        save_members(self.members, folder)
        (folder / "fusion.pkl").write_bytes(pickle.dumps({"models": self.models}))

    def _load_state(self, folder: Path) -> None:
        self.members = load_members(folder, self.runtime)
        if (folder / "fusion.pkl").exists():
            # Written by save; a model folder is trusted like any pickled model.
            self.models = pickle.loads((folder / "fusion.pkl").read_bytes())["models"]
