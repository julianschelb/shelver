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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ShelverError
from shelver.evaluation.thresholds import best_threshold, propagate
from shelver.methods.base import Classifier
from shelver.methods.combination._members import fit_members, load_members, save_members
from shelver.methods.lexical.name_match import NameMatcher
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

# =============================================================================
# Fusion
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class FusionConfig(Config):
    """Settings of the fusion (``gbdt_mono`` of the research code)."""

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
        members: The methods to combine, such as ``[HierarchicalGLiClass(...), Annif(...)]``.
        config: A ``FusionConfig``.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("fusion")
    config_class: ClassVar[type[Config]] = FusionConfig
    config: FusionConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        members: Sequence[Any] = (),
        config: FusionConfig | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self.members = list(members)
        self.models: list[Any] = []
        self.monotone: list[int] = []

    # ---------- Features ----------

    def features(self, corpus: Corpus) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """The candidate features of a corpus: (matrix, document index of each row, node of each row)."""
        if not self.members:
            raise ShelverError("Fusion needs member methods: Fusion(taxonomy, [method, ...]).")
        tax = self.taxonomy
        parent = tax.parent_map()
        counts: dict[str, int] = dict(self.label_counts or {})
        matcher = NameMatcher({n: tax.name(n) for n in tax.nodes})
        member_scores = [m.predict_scores(corpus) for m in self.members]
        rows, docs, nodes = [], [], []
        self.monotone = [1, 1, 1, 0, 0, 0] * len(self.members) + [0, 0, 0, 0, 1, 0, 0, 0]
        for j, d in enumerate(corpus):
            matched = matcher.match(d.text)
            lex_child: dict[str, int] = {}
            lex_desc: dict[str, int] = {}
            for n in matched:
                p = parent[n]
                if p != ROOT:
                    lex_child[p] = 1
                while p != ROOT:
                    lex_desc[p] = lex_desc.get(p, 0) + 1
                    p = parent[p]
            per_member = []
            candidates: set[str] = set()
            for m, scores in zip(self.members, member_scores):
                raw = scores[j]
                prop = propagate(raw.items(), parent)
                candidates |= set(prop)
                order = sorted(prop, key=lambda n: (-prop[n], tax.level(n)))
                rank = {n: r for r, n in enumerate(order)}
                child_sum: dict[str, float] = {}
                for n, s in prop.items():
                    if parent[n] != ROOT:
                        child_sum[parent[n]] = child_sum.get(parent[n], 0.0) + s
                subtree: dict[str, int] = {}
                for n in raw:
                    a = n
                    while a in parent and a != ROOT:
                        subtree[a] = subtree.get(a, 0) + 1
                        a = parent[a]
                predicted = sum(1 for s in prop.values() if s >= m.threshold)
                per_member.append((raw, prop, rank, child_sum, subtree, predicted))
            for n in matched:
                candidates |= {n, *tax.ancestors(n)}
            words = math.log1p(len(d.text.split()))
            for n in sorted(candidates):
                row: list[float] = []
                for raw, prop, rank, child_sum, subtree, predicted in per_member:
                    r = rank.get(n)
                    row += [
                        prop.get(n, 0.0),
                        raw.get(n, 0.0),
                        0.0 if r is None else 1.0 / (1 + r),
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
                    float(lex_child.get(n, 0)),
                    lex_desc.get(n, 0),
                    words,
                ]
                rows.append(row)
                docs.append(j)
                nodes.append(n)
        return (
            np.asarray(rows, dtype=np.float32).reshape(len(rows), len(self.monotone)),
            np.asarray(docs),
            nodes,
        )

    def _fit_model(self, x: np.ndarray, y: np.ndarray) -> Any:
        from sklearn.ensemble import HistGradientBoostingClassifier

        c = self.config
        rng = np.random.default_rng(13)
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
            random_state=13,
        )
        return model.fit(x[idx], y[idx], sample_weight=weights)

    def _consistent(
        self, scores: np.ndarray, docs: np.ndarray, nodes: Sequence[str]
    ) -> list[dict[str, float]]:
        out: list[dict[str, float]] = [{} for _ in range(int(docs.max()) + 1 if len(docs) else 0)]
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
        fit_members(self.members, train, dev)

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        fit_members(self.members, None, dev)
        x, docs, nodes = self.features(dev)
        gold = [d.labels if isinstance(d, LabelledDocument) else frozenset() for d in dev]
        y = np.array([n in gold[j] for j, n in zip(docs, nodes)])
        half = np.random.default_rng(13).permutation(len(dev)) % 2 == 0
        oof = np.zeros(len(y))
        self.models = []
        for side in (half, ~half):
            rows = side[docs]
            model = self._fit_model(x[rows], y[rows])
            oof[~rows] = model.predict_proba(x[~rows])[:, 1]
            self.models.append(model)
        scores = self._consistent(oof, docs, nodes)
        preds = {
            i: sorted(scores[j].items(), key=lambda kv: -kv[1])
            for j, i in enumerate(dev.ids)
            if j < len(scores)
        }
        gold_map = {d.id: set(g) for d, g in zip(dev, gold)}
        threshold, hf1 = best_threshold(preds, gold_map, self.taxonomy.parent_map())
        return {"threshold": threshold, "dev_hf1": hf1, "candidates": len(y)}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        if not self.models:
            return [{} for _ in corpus]
        x, docs, nodes = self.features(corpus)
        mean = (
            np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)
            if len(x)
            else np.zeros(0)
        )
        scores = self._consistent(mean, docs, nodes)
        scores += [{} for _ in range(len(corpus) - len(scores))]
        return [dict(sorted(s.items(), key=lambda kv: -kv[1])[:top]) for s in scores]

    def _save_state(self, folder: Path) -> None:
        save_members(self.members, folder)
        (folder / "fusion.pkl").write_bytes(
            pickle.dumps({"models": self.models, "monotone": self.monotone})
        )

    def _load_state(self, folder: Path) -> None:
        self.members = load_members(folder, self.runtime.device)
        if (folder / "fusion.pkl").exists():
            state = pickle.loads(
                (folder / "fusion.pkl").read_bytes()
            )  # written by save(); a model folder is trusted
            self.models, self.monotone = state["models"], state["monotone"]
