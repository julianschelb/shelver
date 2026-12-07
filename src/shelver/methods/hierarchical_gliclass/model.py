# methods/hierarchical_gliclass/model.py
"""The hierarchical GLiClass: GLiClass fine-tuned on the decisions of a top-down walk.

GLiClass encodes a document together with a list of label texts in one pass and returns one
probability per label. The hierarchical GLiClass keeps its architecture and trains it on the
decisions of a walk through the taxonomy, so that one model scores nodes with many, few and no
training documents (Section 4.3 of the paper):

- **Label texts:** the path of a node; an inner node lists names of its descendants
  (``label_texts.py``).
- **Training:** an item pairs a document with the children of one node; binary cross-entropy over
  the children (``items.py``, ``losses.py``, ``training.py``).
- **Inference:** the walk; a node scores the product of the decisions along its path, optionally
  after a bottom-up flow of evidence (``walk.py``, ``decoding.py``, ``extensions.py``).
- **Tuning:** the walk settings and the threshold on development documents, by replay
  (``tuning.py``).

Example:
    ```python
    from shelver import HierarchicalGLiClass, load_example

    data = load_example()
    model = HierarchicalGLiClass(data.taxonomy, model="edge").fit(data.train, dev=data.dev)
    print(model.predict(["Black holes bend the light of the stars behind them."])[0])
    ```
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ShelverError
from shelver.methods.base import Classifier
from shelver.methods.hierarchical_gliclass.config import HGLiClassConfig
from shelver.methods.hierarchical_gliclass.config import presets as all_presets
from shelver.methods.hierarchical_gliclass.decoding import (
    average,
    combine_direct,
    count_passes,
    expected_hf1,
    per_doc_norm,
    relative,
    top_list,
)
from shelver.methods.hierarchical_gliclass.extensions import (
    children_decisions,
    direct_scores,
    entry_decisions,
    teacher_forced_nodes,
)
from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.methods.hierarchical_gliclass.losses import Loss, prior_logits
from shelver.methods.hierarchical_gliclass.training import train
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.methods.hierarchical_gliclass.tuning import settings, tune
from shelver.methods.hierarchical_gliclass.walk import Decisions, decide, replay
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

logger = logging.getLogger("shelver")

Views = tuple[list[list[Decisions]], list[dict[str, float]] | None, float]
"""Per walk the decisions of every document, the direct scores if any, and passes per document."""

# =============================================================================
# HierarchicalGLiClass
# =============================================================================


class HierarchicalGLiClass(Classifier):
    """GLiClass fine-tuned on the walk through the taxonomy; the recommended method.

    Without training documents, ``fit(dev=dev)`` tunes the pretrained model as a zero-shot
    classifier with children-aware label texts.

    Args:
        taxonomy: The taxonomy.
        config: An ``HGLiClassConfig``; by default the ``"recommended"`` preset.
        scorer: A decision model to use instead of loading GLiClass (for tests and research).
        encoder: A dense encoder to use instead of loading bge-m3.
        loss: A training loss ``(logits, targets, mask) -> loss``.
        **kwargs: A ``preset``, runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("hierarchical-gliclass")
    config_class = HGLiClassConfig
    presets = all_presets()
    default_preset = "recommended"
    tunable: ClassVar[frozenset[str]] = frozenset(
        {
            "expand_thresholds",
            "max_children",
            "per_doc_norm",
            "bottom_up",
            "entry_points",
            "direct",
            "direct_weights",
            "walks",
            "decoder",
            "decoder_grid",
            "dev_max",
        }
    )
    summary_fields: ClassVar[tuple[str, ...]] = ("model", "children", "depth", "bottom_up")
    config: HGLiClassConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: HGLiClassConfig | None = None,
        *,
        scorer: Any = None,
        encoder: Any = None,
        loss: Loss | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self._scorer = scorer
        self._encoder = encoder
        self._loss = loss
        self._weights: Path | None = None
        self._trained = False
        self._labels: LabelTexts | None = None
        self._tree: ChunkTree | None = None
        self._node_vectors: dict[str, np.ndarray] = {}
        self.budget: dict[str, int] = {}

    # ---------- Backbones ----------

    @property
    def scorer(self) -> Any:
        """The decision model, loaded on first use."""
        if self._scorer is None:
            from shelver.backbones.gliclass import GLiClassScorer, resolve_gliclass

            c = self.config
            if self._weights is not None:
                repo, revision = str(self._weights), None
            else:
                repo, revision = resolve_gliclass(c.model, c.language, c.revision)
            batch = self.runtime.batch_size
            self._scorer = GLiClassScorer(
                repo,
                revision,
                device=self.runtime.resolved_device(),
                batch_size=32 if batch == "auto" else int(batch),
                max_length=c.max_length,
                min_text_tokens=c.min_text_tokens,
            )
        return self._scorer

    @property
    def encoder(self) -> Any:
        """The dense encoder for relevance, entry points and the direct score, loaded on first use."""
        if self._encoder is None:
            from shelver.backbones.embedder import DenseEncoder

            c = self.config
            self._encoder = DenseEncoder(
                c.embedder,
                c.embedder_revision,
                device=self.runtime.resolved_device(),
                batch_size=16,
                max_tokens=c.embedder_max_tokens,
                max_batch_tokens=16384,
            )
        return self._encoder

    def _structures(self) -> tuple[Any, ChunkTree, LabelTexts]:
        """The scorer, the chunk tree and the label texts, rebuilt when the taxonomy grew."""
        tax, c = self.taxonomy, self.config
        if (
            self._tree is None
            or self._labels is None
            or self._tree.version != tax.version
            or len(self._tree.parent) != len(tax)
        ):
            labels = LabelTexts(tax, c.children, c.depth, c.words)
            scorer = self.scorer
            self._tree = ChunkTree(
                tax, labels, scorer.label_tokens, scorer.label_budget, c.chunk_size
            )
            if c.needs_embeddings:
                missing = [n for n in tax.nodes if n not in self._node_vectors]
                if missing:
                    vectors = self.encoder.encode([tax.path_text(n) for n in missing])
                    self._node_vectors.update(zip(missing, vectors))
                labels.set_node_vectors(
                    tax.nodes, np.stack([self._node_vectors[n] for n in tax.nodes])
                )
            self._labels = labels
        return self.scorer, self._tree, self._labels

    def _embed(self, keys: Sequence[str], texts: Sequence[str]) -> None:
        """Similarities of these documents to every node, for the label texts and the extra views."""
        _, _, labels = self._structures()
        if self.config.needs_embeddings:
            labels.sims = {}
            labels.add_documents(keys, self.encoder.encode(texts))

    # ---------- Views and decoding ----------

    def _views(
        self, keys: Sequence[str], texts: Sequence[str], setting: Mapping[str, Any] | None = None
    ) -> Views:
        """The decisions of the walks and the extra views; the loosest walk unless ``setting``."""
        scorer, tree, labels = self._structures()
        c = self.config
        self._embed(keys, texts)
        if setting is None:
            t, k = min(c.expand_thresholds), max(c.max_children)
        else:
            t, k = setting["expand_threshold"], setting["max_children"]
        scorer.model.eval()
        walks = []
        ppd = 0.0
        for r in range(c.walks):
            dec, ppd_r = decide(
                scorer, tree, labels, keys, texts, t, k, walk_index=r if c.walks > 1 else None
            )
            ppd = ppd or ppd_r
            if c.entry_points:
                dec, _ = entry_decisions(scorer, tree, labels, keys, texts, dec, c.entry_points)
            walks.append(dec)
        dirs = direct_scores(scorer, tree, labels, keys, texts, c.direct) if c.direct else None
        return walks, dirs, ppd

    def _decode(
        self,
        tree: ChunkTree,
        walks: Sequence[Sequence[Decisions]],
        dirs: Sequence[Mapping[str, float]] | None,
        j: int,
        setting: Mapping[str, Any],
    ) -> dict[str, float]:
        """The node scores of document ``j`` under a setting."""
        c = self.config
        t, k, lam = setting["expand_threshold"], setting["max_children"], setting["bottom_up"]
        per_walk = []
        for dec in walks:
            if c.decoder == "relative":
                per_walk.append(relative(tree, dec[j], t, k, lam, setting["rho"]))
            elif c.decoder == "expected_hf1":
                per_walk.append(expected_hf1(tree, dec[j], t, k, lam, setting["alpha"]))
            else:
                per_walk.append(replay(tree, dec[j], t, k, lam))
        scores = per_walk[0] if len(per_walk) == 1 else average(per_walk)
        if dirs is not None:
            scores = combine_direct(tree, scores, dirs[j], setting["beta"])
        return scores

    def _grid(self) -> Any:
        c = self.config
        if c.direct:
            return settings(
                c.expand_thresholds, c.max_children, c.bottom_up, ("beta", c.direct_weights)
            )
        if c.decoder != "walk":
            name = "rho" if c.decoder == "relative" else "alpha"
            return settings(
                c.expand_thresholds, c.max_children, c.bottom_up, (name, c.grid), lam_inside=True
            )
        return settings(c.expand_thresholds, c.max_children, c.bottom_up)

    def _default_setting(self) -> dict[str, Any]:
        c = self.config
        grid = sorted(c.expand_thresholds)
        setting: dict[str, Any] = {
            "expand_threshold": 0.1 if 0.1 in grid else grid[0],
            "max_children": max(c.max_children),
            "bottom_up": c.bottom_up[0],
            "per_doc_norm": False,
        }
        if c.direct:
            setting["beta"] = c.direct_weights[0]
        elif c.decoder != "walk":
            setting["rho" if c.decoder == "relative" else "alpha"] = c.grid[0]
        return setting

    def _walks_directly(self, setting: Mapping[str, Any]) -> bool:
        """Whether a walk with the tuned (t, k) gives the same scores as replaying the loosest walk."""
        c = self.config
        return (
            not setting["bottom_up"]
            and c.decoder == "walk"
            and c.walks == 1
            and not c.entry_points
            and not c.direct
        )

    # ---------- Hooks ----------

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        dev = dev[: self.config.dev_max]
        _, tree, _ = self._structures()
        walks, dirs, ppd = self._views(dev.ids, dev.texts)
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        tuned = tune(
            dev.ids,
            gold,
            tree.parent,
            lambda j, s: self._decode(tree, walks, dirs, j, s),
            self._grid(),
            per_doc=self.config.per_doc_norm,
        )
        return {**tuned.setting, "dev_hf1": tuned.dev_hf1, "passes_per_doc": round(ppd, 2)}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        setting = self.settings if self.threshold_tuned else self._default_setting()
        _, tree, _ = self._structures()
        walks, dirs, _ = self._views(
            corpus.ids, corpus.texts, setting if self._walks_directly(setting) else None
        )
        out = []
        for j in range(len(corpus)):
            items = top_list(self._decode(tree, walks, dirs, j, setting), top)
            out.append(dict(per_doc_norm(items) if setting["per_doc_norm"] else items))
        return out

    def _train(self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        import torch

        c = self.config
        torch.manual_seed(c.seed)
        rng = random.Random(c.seed)
        scorer = self.scorer  # loaded right after the seed, as in the research code
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        _, tree, labels = self._structures()
        self._embed(train_set.ids, train_set.texts)
        train_sims = labels.sims
        gold = [d.labels for d in train_set if isinstance(d, LabelledDocument)]
        prior = prior_logits(tree.parent, gold) if c.logit_adjustment else None
        torch.set_rng_state(cpu_state)  # loading bge-m3 must not shift the training randomness
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

        def on_epoch_end(epoch: int, record: dict[str, Any]) -> bool:
            if c.eval_every_epoch and dev is not None:
                record["dev_hf1"] = self._tune(dev)["dev_hf1"]
                labels.sims = train_sims
                scorer.model.train()
            return any(bool(cb.on_epoch_end(self, epoch, record)) for cb in callbacks)

        self.history, self.budget = train(
            scorer,
            tree,
            labels,
            gold,
            train_set.texts,
            train_set.ids,
            c,
            rng,
            prior=prior,
            loss=self._loss,
            show_progress=self.runtime.progress,
            on_epoch_end=on_epoch_end,
        )
        self._trained = True

    # ---------- Research helpers ----------

    def decisions(self, docs: Any, *, teacher_forced: bool = False) -> list[Decisions]:
        """The decisions of the loosest walk, or the teacher-forced decisions among the children of
        the root and of every gold node (which needs labelled documents)."""
        from shelver.inputs import as_corpus

        corpus = as_corpus(docs, taxonomy=self.taxonomy, labelled=teacher_forced)
        if not teacher_forced:
            return self._views(corpus.ids, corpus.texts)[0][0]
        scorer, tree, labels = self._structures()
        self._embed(corpus.ids, corpus.texts)
        wanted = [
            teacher_forced_nodes(tree, d.labels) for d in corpus if isinstance(d, LabelledDocument)
        ]
        return children_decisions(scorer, tree, labels, corpus.ids, corpus.texts, wanted)

    @classmethod
    def ensemble(
        cls, models: Sequence[HierarchicalGLiClass], **kwargs: Any
    ) -> HierarchicalGLiClassEnsemble:
        """Average the path scores of several models (pilot variant K2); tune it with ``tune(dev)``."""
        if not models:
            raise ShelverError("an ensemble needs at least one model.")
        return HierarchicalGLiClassEnsemble(
            models[0].taxonomy, models[0].config, members=models, **kwargs
        )

    # ---------- Persistence ----------

    def _save_state(self, folder: Path) -> None:
        if self._trained:
            self.scorer.save(folder / "model")
        if self._node_vectors:
            nodes = sorted(self._node_vectors)
            np.save(folder / "node_vectors.npy", np.stack([self._node_vectors[n] for n in nodes]))
            (folder / "node_vectors.json").write_text(json.dumps(nodes))
        (folder / "hgliclass.json").write_text(
            json.dumps({"trained": self._trained, "budget": self.budget})
        )

    def _load_state(self, folder: Path) -> None:
        extra = folder / "hgliclass.json"
        info = json.loads(extra.read_text()) if extra.exists() else {}
        self._trained = bool(info.get("trained"))
        self.budget = dict(info.get("budget") or {})
        if self._trained:
            self._weights = folder / "model"
        if (folder / "node_vectors.npy").exists():
            nodes = json.loads((folder / "node_vectors.json").read_text())
            self._node_vectors = dict(zip(nodes, np.load(folder / "node_vectors.npy")))


# =============================================================================
# HierarchicalGLiClassEnsemble
# =============================================================================


class HierarchicalGLiClassEnsemble(HierarchicalGLiClass):
    """Several hierarchical GLiClass models whose path scores are averaged (pilot variant K2).

    The members keep their own weights and label texts; the ensemble tunes the walk settings and
    the threshold on the averaged scores. Build one with ``HierarchicalGLiClass.ensemble``.
    """

    info = method_info("hierarchical-gliclass-ensemble")

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: HGLiClassConfig | None = None,
        *,
        members: Sequence[HierarchicalGLiClass] = (),
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self.members = list(members)

    def _views(
        self, keys: Sequence[str], texts: Sequence[str], setting: Mapping[str, Any] | None = None
    ) -> Views:
        walks: list[list[Decisions]] = []
        ppd = 0.0
        for member in self.members:
            member_walks, _, member_ppd = member._views(keys, texts)
            walks.extend(member_walks)
            ppd += member_ppd
        return walks, None, ppd

    def _structures(self) -> tuple[Any, ChunkTree, LabelTexts]:
        if not self.members:
            raise ShelverError("the ensemble has no members.")
        return self.members[0]._structures()

    def _grid(self) -> Any:
        c = self.config
        return settings(c.expand_thresholds, c.max_children, c.bottom_up, lam_inside=True)

    def _train(self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        for member in self.members:
            if not member.is_fitted:
                member.fit(train_set, dev, callbacks=callbacks)

    def _walks_directly(self, setting: Mapping[str, Any]) -> bool:
        return False

    def _save_state(self, folder: Path) -> None:
        for i, member in enumerate(self.members):
            member.save(folder / "members" / str(i))

    def _load_state(self, folder: Path) -> None:
        root = folder / "members"
        paths = sorted(root.iterdir(), key=lambda p: int(p.name)) if root.exists() else []
        self.members = [HierarchicalGLiClass.load(p, device=self.runtime.device) for p in paths]


# =============================================================================
# ZeroShotGLiClass
# =============================================================================


class ZeroShotGLiClass(HierarchicalGLiClass):
    """GLiClass without training: it walks down the taxonomy and decides which children apply.

    The label text of a node is its path. Tuning chooses the expand threshold, the number of
    children, the normalisation and the threshold on development documents; a tie goes to the
    setting with fewer passes, as in ``hmc/methods/gliclass/gliclass_zs.py``.
    """

    info = method_info("zero-shot-gliclass")
    presets = {
        "default": {"children": "none"},
        "base": {"children": "none", "model": "base"},
        "edge": {"children": "none", "model": "edge"},
    }
    default_preset = "default"
    summary_fields: ClassVar[tuple[str, ...]] = ("model",)

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        c = self.config
        dev = dev[: c.dev_max]
        _, tree, _ = self._structures()
        walks, _, _ = self._views(dev.ids, dev.texts)
        dec = walks[0]
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        results = []
        from shelver.evaluation.thresholds import best_threshold

        for t in sorted(c.expand_thresholds):
            for k in sorted(c.max_children):
                raw = {i: top_list(replay(tree, d, t, k), 200) for i, d in zip(dev.ids, dec)}
                passes = round(sum(count_passes(tree, d, t, k) for d in dec) / max(1, len(dec)), 2)
                for norm in c.per_doc_norm:
                    preds = {i: per_doc_norm(x) if norm else x for i, x in raw.items()}
                    threshold, hf1 = best_threshold(preds, gold, tree.parent)
                    results.append(
                        {
                            "expand_threshold": t,
                            "max_children": k,
                            "bottom_up": 0.0,
                            "per_doc_norm": norm,
                            "threshold": threshold,
                            "dev_hf1": round(hf1, 5),
                            "passes_per_doc": passes,
                        }
                    )
        return max(results, key=lambda r: (r["dev_hf1"], -r["passes_per_doc"]))

    def _train(self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        raise ShelverError(
            "ZeroShotGLiClass does not train; use HierarchicalGLiClass to fine-tune."
        )
