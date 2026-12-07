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

import logging
import random
import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from shelver.backbones.embedder import NodeVectors
from shelver.callbacks import notify
from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.methods.hierarchical_gliclass.config import PRESETS, HGLiClassConfig
from shelver.methods.hierarchical_gliclass.decoding import (
    average,
    combine_direct,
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
from shelver.methods.hierarchical_gliclass.tuning import setting_grid, tune
from shelver.methods.hierarchical_gliclass.walk import Decisions, Scorer, replay
from shelver.methods.hierarchical_gliclass.walker import GLiClassWalker
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

if TYPE_CHECKING:
    from shelver.methods.hierarchical_gliclass.ensemble import HierarchicalGLiClassEnsemble

logger = logging.getLogger("shelver")

ENCODER_BATCH = 16
"""Documents per batch of the dense encoder, as in the research caches."""
ENCODER_BATCH_TOKENS = 16384
"""Tokens per batch of the dense encoder."""

Views = tuple[list[list[Decisions]], list[dict[str, float]] | None, float]
"""Per walk the decisions of every document, the direct scores if any, and passes per document."""

# =============================================================================
# HierarchicalGLiClass
# =============================================================================


class HierarchicalGLiClass(GLiClassWalker):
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
    presets = PRESETS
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
    summary_fields: ClassVar[tuple[str, ...]] = (
        "model",
        "label_children",
        "label_depth",
        "bottom_up",
    )
    uses_callbacks = True
    config: HGLiClassConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: HGLiClassConfig | None = None,
        *,
        scorer: Scorer | None = None,
        encoder: Any = None,
        loss: Loss | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, scorer=scorer, **kwargs)
        self._encoder = encoder
        self._loss = loss
        self._trained = False
        self._node_vectors = NodeVectors()
        self.budget: dict[str, int] = {}

    # ---------- Backbones ----------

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
                precision=self.runtime.precision_for("fp16"),
                batch_size=ENCODER_BATCH,
                max_tokens=c.embedder_max_tokens,
                max_batch_tokens=ENCODER_BATCH_TOKENS,
            )
        return self._encoder

    def _label_texts(self) -> LabelTexts:
        c = self.config
        labels = LabelTexts(self.taxonomy, c.label_children, c.label_depth, c.label_words)
        if c.needs_embeddings:
            labels.set_node_vectors(
                self.taxonomy.nodes, self._node_vectors.matrix(self.taxonomy, self.encoder)
            )
        return labels

    def _structures_key(self) -> tuple[Any, ...]:
        return (*super()._structures_key(), self.config.needs_embeddings)

    def _document_labels(self, keys: Sequence[str], texts: Sequence[str]) -> LabelTexts:
        """The label texts for these documents, with their similarities to the nodes if needed."""
        _, _, labels = self._structures()
        if not self.config.needs_embeddings:
            return labels
        return labels.for_documents(keys, self.encoder.encode(texts))

    # ---------- Views and decoding ----------

    def _views(
        self, keys: Sequence[str], texts: Sequence[str], setting: Mapping[str, Any] | None = None
    ) -> Views:
        """The decisions of the walks and the extra views; the loosest walk unless ``setting``."""
        scorer, tree, _ = self._structures()
        c = self.config
        labels = self._document_labels(keys, texts)
        if setting is None:
            t, k = min(c.expand_thresholds), max(c.max_children)
        else:
            t, k = setting["expand_threshold"], setting["max_children"]
        walks = []
        passes_per_doc = 0.0
        for r in range(c.walks):
            decisions, passes = self._walk(
                labels, keys, texts, t, k, walk_index=r if c.walks > 1 else None
            )
            passes_per_doc = passes_per_doc or passes  # the first walk's count, as the pilot
            if c.entry_points:
                decisions, _ = entry_decisions(
                    scorer, tree, labels, keys, texts, decisions, c.entry_points
                )
            walks.append(decisions)
        direct = direct_scores(scorer, tree, labels, keys, texts, c.direct) if c.direct else None
        return walks, direct, passes_per_doc

    def _decode(
        self,
        tree: ChunkTree,
        walks: Sequence[Sequence[Decisions]],
        direct: Sequence[Mapping[str, float]] | None,
        j: int,
        setting: Mapping[str, Any],
    ) -> dict[str, float]:
        """The node scores of document ``j`` under a setting."""
        c = self.config
        t, k, lam = setting["expand_threshold"], setting["max_children"], setting["bottom_up"]
        per_walk = []
        for decisions in walks:
            if c.decoder == "relative":
                per_walk.append(relative(tree, decisions[j], t, k, lam, setting["rho"]))
            elif c.decoder == "expected_hf1":
                per_walk.append(expected_hf1(tree, decisions[j], t, k, lam, setting["alpha"]))
            else:
                per_walk.append(replay(tree, decisions[j], t, k, lam))
        scores = per_walk[0] if len(per_walk) == 1 else average(per_walk)
        if direct is not None:
            scores = combine_direct(tree, scores, direct[j], setting["beta"])
        return scores

    def _setting_grid(self) -> Iterator[dict[str, Any]]:
        c = self.config
        if c.direct:
            return setting_grid(
                c.expand_thresholds, c.max_children, c.bottom_up, ("beta", c.direct_weights)
            )
        if c.decoder != "walk":
            name = "rho" if c.decoder == "relative" else "alpha"
            return setting_grid(
                c.expand_thresholds,
                c.max_children,
                c.bottom_up,
                (name, c.decoder_values),
                bottom_up_innermost=True,
            )
        return setting_grid(c.expand_thresholds, c.max_children, c.bottom_up)

    def _default_setting(self) -> dict[str, Any]:
        """The setting before tuning: the first of every grid, 0.1 as expand threshold if offered."""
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
            setting["rho" if c.decoder == "relative" else "alpha"] = c.decoder_values[0]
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
        _, tree, _ = self._structures()
        walks, direct, passes_per_doc = self._views(dev.ids, dev.texts)
        tuned = tune(
            dev.ids,
            dev.gold(),
            tree.parent,
            lambda j, s: self._decode(tree, walks, direct, j, s),
            self._setting_grid(),
            per_doc=self.config.per_doc_norm,
        )
        return {
            **tuned.setting,
            "dev_hf1": tuned.dev_hf1,
            "passes_per_doc": round(passes_per_doc, 2),
        }

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        setting = self.settings if self.threshold_tuned else self._default_setting()
        _, tree, _ = self._structures()
        walks, direct, _ = self._views(
            corpus.ids, corpus.texts, setting if self._walks_directly(setting) else None
        )
        out = []
        for j in range(len(corpus)):
            items = top_list(self._decode(tree, walks, direct, j, setting), top)
            out.append(dict(per_doc_norm(items) if setting["per_doc_norm"] else items))
        return out

    def _train(self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        import torch

        c = self.config
        devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
        # The caller's random state is restored afterwards; inside, the seeding follows the
        # research code.
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(c.seed)
            rng = random.Random(c.seed)
            scorer = self.scorer  # loaded right after the seed, as in the research code
            with torch.random.fork_rng(devices=devices):  # loading bge-m3 must not shift it
                _, tree, _ = self._structures()
                labels = self._document_labels(train_set.ids, train_set.texts)
            gold = list(train_set.gold().values())
            prior = prior_logits(tree.parent, gold) if c.logit_adjustment else None

            def on_epoch_end(epoch: int, record: dict[str, Any]) -> bool:
                if c.eval_every_epoch and dev is not None:
                    record["dev_hf1"] = self._tune(dev)["dev_hf1"]
                    scorer.model.train()
                return notify(callbacks, self, epoch, record)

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
        scorer, tree, _ = self._structures()
        labels = self._document_labels(corpus.ids, corpus.texts)
        wanted = [teacher_forced_nodes(tree, gold) for gold in corpus.gold().values()]
        return children_decisions(scorer, tree, labels, corpus.ids, corpus.texts, wanted)

    @classmethod
    def ensemble(
        cls, models: Sequence[HierarchicalGLiClass], **kwargs: Any
    ) -> HierarchicalGLiClassEnsemble:
        """Average the path scores of several models (pilot variant K2); tune it with ``tune(dev)``.

        Raises:
            ConfigError: Without models.
        """
        # Imported here: the ensemble module builds on this one.
        from shelver.methods.hierarchical_gliclass.ensemble import HierarchicalGLiClassEnsemble

        if not models:
            raise ConfigError("an ensemble needs at least one model.")
        return HierarchicalGLiClassEnsemble(
            models[0].taxonomy, models[0].config, members=models, **kwargs
        )

    # ---------- Persistence ----------

    def _state(self) -> dict[str, Any]:
        return {"trained": self._trained, "budget": self.budget}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        self._trained = bool(state.get("trained"))
        self.budget = dict(state.get("budget") or {})

    def _save_state(self, folder: Path) -> None:
        if self._trained:
            if self._scorer is None and self._weights is not None:
                shutil.copytree(self._weights, folder / "model")  # not loaded: copy the files
            else:
                self.scorer.save(folder / "model")
        self._node_vectors.save(folder)

    def _load_state(self, folder: Path) -> None:
        if self._trained:
            self._weights = folder / "model"
        self._node_vectors = NodeVectors.load(folder)
