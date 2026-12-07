# methods/base.py
"""The interface every method shares: fit, tune, predict, evaluate, save and load.

A method subclasses ``Classifier`` and implements a few hooks: ``_score`` (node scores for
documents), and for trained methods ``_train``; ``_tune`` when it tunes more than the threshold;
``_state`` and ``_set_state`` for small state kept in ``shelver.json``; ``_save_state`` and
``_load_state`` for files, such as weights. The base class does everything else the same way for
every method: converting and validating inputs, holding out a development set, tuning the
threshold, building ``Predictions``, warning about untuned thresholds and about nodes a model
cannot score, and the saved model folder (``shelver.methods.persistence``).
"""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from shelver.catalogue import MethodInfo
from shelver.config import Config, Precision, Runtime, check_names, resolve_config
from shelver.corpus import Corpus
from shelver.errors import ConfigError, CorpusError, LabelError, NotFittedError, ShelverWarning
from shelver.evaluation.evaluate import evaluate
from shelver.evaluation.thresholds import best_threshold
from shelver.inputs import as_corpus
from shelver.methods import persistence
from shelver.predictions import TOP_NODES, Predictions, top_scores
from shelver.taxonomy import Taxonomy

if TYPE_CHECKING:
    from shelver.evaluation.report import Report

logger = logging.getLogger("shelver")

DEV_FRACTION = 0.1
"""The share of the training documents held out as development set when none is given."""
DEV_MAX = 1000
"""The most training documents held out as development set."""
MIN_DOCS_FOR_SPLIT = 20
"""The fewest training documents from which a development set is held out."""

# =============================================================================
# Classifier
# =============================================================================


class Classifier(ABC):
    """Base class of every method.

    Args:
        taxonomy: The taxonomy whose nodes the method assigns, or the path of a ``taxonomy.tsv``.
        config: A complete config of the method's config class.
        preset: A named preset of the method; ``None`` uses the method's default preset.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or ``"mps"``.
        precision: ``"auto"``, ``"bf16"``, ``"fp16"`` or ``"fp32"``.
        inference_batch_size: Documents per batch when scoring, or ``"auto"``.
        progress: Show progress bars.
        **overrides: Settings of the config, as keyword shortcuts.

    Attributes:
        taxonomy: The taxonomy.
        config: The settings.
        runtime: The device, precision, inference batch size and progress choice.
        threshold: The decision threshold: tuned on dev, or the method's default before tuning.
        threshold_tuned: Whether the threshold was tuned.
        settings: The tuned inference settings, with the threshold and the dev hF1.
        label_counts: Training documents per node, after ``fit`` with training documents.
        trained_on: The number of training documents, if trained.
        tuned_on: The number of development documents of the last tuning.
        history: One dict per epoch of the last training.

    Raises:
        ConfigError: For an unknown preset or setting, a config of the wrong class, or both a
            config and a preset.
    """

    info: ClassVar[MethodInfo]
    config_class: ClassVar[type[Config]] = Config
    presets: ClassVar[Mapping[str, Mapping[str, Any]]] = {"default": {}}
    default_preset: ClassVar[str] = "default"
    tunable: ClassVar[frozenset[str]] = frozenset()
    default_threshold: ClassVar[float] = 0.5
    summary_fields: ClassVar[tuple[str, ...]] = ()
    uses_callbacks: ClassVar[bool] = False
    """Whether training calls the callbacks of ``fit`` (or passes them to the members)."""

    def __init__(
        self,
        taxonomy: Taxonomy | str | Path,
        config: Config | None = None,
        *,
        preset: str | None = None,
        device: str = "auto",
        precision: Precision = "auto",
        inference_batch_size: Any = "auto",
        progress: bool = True,
        **overrides: Any,
    ):
        if isinstance(taxonomy, (str, Path)):
            taxonomy = Taxonomy.from_tsv(taxonomy)
        if not isinstance(taxonomy, Taxonomy):
            raise TypeError(
                f"{type(self).__name__} needs a Taxonomy or the path of a taxonomy.tsv as its "
                f"first argument, not a {type(taxonomy).__name__}."
            )
        self.taxonomy = taxonomy
        if config is None:
            preset = self.default_preset if preset is None else preset
        self.config = resolve_config(self.config_class, config, self.presets, preset, overrides)
        self.preset = preset
        self.runtime = Runtime(device, precision, inference_batch_size, progress)
        self.threshold: float = self.default_threshold
        self.threshold_tuned = False
        self.settings: dict[str, Any] = {}
        self.label_counts: Counter[str] | None = None
        self.trained_on: int | None = None
        self.tuned_on: int | None = None
        self.history: list[dict[str, Any]] = []
        self._known_nodes: frozenset[str] | None = None
        self._warned: set[str] = set()

    # ---------- State ----------

    @property
    def is_fitted(self) -> bool:
        """Whether the model was trained or tuned."""
        return self.trained_on is not None or self.threshold_tuned

    @property
    def trains(self) -> bool:
        """Whether ``fit`` passes training documents to the method (see ``MethodInfo.trains``)."""
        return self.info.trains

    @property
    def requires_training(self) -> bool:
        """Whether the method cannot predict before it is trained."""
        return self.info.requires_training

    # ---------- The verbs ----------

    def fit(self, train: Any = None, dev: Any = None, *, callbacks: Sequence[Any] = ()) -> Self:
        """Train on labelled documents and tune on development documents.

        1. The inputs are converted and checked against the taxonomy.
        2. Without ``dev``, a method that uses training documents holds out 10% of them (at most
           1,000, drawn with the config's seed); a zero-shot method tunes on the training
           documents, which it does not learn from.
        3. A method that uses training documents trains; the training documents per node are
           stored for the frequency bands of a report.
        4. ``tune`` chooses the inference settings and the threshold on ``dev``.

        Args:
            train: Labelled training documents, in any accepted form.
            dev: Labelled development documents.
            callbacks: Objects with ``on_epoch_end(model, epoch, logs)``, such as early stopping;
                the methods that train an encoder call them.

        Returns:
            The model itself.

        Raises:
            LabelError: Without training documents for a method that needs them.
            CorpusError: For inputs that cannot be read, or too few documents to hold out a
                development set.
        """
        name = type(self).__name__
        train_corpus = (
            as_corpus(train, taxonomy=self.taxonomy, labelled=True, what="training set")
            if train is not None
            else None
        )
        if train_corpus is None and self.requires_training:
            raise LabelError(f"{name} learns from labelled documents: pass fit(train, dev=...).")
        if dev is not None:
            dev_corpus: Corpus | None = as_corpus(
                dev, taxonomy=self.taxonomy, labelled=True, what="development set"
            )
        elif train_corpus is not None and self.trains:
            train_corpus, dev_corpus = self._hold_out(train_corpus)
        else:
            dev_corpus = train_corpus
        if callbacks and not self.uses_callbacks:
            warnings.warn(
                f"{name} trains without epochs and does not call the callbacks of fit.",
                ShelverWarning,
                stacklevel=2,
            )
        if train_corpus is not None and self.trains:
            self.history = []
            self._train(train_corpus, dev_corpus, callbacks)
            self.trained_on = len(train_corpus)
            self._known_nodes = frozenset(self.taxonomy.nodes)
        if train_corpus is not None:
            self.label_counts = train_corpus.label_counts()
        if dev_corpus is not None:
            self.tune(dev_corpus)
        return self

    def tune(self, dev: Any, **overrides: Any) -> Self:
        """Choose the inference settings and the decision threshold on development documents.

        A method with a ``dev_max`` setting tunes on the first ``dev_max`` documents. If tuning
        fails, the model keeps its config, settings and threshold.

        Args:
            dev: Labelled development documents.
            **overrides: Inference settings to change first, such as ``bottom_up=(0.6, 0.8, 1.0)``.

        Returns:
            The model itself.

        Raises:
            ConfigError: For a setting that is unknown or cannot change after training.
            NotFittedError: For a method that needs training and is not trained.
        """
        config = self.config
        if overrides:
            check_names(self.config_class, overrides)
            fixed = sorted(set(overrides) - self.tunable)
            if fixed:
                allowed = ", ".join(sorted(self.tunable)) or "none"
                raise ConfigError(
                    f"{', '.join(fixed)} cannot change after training. Settings that tune can "
                    f"change: {allowed}."
                )
            config = config.replace(**overrides)
        self._check_trained()
        dev_corpus = as_corpus(dev, taxonomy=self.taxonomy, labelled=True, what="development set")
        limit = getattr(config, "dev_max", None)
        if limit is not None:
            dev_corpus = dev_corpus[:limit]
        previous, self.config = self.config, config
        try:
            settings = dict(self._tune(dev_corpus))
        except BaseException:
            self.config = previous
            raise
        self.settings = settings
        self.threshold = float(settings["threshold"])
        self.threshold_tuned = True
        self.tuned_on = len(dev_corpus)
        logger.info(
            "%s: dev hF1 %.1f at threshold %.3g on %d documents",
            type(self).__name__,
            100 * settings.get("dev_hf1", float("nan")),
            self.threshold,
            len(dev_corpus),
        )
        return self

    def predict(
        self, docs: Any, *, threshold: float | None = None, top: int = TOP_NODES
    ) -> Predictions:
        """Score documents and attach the threshold.

        Args:
            docs: The documents, in any accepted form.
            threshold: A threshold instead of the model's.
            top: The most nodes kept per document.

        Returns:
            One prediction per document.

        Raises:
            NotFittedError: For a method that needs training and is not trained.
        """
        corpus = self._prepare_input(docs)
        return Predictions(
            corpus.ids,
            self._score(corpus, top=top),
            taxonomy=self.taxonomy,
            threshold=self.threshold if threshold is None else threshold,
        )

    def predict_scores(self, docs: Any, *, top: int = TOP_NODES) -> list[dict[str, float]]:
        """The raw node scores of documents: one dict of node to score per document, best first.

        This is the low-level interface for research code, such as fusing the scores of several
        methods; ``predict`` gives the rich result objects. Ties keep the order of the node ids,
        so the order is the same in every process.

        Raises:
            NotFittedError: For a method that needs training and is not trained.
        """
        corpus = self._prepare_input(docs)
        return [top_scores(s, top) for s in self._score(corpus, top=top)]

    def evaluate(self, test: Any, **kwargs: Any) -> Report:
        """Evaluate on labelled documents; the same as ``shelver.evaluate(model, test)``."""
        return evaluate(self, test, **kwargs)

    # ---------- Hooks ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        """Learn from the training documents; trained methods implement this."""
        raise NotImplementedError(f"{type(self).__name__} does not train.")

    @abstractmethod
    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        """Node scores in [0, 1] for every document, best ``top`` nodes at least."""

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        """Tune on development documents; the default tunes the threshold only.

        Returns:
            The settings, with at least ``threshold`` and ``dev_hf1``.
        """
        return self._threshold_for(dev, self._score(dev, top=TOP_NODES))

    def _state(self) -> dict[str, Any]:
        """Small state to keep in ``shelver.json``, as plain JSON values."""
        return {}

    def _set_state(self, state: Mapping[str, Any]) -> None:  # noqa: B027 (optional hook)
        """Restore what ``_state`` returned."""

    def _save_state(self, folder: Path) -> None:  # noqa: B027 (optional hook)
        """Write the files the method needs beyond ``shelver.json`` and ``taxonomy.tsv``."""

    def _load_state(self, folder: Path) -> None:  # noqa: B027 (optional hook)
        """Read what ``_save_state`` wrote."""

    # ---------- Helpers for methods ----------

    def _threshold_for(
        self, dev: Corpus, scores: Sequence[Mapping[str, float]]
    ) -> dict[str, float]:
        """The threshold of the research grid with the best hF1 on ``dev``, and that hF1."""
        preds = {i: s.items() for i, s in zip(dev.ids, scores)}
        threshold, dev_hf1 = best_threshold(preds, dev.gold(), self.taxonomy.parent_map())
        return {"threshold": threshold, "dev_hf1": dev_hf1}

    # ---------- Persistence ----------

    def save(self, path: str | Path) -> Path:
        """Save the model to a folder.

        The folder is created, or replaced if it holds a saved model; ``shelver.json`` is written
        last, so a folder with it is complete.

        Returns:
            The folder.

        Raises:
            ModelFolderError: If the folder holds other files.
        """
        return persistence.save(self, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str = "auto",
        precision: Precision = "auto",
        inference_batch_size: Any = "auto",
        progress: bool = True,
    ) -> Self:
        """Load a model saved with ``save``, with new runtime choices.

        Called on ``Classifier`` itself (or through ``shelver.load``), it loads any method. Large
        weights load from the folder on first use, so keep the folder while the model is in use.

        Raises:
            ModelFolderError: If the folder holds no saved model, or another method than this
                class.
        """
        model = persistence.load(
            cls,
            path,
            device=device,
            precision=precision,
            inference_batch_size=inference_batch_size,
            progress=progress,
        )
        return model  # type: ignore[return-value]

    # ---------- Checks and warnings ----------

    def _check_trained(self) -> None:
        if self.requires_training and self.trained_on is None:
            raise NotFittedError(
                f"{type(self).__name__} is not trained yet: call fit(train, dev=...) first."
            )

    def _prepare_input(self, docs: Any) -> Corpus:
        self._check_trained()
        corpus = as_corpus(docs, what="input")
        self._warn_before_predict()
        return corpus

    def _warn_before_predict(self) -> None:
        name = type(self).__name__
        if not self.threshold_tuned and "threshold" not in self._warned:
            self._warned.add("threshold")
            warnings.warn(
                f"{name} uses its default threshold {self.threshold:.3g}, which is not tuned. "
                "Tune it with model.tune(dev) on about 200 labelled documents.",
                ShelverWarning,
                stacklevel=4,
            )
        if self.info.new_nodes or self._known_nodes is None:
            return
        added = [n for n in self.taxonomy.nodes if n not in self._known_nodes]
        key = f"new:{len(added)}"
        if added and key not in self._warned:
            self._warned.add(key)
            shown = ", ".join(added[:5]) + (", ..." if len(added) > 5 else "")
            warnings.warn(
                f"{name} cannot score the {len(added)} node(s) added after training ({shown}); "
                "they score 0. Methods that read node names can: `shelver methods` lists them "
                "under 'new nodes'.",
                ShelverWarning,
                stacklevel=4,
            )

    def _hold_out(self, train: Corpus) -> tuple[Corpus, Corpus]:
        if len(train) < MIN_DOCS_FOR_SPLIT:
            raise CorpusError(
                f"{len(train)} training documents are too few to hold out a development set. "
                "Pass dev=... with labelled documents."
            )
        rest, dev = train.split(DEV_FRACTION, seed=self.config.seed, max_size=DEV_MAX)
        logger.info(
            "%s: no development set given; holding out %d of %d training documents (seed %d)",
            type(self).__name__,
            len(dev),
            len(train),
            self.config.seed,
        )
        return rest, dev

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={getattr(self.config, k)!r}" for k in self.summary_fields)
        if self.trained_on is not None:
            state = f"fitted on {self.trained_on:,} documents"
        else:
            state = "not trained" if self.trains else ""
        if self.threshold_tuned:
            tuned = f"threshold {self.threshold:.3g} tuned on {self.tuned_on:,} dev documents"
        else:
            tuned = f"threshold {self.threshold:.3g} (default, not tuned)"
        parts = "; ".join(p for p in (fields, state, tuned) if p)
        return f"{type(self).__name__}({parts})"


# =============================================================================
# Loading
# =============================================================================


def load(
    path: str | Path,
    *,
    device: str = "auto",
    precision: Precision = "auto",
    inference_batch_size: Any = "auto",
    progress: bool = True,
) -> Classifier:
    """Load any saved model: ``model = shelver.load("my-model/")``."""
    return Classifier.load(
        path,
        device=device,
        precision=precision,
        inference_batch_size=inference_batch_size,
        progress=progress,
    )
