# methods/base.py
"""The interface every method shares: fit, tune, predict, evaluate, save and load.

A method subclasses ``Classifier`` and implements a few hooks: ``_score`` (node scores for
documents), and for trained methods ``_train``; ``_tune``, ``_save_state`` and ``_load_state``
when they hold more than the defaults. The base class does everything else the same way for every
method: converting and validating inputs, holding out a development set, tuning the threshold,
building ``Predictions``, warning about untuned thresholds and about
nodes a model cannot score, and the saved model folder.

Saved model folder:

- ``shelver.json``: the Shelver version, the method, the config, the threshold, the tuned settings,
  the training documents per node and the training history;
- ``taxonomy.tsv``: the taxonomy, including nodes added after training;
- what the method's ``_save_state`` writes, such as the weights in ``model/``.
"""

from __future__ import annotations

import json
import logging
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from shelver.config import Config, Runtime, check_names, resolve_config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ConfigError, CorpusError, ShelverError, ShelverWarning
from shelver.evaluation.thresholds import best_threshold
from shelver.inputs import as_corpus
from shelver.predictions import Predictions
from shelver.registry import MethodInfo
from shelver.taxonomy import Taxonomy

if TYPE_CHECKING:
    from shelver.evaluation.report import Report

logger = logging.getLogger("shelver")

FORMAT_VERSION = 1
DEV_FRACTION = 0.1
DEV_MAX = 1000
MIN_DOCS_FOR_SPLIT = 20

# =============================================================================
# Classifier
# =============================================================================


class Classifier(ABC):
    """Base class of every method.

    Args:
        taxonomy: The taxonomy whose nodes the method assigns.
        config: A complete config of the method's config class.
        preset: A named preset of the method; ``None`` uses the method's default preset.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or ``"mps"``.
        precision: ``"auto"``, ``"bf16"``, ``"fp16"`` or ``"fp32"``.
        batch_size: The inference batch size, or ``"auto"``.
        progress: Show progress bars.
        **overrides: Settings of the config, as keyword shortcuts.

    Attributes:
        taxonomy: The taxonomy.
        config: The settings.
        runtime: The device, precision, batch size and progress choice.
        threshold: The decision threshold: tuned on dev, or the method's default before tuning.
        threshold_tuned: Whether the threshold was tuned.
        settings: The tuned inference settings, with the threshold and the dev hF1.
        label_counts: Training documents per node, after ``fit`` with training documents.
        trained_on: The number of training documents, if trained.
        tuned_on: The number of development documents of the last tuning.
        history: One dict per training epoch.
    """

    info: ClassVar[MethodInfo]
    config_class: ClassVar[type[Config]] = Config
    presets: ClassVar[Mapping[str, Mapping[str, Any]]] = {"default": {}}
    default_preset: ClassVar[str] = "default"
    tunable: ClassVar[frozenset[str]] = frozenset()
    default_threshold: ClassVar[float] = 0.5
    summary_fields: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: Config | None = None,
        *,
        preset: str | None = None,
        device: str = "auto",
        precision: Any = "auto",
        batch_size: Any = "auto",
        progress: bool = True,
        **overrides: Any,
    ):
        if not isinstance(taxonomy, Taxonomy):
            raise TypeError(
                f"{type(self).__name__} needs a Taxonomy as its first argument, not a "
                f"{type(taxonomy).__name__}. Read one with Taxonomy.from_tsv('taxonomy.tsv')."
            )
        self.taxonomy = taxonomy
        if config is not None and preset is not None:
            raise ConfigError("pass either config= or preset=, not both.")
        name = self.default_preset if preset is None else preset
        self.config = resolve_config(
            self.config_class,
            config,
            self.presets,
            "default" if config is not None else name,
            overrides,
        )
        self.preset = None if config is not None else name
        self.runtime = Runtime(device, precision, batch_size, progress)
        self.threshold: float = self.default_threshold
        self.threshold_tuned = False
        self.settings: dict[str, Any] = {}
        self.label_counts: Counter[str] | None = None
        self.trained_on: int | None = None
        self.tuned_on: int | None = None
        self.history: list[dict[str, Any]] = []
        self._known_nodes: frozenset[str] | None = None
        self._warned: set[str] = set()

    # ---------- The verbs ----------

    @property
    def is_fitted(self) -> bool:
        """Whether the model was trained or tuned."""
        return self.trained_on is not None or self.threshold_tuned

    @property
    def trains(self) -> bool:
        """Whether the method uses training documents: few-shot methods as examples, combinations
        through their members."""
        return self.info.kind in ("trained", "trained or zero-shot", "few-shot", "combination")

    @property
    def requires_training(self) -> bool:
        """Whether the method cannot work without training documents."""
        return self.info.kind == "trained"

    def fit(self, train: Any = None, dev: Any = None, *, callbacks: Sequence[Any] = ()) -> Self:
        """Train on labelled documents and tune on development documents.

        1. The inputs are converted and checked against the taxonomy.
        2. Without ``dev``, a trained method holds out 10% of the training documents (at most
           1,000, drawn with the config's seed); a zero-shot method tunes on the training
           documents, which it does not learn from.
        3. The training documents per node are stored for the frequency bands of a report.
        4. A trained method trains.
        5. ``tune`` chooses the inference settings and the threshold on ``dev``.

        Args:
            train: Labelled training documents, in any accepted form.
            dev: Labelled development documents.
            callbacks: Objects with ``on_epoch_end(model, epoch, logs)``, such as early stopping.

        Returns:
            The model itself.
        """
        name = type(self).__name__
        train_corpus = (
            as_corpus(train, taxonomy=self.taxonomy, labelled=True, what="training set")
            if train is not None
            else None
        )
        if train_corpus is None and self.requires_training:
            raise ShelverError(f"{name} learns from labelled documents: pass fit(train, dev=...).")
        if dev is not None:
            dev_corpus: Corpus | None = as_corpus(
                dev, taxonomy=self.taxonomy, labelled=True, what="development set"
            )
        elif train_corpus is not None and self.trains:
            train_corpus, dev_corpus = self._hold_out(train_corpus)
        else:
            dev_corpus = train_corpus
        if train_corpus is not None:
            self.label_counts = train_corpus.label_counts()
        if train_corpus is not None and self.trains:
            self._train(train_corpus, dev_corpus, callbacks)
            self.trained_on = len(train_corpus)
            self._known_nodes = frozenset(self.taxonomy.nodes)
        if dev_corpus is not None:
            self.tune(dev_corpus)
        return self

    def tune(self, dev: Any, **overrides: Any) -> Self:
        """Choose the inference settings and the decision threshold on development documents.

        Args:
            dev: Labelled development documents.
            **overrides: Inference settings to change first, such as ``bottom_up=(0.6, 0.8, 1.0)``.

        Returns:
            The model itself.
        """
        if overrides:
            check_names(self.config_class, overrides)
            fixed = sorted(set(overrides) - self.tunable)
            if fixed:
                allowed = ", ".join(sorted(self.tunable)) or "none"
                raise ConfigError(
                    f"{', '.join(fixed)} cannot change after training. Settings that tune can "
                    f"change: {allowed}."
                )
            self.config = self.config.replace(**overrides)
        dev_corpus = as_corpus(dev, taxonomy=self.taxonomy, labelled=True, what="development set")
        settings = dict(self._tune(dev_corpus))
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

    def predict(self, docs: Any, *, threshold: float | None = None, top: int = 200) -> Predictions:
        """Score documents and attach the threshold.

        Args:
            docs: The documents, in any accepted form.
            threshold: A threshold instead of the model's.
            top: The most nodes kept per document.

        Returns:
            One prediction per document.
        """
        corpus = as_corpus(docs, what="input")
        self._warn_before_predict()
        scores = self._score(corpus, top=top)
        return Predictions(
            corpus.ids,
            scores,
            taxonomy=self.taxonomy,
            threshold=self.threshold if threshold is None else threshold,
        )

    def predict_scores(self, docs: Any, *, top: int = 200) -> list[dict[str, float]]:
        """The raw node scores of documents: one dict of node to score per document.

        This is the low-level interface for research code, such as fusing the scores of several
        methods; ``predict`` gives the rich result objects.
        """
        corpus = as_corpus(docs, what="input")
        self._warn_before_predict()
        return [dict(s) for s in self._score(corpus, top=top)]

    def evaluate(self, test: Any, **kwargs: Any) -> Report:
        """Evaluate on labelled documents; the same as ``shelver.evaluate(model, test)``."""
        from shelver.evaluation.evaluate import evaluate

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
        scores = self._score(dev, top=200)
        preds = {i: list(s.items()) for i, s in zip(dev.ids, scores)}
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        threshold, dev_hf1 = best_threshold(preds, gold, self.taxonomy.parent_map())
        return {"threshold": threshold, "dev_hf1": dev_hf1}

    def _save_state(self, folder: Path) -> None:  # noqa: B027 (optional hook)
        """Write what the method needs beyond ``shelver.json`` and ``taxonomy.tsv``."""

    def _load_state(self, folder: Path) -> None:  # noqa: B027 (optional hook)
        """Read what ``_save_state`` wrote."""

    # ---------- Persistence ----------

    def save(self, path: str | Path) -> Path:
        """Save the model to a folder (created if needed).

        Returns:
            The folder.
        """
        from shelver import __version__

        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        state = {
            "format": FORMAT_VERSION,
            "shelver_version": __version__,
            "method": self.info.name,
            "preset": self.preset,
            "config": self.config.to_dict(),
            "threshold": self.threshold,
            "threshold_tuned": self.threshold_tuned,
            "settings": self.settings,
            "label_counts": dict(self.label_counts) if self.label_counts is not None else None,
            "trained_on": self.trained_on,
            "tuned_on": self.tuned_on,
            "known_nodes": sorted(self._known_nodes) if self._known_nodes is not None else None,
            "history": self.history,
        }
        (folder / "shelver.json").write_text(json.dumps(state, indent=1, ensure_ascii=False))
        self.taxonomy.to_tsv(folder / "taxonomy.tsv")
        self._save_state(folder)
        return folder

    @classmethod
    def load(cls, path: str | Path, *, device: str = "auto", progress: bool = True) -> Self:
        """Load a model saved with ``save``.

        Called on ``Classifier`` itself (or through ``shelver.load``), it loads any method. Large
        weights load from the folder on first use, so keep the folder while the model is in use.

        Raises:
            CorpusError: If the folder holds no saved model.
            ShelverError: If the folder holds another method than this class.
        """
        folder = Path(path)
        state_file = folder / "shelver.json"
        if not state_file.exists():
            raise CorpusError(f"{folder} holds no saved model (no shelver.json).")
        state = json.loads(state_file.read_text())
        from shelver.registry import get_method

        method = get_method(state["method"])
        if cls is not Classifier and not issubclass(method, cls):
            raise ShelverError(
                f"{folder} holds a {method.__name__} model, not a {cls.__name__}. Load it with "
                f"{method.__name__}.load or shelver.load."
            )
        taxonomy = Taxonomy.from_tsv(folder / "taxonomy.tsv")
        config = method.config_class.from_dict(state["config"])
        model = method(taxonomy, config=config, device=device, progress=progress)
        model.preset = state.get("preset")
        model.threshold = float(state["threshold"])
        model.threshold_tuned = bool(state["threshold_tuned"])
        model.settings = dict(state["settings"])
        counts = state.get("label_counts")
        model.label_counts = Counter(counts) if counts is not None else None
        model.trained_on = state.get("trained_on")
        model.tuned_on = state.get("tuned_on")
        known = state.get("known_nodes")
        model._known_nodes = frozenset(known) if known is not None else None
        model.history = list(state.get("history") or [])
        model._load_state(folder)
        return model  # type: ignore[return-value]

    # ---------- Warnings ----------

    def _warn_before_predict(self) -> None:
        name = type(self).__name__
        if not self.threshold_tuned and "threshold" not in self._warned:
            self._warned.add("threshold")
            warnings.warn(
                f"{name} uses its default threshold {self.threshold:.3g}, which is not tuned. "
                "Tune it with model.tune(dev) on about 200 labelled documents.",
                ShelverWarning,
                stacklevel=3,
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
                stacklevel=3,
            )

    # ---------- Helpers ----------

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


def load(path: str | Path, *, device: str = "auto", progress: bool = True) -> Classifier:
    """Load any saved model: ``model = shelver.load("my-model/")``."""
    return Classifier.load(path, device=device, progress=progress)
