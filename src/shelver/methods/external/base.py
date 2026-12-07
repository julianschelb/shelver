# methods/external/base.py
"""Out-of-process methods: original research code in its own environment, behind the common interface.

``fit`` writes the documents in the research format to a temporary folder and runs the method's
driver in its environment (``shelver external setup``): our research driver trains, keeps the
epoch with the best dev hF1 and saves the model. ``predict`` runs the driver again to rebuild the
model and score new documents. Data passes through the files of the research format, so the
environments may use any Python and library versions.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError, ExternalMethodError, NotFittedError
from shelver.methods.base import Classifier
from shelver.methods.external.environments import driver_command, environment
from shelver.methods.schedules import research_epochs, research_patience
from shelver.predictions import TOP_NODES, Predictions
from shelver.taxonomy import Taxonomy
from shelver.utils.workdir import temporary_workdir

INFERENCE_BATCH = 32
"""Documents per batch when scoring; ``inference_batch_size`` changes it."""
LOG_TAIL = 3000
"""Characters of the driver's log shown when it fails."""

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class ExternalConfig(Config):
    """Settings shared by the out-of-process methods; the rest are those of the paper's runs."""

    encoder: str = "bert-base-uncased"
    """The encoder (the paper used ``deepset/gbert-base`` for German)."""
    epochs: int | None = None
    """The epoch cap; ``None`` gives the rule of the paper's runs."""
    patience: int | None = None
    """Epochs without a new best dev hF1 before stopping; ``None`` gives the paper's rule."""
    options: tuple[str, ...] = ()
    """More options of the research driver, as ``"name=value"``."""

    def validate(self) -> None:
        """Check the epochs, the patience and the form of the options."""
        super().validate()
        name = type(self).__name__
        for field in ("epochs", "patience"):
            value = getattr(self, field)
            if value is not None and value < 1:
                raise ConfigError(f"{name}: {field} must be None or at least 1, not {value}.")
        for option in self.options:
            if "=" not in option:
                raise ConfigError(f"{name}: options are 'name=value', not {option!r}.")


class ExternalMethod(Classifier):
    """Base class of the methods that run in an environment of their own."""

    default_options: ClassVar[tuple[str, ...]] = ()
    config_class: ClassVar[type[Config]] = ExternalConfig
    summary_fields: ClassVar[tuple[str, ...]] = ("encoder",)
    config: ExternalConfig

    def __init__(self, taxonomy: Taxonomy, config: ExternalConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.model_dir: Path | None = None
        """The trained model and the driver's training log: a temporary folder after ``fit``,
        the model folder's ``external/`` after ``load``."""
        self._dev: dict[str, dict[str, float]] = {}

    # ---------- Driver ----------

    def _env(self) -> dict[str, str]:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        device = self.runtime.device
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif device.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        return env

    def _run(self, log: Path, *args: str) -> None:
        """Run the driver in the method's environment, appending its output to ``log``."""
        env = environment(self.info.name)
        command = driver_command(env, *args, "--method", self.info.name, "--code-dir", env.code_dir)
        with open(log, "a", encoding="utf-8") as out:
            done = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, env=self._env())
        if done.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace")[-LOG_TAIL:]
            raise ExternalMethodError(
                f"the {self.info.name} driver failed (exit {done.returncode}); the end of {log}:"
                f"\n{tail}"
            )

    def driver_options(self) -> tuple[str, ...]:
        """The options passed to the research driver: the method's defaults, then the config's."""
        return (*self.default_options, *self.config.options)

    def _read(self, path: Path) -> dict[str, dict[str, float]]:
        preds = Predictions.read_jsonl(path, self.taxonomy)
        return {p.id: dict(p.scores) for p in preds}

    # ---------- Hooks ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        if dev is None:
            raise ExternalMethodError(
                f"{type(self).__name__} needs development documents to choose its epoch. Pass "
                "dev=... to fit."
            )
        c = self.config
        model_dir = temporary_workdir(self, f"shelver-{self.info.name}-")
        epochs = c.epochs if c.epochs is not None else research_epochs(len(train))
        patience = c.patience if c.patience is not None else research_patience(len(train), epochs)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            self.taxonomy.to_tsv(data / "taxonomy.tsv")
            train.to_jsonl(data / "train.jsonl")
            dev.to_jsonl(data / "dev.jsonl")
            options = [x for o in self.driver_options() for x in ("--option", o)]
            self._run(
                model_dir / "driver.log",
                "train",
                "--data",
                str(data),
                "--model-dir",
                str(model_dir / "model"),
                "--encoder",
                c.encoder,
                "--epochs",
                str(epochs),
                "--patience",
                str(patience),
                "--seed",
                str(c.seed),
                *options,
            )
        self.model_dir = model_dir
        self._dev = self._read(model_dir / "model" / "predictions_dev.jsonl.gz")

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        if set(self._dev) >= set(dev.ids):
            scores = [self._dev[i] for i in dev.ids]  # the driver scored dev after training
        else:
            scores = self._score(dev, top=TOP_NODES)
        return self._threshold_for(dev, scores)

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        if self.model_dir is None:
            raise NotFittedError(
                f"{type(self).__name__} is not trained yet: call fit(train, dev=...) first."
            )
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "docs.jsonl", Path(tmp) / "predictions.jsonl.gz"
            corpus.to_jsonl(src)
            self._run(
                Path(tmp) / "driver.log",
                "predict",
                "--model-dir",
                str(self.model_dir / "model"),
                "--input",
                str(src),
                "--output",
                str(out),
                "--batch-size",
                str(self.runtime.batch_size_for(INFERENCE_BATCH)),
            )
            scores = self._read(out)
        return [dict(list(scores.get(i, {}).items())[:top]) for i in corpus.ids]

    def _save_state(self, folder: Path) -> None:
        if self.model_dir is not None:
            shutil.copytree(self.model_dir, folder / "external")

    def _load_state(self, folder: Path) -> None:
        if (folder / "external").exists():
            self.model_dir = folder / "external"
