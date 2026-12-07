# methods/external/base.py
"""Out-of-process methods: original research code in its own environment, behind the common interface.

``fit`` writes the documents in the research format to a temporary folder and runs the method's driver
in its environment (``shelver external setup``): our research driver trains, keeps the epoch with the
best dev hF1 and saves the model. ``predict`` runs the driver again to rebuild the model and score new
documents. Data passes through the files of the research format, so the environments may use any
Python and library versions.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ExternalMethodError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.base import Classifier
from shelver.methods.encoder import research_epochs, research_patience
from shelver.methods.external.environments import driver_command, environment
from shelver.predictions import Predictions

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
    batch_size: int = 32
    """Documents per batch at prediction."""


class ExternalMethod(Classifier):
    """Base class of the methods that run in an environment of their own."""

    method: ClassVar[str]
    default_options: ClassVar[tuple[str, ...]] = ()
    config_class: ClassVar[type[Config]] = ExternalConfig
    summary_fields: ClassVar[tuple[str, ...]] = ("encoder",)
    config: ExternalConfig

    def __init__(self, taxonomy: Any, config: ExternalConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.model_dir: Path | None = None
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

    def _run(self, *args: str) -> None:
        env = environment(self.method)
        assert self.model_dir is not None
        log = self.model_dir / "driver.log"
        with open(log, "a", encoding="utf-8") as out:
            done = subprocess.run(
                driver_command(env, *args, "--method", self.method, "--code-dir", env.code_dir),
                stdout=out,
                stderr=subprocess.STDOUT,
                env=self._env(),
            )
        if done.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise ExternalMethodError(
                f"the {self.method} driver failed (exit {done.returncode}); the end of {log}:\n{tail}"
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
                f"{type(self).__name__} needs development documents to choose its epoch."
            )
        c = self.config
        # The trained model stays in a temporary folder until save copies it; the folder is removed
        # with the object.
        self.model_dir = Path(tempfile.mkdtemp(prefix=f"shelver-{self.method}-"))
        weakref.finalize(self, shutil.rmtree, self.model_dir, True)
        epochs = c.epochs or research_epochs(len(train))
        patience = c.patience or research_patience(len(train), epochs)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            self.taxonomy.to_tsv(data / "taxonomy.tsv")
            train.to_jsonl(data / "train.jsonl")
            dev.to_jsonl(data / "dev.jsonl")
            options = [x for o in self.driver_options() for x in ("--option", o)]
            self._run(
                "train",
                "--data",
                str(data),
                "--model-dir",
                str(self.model_dir / "model"),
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
        self._dev = self._read(self.model_dir / "model" / "predictions_dev.jsonl.gz")

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        known = set(self._dev)
        scores = (
            [self._dev[i] for i in dev.ids] if known >= set(dev.ids) else self._score(dev, top=200)
        )
        preds = {i: list(s.items()) for i, s in zip(dev.ids, scores)}
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        threshold, hf1 = best_threshold(preds, gold, self.taxonomy.parent_map())
        return {"threshold": threshold, "dev_hf1": hf1}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        if self.model_dir is None:
            return [{} for _ in corpus]
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "docs.jsonl", Path(tmp) / "predictions.jsonl.gz"
            corpus.to_jsonl(src)
            self._run(
                "predict",
                "--model-dir",
                str(self.model_dir / "model"),
                "--input",
                str(src),
                "--output",
                str(out),
                "--batch-size",
                str(self.config.batch_size),
            )
            scores = self._read(out)
        return [dict(list(scores.get(i, {}).items())[:top]) for i in corpus.ids]

    def _save_state(self, folder: Path) -> None:
        if self.model_dir is not None and self.model_dir != folder / "external":
            shutil.copytree(self.model_dir, folder / "external", dirs_exist_ok=True)

    def _load_state(self, folder: Path) -> None:
        if (folder / "external").exists():
            self.model_dir = folder / "external"
