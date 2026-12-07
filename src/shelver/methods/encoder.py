# methods/encoder.py
"""What the trained baselines share: a BERT encoder, a head, and a training loop with early stopping.

The flat, conditional and level-wise (HYDRA) baselines differ only in their head, their loss and
how logits become node scores. The rest is the same and follows the research adapters:

- the encoder reads at most 512 tokens, with dynamic padding and bf16 autocast on a GPU;
- AdamW with weight decay 0.01 (none for biases and LayerNorm weights), one learning rate for the
  encoder and one for the head, a linear warmup and a linear decay over all planned steps;
- after every epoch the dev hF1 at the tuned threshold is computed; the best epoch is kept, and
  training stops when ``patience`` epochs bring no new best, counted only after the warmup;
- the epoch cap and the patience follow the paper's runs (``shelver.methods.schedules``).

A method subclasses ``EncoderMethod`` and implements ``_build_head``, ``_loss`` and
``_node_scores``.
"""

from __future__ import annotations

import copy
import logging
import math
import shutil
import time
from abc import abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.callbacks import notify
from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.methods.base import Classifier
from shelver.methods.schedules import research_epochs, research_patience
from shelver.predictions import TOP_NODES, top_columns
from shelver.taxonomy import Taxonomy
from shelver.utils.device import autocast
from shelver.utils.logging import progress

logger = logging.getLogger("shelver")

INFERENCE_BATCH = 32
"""Documents per batch when scoring; ``inference_batch_size`` changes it."""
MAX_GRAD_NORM = 1.0
"""Gradient clipping, as in the research adapters."""

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class EncoderConfig(Config):
    """Settings shared by the methods with a trained encoder."""

    encoder: str = "bert-base-uncased"
    """The encoder: a Hub id or a local folder (the paper used ``deepset/gbert-base`` for German)."""
    max_length: int = 512
    """Tokens per document."""
    batch_size: int = 16
    """Documents per training batch."""
    lr: float = 2e-5
    """Learning rate of the encoder."""
    head_lr: float = 1e-3
    """Learning rate of the head."""
    weight_decay: float = 0.01
    """Weight decay, except for biases and LayerNorm weights."""
    warmup: float = 0.1
    """Share of the planned steps with a linear warmup."""
    warmup_max_steps: int | None = None
    """The most warmup steps (HYDRA: 500)."""
    epochs: int | None = None
    """The epoch cap; ``None`` gives the rule of the paper's runs (``research_epochs``)."""
    patience: int | None = None
    """Epochs without a new best dev hF1 before stopping; ``None`` gives the paper's rule."""

    def validate(self) -> None:
        """Check the batch size, the length, the epochs and the patience."""
        super().validate()
        name = type(self).__name__
        if self.batch_size < 1 or self.max_length < 8:
            raise ConfigError(
                f"{name}: batch_size must be at least 1 and max_length at least 8 "
                f"(got {self.batch_size} and {self.max_length})."
            )
        for field in ("epochs", "patience"):
            value = getattr(self, field)
            if value is not None and value < 1:
                raise ConfigError(f"{name}: {field} must be None or at least 1, not {value}.")


# =============================================================================
# Heads
# =============================================================================


def pooled_output(output: Any) -> Any:
    """The pooled output of a BERT encoder, or the [CLS] vector of an encoder without a pooler."""
    pooled = getattr(output, "pooler_output", None)
    return pooled if pooled is not None else output.last_hidden_state[:, 0]


def two_layer_head(hidden_size: int, hidden: int, outputs: int, dropout: float) -> Any:
    """Dropout, a hidden layer with ReLU, and one logit per output."""
    import torch

    return torch.nn.Sequential(
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden_size, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, outputs),
    )


# =============================================================================
# EncoderMethod
# =============================================================================


class EncoderMethod(Classifier):
    """Base class of the methods with a trained encoder and a head."""

    config_class: ClassVar[type[Config]] = EncoderConfig
    default_threshold = 0.5
    uses_callbacks = True
    summary_fields: ClassVar[tuple[str, ...]] = ("encoder",)
    config: EncoderConfig

    def __init__(self, taxonomy: Taxonomy, config: EncoderConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.nodes: list[str] = []
        self._encoder: Any = None
        self._head: Any = None
        self._tokenizer: Any = None
        self._weights: Path | None = None

    # ---------- What a method implements ----------

    @abstractmethod
    def _build_head(self, hidden: int) -> Any:
        """The head: a torch module from the encoder output to one logit per node of ``self.nodes``."""

    @abstractmethod
    def _loss(self, logits: Any, targets: Any) -> Any:
        """The training loss of a batch; ``targets`` is a 0/1 matrix over ``self.nodes``."""

    @abstractmethod
    def _node_scores(self, logits: Any) -> Any:
        """Node scores in [0, 1] from logits, both over ``self.nodes``."""

    def _pooled(self, output: Any) -> Any:
        """The document vector from the encoder output; the default is the [CLS] vector."""
        return output.last_hidden_state[:, 0]

    def _prepare(self, train: Corpus) -> None:  # noqa: B027 (optional hook)
        """Called before training with the training documents; for priors and similar."""

    def _node_order(self) -> list[str]:
        """The order of the output nodes; the default is the order of the taxonomy."""
        return list(self.taxonomy.nodes)

    # ---------- Model ----------

    def _device(self) -> Any:
        import torch

        return torch.device(self.runtime.resolved_device())

    def _build(self, nodes: Sequence[str]) -> None:
        from transformers import AutoModel, AutoTokenizer

        source = (
            str(self._weights / "encoder") if self._weights is not None else self.config.encoder
        )
        self.nodes = list(nodes)
        self._tokenizer = AutoTokenizer.from_pretrained(source)
        if self._tokenizer.pad_token is None:
            # Decoder-only encoders (GPT-2 style) have no padding token; their end token pads.
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._encoder = AutoModel.from_pretrained(source)
        self._head = self._build_head(self._encoder.config.hidden_size)
        if self._weights is not None:
            import torch

            self._head.load_state_dict(
                torch.load(self._weights / "head.pt", map_location="cpu", weights_only=True)
            )
        device = self._device()
        self._encoder.to(device)
        self._head.to(device)

    def _forward(self, input_ids: Any, attention_mask: Any) -> Any:
        with autocast(input_ids.device.type, self.runtime.precision_for("bf16")):
            out = self._encoder(input_ids=input_ids, attention_mask=attention_mask)
            return self._head(self._pooled(out)).float()

    def _batches(
        self, texts: Sequence[str], order: Sequence[int], batch_size: int
    ) -> Iterator[tuple[list[int], Any, Any]]:
        """Tokenized batches with dynamic padding, in the given order of documents."""
        device = self._device()
        for b in range(0, len(order), batch_size):
            idx = list(order[b : b + batch_size])
            enc = self._tokenizer(
                [texts[i] for i in idx],
                truncation=True,
                max_length=self.config.max_length,
                padding="longest",
                return_tensors="pt",
            )
            yield idx, enc["input_ids"].to(device), enc["attention_mask"].to(device)

    def _score_matrix(self, texts: Sequence[str]) -> np.ndarray:
        """The node scores of every document (documents x ``self.nodes``)."""
        import torch

        self._encoder.eval()
        self._head.eval()
        batch = self.runtime.batch_size_for(INFERENCE_BATCH)
        out = np.zeros((len(texts), len(self.nodes)), dtype=np.float32)
        with torch.inference_mode():
            for idx, ids, mask in self._batches(texts, range(len(texts)), batch):
                out[idx] = self._node_scores(self._forward(ids, mask)).float().cpu().numpy()
        return out

    def _dev_scores(self, dev: Corpus) -> dict[str, float]:
        """The tuned threshold and the dev hF1 of the current weights."""
        scores = top_columns(self._score_matrix(dev.texts), self.nodes, TOP_NODES)
        return self._threshold_for(dev, scores)

    # ---------- Training ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        import torch

        before = (self.nodes, self._encoder, self._head, self._tokenizer, self._weights)
        devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
        try:
            # The caller's random state is restored afterwards.
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.config.seed)
                self._weights = None
                self._build(self._node_order())
                self._prepare(train)
                self._fit_epochs(train, dev, callbacks)
        except BaseException:
            self.nodes, self._encoder, self._head, self._tokenizer, self._weights = before
            raise

    def _target_matrix(self, train: Corpus) -> np.ndarray:
        """The 0/1 targets of the training documents over ``self.nodes``."""
        index = {n: i for i, n in enumerate(self.nodes)}
        targets = np.zeros((len(train), len(self.nodes)), dtype=np.float32)
        for j, labels in enumerate(train.labels):
            targets[j, [index[n] for n in labels]] = 1.0
        return targets

    def _schedule(self, n_docs: int, epochs: int) -> tuple[Any, Any, int, int]:
        """The optimiser, the learning-rate schedule, the warmup steps and the epochs they span."""
        import torch

        c = self.config
        per_epoch = math.ceil(n_docs / c.batch_size)
        total = per_epoch * epochs
        warmup = int(round(c.warmup * total))
        if c.warmup_max_steps is not None:
            warmup = min(c.warmup_max_steps, warmup)
        opt = torch.optim.AdamW(self._groups(), eps=1e-8)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (
                s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup))
            ),
        )
        return opt, sched, warmup, math.ceil(warmup / per_epoch)

    def _fit_epochs(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        """Train epoch by epoch; keep the epoch with the best dev hF1."""
        import torch

        c = self.config
        epochs = c.epochs if c.epochs is not None else research_epochs(len(train))
        patience = c.patience if c.patience is not None else research_patience(len(train), epochs)
        targets = self._target_matrix(train)
        opt, sched, warmup, warmup_epochs = self._schedule(len(train), epochs)
        generator = torch.Generator().manual_seed(c.seed)
        best, best_state, waits = 0.0, None, 0
        logger.info(
            "training: %d documents, at most %d epochs, patience %d, %d warmup steps",
            len(train),
            epochs,
            patience,
            warmup,
        )
        for epoch in range(1, epochs + 1):
            started = time.time()
            order = torch.randperm(len(train), generator=generator).tolist()
            loss = self._train_epoch(train.texts, order, targets, opt, sched, epoch)
            record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": loss,
                "seconds": round(time.time() - started, 1),
            }
            if dev is not None:
                tuned = self._dev_scores(dev)
                record["dev_hf1"], record["dev_threshold"] = tuned["dev_hf1"], tuned["threshold"]
                if record["dev_hf1"] > best:
                    best, waits = record["dev_hf1"], 0
                    best_state = (
                        copy.deepcopy(self._encoder.state_dict()),
                        copy.deepcopy(self._head.state_dict()),
                    )
                elif epoch > warmup_epochs:
                    waits += 1
            self.history.append(record)
            logger.info("epoch %d: %s", epoch, record)
            stop = notify(callbacks, self, epoch, record)
            if stop or (dev is not None and waits >= patience):
                break
        if best_state is not None:  # the best dev epoch, as in the research adapters
            self._encoder.load_state_dict(best_state[0])
            self._head.load_state_dict(best_state[1])

    def _train_epoch(
        self,
        texts: Sequence[str],
        order: Sequence[int],
        targets: np.ndarray,
        opt: Any,
        sched: Any,
        epoch: int,
    ) -> float:
        """One pass over the training documents in ``order``; the mean training loss."""
        import torch

        self._encoder.train()
        self._head.train()
        device = self._device()
        total_loss, batches = 0.0, 0
        for idx, ids, mask in progress(
            self._batches(texts, order, self.config.batch_size),
            enabled=self.runtime.progress,
            desc=f"epoch {epoch}",
            total=math.ceil(len(order) / self.config.batch_size),
        ):
            y = torch.from_numpy(targets[idx]).to(device)
            value = self._loss(self._forward(ids, mask), y)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(self._parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            total_loss += float(value.detach())
            batches += 1
        return total_loss / max(1, batches)

    def _groups(self) -> list[dict[str, Any]]:
        c = self.config
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = []
        for module, lr in ((self._encoder, c.lr), (self._head, c.head_lr)):
            named = list(module.named_parameters())
            groups.append(
                {
                    "params": [p for n, p in named if not any(x in n for x in no_decay)],
                    "weight_decay": c.weight_decay,
                    "lr": lr,
                }
            )
            groups.append(
                {
                    "params": [p for n, p in named if any(x in n for x in no_decay)],
                    "weight_decay": 0.0,
                    "lr": lr,
                }
            )
        return [g for g in groups if g["params"]]

    def _parameters(self) -> list[Any]:
        return list(self._encoder.parameters()) + list(self._head.parameters())

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        if self._encoder is None:
            self._build(self.nodes)
        return top_columns(self._score_matrix(corpus.texts), self.nodes, top)

    # ---------- Persistence ----------

    def _state(self) -> dict[str, Any]:
        return {"nodes": self.nodes}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        self.nodes = list(state.get("nodes") or [])

    def _save_state(self, folder: Path) -> None:
        import torch

        if self._encoder is None and self._weights is not None:
            # Not loaded since the model was read: copy its files.
            shutil.copytree(self._weights / "encoder", folder / "encoder")
            shutil.copy(self._weights / "head.pt", folder / "head.pt")
            return
        if self._encoder is None:
            return
        self._encoder.save_pretrained(folder / "encoder")
        self._tokenizer.save_pretrained(folder / "encoder")
        torch.save(self._head.state_dict(), folder / "head.pt")

    def _load_state(self, folder: Path) -> None:
        if (folder / "head.pt").exists():
            self._weights = folder
