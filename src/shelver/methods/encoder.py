# methods/encoder.py
"""What the trained baselines share: a BERT encoder, a head, and a training loop with early stopping.

The flat, conditional and level-wise (HYDRA) baselines differ only in their head, their loss and
how logits become node scores. The rest is the same and follows the research adapters:

- the encoder reads at most 512 tokens, with dynamic padding and bf16 autocast on a GPU;
- AdamW with weight decay 0.01 (none for biases and LayerNorm weights), one learning rate for the
  encoder and one for the head, a linear warmup and a linear decay over all planned steps;
- after every epoch the dev hF1 at the tuned threshold is computed; the best epoch is kept, and
  training stops when ``patience`` epochs bring no new best, counted only after the warmup;
- the epoch cap and the patience follow ``hmc/queue.py``: about 400,000 training examples, between
  10 and 20 epochs, at least 32,000 examples, and a patience of a quarter of the cap for up to 2,000
  training documents.

A method subclasses ``EncoderMethod`` and implements ``build_head``, ``loss`` and ``scores``.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ConfigError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.base import Classifier
from shelver.taxonomy import Taxonomy
from shelver.utils.logging import progress

logger = logging.getLogger("shelver")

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
    """Documents per batch."""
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
        if self.batch_size < 1 or self.max_length < 8:
            raise ConfigError(f"{type(self).__name__}: batch_size and max_length are too small.")


def research_epochs(n_docs: int) -> int:
    """The epoch cap of the paper's runs: about 400,000 examples within 10 to 20 epochs, at least 32,000."""
    budget = min(20, max(10, -(-400_000 // n_docs)))
    return max(budget, -(-32_000 // n_docs))


def research_patience(n_docs: int, cap: int) -> int:
    """The patience of the paper's runs: 3, or a quarter of the cap for up to 2,000 documents."""
    return max(3, -(-cap // 4)) if n_docs <= 2000 else 3


# =============================================================================
# EncoderMethod
# =============================================================================


class EncoderMethod(Classifier):
    """Base class of the methods with a trained encoder and a head."""

    config_class: ClassVar[type[Config]] = EncoderConfig
    default_threshold = 0.5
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
    def build_head(self, hidden: int) -> Any:
        """The head: a torch module from the encoder output to one logit per node of ``self.nodes``."""

    @abstractmethod
    def loss(self, logits: Any, targets: Any) -> Any:
        """The training loss of a batch; ``targets`` is a 0/1 matrix over ``self.nodes``."""

    @abstractmethod
    def scores(self, logits: Any) -> Any:
        """Node scores in [0, 1] from logits, both over ``self.nodes``."""

    def pooled(self, output: Any) -> Any:
        """The document vector from the encoder output; the default is the [CLS] vector."""
        return output.last_hidden_state[:, 0]

    def prepare(self, train: Corpus) -> None:
        """Called before training with the training documents; for priors and similar."""

    def node_order(self) -> list[str]:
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
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._encoder = AutoModel.from_pretrained(source)
        self._head = self.build_head(self._encoder.config.hidden_size)
        if self._weights is not None:
            import torch

            self._head.load_state_dict(
                torch.load(self._weights / "head.pt", map_location="cpu", weights_only=True)
            )
        device = self._device()
        self._encoder.to(device)
        self._head.to(device)

    def _forward(self, input_ids: Any, attention_mask: Any) -> Any:
        import torch

        gpu = input_ids.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            out = self._encoder(input_ids=input_ids, attention_mask=attention_mask)
            return self._head(self.pooled(out)).float()

    def _batches(self, texts: Sequence[str], order: Sequence[int], batch_size: int) -> Any:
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

    def _logits(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        self._encoder.eval()
        self._head.eval()
        batch = 32 if self.runtime.batch_size == "auto" else int(self.runtime.batch_size)
        out = np.zeros((len(texts), len(self.nodes)), dtype=np.float32)
        with torch.inference_mode():
            for idx, ids, mask in self._batches(texts, range(len(texts)), batch):
                out[idx] = self.scores(self._forward(ids, mask)).float().cpu().numpy()
        return out

    def _score_matrix(self, scores: np.ndarray, top: int) -> list[dict[str, float]]:
        k = min(top, scores.shape[1])
        out = []
        for row in scores:
            idx = np.argsort(-row, kind="stable")[:k]
            out.append({self.nodes[i]: float(row[i]) for i in idx})
        return out

    def _dev_hf1(self, dev: Corpus) -> tuple[float, float]:
        scores = self._score_matrix(self._logits(dev.texts), 200)
        preds = {i: list(s.items()) for i, s in zip(dev.ids, scores)}
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        threshold, hf1 = best_threshold(preds, gold, self.taxonomy.parent_map())
        return hf1, threshold

    # ---------- Hooks ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        import torch

        c = self.config
        torch.manual_seed(c.seed)
        np.random.seed(c.seed)
        self._weights = None
        self._build(self.node_order())
        self.prepare(train)
        device = self._device()
        index = {n: i for i, n in enumerate(self.nodes)}
        targets = np.zeros((len(train), len(self.nodes)), dtype=np.float32)
        for j, d in enumerate(train):
            if isinstance(d, LabelledDocument):
                targets[j, [index[n] for n in d.labels]] = 1.0
        epochs = c.epochs or research_epochs(len(train))
        patience = c.patience or research_patience(len(train), epochs)
        per_epoch = math.ceil(len(train) / c.batch_size)
        total = per_epoch * epochs
        warmup = (
            int(round(c.warmup * total))
            if c.warmup_max_steps is None
            else min(c.warmup_max_steps, int(round(c.warmup * total)))
        )
        warmup_end = -(-warmup // per_epoch)
        opt = torch.optim.AdamW(self._groups(), eps=1e-8)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (
                s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup))
            ),
        )
        generator = torch.Generator().manual_seed(c.seed)
        best, best_state, waits = 0.0, None, 0
        texts = train.texts
        logger.info(
            "training: %d documents, at most %d epochs, patience %d, %d warmup steps",
            len(train),
            epochs,
            patience,
            warmup,
        )
        for epoch in range(1, epochs + 1):
            started = time.time()
            self._encoder.train()
            self._head.train()
            order = torch.randperm(len(train), generator=generator).tolist()
            total_loss, batches = 0.0, 0
            for idx, ids, mask in progress(
                self._batches(texts, order, c.batch_size),
                enabled=self.runtime.progress,
                desc=f"epoch {epoch}",
                total=per_epoch,
            ):
                y = torch.from_numpy(targets[idx]).to(device)
                value = self.loss(self._forward(ids, mask), y)
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), 1.0)
                opt.step()
                sched.step()
                total_loss += float(value.detach())
                batches += 1
            record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": total_loss / max(1, batches),
                "seconds": round(time.time() - started, 1),
            }
            if dev is not None:
                record["dev_hf1"], record["dev_threshold"] = self._dev_hf1(dev)
                if record["dev_hf1"] > best:
                    best, waits = record["dev_hf1"], 0
                    best_state = (
                        copy.deepcopy(self._encoder.state_dict()),
                        copy.deepcopy(self._head.state_dict()),
                    )
                elif epoch > warmup_end:
                    waits += 1
            self.history.append(record)
            logger.info("epoch %d: %s", epoch, record)
            stop = any(bool(cb.on_epoch_end(self, epoch, record)) for cb in callbacks)
            if stop or (dev is not None and waits >= patience):
                break
        if best_state is not None:  # the best dev epoch, as in the research adapters
            self._encoder.load_state_dict(best_state[0])
            self._head.load_state_dict(best_state[1])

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
            if self._weights is None:
                return [{} for _ in corpus]  # not trained: no scores
            self._build(self.nodes)
        return self._score_matrix(self._logits(corpus.texts), top)

    # ---------- Persistence ----------

    def _save_state(self, folder: Path) -> None:
        import torch

        if self._encoder is None and self._weights is not None:
            self._build(self.nodes)
        if self._encoder is None:
            return
        self._encoder.save_pretrained(folder / "encoder")
        self._tokenizer.save_pretrained(folder / "encoder")
        torch.save(self._head.state_dict(), folder / "head.pt")
        (folder / "nodes.json").write_text(json.dumps(self.nodes))
        self.save_extra(folder)

    def _load_state(self, folder: Path) -> None:
        if (folder / "nodes.json").exists():
            self.nodes = json.loads((folder / "nodes.json").read_text())
            self._weights = folder
            self.load_extra(folder)

    def save_extra(self, folder: Path) -> None:
        """Write what a method needs beyond the encoder and the head."""

    def load_extra(self, folder: Path) -> None:
        """Read what ``save_extra`` wrote."""
