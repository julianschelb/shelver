# methods/hierarchical_gliclass/training.py
"""The training loop: AdamW over all parameters, warmup and linear decay, accumulation, clipping.

A port of ``train_model`` of ``hmc/methods/hgli/pilot.py`` with the item cap of
``hmc/methods/hgli/hgli.py``:

- 3 epochs up to 2,000 training documents; above, one epoch of at most 400,000 items;
- the items of an epoch are built and shuffled with the method's random generator, which also
  draws the random children of a batch, in the order of the research code;
- bf16 autocast on a GPU; a batch that runs out of GPU memory is skipped and counted, as in the
  research runs;
- the last epoch's model is kept.

The loss is a callable ``(logits, targets, mask) -> loss`` (``losses.py``).
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from shelver.methods.hierarchical_gliclass.config import HGLiClassConfig
from shelver.methods.hierarchical_gliclass.items import build_items
from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.methods.hierarchical_gliclass.losses import Loss, bce, bce_with_rank
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.utils.logging import progress

logger = logging.getLogger("shelver")

# =============================================================================
# Training
# =============================================================================


def default_loss(config: HGLiClassConfig) -> Loss:
    """Binary cross-entropy, plus the rank loss when ``rank_weight`` is set."""
    return bce_with_rank(config.rank_weight) if config.rank_weight else bce


def train(
    scorer: Any,
    tree: ChunkTree,
    labels: LabelTexts,
    gold_sets: Sequence[frozenset[str]],
    texts: Sequence[str],
    keys: Sequence[str],
    config: HGLiClassConfig,
    rng: random.Random,
    *,
    prior: Mapping[str, float] | None = None,
    loss: Loss | None = None,
    show_progress: bool = True,
    on_epoch_end: Callable[[int, dict[str, Any]], bool | None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fine-tune the decision model on the decisions of the walk.

    Args:
        scorer: The ``GLiClassScorer`` whose model is trained.
        tree: The chunks of the walk.
        labels: The label texts.
        gold_sets: The gold labels of the training documents.
        texts: Their texts.
        keys: Their ids (the keys of the label texts).
        config: The settings.
        rng: The random generator of items and random children.
        prior: log prior(node | parent), for the logit adjustment.
        loss: The loss; ``default_loss(config)`` if not given.
        show_progress: Show a progress bar per epoch.
        on_epoch_end: Called with the epoch and its record; returning ``True`` stops training.

    Returns:
        One record per epoch, and the budget (epochs, items per epoch, steps).
    """
    import torch

    loss_fn = loss or default_loss(config)
    model = scorer.model
    n_docs = len(gold_sets)
    epochs = config.epochs or (3 if n_docs <= config.small_data else 1)
    cap = 0 if n_docs <= config.small_data else config.max_items
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    n0 = len(build_items(gold_sets, tree, config.negatives, random.Random(0)))
    per_epoch = min(n0, cap) if cap else n0
    steps = max(1, epochs * math.ceil(per_epoch / (config.batch_size * config.grad_accum)))
    warm = max(1, config.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / steps)
    )
    cut, _ = scorer.cut_texts(texts)
    device = scorer.device
    logger.info(
        "training: %d documents, %d items per epoch, %d epochs, %d steps",
        n_docs,
        per_epoch,
        epochs,
        steps,
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        items = build_items(gold_sets, tree, config.negatives, rng)
        rng.shuffle(items)
        items = items[:per_epoch]
        started, total, batches, oom = time.time(), 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        starts = range(0, len(items), config.batch_size)
        for b in progress(starts, enabled=show_progress, desc=f"epoch {epoch}", total=len(starts)):
            batch = items[b : b + config.batch_size]
            batch_texts = [cut[di] for di, _, _, _ in batch]
            batch_labels = [
                [labels.text(keys[di], c, rng=rng) for c in chunk] for di, chunk, _, _ in batch
            ]
            n_cls = max(len(x) for x in batch_labels)
            y = torch.zeros(len(batch), n_cls, device=device)
            mask = torch.zeros(len(batch), n_cls, device=device)
            adj = torch.zeros(len(batch), n_cls, device=device)
            for j, (_, chunk, _, targets) in enumerate(batch):
                y[j, : len(targets)] = torch.tensor(targets, device=device)
                mask[j, : len(targets)] = 1.0
                if config.logit_adjustment and prior is not None:
                    adj[j, : len(chunk)] = torch.tensor(
                        [config.logit_adjustment * prior[c] for c in chunk], device=device
                    )
            try:
                logits = scorer.logits(batch_texts, batch_labels) + adj
                value = loss_fn(logits, y, mask)
                (value / config.grad_accum).backward()
            except torch.OutOfMemoryError:
                oom += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            total += float(value.detach())
            batches += 1
            if batches % config.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        record = {
            "epoch": epoch,
            "train_loss": total / max(1, batches),
            "items": len(items),
            "oom_batches": oom,
            "seconds": round(time.time() - started, 1),
        }
        if oom:
            logger.warning(
                "epoch %d: %d batches ran out of GPU memory and were skipped", epoch, oom
            )
        stop = on_epoch_end(epoch, record) if on_epoch_end is not None else None
        history.append(record)
        logger.info("epoch %d: %s", epoch, record)
        if stop:
            break
    model.eval()
    return history, {"epochs": epochs, "items_per_epoch": per_epoch, "steps": steps}
