# callbacks.py
"""Callbacks: code that runs after every training epoch.

A callback has ``on_epoch_end(model, epoch, logs)``; ``logs`` holds the epoch's record (training
loss, seconds and, when the method evaluates every epoch, the dev hF1). Returning ``True`` stops
training.

Example:
    ```python
    from shelver.callbacks import EarlyStopping, PrintMetrics

    model.fit(train, dev=dev, callbacks=[PrintMetrics(), EarlyStopping(patience=3)])
    ```
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

# =============================================================================
# Callbacks
# =============================================================================


def notify(callbacks: Sequence[Any], model: Any, epoch: int, logs: dict[str, Any]) -> bool:
    """Call every callback after an epoch; whether any of them asks to stop.

    Every callback runs, even after one has asked to stop, so that each sees every epoch.
    """
    stops = [bool(cb.on_epoch_end(model, epoch, logs)) for cb in callbacks]
    return any(stops)


class Callback:
    """Base class; override ``on_epoch_end``."""

    def on_epoch_end(self, model: Any, epoch: int, logs: dict[str, Any]) -> bool | None:
        """Called after every epoch; return ``True`` to stop training."""
        return None


class PrintMetrics(Callback):
    """Print the record of every epoch."""

    def on_epoch_end(self, model: Any, epoch: int, logs: dict[str, Any]) -> bool | None:
        """Print the epoch's record; never stops training."""
        shown = ", ".join(
            f"{k} {100 * v:.1f}"
            if k.endswith("hf1")
            else f"{k} {v:.4g}"
            if isinstance(v, float)
            else f"{k} {v}"
            for k, v in logs.items()
            if k != "epoch"
        )
        print(f"{type(model).__name__} epoch {epoch}: {shown}")
        return None


class EarlyStopping(Callback):
    """Stop when a metric has not improved for ``patience`` epochs.

    Args:
        patience: Epochs without improvement before stopping.
        metric: The key in the epoch's record; larger is better.
    """

    def __init__(self, patience: int = 3, metric: str = "dev_hf1"):
        self.patience, self.metric = patience, metric
        self.best = float("-inf")
        self.bad = 0

    def on_epoch_end(self, model: Any, epoch: int, logs: dict[str, Any]) -> bool | None:
        """Stop when the metric has not improved for ``patience`` epochs."""
        value = logs.get(self.metric)
        if value is None:
            return None
        if value > self.best:
            self.best, self.bad = value, 0
            return None
        self.bad += 1
        return self.bad >= self.patience
