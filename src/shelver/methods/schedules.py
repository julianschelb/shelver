# methods/schedules.py
"""The epoch cap and the early-stopping patience of the paper's runs (``hmc/queue.py``).

The trained baselines and the out-of-process methods train with these rules. A run sees about
400,000 training examples, as 10 to 20 epochs, and at least 32,000 examples. With few steps per
epoch the development hF1 is noisy, so up to 2,000 training documents the patience is a quarter of
the cap rather than 3 epochs.
"""

from __future__ import annotations

import math

EXAMPLE_BUDGET = 400_000
"""Training examples a run aims at."""
MIN_EXAMPLES = 32_000
"""Training examples every run sees at least."""
MIN_EPOCHS, MAX_EPOCHS = 10, 20
"""The range of the epoch cap from the example budget."""
SMALL_SUBSET = 2000
"""Up to this many training documents, the patience scales with the epoch cap."""
PATIENCE = 3
"""Epochs without a new best development hF1 before a run stops."""

# =============================================================================
# Rules
# =============================================================================


def research_epochs(n_docs: int) -> int:
    """The epoch cap of the paper's runs for ``n_docs`` training documents."""
    budget = min(MAX_EPOCHS, max(MIN_EPOCHS, math.ceil(EXAMPLE_BUDGET / n_docs)))
    return max(budget, math.ceil(MIN_EXAMPLES / n_docs))


def research_patience(n_docs: int, cap: int) -> int:
    """The patience of the paper's runs: 3, or a quarter of the cap for up to 2,000 documents."""
    return max(PATIENCE, math.ceil(cap / 4)) if n_docs <= SMALL_SUBSET else PATIENCE
