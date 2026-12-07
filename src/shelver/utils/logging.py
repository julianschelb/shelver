# utils/logging.py
"""The ``shelver`` logger and progress bars.

Shelver logs to the ``shelver`` logger and never configures logging itself; the command-line tool
does. Progress bars use tqdm and can be switched off per model with ``progress=False``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")

logger = logging.getLogger("shelver")

# =============================================================================
# Progress
# =============================================================================


def progress(
    items: Iterable[T], *, enabled: bool = True, desc: str = "", total: int | None = None
) -> Iterator[T]:
    """Iterate with a tqdm progress bar, or plainly when ``enabled`` is false."""
    if not enabled:
        yield from items
        return
    from tqdm.auto import tqdm

    yield from tqdm(items, desc=desc, total=total, leave=False)
