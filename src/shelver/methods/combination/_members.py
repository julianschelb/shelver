# methods/combination/_members.py
"""Saving, loading and fitting the member methods of a combination."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any


def fit_members(members: Sequence[Any], train: Any, dev: Any) -> None:
    """Fit every member that is not fitted yet (zero-shot members are tuned on ``dev``)."""
    for member in members:
        if not member.is_fitted:
            member.fit(train, dev)


def save_members(members: Sequence[Any], folder: Path) -> None:
    for i, member in enumerate(members):
        member.save(folder / "members" / str(i))


def load_members(folder: Path, device: str) -> list[Any]:
    from shelver.methods.base import load

    root = folder / "members"
    if not root.exists():
        return []
    return [load(p, device=device) for p in sorted(root.iterdir(), key=lambda p: int(p.name))]
