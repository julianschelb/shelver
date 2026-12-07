# methods/members.py
"""The member models of a combination: fitting, saving and loading them.

The combinations (``Hybrid``, ``Fusion``) and the ensemble of the hierarchical GLiClass hold other
models as members. A member is saved into ``members/<position>/`` of the combination's folder and
loaded with the combination's runtime choices.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shelver.config import Runtime

# =============================================================================
# Members
# =============================================================================


def fit_members(
    members: Sequence[Any], train: Any, dev: Any, *, callbacks: Sequence[Any] = ()
) -> None:
    """Fit every member that is not fitted yet (zero-shot members are tuned on ``dev``)."""
    for member in members:
        if not member.is_fitted:
            member.fit(train, dev, callbacks=callbacks)


def save_members(members: Sequence[Any], folder: Path) -> None:
    """Save every member into ``members/<position>/`` of ``folder``."""
    for i, member in enumerate(members):
        member.save(folder / "members" / str(i))


def load_members(folder: Path, runtime: Runtime) -> list[Any]:
    """The members ``save_members`` wrote, in their order, with the given runtime choices."""
    # Imported here: the base class module saves and loads through this package.
    from shelver.methods.base import load

    root = folder / "members"
    if not root.exists():
        return []
    paths = sorted(root.iterdir(), key=lambda p: int(p.name))
    return [load(p, **asdict(runtime)) for p in paths]
