# registry.py
"""The registry of methods: what each one needs, and where its class lives.

``shelver.catalogue`` describes every method of the paper. Classes are imported only when a method
is asked for, so that ``import shelver`` stays fast and does not import ``torch`` or an optional
extra. Research names of the methods (``hgli``, ``cond``, ``qwen_rag``, ...) work as aliases.

Example:
    ```python
    import shelver

    print(shelver.list_methods())                       # the table, as `shelver methods` prints it
    Hydra = shelver.get_method("hydra")            # the class
    model = shelver.create("label-prior", taxonomy)
    ```
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

from shelver.errors import MethodNotAvailableError, did_you_mean

if TYPE_CHECKING:
    import pandas as pd

    from shelver.methods.base import Classifier
    from shelver.taxonomy import Taxonomy

Kind = Literal["trained", "trained or zero-shot", "zero-shot", "few-shot", "combination"]
Gpu = Literal["no", "recommended", "required"]
Implementation = Literal["native", "wrapped", "external"]
Status = Literal["available", "planned"]

# =============================================================================
# MethodInfo
# =============================================================================


@dataclass(frozen=True)
class MethodInfo:
    """What a method is and what it needs.

    Attributes:
        name: The registry name, such as ``"hierarchical-gliclass"``.
        cls: The class name, such as ``"HierarchicalGLiClass"``.
        family: The family of the method, such as ``"zero-shot"`` or ``"level-wise"``.
        kind: Whether it trains, works zero-shot, uses examples without training (few-shot) or
            combines other methods.
        summary: One sentence on what it does.
        training_data: What it needs to work well.
        gpu: Whether it needs a GPU.
        implementation: ``native`` (in Shelver), ``wrapped`` (a package, through an extra) or
            ``external`` (original code in its own environment).
        new_nodes: Whether it scores nodes added to the taxonomy after training.
        paper: The reference.
        module: The module of the class.
        extras: The extras it needs.
        aliases: Other names, such as the research names.
        status: ``available``, or ``planned`` for a later version.
    """

    name: str
    cls: str
    family: str
    kind: Kind
    summary: str
    training_data: str
    gpu: Gpu
    implementation: Implementation
    new_nodes: bool
    paper: str
    module: str
    extras: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    status: Status = "planned"

    def load(self) -> type[Classifier]:
        """Import and return the class.

        Raises:
            MethodNotAvailableError: If the method is planned and not part of this version.
        """
        if self.status != "available":
            raise MethodNotAvailableError(
                f"{self.cls} ({self.name!r}) is planned and not part of this version of Shelver. "
                "`shelver methods` lists the available methods."
            )
        return getattr(importlib.import_module(self.module), self.cls)


# =============================================================================
# Lookup
# =============================================================================


@functools.cache
def _aliases() -> dict[str, MethodInfo]:
    from shelver.catalogue import CATALOGUE

    return {
        key: m
        for m in CATALOGUE
        for key in (m.name, m.cls, m.cls.lower(), *m.aliases, m.name.replace("-", "_"))
    }


def method_info(name: str) -> MethodInfo:
    """The entry of a method, by registry name, class name or research name.

    Raises:
        MethodNotAvailableError: For an unknown name.
    """
    aliases = _aliases()
    if name in aliases:
        return aliases[name]
    from shelver.catalogue import CATALOGUE

    names = [m.name for m in CATALOGUE]
    raise MethodNotAvailableError(
        f"unknown method {name!r}.{did_you_mean(name, names)} `shelver methods` lists them all."
    )


def get_method(name: str) -> type[Classifier]:
    """The class of a method, imported on first use.

    Raises:
        MethodNotAvailableError: For an unknown or planned method.
    """
    return method_info(name).load()


def create(name: str, taxonomy: Taxonomy, **kwargs: Any) -> Classifier:
    """A new model of a method: ``create("hydra", taxonomy, epochs=5)``."""
    return get_method(name)(taxonomy, **kwargs)


def methods(*, available_only: bool = False, family: str | None = None) -> MethodTable:
    """The methods of the catalogue, as a table that prints itself.

    Args:
        available_only: Leave out planned methods.
        family: Keep one family, such as ``"zero-shot"``.
    """
    from shelver.catalogue import CATALOGUE

    rows = [
        m
        for m in CATALOGUE
        if (not available_only or m.status == "available")
        and (family is None or m.family == family)
    ]
    return MethodTable(rows)


# =============================================================================
# MethodTable
# =============================================================================


class MethodTable(Sequence[MethodInfo]):
    """A list of ``MethodInfo`` that prints as a table and converts to pandas."""

    def __init__(self, rows: Sequence[MethodInfo]):
        self._rows = tuple(rows)

    def __len__(self) -> int:
        return len(self._rows)

    @overload
    def __getitem__(self, key: int) -> MethodInfo: ...

    @overload
    def __getitem__(self, key: slice) -> MethodTable: ...

    def __getitem__(self, key: int | slice) -> MethodInfo | MethodTable:
        if isinstance(key, slice):
            return MethodTable(self._rows[key])
        return self._rows[key]

    def __iter__(self) -> Iterator[MethodInfo]:
        return iter(self._rows)

    def to_frame(self) -> pd.DataFrame:
        """One row per method with every field of ``MethodInfo``."""
        import pandas as pd

        from shelver.recommended import RECOMMENDED

        return pd.DataFrame(
            [{**m.__dict__, "recommended": m.name == RECOMMENDED.method} for m in self._rows]
        )

    def __repr__(self) -> str:
        from shelver.recommended import RECOMMENDED

        header = ("method", "family", "kind", "GPU", "new nodes", "extra", "status")
        rows = [
            (
                m.name + (" *" if m.name == RECOMMENDED.method else ""),
                m.family,
                m.kind,
                m.gpu,
                "yes" if m.new_nodes else "no",
                ", ".join(m.extras)
                or ("own environment" if m.implementation == "external" else "-"),
                m.status,
            )
            for m in self._rows
        ]
        widths = [max(len(r[k]) for r in [header, *rows]) for k in range(len(header))]
        lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in [header, *rows]]
        lines.insert(1, "  ".join("-" * w for w in widths))
        lines.append("")
        lines.append(f"* {RECOMMENDED.note}")
        return "\n".join(lines)
