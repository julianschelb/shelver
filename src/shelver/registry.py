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
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, overload

from shelver.catalogue import CATALOGUE, MethodInfo
from shelver.errors import MethodNotAvailableError, did_you_mean
from shelver.recommended import RECOMMENDED

if TYPE_CHECKING:
    import pandas as pd

    from shelver.methods.base import Classifier
    from shelver.taxonomy import Taxonomy

# =============================================================================
# Lookup
# =============================================================================


@functools.cache
def _aliases() -> dict[str, MethodInfo]:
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


def recommended(taxonomy: Taxonomy, **kwargs: Any) -> Classifier:
    """A new model of the recommended method (``RECOMMENDED``) with its recommended preset.

    Args:
        taxonomy: The taxonomy.
        **kwargs: Settings and runtime choices, as for the method's class.
    """
    kwargs.setdefault("preset", RECOMMENDED.preset)
    return get_method(RECOMMENDED.method)(taxonomy, **kwargs)


def methods(*, available_only: bool = False, family: str | None = None) -> MethodTable:
    """The methods of the catalogue, as a table that prints itself.

    Args:
        available_only: Leave out planned methods.
        family: Keep one family, such as ``"zero-shot"``.
    """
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

        return pd.DataFrame(
            [{**m.__dict__, "recommended": m.name == RECOMMENDED.method} for m in self._rows]
        )

    def __repr__(self) -> str:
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
