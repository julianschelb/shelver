# taxonomy/readers.py
"""Readers that turn taxonomy sources into the mappings a ``Taxonomy`` is built from.

Each reader returns plain dicts (node to parent, node to name and, for files, node to level and
line) and raises a ``TaxonomyError`` for problems that only the source can explain, such as a
duplicate row or a level that is not a number. ``Taxonomy`` checks the tree itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from shelver.errors import TaxonomyError
from shelver.io import open_text
from shelver.taxonomy.validation import ROOT

if TYPE_CHECKING:
    import pandas as pd

TSV_HEADER = ("node", "parent", "level", "name")

# =============================================================================
# Readers
# =============================================================================


class TsvRows(NamedTuple):
    """The rows of a taxonomy file: parents, names, given levels and the line of each node."""

    parents: dict[str, str]
    names: dict[str, str]
    levels: dict[str, int]
    lines: dict[str, int]


def read_tsv(path: Path) -> TsvRows:
    """Read the research TSV format; see ``Taxonomy.from_tsv``."""
    path = Path(path)
    with open_text(path) as f:
        lines = f.read().splitlines()
    if not lines:
        raise TaxonomyError(f"{path} is empty. Expected the header: {', '.join(TSV_HEADER)}.")
    header = [h.strip().lower() for h in lines[0].split("\t")]
    if "node" not in header or "parent" not in header:
        raise TaxonomyError(
            f"{path}, line 1: expected a tab-separated header with the columns "
            f"{', '.join(TSV_HEADER)}; found {lines[0]!r}."
        )
    col = {h: i for i, h in enumerate(header)}
    parents: dict[str, str] = {}
    names: dict[str, str] = {}
    levels: dict[str, int] = {}
    line_of: dict[str, int] = {}
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = line.split("\t", len(header) - 1)
        fields += [""] * (len(header) - len(fields))
        node = fields[col["node"]].strip()
        if node in parents:
            raise TaxonomyError(
                f"{path}, line {number}: node {node!r} also appears on line {line_of[node]}. "
                "Every node needs a unique id."
            )
        parents[node] = fields[col["parent"]].strip()
        line_of[node] = number
        if "name" in col:
            names[node] = fields[col["name"]]
        if "level" in col and fields[col["level"]].strip():
            try:
                levels[node] = int(fields[col["level"]])
            except ValueError:
                raise TaxonomyError(
                    f"{path}, line {number}: the level {fields[col['level']]!r} is not a number."
                ) from None
    return TsvRows(parents, names, levels, line_of)


def parents_from_edges(edges: Iterable[tuple[str | None, str]]) -> dict[str, str]:
    """Node to parent from (parent, child) pairs; see ``Taxonomy.from_edges``."""
    order: dict[str, None] = {}
    parents: dict[str, str] = {}
    for parent, child in edges:
        parent = ROOT if parent is None else str(parent)
        child = str(child)
        if parent != ROOT:
            order.setdefault(parent, None)
        order.setdefault(child, None)
        previous = parents.get(child)
        if previous is not None and previous != parent:
            raise TaxonomyError(
                f"node {child!r} has two parents, {previous!r} and {parent!r}. A taxonomy is a "
                "tree: keep one parent per node."
            )
        parents[child] = parent
    return {n: parents.get(n, ROOT) for n in order}


def parents_from_frame(
    frame: pd.DataFrame, node: str, parent: str, name: str | None
) -> tuple[dict[str, str], dict[str, str]]:
    """Node to parent and node to name from a DataFrame; see ``Taxonomy.from_frame``."""
    for column in (node, parent) + ((name,) if name else ()):
        if column not in frame.columns:
            raise TaxonomyError(
                f"the DataFrame has no column {column!r}; its columns are {list(frame.columns)}."
            )
    parents: dict[str, str] = {}
    names: dict[str, str] = {}
    name_column = frame[name].tolist() if name else [None] * len(frame)
    for n, p, nm in zip(frame[node].tolist(), frame[parent].tolist(), name_column):
        n = str(n)
        empty = p is None or p != p or str(p).strip() == ""  # p != p: a missing value (NaN)
        parents[n] = ROOT if empty else str(p)
        if name:
            names[n] = "" if nm is None or nm != nm else str(nm)
    return parents, names


def parents_from_paths(paths: Iterable[str], sep: str) -> tuple[dict[str, str], dict[str, str]]:
    """Node to parent and node to name from paths of names; see ``Taxonomy.from_paths``."""
    parents: dict[str, str] = {}
    names: dict[str, str] = {}
    for text in paths:
        parts = [p.strip() for p in text.split(sep) if p.strip()]
        for depth in range(1, len(parts) + 1):
            node = sep.join(parts[:depth])
            if node not in parents:
                parents[node] = sep.join(parts[: depth - 1]) if depth > 1 else ROOT
                names[node] = parts[depth - 1]
    return parents, names
