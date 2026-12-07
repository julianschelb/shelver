# taxonomy/validation.py
"""The checks that make a set of (node, parent) pairs a valid tree, and the index built from it.

A taxonomy is valid if every id is non-empty and not ``ROOT``, every parent exists, there is no
cycle, and every level given by the source matches the depth of the node. Messages name the place in
the source through a ``locate`` function (``"taxonomy.tsv, line 41"``) and end with what to do.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from shelver.errors import TaxonomyError, did_you_mean

ROOT = "ROOT"
"""Id of the implicit root. Level-1 nodes have it as their parent; no node may use it as its id."""

# =============================================================================
# Index
# =============================================================================


class TreeIndex(NamedTuple):
    """Node to parent, node to name, node (and ``ROOT``) to children, and node to level."""

    parent: dict[str, str]
    name: dict[str, str]
    children: dict[str, list[str]]
    level: dict[str, int]


def index_tree(
    parents: Mapping[str, str],
    names: Mapping[str, str],
    *,
    given_levels: Mapping[str, int] | None = None,
    locate: Callable[[str], str] | None = None,
) -> TreeIndex:
    """Check the pairs and build the index; children keep the order of ``parents``.

    Raises:
        TaxonomyError: For a bad id, a missing parent, a cycle or a level that does not match.
    """
    where = locate or (lambda node: f"node {node!r}")
    parent_of: dict[str, str] = {}
    name_of: dict[str, str] = {}
    children: dict[str, list[str]] = {ROOT: []}
    for raw_id, parent in parents.items():
        node, parent = check_id(raw_id, where), str(parent)
        if node in parent_of:
            raise TaxonomyError(
                f"{where(node)}: the id {raw_id!r} is {node!r} once spaces are removed, which "
                "another node has already. Give every node a distinct id."
            )
        parent_of[node] = parent
        name = names.get(node)
        name_of[node] = (str(name).strip() if name is not None else "") or node
    for node, parent in parent_of.items():
        if parent != ROOT and parent not in parent_of:
            raise TaxonomyError(
                f"{where(node)}: the parent {parent!r} of node {node!r} is not in the taxonomy."
                f"{did_you_mean(parent, parent_of)} Top-level nodes have the parent {ROOT!r}."
            )
        children.setdefault(parent, []).append(node)
    level_of = compute_levels(parent_of, where)
    for node, given in (given_levels or {}).items():
        if given != level_of[node]:
            parent = parent_of[node]
            detail = (
                f"its parent {parent!r} has level {level_of[parent]}"
                if parent != ROOT
                else f"its parent is {ROOT!r}"
            )
            raise TaxonomyError(
                f"{where(node)}: node {node!r} has level {given}, but {detail}, so its level "
                f"is {level_of[node]}. Fix the level column or leave it out."
            )

    return TreeIndex(parent_of, name_of, children, level_of)


def compute_levels(parent_of: Mapping[str, str], where: Callable[[str], str]) -> dict[str, int]:
    """The level of every node, 1 for the top level.

    Raises:
        TaxonomyError: If the parents form a cycle.
    """
    level: dict[str, int] = {}
    for start in parent_of:
        chain: list[str] = []
        on_chain: set[str] = set()
        node = start
        while node != ROOT and node not in level:
            if node in on_chain:
                cycle = " -> ".join([*chain[chain.index(node) :], node])
                raise TaxonomyError(f"{where(start)}: the taxonomy has a cycle: {cycle}.")
            chain.append(node)
            on_chain.add(node)
            node = parent_of[node]
        base = 0 if node == ROOT else level[node]
        for depth, n in enumerate(reversed(chain), start=1):
            level[n] = base + depth
    return level


def check_id(node: Any, where: Callable[[str], str]) -> str:
    """A node id as a stripped string.

    Raises:
        TaxonomyError: If the id is empty, ``ROOT``, or contains a tab or a line break.
    """
    text: str = str(node).strip()
    node = text
    if not node:
        raise TaxonomyError(f"{where(node)}: a node id is empty. Give every node a non-empty id.")
    if node == ROOT:
        raise TaxonomyError(
            f"{where(node)}: {ROOT!r} is reserved for the implicit root. Use another id."
        )
    if "\t" in node or "\n" in node:
        raise TaxonomyError(
            f"{where(node)}: the node id {node!r} contains a tab or a line break. Remove them "
            "from the id."
        )
    return text
