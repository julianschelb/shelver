# taxonomy/tree.py
"""The taxonomy: a tree of named nodes, read from and written to the research TSV format.

A taxonomy is a rooted tree. Every node has one parent and one level, and the root is implicit: its
id ``ROOT`` is reserved, and the nodes of level 1 hang under it. Children keep the order in which
they were given, since the walk of the GLiClass methods scores the children of a node in that order.

The only change a taxonomy allows after it is built is ``Taxonomy.add_node``. It appends a node
and raises ``Taxonomy.version``, so that a model can see that its label texts and other derived
structures are out of date and rebuild them.

Example:
    ```python
    from shelver import Taxonomy

    taxonomy = Taxonomy.from_edges(
        [("S", "SM"), ("SM", "SMN")],
        names={"S": "Science", "SM": "Mathematics", "SMN": "Number theory"},
    )
    taxonomy.path_text("SMN")   # 'Science > Mathematics > Number theory'
    taxonomy.close(["SMN"])     # frozenset({'S', 'SM', 'SMN'})
    ```
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shelver.errors import TaxonomyError, UnknownNodeError, did_you_mean
from shelver.io import open_text
from shelver.taxonomy.readers import (
    TSV_HEADER,
    parents_from_edges,
    parents_from_frame,
    parents_from_paths,
    read_tsv,
)
from shelver.taxonomy.validation import ROOT, check_id, index_tree

if TYPE_CHECKING:
    import pandas as pd


# =============================================================================
# Node
# =============================================================================


@dataclass(frozen=True)
class Node:
    """One node of a taxonomy.

    Attributes:
        id: The node id, unique in the taxonomy.
        name: The display name; the id when the source gave none.
        parent: The id of the parent, or ``ROOT`` for level 1.
        level: The depth of the node, 1 for the top level.
    """

    id: str
    name: str
    parent: str
    level: int


# =============================================================================
# Taxonomy
# =============================================================================


class Taxonomy:
    """A tree of named nodes.

    Build a taxonomy with one of the constructors (``from_tsv``, ``from_edges``,
    ``from_frame``, ``from_paths``) or directly from a mapping of node to parent. Validation
    happens here, before any model sees the taxonomy: every parent must exist, the tree must have no
    cycle, and levels given in a file must match the tree.

    Args:
        parents: Node id to parent id, with ``ROOT`` as the parent of the top level. The order of
            the mapping is the order of the nodes and of each node's children.
        names: Node id to display name. A node without a name uses its id.

    Example:
        ```python
        taxonomy = Taxonomy({"S": "ROOT", "SM": "S"}, names={"S": "Science", "SM": "Mathematics"})
        taxonomy["SM"]            # Node(id='SM', name='Mathematics', parent='S', level=2)
        taxonomy.children("S")    # ('SM',)
        ```
    """

    def __init__(self, parents: Mapping[str, str], names: Mapping[str, str] | None = None):
        self._build(parents, names or {}, given_levels=None, locate=None)

    # ---------- Construction ----------

    def _build(
        self,
        parents: Mapping[str, str],
        names: Mapping[str, str],
        *,
        given_levels: Mapping[str, int] | None,
        locate: Callable[[str], str] | None,
    ) -> None:
        index = index_tree(parents, names, given_levels=given_levels, locate=locate)
        self._parent, self._name, self._children, self._level = index
        self._version = 0

    @classmethod
    def from_tsv(cls, path: str | Path) -> Taxonomy:
        """Read a taxonomy from the research TSV format.

        The file has the header ``node, parent, level, name``, tab-separated, and one row per node.
        ``parent`` is ``ROOT`` for the top level. The ``level`` and ``name`` columns may be missing;
        a given level must match the tree.

        Args:
            path: The file, optionally gzip-compressed (``.gz``).

        Raises:
            TaxonomyError: For a missing header, a duplicate node, a missing parent, a cycle or a
                wrong level; the message names the line.
        """
        path = Path(path)
        rows = read_tsv(path)
        taxonomy = cls.__new__(cls)
        taxonomy._build(
            rows.parents,
            rows.names,
            given_levels=rows.levels,
            locate=lambda node: f"{path}, line {rows.lines.get(node, '?')}",
        )
        return taxonomy

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[tuple[str | None, str]],
        names: Mapping[str, str] | None = None,
    ) -> Taxonomy:
        """Build a taxonomy from (parent, child) pairs.

        A node that never appears as a child is a top-level node; a parent of ``None`` or ``ROOT``
        makes a child top-level explicitly. Nodes keep the order of their first appearance.

        Raises:
            TaxonomyError: If a node has two different parents. A taxonomy is a tree; keep one
                parent per node.
        """
        return cls(parents_from_edges(edges), names)

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        node: str = "node",
        parent: str = "parent",
        name: str | None = "name",
    ) -> Taxonomy:
        """Build a taxonomy from a pandas DataFrame with one row per node.

        Args:
            frame: The table.
            node: The column of node ids.
            parent: The column of parent ids; an empty value or ``ROOT`` marks the top level.
            name: The column of names, or ``None`` if there is none.
        """
        return cls(*parents_from_frame(frame, node, parent, name))

    @classmethod
    def from_paths(cls, paths: Iterable[str], *, sep: str = " > ") -> Taxonomy:
        """Build a taxonomy from paths of names, such as ``"Science > Mathematics"``.

        Every prefix of a path becomes a node. The id of a node is its path and its name is the last
        part, so ``"Science > Mathematics"`` becomes the node of that id with the name
        ``"Mathematics"`` under ``"Science"``.
        """
        return cls(*parents_from_paths(paths, sep))

    # ---------- Nodes ----------

    def __len__(self) -> int:
        return len(self._parent)

    def __contains__(self, node: object) -> bool:
        return node in self._parent

    def __iter__(self) -> Iterator[str]:
        return iter(self._parent)

    def __getitem__(self, node: str) -> Node:
        self._check(node)
        return Node(node, self._name[node], self._parent[node], self._level[node])

    @property
    def nodes(self) -> tuple[str, ...]:
        """All node ids, in the order of the source."""
        return tuple(self._parent)

    @property
    def version(self) -> int:
        """Number of nodes added with ``add_node`` since the taxonomy was built."""
        return self._version

    def name(self, node: str) -> str:
        """The name of a node."""
        self._check(node)
        return self._name[node]

    def parent(self, node: str) -> str:
        """The parent of a node; ``ROOT`` for the top level."""
        self._check(node)
        return self._parent[node]

    def level(self, node: str) -> int:
        """The level of a node, 1 for the top level."""
        self._check(node)
        return self._level[node]

    # ---------- Structure ----------

    def children(self, node: str = ROOT) -> tuple[str, ...]:
        """The children of a node in the order of the source; the top level for ``ROOT``."""
        if node != ROOT:
            self._check(node)
        return tuple(self._children.get(node, ()))

    @property
    def top_level(self) -> tuple[str, ...]:
        """The nodes of level 1."""
        return self.children(ROOT)

    @property
    def leaves(self) -> tuple[str, ...]:
        """The nodes without children."""
        return tuple(n for n in self._parent if not self._children.get(n))

    def is_leaf(self, node: str) -> bool:
        """Whether a node has no children."""
        self._check(node)
        return not self._children.get(node)

    @property
    def depth(self) -> int:
        """The largest level; 0 for an empty taxonomy."""
        return max(self._level.values(), default=0)

    @property
    def nodes_per_level(self) -> dict[int, int]:
        """The number of nodes of every level, from level 1 down."""
        return dict(sorted(Counter(self._level.values()).items()))

    def ancestors(self, node: str) -> tuple[str, ...]:
        """The ancestors of a node, nearest first, without ``ROOT``."""
        self._check(node)
        out = []
        node = self._parent[node]
        while node != ROOT:
            out.append(node)
            node = self._parent[node]
        return tuple(out)

    def descendants(self, node: str) -> tuple[str, ...]:
        """The descendants of a node, level by level."""
        self._check(node)
        out: list[str] = []
        queue = deque(self._children.get(node, ()))
        while queue:
            n = queue.popleft()
            out.append(n)
            queue.extend(self._children.get(n, ()))
        return tuple(out)

    def path(self, node: str) -> tuple[str, ...]:
        """The node and its ancestors from the top level down."""
        return (*reversed(self.ancestors(node)), node)

    def path_text(self, node: str, sep: str = " > ") -> str:
        """The names along the path of a node, such as ``'Science > Mathematics'``.

        This is the label text of the zero-shot methods (``hmc/zeroshot/common.py``).
        """
        return sep.join(self._name[n] for n in self.path(node))

    # ---------- Label sets ----------

    def close(self, labels: Iterable[str]) -> frozenset[str]:
        """The labels with all their ancestors added.

        Raises:
            UnknownNodeError: If a label is not in the taxonomy.
        """
        out: set[str] = set()
        for node in labels:
            self._check(node)
            while node != ROOT and node not in out:
                out.add(node)
                node = self._parent[node]
        return frozenset(out)

    def is_closed(self, labels: Iterable[str]) -> bool:
        """Whether every label's parent is also a label (or ``ROOT``).

        Raises:
            UnknownNodeError: If a label is not in the taxonomy.
        """
        labels = set(labels)
        for n in labels:
            self._check(n)
        return all(self._parent[n] == ROOT or self._parent[n] in labels for n in labels)

    def missing_ancestors(self, labels: Iterable[str]) -> list[tuple[str, str]]:
        """The (label, missing parent) pairs that keep a label set from being closed.

        Raises:
            UnknownNodeError: If a label is not in the taxonomy.
        """
        labels = set(labels)
        for n in labels:
            self._check(n)
        return sorted(
            (n, self._parent[n])
            for n in labels
            if self._parent[n] != ROOT and self._parent[n] not in labels
        )

    def most_specific(self, labels: Iterable[str]) -> tuple[str, ...]:
        """The labels that are not the parent of another label: the deepest node of every path.

        The labels keep their order. For an ancestor-closed set, these nodes and their ancestors
        give the set back.
        """
        labels = list(labels)
        parents = {self._parent.get(n) for n in labels}
        return tuple(n for n in labels if n not in parents)

    # ---------- Growth ----------

    def add_node(self, node: str, parent: str, name: str | None = None) -> Node:
        """Append a node, for example one added to the classification after a model was trained.

        Models that read node names (the GLiClass methods, the LLMs, the embedding method) score
        the new node without retraining. Methods with one trained output per node score it 0.

        Args:
            node: The new id.
            parent: An existing node, or ``ROOT`` for a new top-level node.
            name: The display name; the id if not given.

        Returns:
            The new node.

        Raises:
            TaxonomyError: If the id exists already or the parent does not.
        """
        node = check_id(node, lambda n: f"node {n!r}")
        if node in self._parent:
            raise TaxonomyError(f"node {node!r} is already in the taxonomy. Pick another id.")
        if parent != ROOT and parent not in self._parent:
            raise UnknownNodeError(
                f"the parent {parent!r} is not in the taxonomy.{did_you_mean(parent, self._parent)}"
            )
        self._parent[node] = parent
        self._name[node] = (name or "").strip() or node
        self._children.setdefault(parent, []).append(node)
        self._level[node] = 1 if parent == ROOT else self._level[parent] + 1
        self._version += 1
        return self[node]

    def without(self, nodes: Iterable[str]) -> Taxonomy:
        """A copy without the given nodes and their descendants.

        This simulates nodes that did not exist yet when a model was trained (Appendix F.6 of the
        paper): train on ``taxonomy.without(hidden)``, then test with the full taxonomy.
        """
        drop: set[str] = set()
        for node in nodes:
            drop.add(node)
            drop.update(self.descendants(node))
        return Taxonomy(
            {n: p for n, p in self._parent.items() if n not in drop},
            {n: self._name[n] for n in self._parent if n not in drop},
        )

    def copy(self) -> Taxonomy:
        """An independent copy (its version starts at 0)."""
        return Taxonomy(dict(self._parent), dict(self._name))

    # ---------- Export ----------

    def parent_map(self) -> dict[str, str]:
        """A plain dict of node to parent, as the research evaluation code uses."""
        return dict(self._parent)

    def level_map(self) -> dict[str, int]:
        """A plain dict of node to level."""
        return dict(self._level)

    def rows(self) -> list[Node]:
        """All nodes, in the order of the taxonomy."""
        return [self[n] for n in self._parent]

    def to_tsv(self, path: str | Path) -> None:
        """Write the taxonomy in the research TSV format, in its own order.

        ``Taxonomy.from_tsv`` reads the file back into an equal taxonomy. A taxonomy read from a
        research file keeps that file's order, level by level.
        """
        with open_text(Path(path), "w") as f:
            f.write("\t".join(TSV_HEADER) + "\n")
            for n in self.rows():
                name = n.name.replace("\t", " ").replace("\n", " ")
                f.write(f"{n.id}\t{n.parent}\t{n.level}\t{name}\n")

    def to_frame(self) -> pd.DataFrame:
        """A pandas DataFrame with the columns ``node, parent, level, name``."""
        import pandas as pd

        return pd.DataFrame(
            [(n.id, n.parent, n.level, n.name) for n in self.rows()], columns=list(TSV_HEADER)
        )

    # ---------- Protocols ----------

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Taxonomy):
            return NotImplemented
        return list(self._parent.items()) == list(other._parent.items()) and (
            self._name == other._name
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        per_level = " / ".join(f"{c:,}" for c in self.nodes_per_level.values())
        added = f"; {self._version} added" if self._version else ""
        levels = len(self.nodes_per_level)
        plural = "level" if levels == 1 else "levels"
        return f"Taxonomy({len(self):,} nodes, {levels} {plural}: {per_level}{added})"

    # ---------- Helpers ----------

    def _check(self, node: str) -> None:
        if node not in self._parent:
            hint = did_you_mean(str(node), self._parent)
            raise UnknownNodeError(f"node {node!r} is not in the taxonomy.{hint}")
