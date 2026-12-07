# methods/hierarchical_gliclass/tree.py
"""The chunks of the walk: which children of a node are scored together in one pass.

A node with more than ``chunk_size`` children is split into ``ceil(n / chunk_size)`` contiguous
chunks of balanced size, in taxonomy order. A chunk whose label tokens exceed the label budget of a
pass is split further. Token counts come from the static label texts; the document-dependent texts
have the same word budget. A port of ``Tree`` of ``hmc/methods/gliclass/gliclass_zs.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.taxonomy import ROOT, Taxonomy

# =============================================================================
# ChunkTree
# =============================================================================


class ChunkTree:
    """The taxonomy as the walk sees it: parents, levels, children, label texts and chunks.

    Args:
        taxonomy: The taxonomy.
        labels: The label texts; their static texts give the token counts. Without labels or
            ``label_tokens``, only the structure is built, which suffices to replay decisions.
        label_tokens: Counts the tokens of one label text.
        label_budget: The label tokens that fit into one pass.
        chunk_size: The most children per pass.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        labels: LabelTexts | None = None,
        label_tokens: Callable[[str], int] | None = None,
        label_budget: int = 0,
        chunk_size: int = 32,
    ):
        self.version = taxonomy.version
        self.parent = taxonomy.parent_map()
        self.level = taxonomy.level_map()
        self.children: dict[str, list[str]] = {ROOT: list(taxonomy.top_level)}
        self.children.update(
            {n: list(taxonomy.children(n)) for n in taxonomy.nodes if taxonomy.children(n)}
        )
        self.label = dict(labels.static) if labels is not None else {}
        self.label_token_counts = (
            {n: label_tokens(t) for n, t in self.label.items()} if label_tokens else {}
        )
        self.chunk_size, self.label_budget = chunk_size, label_budget
        self.chunks: dict[str, list[list[str]]] = {}
        self.chunk_tokens: dict[str, list[int]] = {}
        if not self.label_token_counts:
            return  # the structure only: enough to replay recorded decisions
        for node, kids in self.children.items():
            k = math.ceil(len(kids) / chunk_size)
            while True:
                parts = [
                    kids[round(i * len(kids) / k) : round((i + 1) * len(kids) / k)]
                    for i in range(k)
                ]
                if k >= len(kids) or all(
                    sum(self.label_token_counts[c] for c in p) <= label_budget for p in parts
                ):
                    break
                k += 1
            self.chunks[node] = parts
            self.chunk_tokens[node] = [sum(self.label_token_counts[c] for c in p) for p in parts]
