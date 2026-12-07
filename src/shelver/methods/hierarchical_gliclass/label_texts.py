# methods/hierarchical_gliclass/label_texts.py
"""The label text of a node, as the decision model reads it.

The label text of a node is its path (``"Science > Physics > Astrophysics"``). For an inner node,
names of its descendants follow in parentheses, cut to a word budget, so that a decision near the
root sees what lies below it (Section 4.3 of the paper). The descendants are:

- ``"none"``: none; the label text is the path, as for zero-shot GLiClass;
- ``"static"``: the children (and grandchildren, at depth 2) in id order, the same for every
  document; the recipe of the main runs;
- ``"relevance"``: the descendants most similar to the document first (bge-m3 cosine between the
  document and the paths of the nodes; pilot variants A1 and A2);
- ``"random"``: a random order, fixed per document, node and walk at prediction and drawn afresh
  in training (variants A0 and K1).

A port of ``Labels`` and ``static_tree`` of ``hmc/methods/hgli/pilot.py``.
"""

from __future__ import annotations

import copy
import random
import zlib
from collections.abc import Sequence

import numpy as np

from shelver.backbones.embedder import fp16_rounded
from shelver.errors import NotFittedError
from shelver.taxonomy import Taxonomy

# =============================================================================
# LabelTexts
# =============================================================================


class LabelTexts:
    """The label text of every node, for every document.

    The texts with relevance depend on the documents: ``for_documents`` gives a view with their
    similarities to the nodes, and leaves this object unchanged.

    Args:
        taxonomy: The taxonomy.
        mode: ``"none"``, ``"static"``, ``"relevance"`` or ``"random"``.
        depth: 1 lists children, 2 children and grandchildren.
        words: The word budget of the descendant names.
    """

    def __init__(self, taxonomy: Taxonomy, mode: str, depth: int = 1, words: int = 20):
        self.taxonomy, self.mode, self.depth, self.words = taxonomy, mode, depth, words
        self.children = {
            n: list(taxonomy.children(n)) for n in taxonomy.nodes if taxonomy.children(n)
        }
        self.static = {n: self._static_text(n) for n in taxonomy.nodes}
        self.descendants = {
            n: kids + ([g for c in kids for g in self.children.get(c, ())] if depth == 2 else [])
            for n, kids in self.children.items()
        }
        self.nodes: list[str] = []
        self.node_vectors: np.ndarray | None = None
        self.index: dict[str, int] = {}
        self.sims: dict[str, np.ndarray] = {}

    # ---------- Texts ----------

    def _static_text(self, node: str) -> str:
        text = self.taxonomy.path_text(node)
        if self.mode == "none" or not self.words or node not in self.children:
            return text
        kids = sorted(self.children[node])
        listed = kids + (
            sorted(g for c in kids for g in self.children.get(c, ())) if self.depth == 2 else []
        )
        return text + self._names(listed)

    def _names(self, nodes: Sequence[str]) -> str:
        names = "; ".join(self.taxonomy.name(c) for c in nodes)
        return " (" + " ".join(names.split()[: self.words]) + ")"

    def text(
        self, key: str, node: str, *, walk: int | None = None, rng: random.Random | None = None
    ) -> str:
        """The label text of ``node`` for the document ``key``.

        Args:
            key: The document id.
            node: The node.
            walk: For random children at prediction: the walk, whose order is fixed per document
                and node (walk 0 by default).
            rng: For random children in training: the generator of a fresh order.
        """
        if self.mode in ("none", "static") or node not in self.descendants:
            return self.static[node]
        listed = self.descendants[node]
        if self.mode == "relevance":
            row = self.sims[key]
            listed = sorted(listed, key=lambda c: -row[self.index[c]] if c in self.index else 0.0)
        else:
            if rng is None or walk is not None:
                # At prediction, one order per document, node and walk (walk 0 by default).
                rng = random.Random(zlib.crc32(f"{key}|{node}|{walk or 0}".encode()))
            listed = list(listed)
            rng.shuffle(listed)
        return self.taxonomy.path_text(node) + self._names(listed)

    # ---------- Similarities ----------

    def set_node_vectors(self, nodes: Sequence[str], vectors: np.ndarray) -> None:
        """The embeddings of the node paths, rows in the order of ``nodes``."""
        self.nodes = list(nodes)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        self.node_vectors = fp16_rounded(vectors)

    def for_documents(self, keys: Sequence[str], vectors: np.ndarray) -> LabelTexts:
        """A view of the label texts for these documents, with their cosine similarity to every
        node (both sides L2-normalised); this object is not changed.

        Both sides are rounded to fp16 first, as in the research caches, so that rankings agree.
        """
        if self.node_vectors is None:
            raise NotFittedError("set_node_vectors must come before for_documents.")
        view = copy.copy(self)
        view.sims = dict(zip(keys, fp16_rounded(vectors) @ self.node_vectors.T))
        return view

    def top_nodes(self, key: str, m: int, min_level: int = 1) -> list[str]:
        """The ``m`` nodes of at least ``min_level`` most similar to a document."""
        row = self.sims[key]
        out = []
        # The default (unstable) sort, as hmc/methods/hgli/pilot.py: ties among the fp16-rounded
        # similarities are common, and a stable sort would pick other nodes among them.
        for i in np.argsort(-row):
            n = self.nodes[i]
            if n in self.taxonomy and self.taxonomy.level(n) >= min_level:
                out.append(n)
                if len(out) >= m:
                    break
        return out


__all__ = ["LabelTexts"]
