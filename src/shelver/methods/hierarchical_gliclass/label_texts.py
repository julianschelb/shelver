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

import random
import zlib
from collections.abc import Sequence

import numpy as np

from shelver.taxonomy import ROOT, Taxonomy

# =============================================================================
# LabelTexts
# =============================================================================


class LabelTexts:
    """The label text of every node, for every document.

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
        self.desc = {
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
        desc = kids + (
            sorted(g for c in kids for g in self.children.get(c, ())) if self.depth == 2 else []
        )
        return text + self._names(desc)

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
        if self.mode in ("none", "static") or node not in self.desc:
            return self.static[node]
        desc = self.desc[node]
        if self.mode == "relevance":
            row = self.sims[key]
            desc = sorted(desc, key=lambda c: -row[self.index[c]] if c in self.index else 0.0)
        else:
            if rng is None or walk is not None:
                # prediction: one order per (document, node, walk), walk 0 by default
                rng = random.Random(zlib.crc32(f"{key}|{node}|{walk or 0}".encode()))
            order = rng
            desc = list(desc)
            order.shuffle(desc)
        return self.taxonomy.path_text(node) + self._names(desc)

    # ---------- Similarities ----------

    def set_node_vectors(self, nodes: Sequence[str], vectors: np.ndarray) -> None:
        """The embeddings of the node paths, rows in the order of ``nodes``."""
        self.nodes = list(nodes)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        self.node_vectors = _fp16(vectors)

    def add_documents(self, keys: Sequence[str], vectors: np.ndarray) -> None:
        """Cosine similarity of these documents to every node (both sides L2-normalised).

        Both sides are rounded to fp16 first, as in the research caches, so that rankings agree.
        """
        if self.node_vectors is None:
            raise RuntimeError("set_node_vectors must come before add_documents.")
        sims = _fp16(vectors) @ self.node_vectors.T
        for key, row in zip(keys, sims):
            self.sims[key] = row

    def top_nodes(self, key: str, m: int, min_level: int = 1) -> list[str]:
        """The ``m`` nodes of at least ``min_level`` most similar to a document."""
        row = self.sims[key]
        out = []
        for i in np.argsort(-row):
            n = self.nodes[i]
            if n in self.taxonomy and self.taxonomy.level(n) >= min_level:
                out.append(n)
                if len(out) >= m:
                    break
        return out


def path_texts(taxonomy: Taxonomy) -> list[str]:
    """The path text of every node, in the order of ``taxonomy.nodes``; what the encoder embeds."""
    return [taxonomy.path_text(n) for n in taxonomy.nodes]


def _fp16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


__all__ = ["ROOT", "LabelTexts", "path_texts"]
