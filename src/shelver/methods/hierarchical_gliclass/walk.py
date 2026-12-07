# methods/hierarchical_gliclass/walk.py
"""The top-down walk and its replay on recorded decisions.

The walk starts at the root with its children as candidates. One multi-label pass per chunk gives a
decision score per child. The path score of a child is its parent's path score times its decision
(Equation 2 of the paper), so a child never scores above its parent. Children whose path score
reaches the expand threshold ``t`` are kept, at most ``k`` per node, best first, and the kept
children with children are expanded the same way. All documents of a block walk together, one
level at a time, so passes of many documents share a batch.

Tuning walks the development documents once with the loosest setting and records every decision;
every setting of the grid is then evaluated exactly by replaying the walk on the recorded decisions
(``replay``), since a stricter walk visits a subset of the same chunks. Prediction does the
same: one loosest walk, decoded with the tuned setting, as ``hmc/methods/hgli/hgli.py`` does. With
the bottom-up flow this matters: the flow sees the decisions of the deeper nodes the loose walk
visited.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from shelver.backbones.gliclass import Pass
from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.taxonomy import ROOT

Decisions = dict[str, float]
"""Node to the decision score among the children of its parent, for the nodes a walk scored."""

# =============================================================================
# Scorer protocol
# =============================================================================


class Scorer(Protocol):
    """What the walk needs from a decision model; ``GLiClassScorer`` is one."""

    max_length: int
    label_budget: int
    model: Any
    """The torch module, switched to evaluation mode before a walk."""

    def label_tokens(self, text: str) -> int:
        """The tokens of one label text, with its marker."""

    def cut_texts(self, texts: Sequence[str]) -> tuple[list[str], list[int]]:
        """The texts cut to what a pass can read, and their token counts."""

    def score(self, passes: Sequence[Pass]) -> list[list[float]]:
        """The score of every label of every pass."""


class TrainableScorer(Scorer, Protocol):
    """What training needs on top: logits with gradients, the device, and saving."""

    device: Any

    def logits(self, texts: Sequence[str], labels: Sequence[Sequence[str]]) -> Any:
        """The logits of a batch of passes, with gradients."""

    def save(self, folder: Path) -> None:
        """Save the weights and the tokenizer."""


# =============================================================================
# Walk
# =============================================================================


def select(tree: ChunkTree, node: str, path: Mapping[str, float], t: float, k: int) -> list[str]:
    """The kept children of an expanded node that have children: path score >= t, at most k."""
    cand = sorted(
        ((path[c], c) for c in tree.children[node] if path[c] >= t), key=lambda x: (-x[0], x[1])
    )[:k]
    return [c for _, c in cand if c in tree.children]


def walk(
    scorer: Scorer,
    tree: ChunkTree,
    labels: LabelTexts,
    keys: Sequence[str],
    texts: Sequence[str],
    t: float,
    k: int,
    walk_index: int | None = None,
) -> tuple[list[Decisions], list[int]]:
    """Walk all documents together; returns per document the decisions and the number of passes."""
    cut, ntok = scorer.cut_texts(texts)
    n = len(texts)
    decisions: list[Decisions] = [{} for _ in range(n)]
    path: list[dict[str, float]] = [{ROOT: 1.0} for _ in range(n)]
    passes = [0] * n
    frontier = [(j, ROOT) for j in range(n)]
    while frontier:
        batch: list[Pass] = []
        owners: list[tuple[int, list[str]]] = []  # the document and the chunk of every pass
        for j, node in frontier:
            for chunk, tokens in zip(tree.chunks[node], tree.chunk_tokens[node]):
                batch.append(
                    (
                        cut[j],
                        ntok[j],
                        [labels.text(keys[j], c, walk=walk_index) for c in chunk],
                        tokens,
                    )
                )
                owners.append((j, chunk))
        for (j, chunk), scores in zip(owners, scorer.score(batch)):
            passes[j] += 1
            decisions[j].update(zip(chunk, scores))
        next_frontier: list[tuple[int, str]] = []
        for j, node in frontier:
            base = path[j][node]
            for c in tree.children[node]:
                path[j][c] = base * decisions[j][c]
            next_frontier.extend((j, c) for c in select(tree, node, path[j], t, k))
        frontier = next_frontier
    return decisions, passes


def decide(
    scorer: Scorer,
    tree: ChunkTree,
    labels: LabelTexts,
    keys: Sequence[str],
    texts: Sequence[str],
    t: float,
    k: int,
    walk_index: int | None = None,
    block: int = 500,
) -> tuple[list[Decisions], float]:
    """The decisions of a walk for every document, in blocks; and the mean passes per document."""
    dec: list[Decisions] = []
    passes: list[int] = []
    for b in range(0, len(texts), block):
        d, p = walk(
            scorer, tree, labels, keys[b : b + block], texts[b : b + block], t, k, walk_index
        )
        dec += d
        passes += p
    return dec, sum(passes) / max(1, len(passes))


# =============================================================================
# Replay
# =============================================================================


def replay(
    tree: ChunkTree, dec: Mapping[str, float], t: float, k: int, lam: float = 0.0
) -> dict[str, float]:
    """The path scores the walk with (t, k) reaches on recorded decisions.

    With ``lam > 0`` the bottom-up flow comes first: from the deepest level up, a decision becomes
    the larger of its own and ``lam`` times the best raised decision among its scored children
    (Equation 3 of the paper). A port of ``scores_of`` of ``hmc/methods/hgli/hgli.py`` and of
    ``replay`` of ``explore/i26_errors.py``.
    """
    if lam:
        dec = dict(dec)
        for n in sorted(dec, key=lambda n: -tree.level[n]):
            par = tree.parent[n]
            if par in dec and lam * dec[n] > dec[par]:
                dec[par] = lam * dec[n]
    path: dict[str, float] = {ROOT: 1.0}
    out: dict[str, float] = {}
    stack = [ROOT]
    while stack:
        node = stack.pop()
        kids = [c for c in tree.children.get(node, ()) if c in dec]
        for c in kids:
            path[c] = out[c] = path[node] * dec[c]
        keep = sorted((c for c in kids if path[c] >= t), key=lambda c: (-path[c], c))[:k]
        stack.extend(c for c in keep if c in tree.children)
    return out
