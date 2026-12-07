# methods/hierarchical_gliclass/extensions.py
"""Extra passes beyond the walk: entry points, a direct score, and teacher-forced decisions.

- ``entry_decisions`` (pilot variant H+): the ``m`` nodes of level 2 and deeper most similar to the
  document are entry points; the children of every ancestor of an entry point that the walk did not
  reach are scored as well, so that the bottom-up flow can reopen those ancestors.
- ``direct_scores`` (variant J): one flat pass over the ``n`` nodes most similar to the document,
  with the label texts of the walk, gives a direct score per node.
- ``children_decisions``: the decisions among the children of given nodes; with the root and the
  gold nodes these are the teacher-forced decisions of the error analysis.

Ports of ``entries``, ``direct`` and ``score_children_of`` of ``hmc/methods/hgli/pilot.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.methods.hierarchical_gliclass.walk import Decisions, Scorer
from shelver.taxonomy import ROOT

DIRECT_CHUNK_SIZE = 24
"""Nodes per pass of the direct score, as in pilot variant J."""

# =============================================================================
# Extra passes
# =============================================================================


def children_decisions(
    scorer: Scorer,
    tree: ChunkTree,
    labels: LabelTexts,
    keys: Sequence[str],
    texts: Sequence[str],
    wanted: Sequence[set[str]],
) -> list[Decisions]:
    """For document ``j``, the decisions among the children of every node in ``wanted[j]``."""
    cut, ntok = scorer.cut_texts(texts)
    items, where = [], []
    for j, nodes in enumerate(wanted):
        for node in sorted(nodes):
            for chunk, tokens in zip(tree.chunks.get(node, ()), tree.chunk_tokens.get(node, ())):
                items.append((cut[j], ntok[j], [labels.text(keys[j], c) for c in chunk], tokens))
                where.append((j, chunk))
    out: list[Decisions] = [{} for _ in texts]
    for (j, chunk), scores in zip(where, scorer.score(items)):
        out[j].update(zip(chunk, scores))
    return out


def entry_decisions(
    scorer: Scorer,
    tree: ChunkTree,
    labels: LabelTexts,
    keys: Sequence[str],
    texts: Sequence[str],
    walked: Sequence[Decisions],
    m: int,
) -> tuple[list[Decisions], float]:
    """Variant H+: the walk's decisions plus those under the ancestors of ``m`` entry points.

    Returns:
        The merged decisions (the walk's win where both exist) and the mean number of extra
        parents per document.
    """
    wanted = []
    for j, key in enumerate(keys):
        # The parents along the path of every entry point, wherever the walk did not decide the
        # child below them: their children are scored as well.
        need: set[str] = set()
        for entry in labels.top_nodes(key, m, min_level=2):
            n = entry
            while n in tree.parent:
                p = tree.parent[n]
                if n not in walked[j]:
                    need.add(p)
                n = p
        wanted.append(need)
    extra = children_decisions(scorer, tree, labels, keys, texts, wanted)
    merged = [{**e, **d} for d, e in zip(walked, extra)]
    return merged, sum(len(w) for w in wanted) / max(1, len(wanted))


def direct_scores(
    scorer: Scorer,
    tree: ChunkTree,
    labels: LabelTexts,
    keys: Sequence[str],
    texts: Sequence[str],
    n: int,
    chunk: int = DIRECT_CHUNK_SIZE,
) -> list[dict[str, float]]:
    """Variant J: one flat pass over the ``n`` nodes most similar to each document."""
    cut, ntok = scorer.cut_texts(texts)
    items, where = [], []
    for j, key in enumerate(keys):
        candidates = labels.top_nodes(key, n, min_level=1)
        for b in range(0, len(candidates), chunk):
            part = candidates[b : b + chunk]
            tokens = sum(tree.label_token_counts[c] for c in part)
            items.append((cut[j], ntok[j], [labels.text(key, c) for c in part], tokens))
            where.append((j, part))
    out: list[dict[str, float]] = [{} for _ in texts]
    for (j, part), scores in zip(where, scorer.score(items)):
        out[j].update(zip(part, scores))
    return out


def teacher_forced_nodes(tree: ChunkTree, gold: frozenset[str]) -> set[str]:
    """The root and every gold node with children: the nodes of the teacher-forced decisions."""
    return {ROOT} | {n for n in gold if n in tree.children}
