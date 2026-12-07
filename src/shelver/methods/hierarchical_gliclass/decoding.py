# methods/hierarchical_gliclass/decoding.py
"""From recorded decisions to node scores: the decoders, the views and the normalisation.

- ``top_list`` and ``per_doc_norm``: the best nodes of a document, optionally divided by its best
  score (the order stays, so predictions stay consistent; with one global threshold, many documents
  would otherwise get no node).
- ``relative`` (pilot decoder E): a child whose decision reaches ``rho`` times the best decision
  among its scored siblings is raised to that best decision; then the usual walk and product.
- ``expected_hf1`` (decoder G): per document, the ``k`` most probable nodes (path scores to the
  power ``alpha``) that maximise ``2 * sum(p chosen) / (k + sum(p all))``. Chosen nodes get scores in
  [0.5, 1] and the others in [0, 0.25], so that the global threshold keeps the per-document choice.
- ``two_views`` (variant J): the larger of the path score and ``beta`` times a direct score, made
  consistent upwards (a parent scores at least as high as its child).
- ``average``: the mean of several score dicts (variants K1 and K2).

Ports of ``explore/i31_decode.py`` and ``hmc/methods/hgli/pilot.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.methods.hierarchical_gliclass.walk import replay
from shelver.taxonomy import ROOT

Scores = dict[str, float]

# =============================================================================
# Lists
# =============================================================================


def top_list(scores: Mapping[str, float], top: int) -> list[tuple[str, float]]:
    """The ``top`` nodes with a positive score, best first."""
    return sorted(((n, s) for n, s in scores.items() if s > 0), key=lambda x: -x[1])[:top]


def per_doc_norm(items: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Scores divided by the document's best score."""
    m = max((v for _, v in items), default=0.0)
    return [(n, v / m) for n, v in items] if m > 0 else items


# =============================================================================
# Decoders
# =============================================================================


def relative(
    tree: ChunkTree, dec: Mapping[str, float], t: float, k: int, lam: float, rho: float
) -> Scores:
    """Decoder E: decisions near the best sibling's are raised to it, then the walk."""
    raised = dict(dec)
    groups: dict[str, list[str]] = {}
    for n in raised:
        groups.setdefault(tree.parent[n], []).append(n)
    for kids in groups.values():
        best = max(raised[c] for c in kids)
        for c in kids:
            if raised[c] >= rho * best:
                raised[c] = best
    return replay(tree, raised, t, k, lam)


def expected_hf1(
    tree: ChunkTree, dec: Mapping[str, float], t: float, k: int, lam: float, alpha: float
) -> Scores:
    """Decoder G: the node set of the best expected hF1, kept by any threshold in (0.25, 0.5]."""
    scores = replay(tree, dec, t, k, lam)
    ranked = sorted(((n, v**alpha) for n, v in scores.items() if v > 0), key=lambda x: -x[1])
    total = sum(v for _, v in ranked)
    best_k, best_value, acc = 0, 0.0, 0.0
    for j, (_, v) in enumerate(ranked, 1):
        acc += v
        e = 2 * acc / (j + total) if j + total else 0.0
        if e > best_value:
            best_k, best_value = j, e
    return {n: (0.5 + 0.5 * v if j < best_k else 0.25 * v) for j, (n, v) in enumerate(ranked)}


def two_views(
    tree: ChunkTree,
    dec: Mapping[str, float],
    direct: Mapping[str, float],
    t: float,
    k: int,
    beta: float,
    lam: float = 0.0,
) -> Scores:
    """Variant J: the larger of the path score and ``beta`` times the direct score, consistent upwards."""
    return combine_direct(tree, replay(tree, dec, t, k, lam), direct, beta)


def combine_direct(
    tree: ChunkTree, scores: Mapping[str, float], direct: Mapping[str, float], beta: float
) -> Scores:
    """The larger of a score and ``beta`` times the direct score, then a parent at least its child."""
    scores = dict(scores)
    for v, s in direct.items():
        if beta * s > scores.get(v, 0.0):
            scores[v] = beta * s
    for v in sorted(list(scores), key=lambda v: -tree.level[v]):
        p = tree.parent[v]
        if p != ROOT and scores[v] > scores.get(p, 0.0):
            scores[p] = scores[v]
    return scores


def average(scores: Sequence[Mapping[str, float]]) -> Scores:
    """The mean score of every node over several score dicts (a missing node counts 0)."""
    out: Scores = {}
    for s in scores:
        for n, v in s.items():
            out[n] = out.get(n, 0.0) + v / len(scores)
    return out


def count_passes(tree: ChunkTree, dec: Mapping[str, float], t: float, k: int) -> int:
    """The passes of the walk with (t, k) on recorded decisions (``replay`` of ``gliclass_zs.py``)."""
    from shelver.methods.hierarchical_gliclass.walk import select

    passes, path, stack = 0, {ROOT: 1.0}, [ROOT]
    while stack:
        node = stack.pop()
        passes += len(tree.chunks[node])
        for c in tree.children[node]:
            path[c] = path[node] * dec[c]
        stack.extend(select(tree, node, path, t, k))
    return passes
