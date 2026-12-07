# evaluation/bootstrap.py
"""The paired bootstrap over documents (``explore/i31_eval.py`` of the research repository).

Two methods are compared on the same documents. The documents are resampled with replacement
(1,000 times, seed 13), each resample scores both methods on the same documents, and the 2.5th and
97.5th percentiles of the differences give the 95% interval. The comparison covers hF1, macro F1
and the F1 of every training-frequency band. The random draws and the percentile rule are those of
the research script, so the intervals of hF1 and the bands match it for the same documents.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from shelver.evaluation.bands import BANDS, band_of

if TYPE_CHECKING:
    from scipy import sparse

# =============================================================================
# Counts per document
# =============================================================================


def band_counts(
    documents: Sequence[tuple[frozenset[str], frozenset[str]]],
    counts: Mapping[str, int] | None,
) -> np.ndarray:
    """Per document and band: true positives, predicted and gold pairs.

    Returns:
        An array of shape (documents, bands + 1, 3); the last band is all pairs (the hF1 counts).
        Without training counts only the last band is filled.
    """
    n_bands = len(BANDS) + 1
    out = np.zeros((len(documents), n_bands, 3))
    band: dict[str, int] = {}  # node to band index, computed once per node

    def band_index(node: str) -> int | None:
        if counts is None:
            return None
        b = band.get(node)
        if b is None:
            b = band[node] = band_of(counts.get(node, 0))
        return b

    for d, (predicted, gold) in enumerate(documents):
        row = [[0, 0, 0] for _ in range(n_bands)]
        for node in predicted:
            hit = node in gold
            for b in (-1, band_index(node)):
                if b is not None:
                    row[b][0] += hit
                    row[b][1] += 1
        for node in gold:
            for b in (-1, band_index(node)):
                if b is not None:
                    row[b][2] += 1
        out[d] = row
    return out


def f1_of(c: np.ndarray) -> np.ndarray:
    """F1 per band from summed counts; NaN where a band has neither predicted nor gold pairs."""
    tp, p, g = c[..., 0].sum(0), c[..., 1].sum(0), c[..., 2].sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(p + g > 0, 2 * tp / np.maximum(1e-9, p + g), np.nan)


def node_matrices(
    documents: Sequence[tuple[frozenset[str], frozenset[str]]], index: Mapping[str, int]
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Sparse (documents x nodes) matrices of true positives, predicted and gold nodes."""
    from scipy import sparse

    rows: dict[str, list[int]] = {"tp": [], "pred": [], "gold": []}
    cols: dict[str, list[int]] = {"tp": [], "pred": [], "gold": []}
    for d, (predicted, gold) in enumerate(documents):
        for node in predicted:
            rows["pred"].append(d)
            cols["pred"].append(index[node])
            if node in gold:
                rows["tp"].append(d)
                cols["tp"].append(index[node])
        for node in gold:
            rows["gold"].append(d)
            cols["gold"].append(index[node])
    shape = (len(documents), len(index))

    def matrix(key: str) -> sparse.csr_matrix:
        data = np.ones(len(rows[key]))
        return sparse.csr_matrix((data, (rows[key], cols[key])), shape=shape)

    return matrix("tp"), matrix("pred"), matrix("gold")


def macro_f1(
    tp: sparse.csr_matrix, pred: sparse.csr_matrix, gold: sparse.csr_matrix, weights: np.ndarray
) -> float:
    """Macro F1 over the nodes with gold documents, with each document counted ``weights`` times."""
    t, p, g = tp.T @ weights, pred.T @ weights, gold.T @ weights
    keep = g > 0
    if not keep.any():
        return 0.0
    return float(np.mean(2 * t[keep] / (p[keep] + g[keep])))


# =============================================================================
# Bootstrap
# =============================================================================


def paired_bootstrap(
    a: Sequence[tuple[frozenset[str], frozenset[str]]],
    b: Sequence[tuple[frozenset[str], frozenset[str]]],
    counts: Mapping[str, int] | None,
    *,
    resamples: int = 1000,
    seed: int = 13,
    confidence: float = 0.95,
) -> dict[str, tuple[float, float, float]]:
    """Differences ``a - b`` with their bootstrap intervals.

    Args:
        a: Per document, the closed prediction and the gold set of the first method.
        b: The same for the second method, for the same documents in the same order.
        counts: Training documents per node, for the bands; ``None`` compares hF1 and macro F1 only.
        resamples: The number of resamples.
        seed: The seed of ``numpy.random.default_rng``.
        confidence: The coverage of the intervals.

    Returns:
        Metric name (``"hf1"``, ``"macro_f1"`` and the band names) to (difference, lower, upper),
        as fractions.
    """
    n = len(a)
    ca, cb = band_counts(a, counts), band_counts(b, counts)
    nodes = sorted({x for docs in (a, b) for pred, gold in docs for x in pred | gold})
    index = {x: i for i, x in enumerate(nodes)}
    ma, mb = node_matrices(a, index), node_matrices(b, index)
    ones = np.ones(n)
    diff = f1_of(ca) - f1_of(cb)
    macro_diff = macro_f1(*ma, ones) - macro_f1(*mb, ones)
    rng = np.random.default_rng(seed)
    boot, boot_macro = [], []
    for _ in range(resamples):
        ix = rng.integers(0, n, n)
        boot.append(f1_of(ca[ix]) - f1_of(cb[ix]))
        w = np.bincount(ix, minlength=n).astype(np.float64)
        boot_macro.append(macro_f1(*ma, w) - macro_f1(*mb, w))
    tail = 100 * (1 - confidence) / 2
    with warnings.catch_warnings():
        # A band without pairs is NaN in every resample; it is left out below.
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanpercentile(boot, tail, axis=0)
        hi = np.nanpercentile(boot, 100 - tail, axis=0)
    out = {"hf1": (float(diff[-1]), float(lo[-1]), float(hi[-1]))}
    out["macro_f1"] = (
        float(macro_diff),
        float(np.percentile(boot_macro, tail)),
        float(np.percentile(boot_macro, 100 - tail)),
    )
    if counts is not None:
        for k, (_, _, name) in enumerate(BANDS):
            if np.isnan(diff[k]):
                continue
            out[name] = (float(diff[k]), float(lo[k]), float(hi[k]))
    return out
