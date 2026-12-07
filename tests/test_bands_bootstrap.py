"""Tests of the frequency bands and the paired bootstrap."""

import numpy as np
import pytest

import shelver
from shelver import Predictions, ShelverError
from shelver.evaluation.bands import BANDS, band_of, band_scores
from shelver.evaluation.bootstrap import (
    band_counts,
    f1_of,
    macro_f1,
    node_matrices,
    paired_bootstrap,
)


def test_band_edges():
    assert [band_of(k) for k in (0, 1, 9, 10, 99, 100, 10**6)] == [0, 1, 1, 2, 2, 3, 3]
    assert [b[2] for b in BANDS] == ["0", "1-9", "10-99", ">=100"]


def test_band_scores_by_hand():
    docs = [({"a": 0.9, "b": 0.4}, {"a", "c"}), ({"b": 0.8}, {"b"})]
    counts = {"a": 0, "b": 5, "c": 50}
    bands = band_scores(docs, 0.5, counts)
    assert bands["0"].precision == 1.0 and bands["0"].recall == 1.0 and bands["0"].ap == 1.0
    # band 1-9: b scored 0.8 (gold) and 0.4 (not gold); one gold pair, predicted once
    assert bands["1-9"].gold == 1 and bands["1-9"].predicted == 1 and bands["1-9"].f1 == 1.0
    # band 10-99: c is gold but never scored
    assert (
        bands["10-99"].recall == 0.0
        and bands["10-99"].precision is None
        and bands["10-99"].ap == 0.0
    )


def i31_reference(a_docs, b_docs, counts, resamples, seed):
    """explore/i31_eval.py: counts per document and band, the same draws, nanpercentile."""

    def counts_of(docs):
        c = np.zeros((len(docs), len(BANDS) + 1, 3))
        for d, (pred, gold) in enumerate(docs):
            for n in pred:
                c[d, band_of(counts.get(n, 0)), 1] += 1
                c[d, band_of(counts.get(n, 0)), 0] += n in gold
            for n in gold:
                c[d, band_of(counts.get(n, 0)), 2] += 1
        c[:, -1] = c[:, : len(BANDS)].sum(1)
        return c

    def f1(c):
        tp, p, g = c[..., 0].sum(0), c[..., 1].sum(0), c[..., 2].sum(0)
        with np.errstate(invalid="ignore"):
            return np.where(p + g > 0, 2 * tp / np.maximum(1e-9, p + g), np.nan)

    A, B = counts_of(a_docs), counts_of(b_docs)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(resamples):
        ix = rng.integers(0, len(A), len(A))
        boot.append(f1(A[ix]) - f1(B[ix]))
    return f1(A) - f1(B), np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)


@pytest.fixture
def two_methods(data):
    rng = np.random.default_rng(0)
    nodes = list(data.taxonomy.nodes)
    a, b = [], []
    for d in data.dev:
        gold = frozenset(d.labels)
        a.append((frozenset(n for n in nodes if (n in gold) == (rng.random() < 0.8)), gold))
        b.append((frozenset(n for n in nodes if (n in gold) == (rng.random() < 0.6)), gold))
    return a, b, data.train.label_counts()


@pytest.mark.filterwarnings("ignore:All-NaN slice:RuntimeWarning")
def test_bootstrap_matches_the_research_script(two_methods):
    a, b, counts = two_methods
    ours = paired_bootstrap(a, b, counts, resamples=200, seed=13)
    diff, lo, hi = i31_reference(a, b, counts, 200, 13)
    assert ours["hf1"] == pytest.approx((diff[-1], lo[-1], hi[-1]), abs=1e-12)
    for k, (_, _, name) in enumerate(BANDS):
        if name in ours:
            assert ours[name] == pytest.approx((diff[k], lo[k], hi[k]), abs=1e-12)


def test_macro_f1_with_weights_equals_repeated_documents(two_methods):
    a, _, _ = two_methods
    ix = np.array([0, 0, 3, 5, 5, 5, 7, 1])
    nodes = sorted({n for p, g in a for n in p | g})
    index = {n: i for i, n in enumerate(nodes)}
    weights = np.bincount(ix, minlength=len(a)).astype(float)
    repeated = [a[i] for i in ix]
    tp, pred, gold = {}, {}, {}
    for p, g in repeated:
        for n in p:
            pred[n] = pred.get(n, 0) + 1
            tp[n] = tp.get(n, 0) + (n in g)
        for n in g:
            gold[n] = gold.get(n, 0) + 1
    brute = np.mean([2 * tp.get(n, 0) / (pred.get(n, 0) + gold[n]) for n in gold])
    assert macro_f1(*node_matrices(a, index), weights) == pytest.approx(brute, abs=1e-12)


def test_identical_methods_differ_by_zero(two_methods):
    a, _, counts = two_methods
    out = paired_bootstrap(a, a, counts, resamples=50)
    assert all(v == (0.0, 0.0, 0.0) for v in out.values())


def test_band_counts_without_training_counts(two_methods):
    a, _, _ = two_methods
    c = band_counts(a, None)
    assert c[:, :-1].sum() == 0 and f1_of(c)[-1] > 0


def test_report_compare(data):
    def preds(scale):
        return Predictions(
            data.dev.ids,
            [{n: scale for n in d.labels} | {"SPA": 0.6} for d in data.dev],
            taxonomy=data.taxonomy,
            threshold=0.5,
        )

    good = shelver.evaluate(preds(0.9), data.dev, train=data.train)
    bad = shelver.evaluate(preds(0.3), data.dev, train=data.train)
    comparison = good.compare(bad, resamples=100)
    assert comparison["hf1"][0] > 0 and comparison.significant("hf1")
    assert "hF1" in str(comparison) and "band 1 to 9" in str(comparison)
    assert repr(comparison).startswith("Comparison(predictions minus predictions: hF1 +")


def test_compare_needs_the_same_documents(data):
    p = Predictions(data.dev.ids, [{} for _ in data.dev], taxonomy=data.taxonomy, threshold=0.5)
    r1 = shelver.evaluate(p, data.dev)
    r2 = shelver.evaluate(p, data.dev[:4])
    with pytest.raises(ShelverError, match="different documents"):
        r1.compare(r2)
