"""Parity of the evaluation with the research evaluator (hmc/evaluate.py, explore/i30_errors.py).

expected_metrics.json was written by tests/fixtures/make_parity_fixture.py with the research code
itself. If the environment variable SHELVER_HMC_PATH points to a research checkout, the research
evaluator is also run here on random predictions.
"""

import gzip
import json
import os
import random
import sys

import pytest

import shelver
from shelver import Corpus, Predictions
from shelver.evaluation import metrics
from shelver.evaluation.thresholds import THRESHOLDS, best_threshold, hf1_by_threshold

EXACT = pytest.approx


def raw_predictions(path):
    """The reader of hmc/evaluate.py: lists of (node, score), duplicates kept."""
    with gzip.open(path, "rt") as f:
        return {str(r["id"]): [(n, float(s)) for n, s in r["scores"]] for r in map(json.loads, f)}


@pytest.fixture
def expected(fixtures):
    return json.loads((fixtures / "expected_metrics.json").read_text())


@pytest.fixture
def plain(data, fixtures):
    parent, level = data.taxonomy.parent_map(), data.taxonomy.level_map()
    gold_dev = {d.id: set(d.labels) for d in data.dev}
    gold_test = {d.id: set(d.labels) for d in data.test}
    return {
        "parent": parent,
        "level": level,
        "gold_dev": gold_dev,
        "gold_test": gold_test,
        "dev": raw_predictions(fixtures / "predictions_dev.jsonl.gz"),
        "test": raw_predictions(fixtures / "predictions.jsonl.gz"),
    }


def assert_metrics(actual, wanted):
    assert set(actual) == set(wanted)
    for key, value in wanted.items():
        if isinstance(value, float):
            assert actual[key] == EXACT(value, rel=0, abs=1e-12), key
        else:
            assert actual[key] == value, key


class TestPortOnPlainDicts:
    def test_threshold(self, plain, expected):
        t, hf1 = metrics.tune_threshold(plain["dev"], plain["gold_dev"], plain["parent"])
        assert (t, hf1) == (expected["threshold"], EXACT(expected["dev_hf1"], abs=1e-12))

    def test_fast_threshold_search(self, plain, expected):
        t, hf1 = best_threshold(plain["dev"], plain["gold_dev"], plain["parent"])
        assert t == expected["threshold"] and hf1 == EXACT(expected["dev_hf1"], abs=1e-12)
        curve = hf1_by_threshold(plain["dev"], plain["gold_dev"], plain["parent"])
        assert curve == EXACT(expected["dev_hf1_by_threshold"], abs=1e-12)

    def test_metrics(self, plain, expected):
        actual = metrics.evaluate(
            plain["test"],
            plain["gold_test"],
            plain["parent"],
            plain["level"],
            expected["threshold"],
        )
        assert_metrics(actual, expected["test"])
        actual = metrics.evaluate(
            plain["test"], plain["gold_test"], plain["parent"], plain["level"], 0.5
        )
        assert_metrics(actual, expected["test_at_0.5"])

    def test_grid(self):
        assert len(THRESHOLDS) == 107 and THRESHOLDS[0] == 1e-4 and THRESHOLDS[-1] == 0.99


class TestPortThroughTheApi:
    def test_tune_threshold(self, data, fixtures, expected):
        dev = Predictions.read_jsonl(fixtures / "predictions_dev.jsonl.gz", data.taxonomy)
        t, hf1 = shelver.tune_threshold(dev, data.dev)
        assert t == expected["threshold"] and hf1 == EXACT(expected["dev_hf1"], abs=1e-12)

    def test_report(self, data, fixtures, expected):
        test = Predictions.read_jsonl(fixtures / "predictions.jsonl.gz", data.taxonomy)
        report = shelver.evaluate(
            test, data.test, threshold=expected["threshold"], train=data.train
        )
        actual = report.to_dict()
        assert actual["test_docs"] == 8
        assert_metrics({k: actual[k] for k in expected["test"]}, expected["test"])

    def test_bands(self, data, fixtures, expected):
        test = Predictions.read_jsonl(fixtures / "predictions.jsonl.gz", data.taxonomy)
        report = shelver.evaluate(
            test, data.test, threshold=expected["threshold"], train=data.train
        )
        bands = report.to_dict()["bands"]
        assert set(bands) == set(expected["bands"])
        for name, wanted in expected["bands"].items():
            assert_metrics(bands[name], wanted)


def random_case(rng, taxonomy, n_docs=40):
    nodes = list(taxonomy.nodes) + ["UNKNOWN"]
    gold, preds = {}, {}
    grid = list(THRESHOLDS)
    for d in range(n_docs):
        leaf = rng.choice(taxonomy.leaves)
        gold[str(d)] = set(taxonomy.close([leaf]))
        items = []
        for node in rng.sample(nodes, rng.randint(0, len(nodes))):
            score = (
                rng.choice(grid)
                if rng.random() < 0.3
                else round(rng.random(), rng.choice([2, 3, 6]))
            )
            items.append((node, score))
        if rng.random() < 0.9:
            preds[str(d)] = items
    return preds, gold


@pytest.mark.parametrize("seed", range(25))
def test_fast_search_equals_the_loop_on_random_cases(seed, taxonomy):
    preds, gold = random_case(random.Random(seed), taxonomy)
    parent = taxonomy.parent_map()
    assert best_threshold(preds, gold, parent) == metrics.tune_threshold(preds, gold, parent)


@pytest.mark.skipif("SHELVER_HMC_PATH" not in os.environ, reason="needs a research checkout")
@pytest.mark.parametrize("seed", range(10))
def test_against_the_research_evaluator(seed, taxonomy, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(os.environ["SHELVER_HMC_PATH"])
    from hmc import evaluate as research

    preds, gold = random_case(random.Random(100 + seed), taxonomy)
    parent, level = taxonomy.parent_map(), taxonomy.level_map()
    assert best_threshold(preds, gold, parent) == research.tune_threshold(preds, gold, parent)
    t = research.tune_threshold(preds, gold, parent)[0]
    assert metrics.evaluate(preds, gold, parent, level, t) == research.evaluate(
        preds, gold, parent, level, t
    )


def test_documents_missing_from_the_predictions_count_as_empty(data):
    preds = Predictions(["d01"], [{"S": 0.9}], taxonomy=data.taxonomy, threshold=0.5)
    report = shelver.evaluate(preds, data.dev)
    assert report.n_docs == 8 and report.docs_without_prediction == 7


def test_predictions_need_a_threshold(data):
    preds = Predictions(["d01"], [{"S": 0.9}], taxonomy=data.taxonomy)
    with pytest.raises(shelver.NotFittedError, match="tune_threshold"):
        shelver.evaluate(preds, data.dev)


def test_test_documents_are_checked(data):
    preds = Predictions(["x"], [{"S": 0.9}], taxonomy=data.taxonomy, threshold=0.5)
    with pytest.raises(shelver.LabelError, match="test set needs labelled documents"):
        shelver.evaluate(preds, Corpus.from_texts(["x"]))
