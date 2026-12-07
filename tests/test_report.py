"""Tests of reports and comparison tables."""

import pytest

import shelver
from shelver import LabelPrior, Predictions

RESEARCH_KEYS = {
    "hf1",
    "h_precision",
    "h_recall",
    "macro_f1",
    "inconsistency",
    "macro_f1_per_level",
    "nodes_per_level_test",
    "avg_predicted_nodes",
    "docs_without_prediction",
    "per_node_tp_fp_fn",
}


def report(data, **kwargs):
    model = LabelPrior(data.taxonomy, progress=False).fit(data.train, dev=data.dev)
    return shelver.evaluate(model, data.test, **kwargs)


def test_printed_report(data):
    text = str(report(data))
    assert text.startswith("Report: LabelPrior on 8 documents, threshold")
    assert "(tuned on dev)" in text
    for part in (
        "hP",
        "hR",
        "hF1",
        "macro F1",
        "level 3",
        "0 documents",
        "10 to 99",
        "inconsistency",
    ):
        assert part in text


def test_to_dict_has_the_research_keys(data):
    out = report(data).to_dict()
    assert RESEARCH_KEYS <= set(out) and "bands" in out and out["test_docs"] == 8


def test_without_bands(data):
    r = report(data, bands=False)
    assert r.bands is None and "band" not in str(r)


def test_nodes_frame(data):
    frame = report(data).nodes
    assert {"node", "name", "level", "train_documents", "tp", "fp", "fn", "f1"} <= set(
        frame.columns
    )
    assert frame.loc[frame.node == "SPA", "train_documents"].iloc[0] == 0


def test_threshold_override(data):
    assert report(data, threshold=0.99).threshold_source == "given"


def test_comparison_table(data):
    prior = LabelPrior(data.taxonomy, progress=False)
    perfect = Predictions(
        data.test.ids,
        [{n: 1.0 for n in d.labels} for d in data.test],
        taxonomy=data.taxonomy,
        threshold=0.5,
    )
    table = shelver.compare(
        {"prior": prior, "oracle": perfect},
        data.test,
        train=data.train,
        dev=data.dev,
        resamples=100,
    )
    assert prior.is_fitted
    assert table["oracle"].hf1 == 1.0
    text = str(table)
    assert "against prior" in text and "oracle" in text and "↑" in text
    assert list(table.to_frame().method) == ["prior", "oracle"]
    assert repr(table) == "ComparisonTable(2 methods, baseline prior)"


def test_comparison_table_names_duplicates(data):
    a = LabelPrior(data.taxonomy, progress=False)
    b = LabelPrior(data.taxonomy, progress=False)
    table = shelver.compare([a, b], data.test, train=data.train, dev=data.dev, resamples=20)
    assert table.names == ("LabelPrior", "LabelPrior #2")
    with pytest.raises(shelver.ConfigError, match="baseline 'Label' is not one of"):
        shelver.compare([a, b], data.test, baseline="Label")
    with pytest.raises(shelver.MethodNotAvailableError, match="no method 'Prior'"):
        table["Prior"]
