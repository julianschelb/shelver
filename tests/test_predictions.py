"""Tests of predictions: thresholds, closure, candidates and the research file format."""

import gzip
import json

import pytest

from shelver import NotFittedError, Prediction, Predictions


def make(taxonomy, threshold=0.5):
    return Predictions(
        ["a", "b"],
        [{"SMN": 0.8, "SM": 0.3, "XX": 0.9, "ALP": 0.55}, {"S": 0.2}],
        taxonomy=taxonomy,
        threshold=threshold,
    )


class TestPrediction:
    def test_labels_are_closed_and_ordered(self, taxonomy):
        p = make(taxonomy)[0]
        assert p.raw_labels == ("SMN", "ALP")
        assert p.labels == ("A", "S", "SM", "AL", "SMN", "ALP")  # by level, then by score
        assert not p.is_consistent

    def test_scores_are_sorted(self, taxonomy):
        assert list(make(taxonomy)[0].scores) == ["XX", "SMN", "ALP", "SM"]

    def test_top_skips_unknown_nodes(self, taxonomy):
        top = make(taxonomy)[0].top(2)
        assert [c.node for c in top] == ["SMN", "ALP"]
        assert top[0].path == "Science > Mathematics > Number theory" and top[0].level == 3
        assert repr(top[0]) == "Candidate(0.80, 'SMN', 'Science > Mathematics > Number theory')"

    def test_no_threshold(self, taxonomy):
        p = Prediction("a", {"S": 0.4}, None, taxonomy)
        with pytest.raises(NotFittedError, match="with_threshold"):
            p.labels
        assert p.with_threshold(0.3).labels == ("S",)
        assert "no threshold" in repr(p)

    def test_repr_marks_the_labels(self, taxonomy):
        text = repr(make(taxonomy)[0])
        assert text.splitlines()[0] == "Prediction('a', 6 labels at threshold 0.5)"
        assert "+ 0.80  SMN  Science > Mathematics > Number theory" in text
        assert "  0.30  SM " not in text  # SM is a label (an ancestor), so it is marked
        assert "+ 0.30  SM " in text

    def test_threshold_is_inclusive(self, taxonomy):
        assert Prediction("a", {"S": 0.5}, 0.5, taxonomy).labels == ("S",)


class TestPredictions:
    def test_access(self, taxonomy):
        preds = make(taxonomy)
        assert preds["b"].id == "b" and preds[1].id == "b" and "a" in preds
        assert preds.labels[1] == ()
        assert repr(preds) == "Predictions(2 documents, threshold 0.5, 3.0 labels per document)"
        assert repr(preds[:1]).startswith("Predictions(1 document,")

    def test_with_threshold(self, taxonomy):
        assert make(taxonomy).with_threshold(0.1).labels[1] == ("S",)

    def test_frame(self, taxonomy):
        frame = make(taxonomy).to_frame()
        assert list(frame.columns) == ["id", "node", "name", "level", "path", "score", "predicted"]
        row = frame[(frame.id == "a") & (frame.node == "S")].iloc[0]
        assert row.predicted and row.score == 0.0  # S is predicted by closure only
        assert set(make(taxonomy).to_frame(predicted_only=True).node) == {
            "A",
            "S",
            "AL",
            "SM",
            "ALP",
            "SMN",
        }

    def test_records(self, taxonomy):
        records = make(taxonomy).to_records(top=2, labels=True)
        assert records[0] == {
            "id": "a",
            "scores": [["XX", 0.9], ["SMN", 0.8]],
            "labels": ["A", "S", "SM", "AL", "SMN", "ALP"],
        }

    def test_jsonl_round_trip(self, taxonomy, tmp_path):
        make(taxonomy).to_jsonl(tmp_path / "p.jsonl.gz")
        with gzip.open(tmp_path / "p.jsonl.gz", "rt") as f:
            assert json.loads(f.readline())["id"] == "a"
        back = Predictions.read_jsonl(tmp_path / "p.jsonl.gz", taxonomy, threshold=0.5)
        assert back.labels == make(taxonomy).labels

    def test_read_keeps_the_largest_duplicate(self, taxonomy, tmp_path):
        path = tmp_path / "p.jsonl"
        path.write_text('{"id": 1, "scores": [["S", 0.2], ["S", 0.7]]}\n')
        assert Predictions.read_jsonl(path, taxonomy)["1"].scores["S"] == 0.7

    def test_zero_scores_are_not_written(self, taxonomy):
        preds = Predictions(["a"], [{"S": 0.0, "A": 0.4}], taxonomy=taxonomy)
        assert preds.to_records()[0]["scores"] == [["A", 0.4]]
