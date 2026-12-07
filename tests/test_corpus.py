"""Tests of corpora: reading, validation messages, subsets, statistics and export."""

import json
import random

import pandas as pd
import pytest

from shelver import Corpus, CorpusError, Document, LabelError, LabelledDocument, UnknownNodeError


def jsonl(tmp_path, records, name="docs.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


class TestReading:
    def test_example(self, data):
        assert len(data.train) == 14 and data.train.is_labelled
        assert data.train["t13"].labels == {"S", "SM", "SMN", "A", "AL", "ALP"}
        assert (
            repr(data.train)
            == "Corpus(14 labelled documents, 2.9 labels per document, 13 of 15 nodes seen)"
        )

    def test_label_counts(self, data):
        counts = data.train.label_counts()
        assert counts["S"] == 11 and counts["SMN"] == 3 and counts["SPA"] == 0

    def test_unknown_label_names_the_line(self, tmp_path, taxonomy):
        path = jsonl(
            tmp_path,
            [
                {"id": "a", "text": "x", "labels": ["S"]},
                {"id": "b", "text": "y", "labels": ["SMM"]},
            ],
        )
        with pytest.raises(
            UnknownNodeError, match=r"document 'b' \(.*line 2\).*'SMM'.*Did you mean .*'SMN'"
        ):
            Corpus.from_jsonl(path, taxonomy=taxonomy)

    def test_labels_must_be_closed(self, tmp_path, taxonomy):
        path = jsonl(tmp_path, [{"id": "a", "text": "x", "labels": ["SMN"]}])
        with pytest.raises(LabelError, match="'SMN' without its parent 'SM'.*add_ancestors=True"):
            Corpus.from_jsonl(path, taxonomy=taxonomy)

    def test_add_ancestors(self, tmp_path, taxonomy):
        path = jsonl(tmp_path, [{"id": "a", "text": "x", "labels": ["SMN"]}])
        corpus = Corpus.from_jsonl(path, taxonomy=taxonomy, add_ancestors=True)
        assert corpus["a"].labels == {"S", "SM", "SMN"}

    def test_duplicate_ids(self, tmp_path):
        path = jsonl(tmp_path, [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
        with pytest.raises(CorpusError, match=r"line 2\): the id is used twice"):
            Corpus.from_jsonl(path)

    def test_bad_json_names_the_line(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"id": "a", "text": "x"}\n{oops\n')
        with pytest.raises(CorpusError, match="line 2: not valid JSON"):
            Corpus.from_jsonl(path)

    def test_missing_text(self, tmp_path):
        with pytest.raises(CorpusError, match="no 'text' field"):
            Corpus.from_jsonl(jsonl(tmp_path, [{"id": "a"}]))

    def test_unlabelled_lines_and_missing_ids(self, tmp_path):
        corpus = Corpus.from_jsonl(jsonl(tmp_path, [{"text": "x"}, {"text": "y"}]))
        assert corpus.ids == ("1", "2") and not corpus.is_labelled

    def test_records(self, taxonomy):
        corpus = Corpus.from_records([{"id": 1, "text": "x", "labels": ["S"]}], taxonomy=taxonomy)
        assert corpus["1"].labels == {"S"}

    def test_frame(self, taxonomy):
        frame = pd.DataFrame(
            {"doi": ["a", "b"], "abstract": ["x", "y"], "msc": [["S"], ["A", "AL"]]}
        )
        corpus = Corpus.from_frame(
            frame, id="doi", text="abstract", labels="msc", taxonomy=taxonomy
        )
        assert corpus["b"].labels == {"A", "AL"}

    def test_frame_with_separated_labels_and_no_id_column(self):
        frame = pd.DataFrame({"text": ["x"], "labels": ["S|SM"]})
        corpus = Corpus.from_frame(frame, labels_sep="|")
        assert corpus.ids == ("0",) and corpus[0].labels == {"S", "SM"}
        with pytest.raises(CorpusError, match="labels_sep"):
            Corpus.from_frame(frame)

    def test_texts(self):
        corpus = Corpus.from_texts(["a", "b"])
        assert corpus.ids == ("1", "2") and corpus.texts == ("a", "b")

    def test_only_documents(self):
        with pytest.raises(TypeError, match="from_records"):
            Corpus([{"id": "a", "text": "x"}])


class TestAccess:
    def test_index_id_slice(self, data):
        assert data.dev[0].id == "d01"
        assert data.dev["d03"].text.startswith("Every even number")
        part = data.dev[2:4]
        assert (
            isinstance(part, Corpus)
            and part.ids == ("d03", "d04")
            and part.taxonomy is data.taxonomy
        )

    def test_unknown_id(self, data):
        with pytest.raises(KeyError, match="Did you mean 'd03'"):
            data.dev["d3"]

    def test_contains(self, data):
        assert "d01" in data.dev and data.dev[0] in data.dev and "x" not in data.dev

    def test_labels_need_labels(self):
        with pytest.raises(LabelError, match="has no labels"):
            Corpus.from_texts(["a"]).label_counts()


class TestSubsets:
    def test_sample_reproduces_the_research_subsets(self, data):
        # hmc/data/subsets.py: random.Random(13).shuffle(lines), then the first n lines.
        lines = list(data.train.ids)
        random.Random(13).shuffle(lines)
        assert data.train.sample(5, seed=13).ids == tuple(lines[:5])

    def test_sample_checks_the_size(self, data):
        with pytest.raises(CorpusError):
            data.train.sample(15)

    def test_split(self, data):
        rest, held = data.train.split(0.25, seed=3)
        assert len(held) == 4 and len(rest) == 10
        assert not set(rest.ids) & set(held.ids)
        assert data.train.split(0.25, seed=3)[1].ids == held.ids
        assert list(rest.ids) == [i for i in data.train.ids if i in set(rest.ids)]

    def test_split_cap(self, data):
        assert len(data.train.split(0.5, max_size=2)[1]) == 2

    def test_subset_and_without_labels(self, data):
        sub = data.train.subset(["t02", "t01"])
        assert sub.ids == ("t02", "t01")
        hidden = data.train.without_labels(["SM"])
        assert hidden["t01"].labels == {"S"}

    def test_describe(self, data):
        stats = data.train.describe()
        assert stats["documents"] == 14 and stats["nodes_seen"] == 13 and stats["nodes"] == 15
        assert stats["single_path"] is False


class TestExport:
    def test_jsonl_round_trip(self, data, tmp_path):
        data.train.to_jsonl(tmp_path / "train.jsonl.gz")
        back = Corpus.from_jsonl(tmp_path / "train.jsonl.gz", taxonomy=data.taxonomy)
        assert back == data.train

    def test_records_sort_labels_by_level(self, data):
        assert data.train.to_records()[12]["labels"] == ["A", "S", "AL", "SM", "ALP", "SMN"]

    def test_frame(self, data):
        assert list(data.dev.to_frame().columns) == ["id", "text", "labels"]


def test_documents_and_labelled_documents_mix():
    corpus = Corpus([Document("a", "x"), LabelledDocument("b", "y", {"S"})])
    assert not corpus.is_labelled
