"""Tests of the conversion layer that every method uses for its inputs."""

import pandas as pd
import pytest

from shelver import Corpus, Document, EmptyCorpusError, LabelError
from shelver.inputs import as_corpus


def test_text():
    assert as_corpus("A study of primes.").texts == ("A study of primes.",)


def test_list_of_texts():
    assert len(as_corpus(["a", "b"])) == 2


def test_path_as_string_and_path(example_dir, taxonomy):
    for source in (str(example_dir / "dev.jsonl"), example_dir / "dev.jsonl"):
        corpus = as_corpus(source, taxonomy=taxonomy, labelled=True)
        assert len(corpus) == 8 and corpus.taxonomy is taxonomy


def test_missing_file(tmp_path):
    with pytest.raises(Exception, match="does not exist"):
        as_corpus(str(tmp_path / "nothing.jsonl"))


def test_records_frame_document(taxonomy):
    assert as_corpus([{"id": "a", "text": "x", "labels": ["S"]}], taxonomy=taxonomy)[
        "a"
    ].labels == {"S"}
    assert len(as_corpus({"text": "x"})) == 1
    assert len(as_corpus(pd.DataFrame({"text": ["x", "y"]}))) == 2
    assert len(as_corpus(Document("a", "x"))) == 1


def test_corpus_is_checked_against_a_new_taxonomy(data):
    other = data.taxonomy.without(["SM"])
    with pytest.raises(Exception, match="not in the taxonomy"):
        as_corpus(data.train, taxonomy=other)


def test_corpus_with_the_same_taxonomy_is_kept(data):
    assert as_corpus(data.train, taxonomy=data.taxonomy) is data.train


def test_empty():
    with pytest.raises(EmptyCorpusError, match="the development set is empty"):
        as_corpus([], what="development set")


def test_labels_required():
    with pytest.raises(LabelError, match="the training set needs labelled documents"):
        as_corpus(["a"], labelled=True, what="training set")


def test_mixed_list():
    with pytest.raises(TypeError, match="only strings"):
        as_corpus(["a", {"text": "b"}])


def test_unsupported_type():
    with pytest.raises(TypeError, match="cannot read documents"):
        as_corpus(42)


def test_corpus_passes_through():
    corpus = Corpus.from_texts(["a"])
    assert as_corpus(corpus) is corpus
