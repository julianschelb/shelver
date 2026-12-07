"""Tests of documents and labelled documents."""

import pytest

from shelver import Document, LabelledDocument


def test_ids_become_strings():
    assert Document(7, "text").id == "7"


def test_labels_become_a_frozenset():
    doc = LabelledDocument("d", "text", ["S", "SM"])
    assert doc.labels == frozenset({"S", "SM"})


def test_labels_as_a_string_are_rejected():
    with pytest.raises(TypeError, match="list of node ids"):
        LabelledDocument("d", "text", "S")


def test_text_must_be_a_string():
    with pytest.raises(TypeError, match="not a string"):
        Document("d", None)


def test_repr_shortens_the_text():
    doc = LabelledDocument("d", "word " * 40, {"S"})
    assert repr(doc).startswith("LabelledDocument(id='d', text='word word")
    assert "..." in repr(doc) and "labels={'S'}" in repr(doc)
