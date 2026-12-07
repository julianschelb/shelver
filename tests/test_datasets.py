"""Tests of dataset folders and the example dataset."""

import shutil

import pytest

import shelver
from shelver import CorpusError


def test_example(data):
    assert len(data.train) == 14 and len(data.dev) == 8 and len(data.test) == 8
    assert data.train.taxonomy is data.taxonomy


def test_folder_with_gzip_and_missing_split(tmp_path, example_dir):
    shutil.copy(example_dir / "taxonomy.tsv", tmp_path)
    data = shelver.load_example()
    data.dev.to_jsonl(tmp_path / "dev.jsonl.gz")
    loaded = shelver.load_dataset(tmp_path)
    assert loaded.train is None and len(loaded.dev) == 8 and loaded.test is None


def test_folder_without_taxonomy(tmp_path):
    with pytest.raises(CorpusError, match="no taxonomy.tsv"):
        shelver.load_dataset(tmp_path)
