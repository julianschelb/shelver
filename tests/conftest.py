"""Shared fixtures: the example dataset that ships with Shelver and the parity fixture files."""

from pathlib import Path

import pytest

import shelver

FIXTURES = Path(__file__).parent / "fixtures" / "tiny"
EXAMPLE = Path(shelver.__file__).parent / "data" / "example"


@pytest.fixture
def data():
    """A fresh copy of the example dataset (taxonomies are mutable through add_node)."""
    return shelver.load_example()


@pytest.fixture
def taxonomy(data):
    return data.taxonomy


@pytest.fixture
def fixtures():
    return FIXTURES


@pytest.fixture
def example_dir():
    return EXAMPLE
