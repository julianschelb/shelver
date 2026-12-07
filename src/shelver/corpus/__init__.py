# corpus/__init__.py
"""Corpora: ordered collections of documents, validated against a taxonomy.

Exports:

- ``Corpus``: the collection, its constructors, subsets, statistics and export.

``shelver.corpus.readers`` reads JSONL files, dicts and DataFrames; ``shelver.corpus.validation``
checks labels against a taxonomy.
"""

from shelver.corpus.corpus import Corpus

__all__ = ["Corpus"]
