# datasets.py
"""Dataset folders in the research format, and the small example dataset that ships with Shelver.

A dataset folder holds ``taxonomy.tsv`` and any of ``train.jsonl``, ``dev.jsonl`` and ``test.jsonl``
(plain or ``.gz``). ``load_dataset`` reads it and checks every split against the taxonomy.

Example:
    ```python
    import shelver

    data = shelver.load_example()
    data.taxonomy        # Taxonomy(15 nodes, 3 levels: 2 / 5 / 8)
    data.train           # Corpus(14 labelled documents, ...)
    ```
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

from shelver.corpus import Corpus
from shelver.errors import CorpusError
from shelver.taxonomy import Taxonomy

SPLITS = ("train", "dev", "test")

# =============================================================================
# Dataset
# =============================================================================


class Dataset(NamedTuple):
    """A taxonomy with its training, development and test documents; missing splits are ``None``."""

    taxonomy: Taxonomy
    train: Corpus | None = None
    dev: Corpus | None = None
    test: Corpus | None = None


def load_dataset(folder: str | Path, *, add_ancestors: bool = False) -> Dataset:
    """Read a dataset folder in the research format.

    Args:
        folder: The folder with ``taxonomy.tsv`` and the split files.
        add_ancestors: Add missing ancestors to the labels instead of raising.

    Returns:
        The taxonomy and the splits that exist.

    Raises:
        CorpusError: If the folder or its ``taxonomy.tsv`` does not exist.
    """
    folder = Path(folder)
    taxonomy_file = _first(folder, "taxonomy.tsv")
    if taxonomy_file is None:
        raise CorpusError(f"{folder} has no taxonomy.tsv.")
    taxonomy = Taxonomy.from_tsv(taxonomy_file)
    splits: dict[str, Corpus | None] = {}
    for split in SPLITS:
        path = _first(folder, f"{split}.jsonl")
        splits[split] = (
            Corpus.from_jsonl(path, taxonomy=taxonomy, add_ancestors=add_ancestors)
            if path is not None
            else None
        )
    return Dataset(taxonomy, **splits)


def load_example() -> Dataset:
    """The example dataset: 15 nodes on 3 levels and 30 short documents.

    The documents are synthetic and short; they exist for examples and tests. The nodes ``SPA``
    (Astrophysics) and ``AMJ`` (Jazz) have no training document, as many nodes of a real
    taxonomy do.
    """
    return load_dataset(Path(str(files("shelver") / "data" / "example")))


def _first(folder: Path, name: str) -> Path | None:
    for candidate in (folder / name, folder / f"{name}.gz"):
        if candidate.exists():
            return candidate
    return None
