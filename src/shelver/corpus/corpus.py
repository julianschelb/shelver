# corpus/corpus.py
"""A corpus: an ordered collection of documents, validated against a taxonomy.

Validation happens when the corpus is built, not deep inside training. Every label must be a node of
the taxonomy, and labels must be ancestor-closed. ``add_ancestors=True`` closes them instead of
raising. Messages name the document and, for files, the line.

Example:
    ```python
    from shelver import Corpus, load_example

    data = load_example()             # a tiny dataset that ships with Shelver
    train = data.train                # or Corpus.from_jsonl("train.jsonl", taxonomy=taxonomy)
    train.label_counts()["SMN"]       # training documents of the node SMN
    small = train.sample(5, seed=13)  # the same draw as the research subsets
    ```
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from shelver.corpus.readers import (
    documents_from_frame,
    documents_from_jsonl,
    documents_from_records,
)
from shelver.corpus.validation import check_labels
from shelver.documents import Document, LabelledDocument
from shelver.errors import CorpusError, LabelError, UnknownDocumentError, did_you_mean
from shelver.io import write_jsonl
from shelver.taxonomy import Taxonomy

if TYPE_CHECKING:
    import pandas as pd

# =============================================================================
# Corpus
# =============================================================================


class Corpus(Sequence[Document]):
    """An ordered, immutable collection of documents.

    Build a corpus from documents, or with ``from_jsonl``, ``from_records``,
    ``from_frame`` or ``from_texts``. Documents can be looked up by position or by id.

    Args:
        documents: ``Document`` or
            ``LabelledDocument`` objects with unique ids.
        taxonomy: The taxonomy to check the labels against. Without it, labels are checked when
            the corpus is used with a model.
        add_ancestors: Add missing ancestors to the labels instead of raising.

    Raises:
        CorpusError: If two documents share an id.
        UnknownNodeError: If a label is not in the taxonomy.
        LabelError: If labels are not ancestor-closed and ``add_ancestors`` is false.
    """

    def __init__(
        self,
        documents: Iterable[Document] = (),
        *,
        taxonomy: Taxonomy | None = None,
        add_ancestors: bool = False,
        _where: Callable[[int, Document], str] | None = None,
    ):
        where = _where or (lambda i, doc: f"document {doc.id!r}")
        docs: list[Document] = []
        index: dict[str, int] = {}
        for i, doc in enumerate(documents):
            if not isinstance(doc, Document):
                raise TypeError(
                    f"a Corpus holds Document objects, not {type(doc).__name__}. Use "
                    "Corpus.from_records for dicts and Corpus.from_texts for strings."
                )
            if doc.id in index:
                raise CorpusError(
                    f"{where(i, doc)}: the id is used twice (also by document number "
                    f"{index[doc.id] + 1}). Every document needs a unique id."
                )
            if taxonomy is not None and isinstance(doc, LabelledDocument):
                doc = check_labels(doc, taxonomy, add_ancestors, where(i, doc))
            index[doc.id] = len(docs)
            docs.append(doc)
        self._docs: tuple[Document, ...] = tuple(docs)
        self._index = index
        self._taxonomy = taxonomy

    # ---------- Constructors ----------

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        taxonomy: Taxonomy | None = None,
        add_ancestors: bool = False,
        id: str = "id",
        text: str = "text",
        labels: str = "labels",
    ) -> Corpus:
        """Read a JSONL file of the research format: one ``{"id", "text", "labels"}`` per line.

        ``labels`` is optional; without it a line becomes an unlabelled document. Without an id,
        a document gets its line number as id. Gzip files (``.gz``) work as well.

        Args:
            path: The file.
            taxonomy: The taxonomy to check the labels against.
            add_ancestors: Add missing ancestors instead of raising.
            id: The key of the id.
            text: The key of the text.
            labels: The key of the labels.
        """
        path = Path(path)
        docs, lines = documents_from_jsonl(path, id, text, labels)
        return cls(
            docs,
            taxonomy=taxonomy,
            add_ancestors=add_ancestors,
            _where=lambda i, doc: f"document {doc.id!r} ({path}, line {lines[i]})",
        )

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        *,
        taxonomy: Taxonomy | None = None,
        add_ancestors: bool = False,
        id: str = "id",
        text: str = "text",
        labels: str = "labels",
    ) -> Corpus:
        """Build a corpus from dicts with an id, a text and optionally labels.

        Example:
            ```python
            Corpus.from_records([{"id": "d1", "text": "...", "labels": ["S", "SM"]}])
            ```
        """
        docs = documents_from_records(records, id, text, labels)
        return cls(docs, taxonomy=taxonomy, add_ancestors=add_ancestors)

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        taxonomy: Taxonomy | None = None,
        add_ancestors: bool = False,
        id: str | None = "id",
        text: str = "text",
        labels: str | None = "labels",
        labels_sep: str | None = None,
    ) -> Corpus:
        """Build a corpus from a pandas DataFrame with one row per document.

        Args:
            frame: The table.
            taxonomy: The taxonomy to check the labels against.
            add_ancestors: Add missing ancestors instead of raising.
            id: The id column; if it is missing, the row index is the id.
            text: The text column.
            labels: The label column, holding lists of node ids; ``None`` or a missing column gives
                unlabelled documents.
            labels_sep: If the label column holds strings such as ``"S|SM"``, the separator.
        """
        docs = documents_from_frame(frame, id, text, labels, labels_sep)
        return cls(docs, taxonomy=taxonomy, add_ancestors=add_ancestors)

    @classmethod
    def from_texts(cls, texts: Iterable[str], *, ids: Iterable[str] | None = None) -> Corpus:
        """Build an unlabelled corpus from texts; ids default to ``"1"``, ``"2"``, ..."""
        texts = list(texts)
        id_list = (
            [str(i) for i in ids] if ids is not None else [str(i + 1) for i in range(len(texts))]
        )
        if len(id_list) != len(texts):
            raise CorpusError(f"got {len(texts)} texts but {len(id_list)} ids.")
        return cls(Document(i, t) for i, t in zip(id_list, texts))

    # ---------- Sequence ----------

    def __len__(self) -> int:
        return len(self._docs)

    @overload
    def __getitem__(self, key: int | str) -> Document: ...

    @overload
    def __getitem__(self, key: slice) -> Corpus: ...

    def __getitem__(self, key: int | str | slice) -> Document | Corpus:
        if isinstance(key, slice):
            return self._derive(self._docs[key])
        if isinstance(key, str):
            if key not in self._index:
                raise UnknownDocumentError(
                    f"no document with id {key!r}.{did_you_mean(key, self._index)}"
                )
            return self._docs[self._index[key]]
        return self._docs[key]

    def __iter__(self) -> Iterator[Document]:
        return iter(self._docs)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Document):
            return item.id in self._index and self._docs[self._index[item.id]] == item
        return item in self._index

    # ---------- Properties ----------

    @property
    def taxonomy(self) -> Taxonomy | None:
        """The taxonomy the labels were checked against, if any."""
        return self._taxonomy

    @property
    def ids(self) -> tuple[str, ...]:
        """The document ids, in order."""
        return tuple(d.id for d in self._docs)

    @property
    def texts(self) -> tuple[str, ...]:
        """The texts, in order."""
        return tuple(d.text for d in self._docs)

    @property
    def is_labelled(self) -> bool:
        """Whether every document has labels."""
        return all(isinstance(d, LabelledDocument) for d in self._docs)

    @property
    def labels(self) -> tuple[frozenset[str], ...]:
        """The label sets, in order.

        Raises:
            LabelError: If a document has no labels.
        """
        self._require_labels("labels")
        return tuple(d.labels for d in self._docs if isinstance(d, LabelledDocument))

    def gold(self) -> dict[str, frozenset[str]]:
        """The label set of every document, by id, in order: the gold standard of an evaluation.

        Raises:
            LabelError: If a document has no labels.
        """
        self._require_labels("gold")
        return {d.id: d.labels for d in self._docs if isinstance(d, LabelledDocument)}

    def label_counts(self) -> Counter[str]:
        """The number of documents per node; these are the training documents of a node."""
        self._require_labels("label_counts")
        counts: Counter[str] = Counter()
        for d in self._docs:
            if isinstance(d, LabelledDocument):
                counts.update(d.labels)
        return counts

    # ---------- Subsets ----------

    def sample(self, n: int, *, seed: int = 13) -> Corpus:
        """The first ``n`` documents of a seeded shuffle.

        This is the draw of ``hmc/data/subsets.py``: seed 13 gives the nested subsets of the
        learning curves, and draw ``k`` of the 500-document setting uses seed ``12 + k``. The
        documents come in shuffled order, as in the research subset files.
        """
        if not 0 < n <= len(self):
            raise CorpusError(f"cannot sample {n} documents from a corpus of {len(self)}.")
        order = list(range(len(self)))
        random.Random(seed).shuffle(order)
        return self._derive(self._docs[i] for i in order[:n])

    def split(
        self, fraction: float = 0.1, *, seed: int = 13, max_size: int | None = None
    ) -> tuple[Corpus, Corpus]:
        """Split off a share of the documents, for example as a development set.

        Args:
            fraction: The share of documents held out.
            seed: The seed of the shuffle that picks them.
            max_size: The most documents to hold out.

        Returns:
            The remaining documents and the held-out documents, each in their original order.
        """
        if not 0 < fraction < 1:
            raise CorpusError(f"fraction must be between 0 and 1, not {fraction}.")
        k = max(1, round(fraction * len(self)))
        if max_size is not None:
            k = min(k, max_size)
        if k >= len(self):
            raise CorpusError(f"cannot hold out {k} of {len(self)} documents and keep any.")
        order = list(range(len(self)))
        random.Random(seed).shuffle(order)
        held = set(order[:k])
        rest = self._derive(d for i, d in enumerate(self._docs) if i not in held)
        return rest, self._derive(d for i, d in enumerate(self._docs) if i in held)

    def subset(self, ids: Iterable[str]) -> Corpus:
        """The documents with the given ids, in the order of the ids."""
        return self._derive(self[i] for i in ids)

    def without_labels(self, nodes: Iterable[str]) -> Corpus:
        """A copy whose labels no longer contain the given nodes (nor, with a taxonomy, their
        descendants), for example to hide nodes in training (Appendix F.6 of the paper)."""
        drop = set(nodes)
        if self._taxonomy is not None:
            for node in list(drop):
                if node in self._taxonomy:
                    drop.update(self._taxonomy.descendants(node))
        docs = [
            LabelledDocument(d.id, d.text, d.labels - drop)
            if isinstance(d, LabelledDocument)
            else d
            for d in self._docs
        ]
        return Corpus(docs, taxonomy=self._taxonomy)

    def with_taxonomy(self, taxonomy: Taxonomy, *, add_ancestors: bool = False) -> Corpus:
        """The same documents, checked against another taxonomy."""
        return Corpus(self._docs, taxonomy=taxonomy, add_ancestors=add_ancestors)

    # ---------- Statistics ----------

    def describe(self) -> dict[str, Any]:
        """Counts in the style of the research ``stats.json``."""
        out: dict[str, Any] = {"documents": len(self), "labelled": self.is_labelled}
        if self._docs:
            words = [len(d.text.split()) for d in self._docs]
            out["words_per_document"] = round(sum(words) / len(words), 1)
        if self.is_labelled and self._docs:
            labels = self.labels
            out["labels_per_document"] = round(sum(map(len, labels)) / len(labels), 2)
            seen = set().union(*labels)
            out["nodes_seen"] = len(seen)
            if self._taxonomy is not None:
                tax = self._taxonomy
                paths = [len(tax.most_specific(ls)) for ls in labels]
                out["paths_per_document"] = round(sum(paths) / len(paths), 2)
                out["single_path"] = max(paths, default=0) <= 1
                out["nodes"] = len(tax)
        return out

    # ---------- Export ----------

    def to_records(self) -> list[dict[str, Any]]:
        """One dict per document, with labels sorted by level and id."""
        out = []
        for d in self._docs:
            record: dict[str, Any] = {"id": d.id, "text": d.text}
            if isinstance(d, LabelledDocument):
                record["labels"] = self._sorted_labels(d.labels)
            out.append(record)
        return out

    def to_jsonl(self, path: str | Path) -> None:
        """Write the corpus in the research JSONL format."""
        write_jsonl(path, self.to_records())

    def to_frame(self) -> pd.DataFrame:
        """A pandas DataFrame with the columns ``id``, ``text`` and, if labelled, ``labels``."""
        import pandas as pd

        return pd.DataFrame(self.to_records())

    # ---------- Protocols ----------

    def __repr__(self) -> str:
        n = len(self)
        if not self.is_labelled or n == 0:
            return f"Corpus({n:,} documents)"
        labels = self.labels
        per_doc = sum(map(len, labels)) / n
        seen = len(set().union(*labels))
        nodes = f" of {len(self._taxonomy):,}" if self._taxonomy is not None else ""
        return (
            f"Corpus({n:,} labelled documents, {per_doc:.1f} labels per document, "
            f"{seen:,}{nodes} nodes seen)"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Corpus):
            return NotImplemented
        return self._docs == other._docs

    __hash__ = None  # type: ignore[assignment]

    # ---------- Helpers ----------

    def _derive(self, docs: Iterable[Document]) -> Corpus:
        # The documents were checked already; skip the label check.
        out = Corpus(docs)
        out._taxonomy = self._taxonomy
        return out

    def _require_labels(self, what: str) -> None:
        for d in self._docs:
            if not isinstance(d, LabelledDocument):
                raise LabelError(
                    f"{what} needs labelled documents, but document {d.id!r} has no labels."
                )

    def _sorted_labels(self, labels: frozenset[str]) -> list[str]:
        tax = self._taxonomy
        if tax is None:
            return sorted(labels)
        return sorted(labels, key=lambda n: (tax.level(n) if n in tax else 0, n))
