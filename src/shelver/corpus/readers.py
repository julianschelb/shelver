# corpus/readers.py
"""Readers that turn JSONL files, dicts and DataFrames into documents.

Each reader returns ``Document`` and ``LabelledDocument`` objects and raises a ``CorpusError`` that
names the line, record or row for problems that only the source can explain: invalid JSON, a missing
text, labels that are not a list. ``Corpus`` then checks ids and labels.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shelver.documents import Document, LabelledDocument
from shelver.errors import CorpusError
from shelver.io import read_jsonl

if TYPE_CHECKING:
    import pandas as pd

# =============================================================================
# Readers
# =============================================================================


def documents_from_jsonl(
    path: Path, id_key: str, text_key: str, labels_key: str
) -> tuple[list[Document], list[int]]:
    """The documents of a JSONL file and the line of each; see ``Corpus.from_jsonl``."""
    path = Path(path)
    if not path.exists():
        raise CorpusError(
            f"{path} does not exist. A corpus file has one JSON object per line, such as "
            '{"id": "1", "text": "...", "labels": ["A", "A1"]}.'
        )
    docs: list[Document] = []
    lines: list[int] = []
    for number, record in read_jsonl(path):
        if not isinstance(record, Mapping):
            raise CorpusError(
                f"{path}, line {number}: expected a JSON object, such as "
                '{"id": "1", "text": "...", "labels": ["A", "A1"]}.'
            )
        docs.append(
            document_from_record(
                record, id_key, text_key, labels_key, str(number), f"{path}, line {number}"
            )
        )
        lines.append(number)
    return docs, lines


def documents_from_records(
    records: Iterable[Mapping[str, Any]], id_key: str, text_key: str, labels_key: str
) -> list[Document]:
    """The documents of a list of dicts; see ``Corpus.from_records``."""
    return [
        document_from_record(r, id_key, text_key, labels_key, str(i), f"record {i}")
        for i, r in enumerate(records, start=1)
    ]


def documents_from_frame(
    frame: pd.DataFrame,
    id_key: str | None,
    text_key: str,
    labels_key: str | None,
    labels_sep: str | None,
) -> list[Document]:
    """The documents of a DataFrame, one per row; see ``Corpus.from_frame``."""
    if text_key not in frame.columns:
        raise CorpusError(
            f"the DataFrame has no text column {text_key!r}; its columns are "
            f"{list(frame.columns)}. Pass text=... with the name of the text column."
        )
    use_ids = id_key is not None and id_key in frame.columns
    use_labels = labels_key is not None and labels_key in frame.columns
    docs: list[Document] = []
    for position, (index, row) in enumerate(frame.iterrows(), start=1):
        doc_id = str(row[id_key]) if use_ids and id_key is not None else str(index)
        where = f"row {position}"
        if not isinstance(row[text_key], str):
            raise CorpusError(f"{where}: the text is not a string ({row[text_key]!r}).")
        if not use_labels or labels_key is None:
            docs.append(Document(doc_id, row[text_key]))
            continue
        value = row[labels_key]
        if isinstance(value, str):
            if labels_sep is None:
                raise CorpusError(
                    f"{where}: the labels are a string ({value!r}). Store lists of node ids, "
                    "or pass labels_sep, such as labels_sep='|'."
                )
            value = [v for v in value.split(labels_sep) if v.strip()]
        elif not isinstance(value, Iterable):
            raise CorpusError(
                f"{where}: the labels are missing ({value!r}). Give every row a list of node "
                "ids, or an empty list for a document without labels."
            )
        docs.append(LabelledDocument(doc_id, row[text_key], frozenset(str(v) for v in value)))
    return docs


def document_from_record(
    record: Mapping[str, Any],
    id_key: str,
    text_key: str,
    labels_key: str,
    fallback: str,
    where: str,
) -> Document:
    """One document from a dict; ``fallback`` is the id when the dict has none."""
    if text_key not in record:
        raise CorpusError(f"{where}: no {text_key!r} field. Found the fields {sorted(record)}.")
    text = record[text_key]
    if not isinstance(text, str):
        raise CorpusError(f"{where}: the {text_key!r} field is not a string.")
    doc_id = str(record[id_key]) if id_key in record else fallback
    if labels_key not in record:
        return Document(doc_id, text)
    labels = record[labels_key]
    if isinstance(labels, str) or not isinstance(labels, Iterable):
        raise CorpusError(
            f"{where}: the {labels_key!r} field must be a list of node ids, not {labels!r}."
        )
    return LabelledDocument(doc_id, text, frozenset(str(n) for n in labels))
