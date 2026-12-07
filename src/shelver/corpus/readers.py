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
    path: Path, id: str, text: str, labels: str
) -> tuple[list[Document], list[int]]:
    """The documents of a JSONL file and the line of each; see ``Corpus.from_jsonl``."""
    path = Path(path)
    if not path.exists():
        raise CorpusError(f"{path} does not exist.")
    docs: list[Document] = []
    lines: list[int] = []
    try:
        for number, record in read_jsonl(path):
            if not isinstance(record, Mapping):
                raise CorpusError(f"{path}, line {number}: expected a JSON object.")
            docs.append(
                document_from_record(
                    record, id, text, labels, str(number), f"{path}, line {number}"
                )
            )
            lines.append(number)
    except ValueError as error:
        if isinstance(error, CorpusError):
            raise
        raise CorpusError(str(error)) from None
    return docs, lines


def documents_from_records(
    records: Iterable[Mapping[str, Any]], id: str, text: str, labels: str
) -> list[Document]:
    """The documents of a list of dicts; see ``Corpus.from_records``."""
    return [
        document_from_record(r, id, text, labels, str(i), f"record {i}")
        for i, r in enumerate(records, start=1)
    ]


def documents_from_frame(
    frame: pd.DataFrame, id: str | None, text: str, labels: str | None, labels_sep: str | None
) -> list[Document]:
    """The documents of a DataFrame, one per row; see ``Corpus.from_frame``."""
    if text not in frame.columns:
        raise CorpusError(
            f"the DataFrame has no text column {text!r}; its columns are {list(frame.columns)}."
        )
    use_ids = id is not None and id in frame.columns
    use_labels = labels is not None and labels in frame.columns
    docs: list[Document] = []
    for position, (index, row) in enumerate(frame.iterrows(), start=1):
        doc_id = str(row[id]) if use_ids and id is not None else str(index)
        where = f"row {position}"
        if not isinstance(row[text], str):
            raise CorpusError(f"{where}: the text is not a string ({row[text]!r}).")
        if not use_labels or labels is None:
            docs.append(Document(doc_id, row[text]))
            continue
        value = row[labels]
        if isinstance(value, str):
            if labels_sep is None:
                raise CorpusError(
                    f"{where}: the labels are a string ({value!r}). Store lists of node ids, "
                    "or pass labels_sep, such as labels_sep='|'."
                )
            value = [v for v in value.split(labels_sep) if v.strip()]
        docs.append(LabelledDocument(doc_id, row[text], frozenset(str(v) for v in value)))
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
