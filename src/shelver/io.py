# io.py
"""Readers and writers for the files of the research format: JSONL and TSV, plain or gzip.

A path that ends in ``.gz`` is read and written with gzip. Gzip files are written with a fixed
modification time, so that the same content always gives the same bytes.
"""

from __future__ import annotations

import gzip
import io
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO, Any

from shelver.errors import CorpusError

# =============================================================================
# Files
# =============================================================================


def open_text(path: str | Path, mode: str = "r") -> IO[str]:
    """Open a text file for reading (``"r"``) or writing (``"w"``), with gzip for ``.gz`` paths."""
    path = Path(path)
    if mode not in ("r", "w"):
        raise ValueError(f"mode must be 'r' or 'w', not {mode!r}.")
    if path.suffix == ".gz":
        if mode == "r":
            return gzip.open(path, "rt", encoding="utf-8")
        # The caller closes the returned file, which also closes this one.
        handle = open(path, "wb")  # noqa: SIM115
        raw = gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0)
        return _ClosingTextWrapper(raw, handle)
    return open(path, mode, encoding="utf-8")


class _ClosingTextWrapper(io.TextIOWrapper):
    """A text wrapper around a GzipFile that also closes the underlying file object."""

    def __init__(self, raw: gzip.GzipFile, handle: IO[bytes]):
        super().__init__(raw, encoding="utf-8")
        self._handle = handle

    def close(self) -> None:
        super().close()
        self._handle.close()


# =============================================================================
# JSONL
# =============================================================================


def read_jsonl(path: str | Path) -> Iterator[tuple[int, Any]]:
    """Yield (line number, parsed object) for every non-empty line of a JSONL file.

    Raises:
        CorpusError: For a line that is not valid JSON; the message names the line.
    """
    path = Path(path)
    with open_text(path) as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield number, json.loads(line)
            except json.JSONDecodeError as error:
                raise CorpusError(
                    f"{path}, line {number}: not valid JSON ({error.msg}). Write one JSON object "
                    "per line."
                ) from None


def write_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    """Write one JSON object per line, keeping non-ASCII characters as they are."""
    with open_text(Path(path), "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# =============================================================================
# JSON
# =============================================================================


def write_json(path: str | Path, obj: Any) -> None:
    """Write a JSON file in UTF-8, keeping non-ASCII characters as they are.

    Infinite and NaN floats are refused, since strict JSON readers reject them.
    """
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path: str | Path) -> Any:
    """Read a JSON file written by ``write_json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
