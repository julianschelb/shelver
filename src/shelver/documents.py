# documents.py
"""Documents with and without labels.

A ``Document`` is an id and a text. A ``LabelledDocument`` adds the set of nodes it belongs
to. Labels are ancestor-closed: they hold every ancestor of every node, as in the research format.
``Corpus`` checks this against the taxonomy.

Example:
    ```python
    from shelver import Document, LabelledDocument

    Document("d1", "A study of the gaps between primes.")
    LabelledDocument("d2", "Euclid's axioms.", labels={"S", "SM", "SMG"})
    ```
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

# =============================================================================
# Document
# =============================================================================


@dataclass(frozen=True, repr=False)
class Document:
    """A text with an id.

    Attributes:
        id: The document id; numbers are turned into strings.
        text: The text.
    """

    id: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            object.__setattr__(self, "id", str(self.id))
        if not isinstance(self.text, str):
            raise TypeError(
                f"the text of document {self.id!r} is a {type(self.text).__name__}, not a string."
            )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(id={self.id!r}, text={_short(self.text)!r}{self._extra()})"

    def _extra(self) -> str:
        return ""


# =============================================================================
# LabelledDocument
# =============================================================================


@dataclass(frozen=True, repr=False)
class LabelledDocument(Document):
    """A document with the nodes it belongs to.

    Attributes:
        labels: The node ids, ancestors included.
    """

    labels: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        super().__post_init__()
        labels = self.labels
        if isinstance(labels, str):
            raise TypeError(
                f"the labels of document {self.id!r} are a string; give a list of node ids, "
                f"such as [{labels!r}]."
            )
        if not isinstance(labels, frozenset):
            object.__setattr__(self, "labels", frozenset(str(n) for n in _iterable(labels)))

    def _extra(self) -> str:
        shown = "{" + ", ".join(repr(n) for n in sorted(self.labels)) + "}"
        return f", labels={shown}"


def _iterable(labels: Iterable[str] | None) -> Iterable[str]:
    return () if labels is None else labels


def _short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."
