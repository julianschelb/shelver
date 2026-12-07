# corpus/validation.py
"""The label check of a corpus: every label in the taxonomy, and every label with its parent."""

from __future__ import annotations

from shelver.documents import LabelledDocument
from shelver.errors import LabelError, UnknownNodeError, did_you_mean
from shelver.taxonomy import Taxonomy

# =============================================================================
# Labels
# =============================================================================


def check_labels(
    doc: LabelledDocument, taxonomy: Taxonomy, add_ancestors: bool, where: str
) -> LabelledDocument:
    """The document, its labels closed if ``add_ancestors``; raises for bad labels."""
    for node in sorted(doc.labels):
        if node not in taxonomy:
            raise UnknownNodeError(
                f"{where} has the label {node!r}, which is not in the taxonomy."
                f"{did_you_mean(node, taxonomy.nodes)}"
            )
    missing = taxonomy.missing_ancestors(doc.labels)
    if not missing:
        return doc
    if add_ancestors:
        return LabelledDocument(doc.id, doc.text, taxonomy.close(doc.labels))
    node, parent = missing[0]
    more = f" ({len(missing) - 1} more such labels)" if len(missing) > 1 else ""
    raise LabelError(
        f"{where} has the label {node!r} without its parent {parent!r}{more}. Labels must include "
        "every ancestor of a node. Pass add_ancestors=True to add them."
    )
