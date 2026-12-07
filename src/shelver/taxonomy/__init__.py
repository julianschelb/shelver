# taxonomy/__init__.py
"""The taxonomy: a tree of named nodes.

Exports:

- ``Taxonomy``: the tree, its queries, closure and growth;
- ``Node``: one node;
- ``ROOT``: the id of the implicit root;
- ``TSV_HEADER``: the columns of the research TSV format.

``shelver.taxonomy.readers`` turns files, edges, DataFrames and paths into the mappings a taxonomy
is built from.
"""

from shelver.taxonomy.readers import TSV_HEADER
from shelver.taxonomy.tree import Node, Taxonomy
from shelver.taxonomy.validation import ROOT

__all__ = ["ROOT", "TSV_HEADER", "Node", "Taxonomy"]
