# backbones/__init__.py
"""The models that several methods share, loaded only when a method needs them.

Exports:

- ``GLiClassScorer``, ``GLICLASS_MODELS``, ``resolve_gliclass``: the GLiClass decision model of the
  zero-shot and the hierarchical GLiClass;
- ``DenseEncoder``, ``BGE_M3``, ``NodeVectors``, ``fp16_rounded``: the bge-m3 encoder of the
  embedding method and of the children
  chosen by relevance.
"""

from shelver.backbones.embedder import BGE_M3, DenseEncoder, NodeVectors, fp16_rounded
from shelver.backbones.gliclass import GLICLASS_MODELS, GLiClassScorer, resolve_gliclass

__all__ = [
    "BGE_M3",
    "GLICLASS_MODELS",
    "DenseEncoder",
    "GLiClassScorer",
    "NodeVectors",
    "fp16_rounded",
    "resolve_gliclass",
]
