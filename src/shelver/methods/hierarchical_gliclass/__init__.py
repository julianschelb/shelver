# methods/hierarchical_gliclass/__init__.py
"""The hierarchical GLiClass, the method of the paper, and its parts.

Exports:

- ``HierarchicalGLiClass``, ``HGLiClassConfig``: the method and its settings;
- ``HierarchicalGLiClassEnsemble``: several models with averaged path scores (pilot variant K2);
- ``ZeroShotGLiClass``: the same walk without training, with plain path texts;
- ``PRESETS``, ``BOTTOM_UP``: the named settings and the grid of the bottom-up weight.

The submodules are the pieces a researcher may swap: ``label_texts``, ``tree``, ``items``,
``losses``, ``training``, ``walk``, ``decoding``, ``extensions`` and ``tuning``.
"""

from shelver.methods.hierarchical_gliclass import (
    decoding,
    extensions,
    items,
    label_texts,
    losses,
    training,
    tuning,
    walk,
)
from shelver.methods.hierarchical_gliclass.config import BOTTOM_UP, PRESETS, HGLiClassConfig
from shelver.methods.hierarchical_gliclass.model import (
    HierarchicalGLiClass,
    HierarchicalGLiClassEnsemble,
    ZeroShotGLiClass,
)

__all__ = [
    "BOTTOM_UP",
    "PRESETS",
    "HGLiClassConfig",
    "HierarchicalGLiClass",
    "HierarchicalGLiClassEnsemble",
    "ZeroShotGLiClass",
    "decoding",
    "extensions",
    "items",
    "label_texts",
    "losses",
    "training",
    "tuning",
    "walk",
]
