# methods/hierarchical_gliclass/__init__.py
"""The hierarchical GLiClass, the method of the paper, and its parts.

Exports:

- ``HierarchicalGLiClass``, ``HGLiClassConfig``: the method and its settings;
- ``HierarchicalGLiClassEnsemble``: several models with averaged path scores (pilot variant K2);
- ``ZeroShotGLiClass``, ``ZeroShotGLiClassConfig``: the same walk without training, with the paths
  as label texts;
- ``GLiClassWalker``, ``WalkConfig``: what the GLiClass methods share;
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
from shelver.methods.hierarchical_gliclass.ensemble import HierarchicalGLiClassEnsemble
from shelver.methods.hierarchical_gliclass.model import HierarchicalGLiClass
from shelver.methods.hierarchical_gliclass.walker import GLiClassWalker, WalkConfig
from shelver.methods.hierarchical_gliclass.zero_shot import (
    ZeroShotGLiClass,
    ZeroShotGLiClassConfig,
)

__all__ = [
    "BOTTOM_UP",
    "PRESETS",
    "GLiClassWalker",
    "HGLiClassConfig",
    "HierarchicalGLiClass",
    "HierarchicalGLiClassEnsemble",
    "WalkConfig",
    "ZeroShotGLiClass",
    "ZeroShotGLiClassConfig",
    "decoding",
    "extensions",
    "items",
    "label_texts",
    "losses",
    "training",
    "tuning",
    "walk",
]
