# methods/__init__.py
"""The methods, organised by family; every one implements ``Classifier``.

Exports:

- ``Classifier``: the shared interface;
- ``LabelPrior``, ``LabelPriorConfig``: the label prior baseline;
- ``HierarchicalGLiClass``, ``HGLiClassConfig``, ``HierarchicalGLiClassEnsemble``: the method of
  the paper;
- ``ZeroShotGLiClass``, ``EmbeddingSimilarity``, ``EmbeddingConfig``: zero-shot methods.
"""

from shelver.methods.base import Classifier, load
from shelver.methods.baselines import LabelPrior, LabelPriorConfig
from shelver.methods.hierarchical_gliclass import (
    HGLiClassConfig,
    HierarchicalGLiClass,
    HierarchicalGLiClassEnsemble,
)
from shelver.methods.zeroshot import EmbeddingConfig, EmbeddingSimilarity, ZeroShotGLiClass

__all__ = [
    "Classifier",
    "EmbeddingConfig",
    "EmbeddingSimilarity",
    "HGLiClassConfig",
    "HierarchicalGLiClass",
    "HierarchicalGLiClassEnsemble",
    "LabelPrior",
    "LabelPriorConfig",
    "ZeroShotGLiClass",
    "load",
]
