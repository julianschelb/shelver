# methods/combination/__init__.py
"""Combinations of methods.

Exports:

- ``Hybrid``, ``HybridConfig``: a trained method for nodes with enough training documents, a
  zero-shot method for the rest;
- ``Fusion``, ``FusionConfig``: a monotone gradient-boosted model over the scores of several
  methods and the name match, fitted on the development set.
"""

from shelver.methods.combination.fusion import Fusion, FusionConfig
from shelver.methods.combination.hybrid import Hybrid, HybridConfig

__all__ = ["Fusion", "FusionConfig", "Hybrid", "HybridConfig"]
