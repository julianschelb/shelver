# methods/__init__.py
"""The methods, organised by family; every one implements ``Classifier``.

Exports:

- ``Classifier``: the shared interface;
- ``LabelPrior``, ``LabelPriorConfig``: the label prior baseline.

The other families follow in later versions: ``hierarchical_gliclass``, ``zeroshot``, ``llm``,
``flat``, ``levelwise``, ``lexical``, ``combination`` and ``external``.
"""

from shelver.methods.base import Classifier, load
from shelver.methods.baselines import LabelPrior, LabelPriorConfig

__all__ = ["Classifier", "LabelPrior", "LabelPriorConfig", "load"]
