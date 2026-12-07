# methods/__init__.py
"""The methods, organised by family; every one implements ``Classifier``.

Exports:

- ``Classifier``: the shared interface;
- ``LabelPrior``, ``LabelPriorConfig``: the label prior baseline;
- ``HierarchicalGLiClass``, ``HGLiClassConfig``, ``HierarchicalGLiClassEnsemble``: the method of
  the paper;
- ``ZeroShotGLiClass``, ``EmbeddingSimilarity``, ``EmbeddingConfig``: zero-shot methods;
- ``FlatBert``, ``ConditionalBert``, ``Hydra`` and their configs: the trained baselines;
- ``LLMTraversal``, ``LLMRetrievalTraversal``, ``LLMAgent`` and their configs: the LLM methods.
"""

from shelver.methods.base import Classifier, load
from shelver.methods.baselines import LabelPrior, LabelPriorConfig
from shelver.methods.flat import ConditionalBert, ConditionalConfig, FlatBert, FlatConfig
from shelver.methods.hierarchical_gliclass import (
    HGLiClassConfig,
    HierarchicalGLiClass,
    HierarchicalGLiClassEnsemble,
)
from shelver.methods.levelwise import Hydra, HydraConfig
from shelver.methods.llm import (
    AgentConfig,
    LLMAgent,
    LLMConfig,
    LLMRetrievalTraversal,
    LLMTraversal,
    RAGConfig,
)
from shelver.methods.zeroshot import EmbeddingConfig, EmbeddingSimilarity, ZeroShotGLiClass

__all__ = [
    "AgentConfig",
    "Classifier",
    "ConditionalBert",
    "ConditionalConfig",
    "EmbeddingConfig",
    "EmbeddingSimilarity",
    "FlatBert",
    "FlatConfig",
    "HGLiClassConfig",
    "HierarchicalGLiClass",
    "HierarchicalGLiClassEnsemble",
    "Hydra",
    "HydraConfig",
    "LLMAgent",
    "LLMConfig",
    "LLMRetrievalTraversal",
    "LLMTraversal",
    "LabelPrior",
    "LabelPriorConfig",
    "RAGConfig",
    "ZeroShotGLiClass",
    "load",
]
