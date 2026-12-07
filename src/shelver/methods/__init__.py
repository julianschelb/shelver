# methods/__init__.py
"""The methods, organised by family; every one implements ``Classifier``.

Exports:

- ``Classifier``: the shared interface;
- ``LabelPrior``, ``LabelPriorConfig``: the label prior baseline;
- ``HierarchicalGLiClass``, ``HGLiClassConfig``, ``HierarchicalGLiClassEnsemble``: the method of
  the paper;
- ``ZeroShotGLiClass``, ``EmbeddingSimilarity``, ``EmbeddingConfig``: zero-shot methods;
- ``FlatBert``, ``ConditionalBert``, ``Hydra`` and their configs: the trained baselines;
- ``LLMTraversal``, ``LLMRetrievalTraversal``, ``LLMAgent`` and their configs: the LLM methods;
- ``NameMatch``, ``Annif``: lexical methods; ``Hybrid``, ``Fusion``: combinations;
- ``HiLL``, ``Radar``, ``UniDEC``, ``MatchXML``: out of process, in environments of their own.
"""

from shelver.methods.base import Classifier, load
from shelver.methods.baselines import LabelPrior, LabelPriorConfig
from shelver.methods.combination import Fusion, FusionConfig, Hybrid, HybridConfig
from shelver.methods.external import HiLL, MatchXML, Radar, UniDEC
from shelver.methods.flat import ConditionalBert, ConditionalConfig, FlatBert, FlatConfig
from shelver.methods.hierarchical_gliclass import (
    HGLiClassConfig,
    HierarchicalGLiClass,
    HierarchicalGLiClassEnsemble,
)
from shelver.methods.levelwise import Hydra, HydraConfig
from shelver.methods.lexical import Annif, AnnifConfig, NameMatch, NameMatchConfig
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
    "Annif",
    "AnnifConfig",
    "Classifier",
    "ConditionalBert",
    "ConditionalConfig",
    "EmbeddingConfig",
    "EmbeddingSimilarity",
    "FlatBert",
    "FlatConfig",
    "Fusion",
    "FusionConfig",
    "HGLiClassConfig",
    "HierarchicalGLiClass",
    "HiLL",
    "HierarchicalGLiClassEnsemble",
    "Hybrid",
    "HybridConfig",
    "Hydra",
    "HydraConfig",
    "LLMAgent",
    "LLMConfig",
    "LLMRetrievalTraversal",
    "LLMTraversal",
    "LabelPrior",
    "LabelPriorConfig",
    "MatchXML",
    "NameMatch",
    "NameMatchConfig",
    "RAGConfig",
    "Radar",
    "UniDEC",
    "ZeroShotGLiClass",
    "load",
]
