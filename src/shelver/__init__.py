# __init__.py
"""Shelver: assign documents to the nodes of a taxonomy.

Shelver bundles the methods of the paper *Multilabel Hierarchical Classification for Taxonomy
Population* behind one API. Training, prediction, evaluation, saving and loading work the same way
for every method.

```python
import shelver

data = shelver.load_example()
model = shelver.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
predictions = model.predict(["Black holes bend the light of the stars behind them."])
print(predictions[0].top(3))
print(shelver.evaluate(model, data.test))
```

Exports:

- Data: ``Taxonomy``, ``Node``, ``ROOT``, ``Document``, ``LabelledDocument``, ``Corpus``,
  ``Dataset``, ``load_dataset``, ``load_example``;
- Predictions: ``Prediction``, ``Predictions``, ``Candidate``;
- Methods: ``Classifier``, ``HierarchicalGLiClass``, ``HierarchicalGLiClassEnsemble``,
  ``ZeroShotGLiClass``, ``EmbeddingSimilarity``, ``FlatBert``, ``ConditionalBert``, ``Hydra``,
  ``LLMTraversal``, ``LLMRetrievalTraversal``, ``LLMAgent``, ``NameMatch``, ``Annif``,
  ``Hybrid``, ``Fusion``, ``HiLL``, ``Radar``, ``UniDEC``, ``MatchXML``, ``LabelPrior``, each with
  its config, and ``Config``, ``Runtime``, ``load``. A method is imported on first use;
- Registry: ``list_methods``, ``get_method``, ``create``, ``MethodInfo``, ``recommended``,
  ``RECOMMENDED``;
- Evaluation: ``evaluate``, ``tune_threshold``, ``compare``, ``Report``, ``Comparison``,
  ``ComparisonTable``;
- Errors: ``ShelverError`` and its subclasses, ``ShelverWarning``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from shelver._version import __version__
from shelver.catalogue import MethodInfo
from shelver.config import Config, Runtime
from shelver.corpus import Corpus
from shelver.datasets import Dataset, load_dataset, load_example
from shelver.documents import Document, LabelledDocument
from shelver.errors import (
    ConfigError,
    CorpusError,
    EmptyCorpusError,
    ExternalMethodError,
    LabelError,
    MethodNotAvailableError,
    MissingExtraError,
    ModelFolderError,
    NotFittedError,
    ShelverError,
    ShelverWarning,
    TaxonomyError,
    UnknownDocumentError,
    UnknownNodeError,
)
from shelver.evaluation import (
    Comparison,
    ComparisonTable,
    Report,
    compare,
    evaluate,
    tune_threshold,
)
from shelver.methods import EXPORTS as _METHOD_EXPORTS
from shelver.methods import Classifier, load
from shelver.predictions import Candidate, Prediction, Predictions
from shelver.recommended import RECOMMENDED
from shelver.registry import create, get_method, recommended
from shelver.registry import methods as list_methods
from shelver.taxonomy import ROOT, Node, Taxonomy

logging.getLogger("shelver").addHandler(logging.NullHandler())


def __getattr__(name: str) -> Any:
    if name in _METHOD_EXPORTS:
        import shelver.methods

        value = getattr(shelver.methods, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'shelver' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:
    from shelver.methods import (
        AgentConfig,
        Annif,
        AnnifConfig,
        ConditionalBert,
        ConditionalConfig,
        EmbeddingConfig,
        EmbeddingSimilarity,
        ExternalConfig,
        FlatBert,
        FlatConfig,
        Fusion,
        FusionConfig,
        HGLiClassConfig,
        HierarchicalGLiClass,
        HierarchicalGLiClassEnsemble,
        HiLL,
        Hybrid,
        HybridConfig,
        Hydra,
        HydraConfig,
        LabelPrior,
        LabelPriorConfig,
        LLMAgent,
        LLMConfig,
        LLMRetrievalTraversal,
        LLMTraversal,
        MatchXML,
        MatchXMLConfig,
        NameMatch,
        NameMatchConfig,
        Radar,
        RAGConfig,
        UniDEC,
        ZeroShotGLiClass,
        ZeroShotGLiClassConfig,
    )

__all__ = [
    "RECOMMENDED",
    "ROOT",
    "Candidate",
    "Classifier",
    "Comparison",
    "ComparisonTable",
    "Config",
    "ConfigError",
    "Corpus",
    "CorpusError",
    "Dataset",
    "Document",
    "EmptyCorpusError",
    "ExternalMethodError",
    "LabelError",
    "LabelledDocument",
    "MethodInfo",
    "MethodNotAvailableError",
    "MissingExtraError",
    "ModelFolderError",
    "Node",
    "NotFittedError",
    "Prediction",
    "Predictions",
    "Report",
    "Runtime",
    "ShelverError",
    "ShelverWarning",
    "Taxonomy",
    "TaxonomyError",
    "UnknownDocumentError",
    "UnknownNodeError",
    "__version__",
    "compare",
    "create",
    "evaluate",
    "get_method",
    "list_methods",
    "load",
    "load_dataset",
    "load_example",
    "recommended",
    "tune_threshold",
    "AgentConfig",
    "Annif",
    "AnnifConfig",
    "ConditionalBert",
    "ConditionalConfig",
    "EmbeddingConfig",
    "EmbeddingSimilarity",
    "ExternalConfig",
    "FlatBert",
    "FlatConfig",
    "Fusion",
    "FusionConfig",
    "HGLiClassConfig",
    "HiLL",
    "HierarchicalGLiClass",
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
    "MatchXMLConfig",
    "NameMatch",
    "NameMatchConfig",
    "RAGConfig",
    "Radar",
    "UniDEC",
    "ZeroShotGLiClass",
    "ZeroShotGLiClassConfig",
]
