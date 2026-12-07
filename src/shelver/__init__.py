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
- Methods: ``Classifier``, ``HierarchicalGLiClass``, ``HGLiClassConfig``,
  ``HierarchicalGLiClassEnsemble``, ``ZeroShotGLiClass``, ``EmbeddingSimilarity``,
  ``EmbeddingConfig``, ``FlatBert``, ``ConditionalBert``, ``Hydra``, ``LLMTraversal``,
  ``LLMRetrievalTraversal``, ``LLMAgent``, ``NameMatch``, ``Annif``, ``Hybrid``, ``Fusion``
  (with their configs),
  ``LabelPrior``, ``LabelPriorConfig``, ``Config``, ``Runtime``, ``load``;
- Registry: ``methods``, ``get_method``, ``create``, ``MethodInfo``, ``recommended``,
  ``RECOMMENDED``;
- Evaluation: ``evaluate``, ``tune_threshold``, ``compare``, ``Report``, ``Comparison``,
  ``ComparisonTable``;
- Errors: ``ShelverError`` and its subclasses, ``ShelverWarning``.
"""

from __future__ import annotations

import logging

__version__ = "0.0.0"

from shelver.config import Config, Runtime
from shelver.corpus import Corpus
from shelver.datasets import Dataset, load_dataset, load_example
from shelver.documents import Document, LabelledDocument
from shelver.errors import (
    ConfigError,
    CorpusError,
    EmptyCorpusError,
    LabelError,
    MethodNotAvailableError,
    MissingExtraError,
    NotFittedError,
    ShelverError,
    ShelverWarning,
    TaxonomyError,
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
from shelver.methods import (
    AgentConfig,
    Annif,
    AnnifConfig,
    Classifier,
    ConditionalBert,
    ConditionalConfig,
    EmbeddingConfig,
    EmbeddingSimilarity,
    FlatBert,
    FlatConfig,
    Fusion,
    FusionConfig,
    HGLiClassConfig,
    HierarchicalGLiClass,
    HierarchicalGLiClassEnsemble,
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
    NameMatch,
    NameMatchConfig,
    RAGConfig,
    ZeroShotGLiClass,
    load,
)
from shelver.predictions import Candidate, Prediction, Predictions
from shelver.recommended import RECOMMENDED, recommended
from shelver.registry import MethodInfo, create, get_method, methods
from shelver.taxonomy import ROOT, Node, Taxonomy

logging.getLogger("shelver").addHandler(logging.NullHandler())

__all__ = [
    "AgentConfig",
    "Annif",
    "AnnifConfig",
    "RECOMMENDED",
    "ROOT",
    "Candidate",
    "Classifier",
    "Comparison",
    "ConditionalBert",
    "ConditionalConfig",
    "ComparisonTable",
    "Config",
    "ConfigError",
    "Corpus",
    "CorpusError",
    "Dataset",
    "Document",
    "EmbeddingConfig",
    "EmbeddingSimilarity",
    "EmptyCorpusError",
    "FlatBert",
    "FlatConfig",
    "Fusion",
    "FusionConfig",
    "HGLiClassConfig",
    "HierarchicalGLiClass",
    "HierarchicalGLiClassEnsemble",
    "Hybrid",
    "HybridConfig",
    "Hydra",
    "HydraConfig",
    "LabelError",
    "LabelPrior",
    "LabelPriorConfig",
    "LLMAgent",
    "LLMConfig",
    "LLMRetrievalTraversal",
    "LLMTraversal",
    "LabelledDocument",
    "MethodInfo",
    "MethodNotAvailableError",
    "MissingExtraError",
    "NameMatch",
    "NameMatchConfig",
    "Node",
    "NotFittedError",
    "Prediction",
    "Predictions",
    "RAGConfig",
    "Report",
    "Runtime",
    "ShelverError",
    "ShelverWarning",
    "Taxonomy",
    "TaxonomyError",
    "UnknownNodeError",
    "ZeroShotGLiClass",
    "compare",
    "create",
    "evaluate",
    "get_method",
    "load",
    "load_dataset",
    "load_example",
    "methods",
    "recommended",
    "tune_threshold",
]
