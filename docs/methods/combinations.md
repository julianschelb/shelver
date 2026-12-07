# Combinations

```python
from shelver import Fusion, Hybrid, Hydra, HierarchicalGLiClass, LLMTraversal, NameMatch

hybrid = Hybrid(taxonomy, Hydra(taxonomy), LLMTraversal(taxonomy)).fit(train, dev=dev)
fusion = Fusion(taxonomy, [HierarchicalGLiClass(taxonomy), NameMatch(taxonomy)]).fit(train, dev=dev)
```

- **`Hybrid`** takes the trained method's score for nodes with enough training documents and the
  zero-shot method's score for the rest. The number of training documents and the zero-shot
  threshold are tuned on the development documents.
- **`Fusion`** fits a gradient-boosted model over the scores of several methods and the name match,
  monotone in every score, on the development documents.

## Findings of the Paper

Combining HYDRA with Qwen3 did not pay off at the paper's label frequencies: the hybrid never
differed significantly from HYDRA. It gained only on nodes without training documents (macro F1 on
these nodes of PubMed from 0 to 8.7), too few to move hF1. A zero-shot fallback adds coverage, not
accuracy.
