# Methods

Every method in Shelver has the same interface: `fit`, `tune`, `predict`, `predict_scores`,
`evaluate`, `save` and `load`. Each one has a config dataclass whose fields are its settings, and
every field is also a keyword of the constructor.

```python
from shelver import LabelPrior

model = LabelPrior(taxonomy, seed=3)       # a setting as a keyword
model.fit(train, dev=dev)                  # train, then tune the threshold on dev
model.tune(dev)                            # tune again, for example on new documents
```

## Families

- **Ours:** the hierarchical GLiClass, a decision model fine-tuned on a walk through the taxonomy.
- **Zero-shot:** GLiClass and an embedding model, which read node names and need no training.
- **LLMs:** open language models that walk the taxonomy, with or without retrieved examples.
- **Flat and conditional:** a BERT encoder with one output per node.
- **Level-wise:** HYDRA, one head per taxonomy level.
- **Lexical:** the names of the nodes found in the text, and Annif.
- **Combinations:** a hybrid of a trained and a zero-shot method, and a fusion of several.
- **Out of process:** MatchXML, UniDEC, HiLL and RADAr run their original code in an environment of
  their own.
- **Baseline:** the label prior, the score reached without reading the document.

[Choosing a Method](../choosing-a-method.md) lists them all with their needs.
