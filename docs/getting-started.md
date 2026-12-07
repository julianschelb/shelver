# Getting Started

## Installation

```bash
pip install shelver
```

Shelver needs Python 3.11 or newer. The base install brings `torch`, `transformers` and `gliclass`.
Optional extras add the heavier dependencies of some methods:

| Extra | Adds | For |
|---|---|---|
| `shelver[llm]` | vLLM and xgrammar | the LLM methods |
| `shelver[lexical]` | Annif | the Annif method |
| `shelver[docs]` | MkDocs | building this documentation |
| `shelver[dev]` | test and lint tools | development |

## In Five Lines

```python
import shelver

data = shelver.load_dataset("my-data/")    # taxonomy.tsv, train.jsonl, dev.jsonl, test.jsonl
model = shelver.recommended(data.taxonomy).fit(data.train, dev=data.dev)
predictions = model.predict(["A study of the gaps between consecutive primes."])
print(predictions[0].top(5))               # the five best candidates, with names and paths
print(shelver.evaluate(model, data.test))  # hP, hR, hF1, macro F1, per level, per band
```

`shelver.recommended` builds the hierarchical GLiClass with its recommended settings. On a CPU, add
`model="edge"` for the small model.

## Your Data

The quickest way is a dataset folder in the [research format](data-format.md). Shelver also ships a
tiny example dataset:

```python
data = shelver.load_example()
data.taxonomy        # Taxonomy(15 nodes, 3 levels: 2 / 5 / 8)
data.train           # Corpus(14 labelled documents, 2.9 labels per document, 13 of 15 nodes seen)
```

Labels are checked when they are read. A label that is not in the taxonomy, or a label without its
parent, raises an error that names the document and the line, and says what to do.

## Train, Predict, Evaluate

```python
from shelver import HierarchicalGLiClass

model = HierarchicalGLiClass(data.taxonomy, model="edge").fit(data.train, dev=data.dev)

predictions = model.predict(["Black holes bend the light of the stars behind them."])
predictions[0].labels      # the predicted nodes, ancestors included
predictions[0].top(5)      # the five best candidates, with names and paths
predictions.to_frame()     # pandas: one row per document and node

report = shelver.evaluate(model, data.test)
print(report)
```

`fit` tunes the walk settings and the decision threshold on the development documents. Without
them, it holds out 10% of the training documents. Without training documents, `fit(dev=dev)` uses
the model zero-shot.

## Compare with a Baseline

```python
baseline = shelver.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
print(report.compare(shelver.evaluate(baseline, data.test)))   # paired bootstrap, 95% intervals
```

## Save and Load

```python
model.save("my-model/")
model = shelver.load("my-model/")
model.taxonomy.add_node("SPC", parent="SP", name="Cosmology")   # scored without retraining
```
