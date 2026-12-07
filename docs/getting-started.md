# Getting Started

## Installation

```bash
pip install shelver
```

Shelver needs Python 3.11 or newer. The base install brings `torch`, `transformers` and `gliclass`.
Optional extras add the heavier dependencies of some methods:

| Extra | Adds | For |
|---|---|---|
| `shelver[llm]` | vLLM | the LLM methods |
| `shelver[lexical]` | Annif | the Annif method |
| `shelver[docs]` | MkDocs | building this documentation |
| `shelver[dev]` | test and lint tools | development |

## Your Data

Shelver reads a taxonomy and documents. The quickest way is a dataset folder in the
[research format](data-format.md):

```python
import shelver

data = shelver.load_dataset("my-data/")   # taxonomy.tsv, train.jsonl, dev.jsonl, test.jsonl
data.taxonomy                            # Taxonomy(1,234 nodes, 3 levels: 63 / 520 / 651)
data.train                               # Corpus(500 labelled documents, ...)
```

Shelver also ships a tiny example dataset, used on this page:

```python
data = shelver.load_example()
data.taxonomy        # Taxonomy(15 nodes, 3 levels: 2 / 5 / 8)
```

Labels are checked when they are read. A label that is not in the taxonomy, or a label without its
parent, raises an error that names the document and the line, and says what to do.

## Train, Predict, Evaluate

```python
model = shelver.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)

predictions = model.predict(["Black holes bend the light of the stars behind them."])
predictions[0].labels      # the predicted nodes, ancestors included
predictions[0].top(5)      # the five best candidates, with names and paths

report = shelver.evaluate(model, data.test)
print(report)              # hP, hR, hF1, macro F1, per level, per training-frequency band
```

`fit` tunes the decision threshold on the development documents. Without them, it holds out 10% of
the training documents. The label prior is the baseline every method must beat: it gives every
document the same scores, the share of training documents of each node.

## Save and Load

```python
model.save("my-model/")
model = shelver.load("my-model/")
```
