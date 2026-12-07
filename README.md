<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/julianschelb/shelver/main/docs/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/julianschelb/shelver/main/docs/assets/logo.png" alt="Shelver: a taxonomy tree from a root node to its leaves" width="180">
  </picture>
</p>

# Shelver

**Shelver** puts documents on the right shelves of a taxonomy. It assigns each document the nodes of a
hierarchical classification that it belongs to, such as subject headings, patent classes or the subject
classification of a research portal. Every node gets a score that you can threshold, and a reviewer can see a
short list of candidates for each document.

Shelver bundles the methods of the paper *Multilabel Hierarchical Classification for Taxonomy Population*
behind one API. Training, prediction, evaluation, saving and loading work the same way for every method, so
switching methods is a one-word change.

> **Status:** in development, not yet on PyPI. Every method of the paper is available; MatchXML,
> UniDEC, HiLL and RADAr run in an environment of their own (`shelver external setup`). The
> recommended method, the hierarchical GLiClass, is marked "recommended, settings may change" until
> the final results of the paper are in.

## Who It Is For

You have:

- a **taxonomy**, a tree of named nodes, possibly thousands of them, many without a single labelled example;
- **documents** (text);
- perhaps some **labelled documents**, from none to tens of thousands. A document can belong to several nodes
  at several depths.

You want to assign nodes to new documents, show a reviewer the best candidates, and keep the classifier working
when the taxonomy grows.

## Installation

```bash
pip install shelver
```

Optional extras: `shelver[llm]` (vLLM and xgrammar for the LLM methods), `shelver[lexical]` (Annif),
`shelver[docs]` and `shelver[dev]`.

## Quick Start

```python
import shelver

data = shelver.load_dataset("my-data/")    # taxonomy.tsv, train.jsonl, dev.jsonl, test.jsonl
model = shelver.recommended(data.taxonomy).fit(data.train, dev=data.dev)

predictions = model.predict(["A study of the gaps between consecutive primes."])
print(predictions[0].top(5))               # the five best candidates, with names, paths and scores
print(shelver.evaluate(model, data.test))  # hierarchical precision, recall and F1, macro F1, per level
```

## A Closer Look

```python
from shelver import Corpus, HierarchicalGLiClass, Hydra, Taxonomy, evaluate

taxonomy = Taxonomy.from_tsv("taxonomy.tsv")
train = Corpus.from_jsonl("train.jsonl", taxonomy=taxonomy)
dev = Corpus.from_jsonl("dev.jsonl", taxonomy=taxonomy)
test = Corpus.from_jsonl("test.jsonl", taxonomy=taxonomy)

# Training: one call; the decision threshold and the walk settings are tuned on dev
model = HierarchicalGLiClass(taxonomy).fit(train, dev=dev)

# Prediction: rich result objects
predictions = model.predict(["A study of the gaps between consecutive primes.", "..."])
predictions[0].labels        # the predicted nodes, ancestors included
predictions[0].top(5)        # candidates for a reviewer
predictions.to_frame()       # pandas: one row per document and node

# Evaluation: one function, a readable report
report = evaluate(model, test)
print(report)                # hP, hR, hF1, macro F1, per level, per training-frequency band
baseline = Hydra(taxonomy).fit(train, dev=dev)
print(report.compare(evaluate(baseline, test)))   # paired bootstrap with 95% intervals

# Saving, loading, and a taxonomy that grows
model.save("my-model/")
model = HierarchicalGLiClass.load("my-model/")
model.taxonomy.add_node("11B99", parent="11B", name="Prime gaps, other")   # scored without retraining
```

## Choosing a Method

| Your situation | Start with | Why |
|---|---|---|
| No labelled documents | `HierarchicalGLiClass` without training, or `ZeroShotGLiClass` | They recognise nodes by their names. Label about 200 documents to tune the threshold. |
| A few hundred labelled documents | `HierarchicalGLiClass` | One model covers nodes with many, few and no training documents. |
| Tens of thousands of labelled documents | `HierarchicalGLiClass` or `Hydra` | Both learn the frequent nodes well; only the first also scores unseen nodes. |
| No GPU | `Annif` or `EmbeddingSimilarity` | Annif trains on a CPU; the embedding method needs no training. |
| Nodes are added after training | `HierarchicalGLiClass` or a zero-shot method | Trained classifiers with one output per node cannot score a new node. |

`shelver methods` on the command line, or `shelver.list_methods()` in Python, lists every method
with its data needs, its GPU needs and the extra it requires. The
[documentation](https://julianschelb.github.io/shelver/) explains each method and the paper's
findings.

## Examples

The `examples/` folder trains our method on 500 documents, tunes zero-shot GLiClass, evaluates
prediction files with the paper's protocol, and adds a node to a trained model. Each runs on the
example dataset that ships with Shelver.

## Command-Line Interface

```bash
shelver methods
shelver train hierarchical-gliclass --data my-data/ --out my-model/
shelver predict my-model/ new_documents.jsonl --out predictions.jsonl.gz
shelver evaluate my-model/ my-data/test.jsonl
shelver external setup hill          # the environment of an out-of-process method
```

## Data Format

A dataset folder holds `taxonomy.tsv` (columns `node`, `parent`, `level`, `name`; `parent` is `ROOT` for the
top level) and `train.jsonl`, `dev.jsonl` and `test.jsonl` with one document per line:
`{"id": "...", "text": "...", "labels": ["11", "11B", "11B05"]}`. Labels include every ancestor of a node.
Plain Python lists and pandas DataFrames work as well.

## Citation

The paper is under review. A citation entry follows on publication.

## License

MIT
