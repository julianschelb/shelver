# Shelver

**Shelver assigns documents to the nodes of a taxonomy.**

A library assigns subject headings, a patent office assigns patent classes, a publisher tags its
articles, a research portal sorts papers into a subject classification. Each of them has a
taxonomy, a tree of named nodes, and documents that belong to several nodes at several depths.
Shelver learns to make these assignments, or makes them without training data, and gives every
node a score that you can threshold or show to a reviewer.

Shelver bundles the methods of the paper *Multilabel Hierarchical Classification for Taxonomy
Population* behind one API. Training, prediction, evaluation, saving and loading work the same way
for every method, so switching methods is a one-word change.

!!! note "Status"
    Shelver is in development. Every method of the paper is available. Four large research
    codebases (MatchXML, UniDEC, HiLL and RADAr) run in an environment of their own. The settings
    of the recommended hierarchical GLiClass may still change with the paper's final results.

## Who It Is For

You have:

- a **taxonomy**: a tree of named nodes, perhaps thousands, many without a single labelled example;
- **documents**: text;
- perhaps some **labelled documents**: from none to tens of thousands.

You want to assign nodes to new documents, show a reviewer the best candidates for each document,
and keep the classifier working when nodes are added to the taxonomy later.

## In Five Lines

```python
import shelver

data = shelver.load_dataset("my-data/")    # or shelver.load_example()
model = shelver.recommended(data.taxonomy).fit(data.train, dev=data.dev)
predictions = model.predict(["Black holes bend the light of the stars behind them."])
print(shelver.evaluate(model, data.test))
```

## Where to Go Next

- [Getting Started](getting-started.md): installation and a first model.
- [Choosing a Method](choosing-a-method.md): which method for which situation.
- [Data Format](data-format.md): the files Shelver reads and writes.
- [Evaluation](evaluation.md): the metrics of the paper, explained.
- [Growing Taxonomies](growing-taxonomies.md): nodes added after training.
- [API Reference](api/index.md): every public class and function.
