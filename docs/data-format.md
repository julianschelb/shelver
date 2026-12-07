# Data Format

Shelver reads and writes the files of the research repository of the paper. Plain Python lists and
pandas DataFrames work as well.

## Taxonomy: `taxonomy.tsv`

A tab-separated file with the header `node, parent, level, name` and one row per node. `parent` is
`ROOT` for the top level, and `level` starts at 1.

```
node	parent	level	name
S	ROOT	1	Science
SM	S	2	Mathematics
SMN	SM	3	Number theory
```

The taxonomy is a tree: every node has one parent. The `level` and `name` columns may be left out;
a level that is given must match the tree. A node without a name uses its id.

Other sources:

```python
Taxonomy.from_edges([("S", "SM"), ("SM", "SMN")], names={"S": "Science"})
Taxonomy.from_frame(df, node="node", parent="parent", name="name")
Taxonomy.from_paths(["Science > Mathematics > Number theory"])
```

## Documents: `train.jsonl`, `dev.jsonl`, `test.jsonl`

One JSON object per line, with an `id`, a `text` and, for labelled documents, `labels`:

```json
{"id": "t01", "text": "Prime numbers and the gaps between them ...", "labels": ["S", "SM", "SMN"]}
```

Labels are ancestor-closed: they contain every ancestor of every node, without the root. If your
labels hold only the most specific nodes, pass `add_ancestors=True` to add the rest. A document
may end at an inner node, and it may have several paths.

Other sources:

```python
Corpus.from_records([{"id": "d1", "text": "...", "labels": ["S", "SM"]}], taxonomy=taxonomy)
Corpus.from_frame(df, text="abstract", labels="subjects", id="doi", taxonomy=taxonomy)
Corpus.from_texts(["...", "..."])
```

## Predictions: `predictions.jsonl.gz`

One JSON object per document with the scores of the best nodes, highest first:

```json
{"id": "e01", "scores": [["SPA", 0.91], ["SP", 0.88], ["S", 0.88]]}
```

Scores lie between 0 and 1. Lists may be cut to the best 200 nodes. `shelver predict` also writes
the predicted `labels`; readers of the research format ignore the extra key.

```python
predictions.to_jsonl("predictions.jsonl.gz")
Predictions.read_jsonl("predictions.jsonl.gz", taxonomy)
```

## A Saved Model

`model.save("my-model/")` writes `shelver.json` (the method, its settings, the threshold and the
training documents per node), `taxonomy.tsv`, and the weights of the method.
