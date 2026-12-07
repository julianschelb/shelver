# CLI Reference

The `shelver` command trains, predicts and evaluates without writing Python.

## `shelver methods`

Lists every method with its family, kind, GPU needs, whether it scores nodes added after training,
and the extra it needs.

```bash
shelver methods
shelver methods --available
shelver methods --family zero-shot
```

## `shelver train`

Trains a method, or tunes a zero-shot method, and saves the model.

```bash
shelver train label-prior --data my-data/ --out prior/
shelver train label-prior --taxonomy taxonomy.tsv --train train.jsonl --dev dev.jsonl --out prior/
shelver train label-prior --data my-data/ --out prior/ --set seed=3
```

`--set NAME=VALUE` changes a setting and can be repeated; values are read as JSON, so lists and
numbers work. `--preset` picks a named preset of the method.

## `shelver predict`

Scores documents with a saved model and writes the [prediction format](data-format.md).

```bash
shelver predict prior/ new.jsonl --out predictions.jsonl.gz
shelver predict prior/ new.jsonl --out predictions.jsonl.gz --threshold 0.4 --top 50
```

## `shelver evaluate`

Evaluates a saved model, or a prediction file, on labelled documents.

```bash
shelver evaluate prior/ my-data/test.jsonl
shelver evaluate predictions.jsonl.gz test.jsonl --taxonomy taxonomy.tsv \
    --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl
shelver evaluate prior/ my-data/test.jsonl --json
```

A prediction file needs a threshold: `--threshold`, or development predictions and labels to tune
one, which is the protocol of the paper. `--train` adds the scores per training-frequency band, and
`--json` prints the metrics under the keys of the research `metrics.json`.

## `shelver external`

Sets up the environments of the four methods that run out of process: MatchXML, UniDEC, HiLL and
RADAr (see [Own Environments](methods/external.md)).

```bash
shelver external setup hill
shelver external setup matchxml --python-version 3.8
shelver external register hill --code-dir ~/src/HILL --python ~/envs/hill/bin/python
shelver external status
```

`setup` clones the original code at the commit of the paper's runs, applies our patches and installs
the pinned versions. `register` records an existing checkout and Python. `status` shows which
environments are ready.
