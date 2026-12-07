"""Write the fixture predictions and the expected metrics of the research evaluator.

The predictions are random scores over the example dataset (seed 7) with the cases that an
evaluator can get wrong: a node outside the taxonomy, a node listed twice, scores exactly on the
threshold grid, an inconsistent prediction, a document without predictions and an empty score list.

With ``--hmc``, the expected metrics are computed by the research code itself (``hmc/evaluate.py``
and ``band_prf`` of ``explore/i30_errors.py``) and written to ``expected_metrics.json``; the
research checkout is only read. Run it by hand after changing the fixture:

    python tests/fixtures/make_parity_fixture.py --hmc /path/to/research-checkout
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "tiny"
EXAMPLE = Path(__file__).resolve().parents[2] / "src" / "shelver" / "data" / "example"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def taxonomy_nodes() -> list[str]:
    return [line.split("\t")[0] for line in (EXAMPLE / "taxonomy.tsv").read_text().splitlines()[1:]]


def make_scores(docs: list[dict], nodes: list[str], rng: random.Random) -> dict[str, list]:
    out = {}
    for doc in docs:
        gold = set(doc["labels"])
        scores = []
        for node in nodes:
            if rng.random() < 0.55:
                base = 0.35 if node in gold else 0.0
                scores.append([node, round(min(1.0, base + rng.random() * 0.7), 4)])
        out[doc["id"]] = scores
    return out


def write(path: Path, scores: dict[str, list]) -> None:
    with gzip.GzipFile(path, "wb", mtime=0) as raw:
        for doc_id, items in scores.items():
            raw.write((json.dumps({"id": doc_id, "scores": items}) + "\n").encode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hmc", help="a checkout of the research repository, for the expected metrics")
    a = ap.parse_args()
    rng = random.Random(7)
    nodes = taxonomy_nodes()
    dev, test = read_jsonl(EXAMPLE / "dev.jsonl"), read_jsonl(EXAMPLE / "test.jsonl")
    dev_scores = make_scores(dev, nodes, rng)
    test_scores = make_scores(test, nodes, rng)
    # Edge cases.
    dev_scores["d01"] += [["XX", 0.99], ["SPA", 0.5]]  # unknown node; a score on the grid
    dev_scores["d02"] = [["AMJ", 0.9], ["AM", 0.2]]  # inconsistent: A is missing
    dev_scores["d03"] += [["SMN", 0.01], ["SMN", 0.93]]  # a node listed twice
    del dev_scores["d08"]  # a document without predictions
    test_scores["e01"] = []  # an empty score list
    test_scores["e02"] += [["AMJ", 1.0], ["S", 0.0001]]  # score 1.0; the smallest grid value
    test_scores["e07"] = [["SPQ", 0.8], ["AM", 0.75], ["A", 0.3]]  # inconsistent
    test_scores["zz"] = [["S", 0.9]]  # a document not in the gold set
    HERE.mkdir(exist_ok=True)
    write(HERE / "predictions_dev.jsonl.gz", dev_scores)
    write(HERE / "predictions.jsonl.gz", test_scores)
    print(f"wrote {HERE / 'predictions_dev.jsonl.gz'} and {HERE / 'predictions.jsonl.gz'}")
    if a.hmc:
        expected(Path(a.hmc))


def expected(hmc: Path) -> None:
    sys.dont_write_bytecode = True  # nothing is written into the research checkout
    sys.path.insert(0, str(hmc))
    import numpy as np
    from explore.i30_errors import band_prf
    from hmc.evaluate import (
        THRESHOLDS,
        evaluate,
        f1,
        hf1_counts,
        predicted_sets,
        read_gold,
        read_predictions,
        read_taxonomy,
        tune_threshold,
    )

    parent, level = read_taxonomy(EXAMPLE / "taxonomy.tsv")
    gold_dev, gold_test = read_gold(EXAMPLE / "dev.jsonl"), read_gold(EXAMPLE / "test.jsonl")
    preds_dev = read_predictions(HERE / "predictions_dev.jsonl.gz")
    preds_test = read_predictions(HERE / "predictions.jsonl.gz")
    threshold, dev_hf1 = tune_threshold(preds_dev, gold_dev, parent)
    curve = [
        f1(*hf1_counts(predicted_sets(preds_dev, t, parent, gold_dev)[1], gold_dev))[0]
        for t in THRESHOLDS
    ]
    freq: dict[str, int] = {}
    for line in (EXAMPLE / "train.jsonl").read_text().splitlines():
        for n in json.loads(line)["labels"]:
            freq[n] = freq.get(n, 0) + 1

    class Entries:
        """The (document, node) entries that band_prf expects: every node of a scored path."""

        def __init__(self, preds, gold):
            self.nodes, y, score = [], [], []
            self.gold_sets = [gold[i] for i in gold]
            for i, g in gold.items():
                # Entries in Shelver's order (by score, then the order in which nodes are reached),
                # since ties of a parent and its child change the average precision.
                best = {}
                for n, s in preds.get(i, []):
                    best[n] = max(best.get(n, float("-inf")), s)
                prop = {}
                for n, s in sorted(best.items(), key=lambda x: (-x[1], x[0])):
                    while n in parent and n != "ROOT" and prop.get(n, float("-inf")) < s:
                        prop[n] = s
                        n = parent[n]
                for n, s in prop.items():
                    self.nodes.append(n)
                    y.append(n in g)
                    score.append(s)
            self.y, self.score = np.array(y, dtype=bool), np.array(score)

    entries = Entries(preds_test, gold_test)
    bands = band_prf(entries, entries.score >= threshold, entries.score, freq)
    out = {
        "threshold": threshold,
        "dev_hf1": dev_hf1,
        "dev_hf1_by_threshold": curve,
        "test": evaluate(preds_test, gold_test, parent, level, threshold),
        "test_at_0.5": evaluate(preds_test, gold_test, parent, level, 0.5),
        "bands": bands,
    }
    (HERE / "expected_metrics.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {HERE / 'expected_metrics.json'} (threshold {threshold}, dev hF1 {dev_hf1:.4f})")


if __name__ == "__main__":
    main()
