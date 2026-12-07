"""Dev hF1 with a tuned threshold for a dense score matrix: the model-selection metric of the adapters.

Gives the numbers of `hmc.evaluate.tune_threshold` (same THRESHOLDS grid, same ancestor closure, same
micro F1 over closed sets, same tie rule: the lowest threshold with the best hF1 wins) without writing
prediction files. Used by the revisitingHTC and HYDRA adapters for best-checkpoint selection and early
stopping after every epoch.

    scorer = DevScorer("data/processed/bgc/taxonomy.tsv", nodes, gold=dev_label_lists, device="cuda")
    hf1, threshold = scorer(scores)            # scores: N docs x len(nodes), numpy or torch
    hf1, threshold = scorer(scores, gold=Y)    # gold per call: N x len(nodes) multi-hot in the row order
                                               # of `scores` (for dev loaders that shuffle)

How: a node is in the closed predicted set at threshold t iff some node of its subtree (itself included)
has a score >= t. So the maximum score over each subtree is computed once (bottom-up, one scatter per
level) and every threshold is a single comparison; counts for all thresholds come from one bucketize and
two bincounts. Rows are processed in chunks on the given device.

Exactness: by default every row is cut to its `top_k` = 200 highest scores before the closure, as the
prediction files are (docs/FORMAT.md). float64 scores are compared with the thresholds in float64 (as the
evaluator does with the scores read from a file); float32/float16 scores are compared in float32 with each
threshold raised to the smallest float32 >= the threshold, so `s >= t` is decided as in float64. Remaining
differences to the evaluator on the written files: the files round scores to 6 decimals, and ties at the
top-k boundary may be broken differently.

Standard library + numpy + torch. Command line (checks against hmc.evaluate and timing):
    python3 -m hmc.devscore verify <run folder> [--device cuda]
    python3 -m hmc.devscore bench <dataset> [--device cuda] [--docs 5000]
"""
import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hmc.evaluate import THRESHOLDS, f1


def read_parents(taxonomy):
    """taxonomy.tsv -> (node IDs in file order, parent per node; 'ROOT' for level-1 nodes)."""
    with open(taxonomy, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [r["node"] for r in rows], {r["node"]: r["parent"] for r in rows}


def _thresholds(dtype, device):
    t64 = np.array(THRESHOLDS, dtype=np.float64)
    if dtype == torch.float64:
        return torch.tensor(t64, dtype=torch.float64, device=device)
    t32 = t64.astype(np.float32)
    low = t32.astype(np.float64) < t64  # rounded down: take the next float32, the smallest one >= t
    t32[low] = np.nextafter(t32[low], np.float32(np.inf))
    return torch.tensor(t32, dtype=torch.float32, device=device)


class DevScorer:
    def __init__(self, taxonomy, nodes, gold=None, device=None, top_k=200, chunk_elements=2 ** 25):
        """
        taxonomy  path of taxonomy.tsv (the full label space; closure may add nodes that are not columns)
        nodes     node ID of every column of the score matrices, in column order
        gold      optional gold labels per document in row order: list of node-ID lists, or the path of a
                  jsonl file with "labels" (dev.jsonl). Can instead be passed with every call.
        top_k     keep only the top_k scores per row before the closure (None = all), as in the files
        """
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        all_nodes, parent = read_parents(taxonomy)
        self.n_all = len(all_nodes)
        self.pos = {n: i for i, n in enumerate(all_nodes)}
        missing = [n for n in nodes if n not in self.pos]
        assert not missing, "%d score columns are not in the taxonomy, e.g. %r" % (len(missing), missing[:3])
        self.n_cols = len(nodes)
        self.cols = torch.tensor([self.pos[n] for n in nodes], dtype=torch.long, device=self.device)
        self.identity = self.n_cols == self.n_all and bool((self.cols == torch.arange(self.n_all, device=self.device)).all())
        # depth by walking up; levels from the deepest to level 2, each as (child positions, parent positions)
        depth = {}
        for n in all_nodes:
            path = []
            while n != "ROOT" and n not in depth:
                path.append(n)
                n = parent[n]
            d = 0 if n == "ROOT" else depth[n]
            for m in reversed(path):
                d += 1
                depth[m] = d
        self.levels = []
        for d in range(max(depth.values()), 1, -1):
            kids = [n for n in all_nodes if depth[n] == d]
            self.levels.append((torch.tensor([self.pos[n] for n in kids], device=self.device),
                                torch.tensor([self.pos[parent[n]] for n in kids], device=self.device)))
        self.top_k = top_k if top_k and top_k < self.n_all else None
        self.chunk_elements = chunk_elements
        self.gold = None
        if gold is not None:
            if isinstance(gold, (str, Path)):
                with open(gold, encoding="utf8") as f:
                    gold = [json.loads(line)["labels"] for line in f if line.strip()]
            self.gold, self.gold_total = self._gold_matrix(gold)
        self.last = None

    def _gold_matrix(self, gold):
        """List of label lists -> bool matrix (N x all nodes) on the device, and the number of gold labels
        (labels outside the taxonomy count as gold labels that can never be predicted, as in hmc.evaluate)."""
        rows, cols, total = [], [], 0
        for i, labels in enumerate(gold):
            labels = set(labels)
            total += len(labels)
            for n in labels:
                if n in self.pos:
                    rows.append(i)
                    cols.append(self.pos[n])
        g = torch.zeros(len(gold), self.n_all, dtype=torch.bool, device=self.device)
        g[torch.tensor(rows, dtype=torch.long, device=self.device), torch.tensor(cols, dtype=torch.long, device=self.device)] = True
        return g, total

    def _as_tensor(self, x, rows):
        x = x[rows[0]:rows[1]]
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(x))
        return x.to(self.device, non_blocking=True)

    @torch.no_grad()
    def counts(self, scores, gold=None):
        """Returns (tp, n_pred) per threshold and the number of gold labels."""
        start = time.time()
        n = scores.shape[0]
        assert scores.shape[1] == self.n_cols, (scores.shape, self.n_cols)
        if gold is None:
            assert self.gold is not None, "no gold labels"
            assert self.gold.shape[0] == n, "%d score rows, %d gold rows" % (n, self.gold.shape[0])
            gold_total = self.gold_total
        else:
            assert gold.shape == scores.shape, (gold.shape, scores.shape)
            gold_total = int(gold.sum())
        is64 = scores.dtype == (torch.float64 if torch.is_tensor(scores) else np.float64)
        dtype = torch.float64 if is64 else torch.float32
        thr = _thresholds(dtype, self.device)
        k = len(thr)
        cnt_pred = torch.zeros(k + 1, dtype=torch.long, device=self.device)
        cnt_tp = torch.zeros(k + 1, dtype=torch.long, device=self.device)
        step = max(1, self.chunk_elements // self.n_all)
        for r0 in range(0, n, step):
            r1 = min(n, r0 + step)
            s = self._as_tensor(scores, (r0, r1)).to(dtype)
            s = torch.nan_to_num(s, nan=-np.inf)
            if self.identity:
                m = s.clone()
            else:
                m = torch.full((r1 - r0, self.n_all), -np.inf, dtype=dtype, device=self.device)
                m[:, self.cols] = s
            if self.top_k is not None:
                vals, idx = m.topk(self.top_k, dim=1)
                m = torch.full_like(m, -np.inf).scatter_(1, idx, vals)
            for kids, parents in self.levels:  # subtree maximum, bottom-up
                m.scatter_reduce_(1, parents.expand(r1 - r0, -1), m[:, kids], reduce="amax", include_self=True)
            b = torch.bucketize(m, thr, right=True)  # number of thresholds <= score
            if gold is None:
                g = self.gold[r0:r1]
            else:
                gs = self._as_tensor(gold, (r0, r1)).bool()
                if self.identity:
                    g = gs
                else:
                    g = torch.zeros(r1 - r0, self.n_all, dtype=torch.bool, device=self.device)
                    g[:, self.cols] = gs
            cnt_pred += torch.bincount(b.view(-1), minlength=k + 1)
            cnt_tp += torch.bincount(b[g], minlength=k + 1)
        # predicted at threshold j  <=>  bucket > j
        n_pred = torch.flip(torch.cumsum(torch.flip(cnt_pred, [0]), 0), [0])[1:].tolist()
        tp = torch.flip(torch.cumsum(torch.flip(cnt_tp, [0]), 0), [0])[1:].tolist()
        return tp, n_pred, gold_total, time.time() - start

    def __call__(self, scores, gold=None):
        """Returns (best hF1, its threshold) over hmc.evaluate.THRESHOLDS; details in self.last."""
        tp, n_pred, n_gold, seconds = self.counts(scores, gold)
        best = (-1.0, 0.5, 0.0, 0.0)
        for t, a, b in zip(THRESHOLDS, tp, n_pred):
            score, p, r = f1(a, b, n_gold)
            if score > best[0]:
                best = (score, t, p, r)
        self.last = {"hf1": best[0], "threshold": best[1], "precision": best[2], "recall": best[3],
                     "seconds": round(seconds, 3)}
        return best[0], best[1]


# ---------------------------------------------------------------------------------------------- checks
def _dense_from_file(path, ids, nodes):
    """predictions file -> float64 matrix (rows = ids, columns = nodes); absent scores = -inf."""
    col = {n: j for j, n in enumerate(nodes)}
    row = {str(i): r for r, i in enumerate(ids)}
    x = np.full((len(ids), len(nodes)), -np.inf)
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            i = row.get(str(r["id"]))
            if i is None:
                continue
            for n, s in r["scores"]:
                if n in col:
                    x[i, col[n]] = float(s)
    return x


def _verify(run_dir, device):
    from hmc.evaluate import PROJECT_ROOT, read_gold, read_predictions, read_taxonomy, tune_threshold
    run_dir = Path(run_dir)
    dataset, method, size, seed = run_dir.resolve().parts[-4:]
    data = PROJECT_ROOT / "data" / "processed" / dataset
    dev_file = data / "dev.jsonl" if size == "full" else data / "subsets" / f"dev_{size}.jsonl"
    parent, _ = read_taxonomy(data / "taxonomy.tsv")
    gold = read_gold(dev_file)
    t0 = time.time()
    thr_ref, hf1_ref = tune_threshold(read_predictions(run_dir / "predictions_dev.jsonl.gz"), gold, parent)
    t_ref = time.time() - t0
    ids = list(gold)
    nodes, _ = read_parents(data / "taxonomy.tsv")
    x = _dense_from_file(run_dir / "predictions_dev.jsonl.gz", ids, nodes)
    scorer = DevScorer(data / "taxonomy.tsv", nodes, gold=[gold[i] for i in ids], device=device, top_k=None)
    hf1, thr = scorer(x)
    out = {"run": str(run_dir), "evaluate": [hf1_ref, thr_ref], "devscore": [hf1, thr],
           "equal": hf1 == hf1_ref and thr == thr_ref, "evaluate_seconds": round(t_ref, 1),
           "devscore_seconds": scorer.last["seconds"]}
    print(json.dumps(out))
    return out


def _bench(dataset, device, docs, repeats=3):
    from hmc.evaluate import PROJECT_ROOT
    data = PROJECT_ROOT / "data" / "processed" / dataset
    nodes, _ = read_parents(data / "taxonomy.tsv")
    with open(data / "dev.jsonl", encoding="utf8") as f:
        gold = [json.loads(line)["labels"] for line in f if line.strip()][:docs]
    scorer = DevScorer(data / "taxonomy.tsv", nodes, gold=gold, device=device)
    rng = np.random.default_rng(0)
    x = (rng.random((len(gold), len(nodes)), dtype=np.float32) ** 8)  # mostly small scores
    times = []
    for _ in range(repeats):
        if scorer.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        scorer(x)
        if scorer.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(round(time.time() - t0, 3))
    print(json.dumps({"dataset": dataset, "docs": len(gold), "nodes": len(nodes), "device": str(scorer.device),
                      "seconds_per_call": times, "input": "numpy float32 on the CPU"}))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["verify", "bench"])
    p.add_argument("target", help="run folder (verify) or dataset (bench)")
    p.add_argument("--device", default=None)
    p.add_argument("--docs", type=int, default=5000)
    a = p.parse_args(argv)
    if a.mode == "verify":
        _verify(a.target, a.device)
    else:
        _bench(a.target, a.device, a.docs)


if __name__ == "__main__":
    main(sys.argv[1:])
