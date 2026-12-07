"""Turn the PECOS prediction matrices into predictions(_dev).jsonl.gz and complete run_info.json.

Scores: the value PECOS returns for a label is the product, along the path root -> leaf of the label tree
used by the ranker, of exp(-max(0, 1 - w.x)^3) (post-processor "l3-hinge") of the linear ranker at each
of the R tree levels. It lies in [0, 1], is not normalised per document and is therefore comparable
across documents. Because a product of R factors piles up near 0 (good thresholds were around 1e-3 in
the smoke runs), the default --score geomean writes its R-th root, the geometric mean of the level
scores: one fixed monotone map for all documents and labels of a run, so rankings and the set selected
by any threshold are unchanged, only the threshold value moves to a convenient range. --score product
writes the PECOS value itself. Labels outside the beam are not listed (implicit score 0). At most
--topk labels per document, sorted by decreasing score, 6 significant digits.
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np
import scipy.sparse as smat


def write_split(pred_path, ids_path, nodes, out_path, topk, root):
    P = smat.load_npz(pred_path).tocsr()
    ids = open(ids_path, encoding="utf-8").read().splitlines()
    assert P.shape == (len(ids), len(nodes)), (P.shape, len(ids), len(nodes))
    lo, hi, n_scores = 1.0, 0.0, 0
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for i, doc_id in enumerate(ids):
            idx = P.indices[P.indptr[i]:P.indptr[i + 1]]
            val = P.data[P.indptr[i]:P.indptr[i + 1]].astype(np.float64)
            assert np.isfinite(val).all()
            if len(val):
                lo, hi = min(lo, val.min()), max(hi, val.max())
            val = np.clip(val, 0.0, 1.0) ** (1.0 / root)
            order = np.argsort(-val, kind="stable")[:topk]
            n_scores += len(order)
            f.write(json.dumps({"id": doc_id, "scores": [[nodes[idx[j]], float("%.6g" % val[j])] for j in order]},
                               ensure_ascii=False) + "\n")
    return {"docs": len(ids), "avg_scores_per_doc": round(n_scores / max(1, len(ids)), 1),
            "raw_score_min": float(lo), "raw_score_max": float(hi)}


def count_parameters(model_dir):
    """Encoder weights, matcher label head, and non-zero weights of the sparse linear ranker."""
    import torch
    enc = 0
    for path in glob.glob(os.path.join(model_dir, "text_encoder", "**", "pytorch_model.bin"), recursive=True):
        enc += sum(int(v.numel()) for v in torch.load(path, map_location="cpu").values())
    head = 0
    for path in glob.glob(os.path.join(model_dir, "text_encoder", "**", "text_model"), recursive=True):
        if os.path.isfile(path):  # torch-saved label head of the last matcher level (not used at prediction)
            obj = torch.load(path, map_location="cpu")
            state = obj.state_dict() if hasattr(obj, "state_dict") else obj
            head += sum(int(v.numel()) for v in state.values() if hasattr(v, "numel"))
    ranker = 0
    for path in glob.glob(os.path.join(model_dir, "concat_model", "**", "W.npz"), recursive=True):
        ranker += int(smat.load_npz(path).nnz)
    return enc, head, ranker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--topk", type=int, default=200)
    p.add_argument("--method", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--train-size", required=True)
    p.add_argument("--code-commit", required=True)
    p.add_argument("--predict-seconds", type=float, default=None)
    p.add_argument("--score", choices=["geomean", "product"], default="geomean")
    args = p.parse_args()

    data = os.path.join(args.work, "data")
    nodes = open(os.path.join(data, "labels.txt"), encoding="utf-8").read().splitlines()
    hparams = json.load(open(os.path.join(args.work, "hparams.json")))
    levels = len(glob.glob(os.path.join(args.work, "model", "concat_model", "ranker", "*.model")))
    assert levels >= 1
    root = levels if args.score == "geomean" and hparams["post_processor"] == "l3-hinge" else 1
    stats = {
        "dev": write_split(os.path.join(args.work, "P.dev.npz"), os.path.join(data, "ids.dev.txt"), nodes,
                           os.path.join(args.run, "predictions_dev.jsonl.gz"), args.topk, root),
        "test": write_split(os.path.join(args.work, "P.tst.npz"), os.path.join(data, "ids.tst.txt"), nodes,
                            os.path.join(args.run, "predictions.jsonl.gz"), args.topk, root),
    }
    enc, head, ranker = count_parameters(os.path.join(args.work, "model"))
    data_info = json.load(open(os.path.join(data, "data_info.json")))

    import pecos  # noqa: F401
    import torch
    import transformers
    from importlib.metadata import version
    info_path = os.path.join(args.run, "run_info.json")
    info = json.load(open(info_path))
    info.update({
        "method": args.method, "dataset": args.dataset, "seed": args.seed, "train_size": args.train_size,
        "params": enc + head + ranker,
        "params_detail": {"encoder": enc, "matcher_label_head": head, "linear_ranker_nonzeros": ranker},
        "epochs_run": hparams["passes_over_train"],
        "code_commit": args.code_commit,
        "code_commits": {"matchxml": args.code_commit, "pecos": "libpecos==" + version("libpecos") + " (PyPI wheel)"},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "hparams": hparams, "data": data_info, "predictions": stats,
        "predict_seconds": args.predict_seconds,
        "ranker_tree_levels": levels,
        "score": ("product over the %d ranker tree levels of the %s scores" % (levels, hparams["post_processor"]))
                 + (", %d-th root taken (geometric mean)" % root if root > 1 else "")
                 + "; in [0,1], not normalised per document",
    })
    json.dump(info, open(info_path, "w"), indent=2)
    print("write_predictions:", json.dumps({"predictions": stats, "params": info["params_detail"]}))


if __name__ == "__main__":
    main()
