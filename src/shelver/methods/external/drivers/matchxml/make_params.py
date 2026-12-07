"""Write the MatchXML params.json for one run, starting from the authors' EURLex-4K/BERT parameter file.

Changed with respect to third_party/matchxml/params/eurlex-4k/bert/params.json:
  * matcher chain length = number of tree levels of this run (the file has 3 fixed levels);
    first level <- level 1 of the file, last level <- level 3 (contrastive text-label matching loss on),
    levels in between <- level 2
  * encoder, truncate_length (512), seed of the k-means indexers
  * step budget (see step_budget) and save_steps (= validation interval)
  * ranker: tfn negatives on the upper levels, tfn+man on the last (as in the file), chain length = tree depth;
    prediction: beam `--beam` on every level, top `--topk` labels, post-processor `--post-processor`
    on the last level (the file uses "noop" there because the authors ensemble raw scores of 3 models)
  * tree: taxonomy -> fix_clustering=true (the given chain is used by matcher and ranker), no label2vec;
          learned  -> MatchXML default (label2vec + PIFA, refined tree for the ranker)
"""
import argparse
import copy
import json
import os

import numpy as np

PAPER_TRAIN_DOCS = 15449  # EURLex-4K training documents (the reference for the step budget)


def step_budget(paper_steps, paper_batch, n_train, batch, levels, max_epochs, total_steps, evals):
    """Steps per tree level.

    Paper: 480 + 620 + 600 = 1700 steps of batch 16 on 15,449 documents (1.76 passes in total).
    Default total = 1700 * max(1, n_train / 15449) * (16 / batch), i.e. the same number of passes for
    larger training sets and never fewer steps than the paper for smaller ones; an explicit total
    (HMC_TOTAL_STEPS) replaces it. Upper bound in both cases: max_epochs passes over the training data.
    The total is split over the levels in the paper's proportions (first 480 : middle 620 : last 600; the
    middle share is divided among all middle levels; with two levels 480 : 600).
    """
    if total_steps > 0:
        total = total_steps
    else:
        total = sum(paper_steps) * max(1.0, n_train / PAPER_TRAIN_DOCS) * paper_batch / batch
    cap = max_epochs * n_train / batch
    total = min(total, cap)
    if levels == 1:
        w = [1.0]
    elif levels == 2:
        w = [paper_steps[0], paper_steps[-1]]
    else:
        w = [paper_steps[0]] + [paper_steps[1] / (levels - 2)] * (levels - 2) + [paper_steps[-1]]
    steps, save = [], []
    for wi in w:
        s = max(1, int(total * wi / sum(w) // evals))  # validation / checkpoint interval
        save.append(s)
        steps.append(s * evals)  # last step is a checkpoint step
    return steps, save, cap


def tree_depth(nr_labels, indexer_params):
    """Depth of the hierarchical k-means tree PECOS builds for nr_labels (depends on the sizes only)."""
    from pecos.xmc import Indexer
    from pecos.xmc.base import HierarchicalKMeans
    feat = np.random.RandomState(0).randn(nr_labels, 16).astype(np.float32)
    params = HierarchicalKMeans.TrainParams.from_dict(indexer_params)
    return [int(c.shape[0]) for c in Indexer.gen(feat, train_params=params)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--template", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tree", choices=["taxonomy", "learned"], required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-epochs", type=float, default=10)
    p.add_argument("--total-steps", type=int, default=0)
    p.add_argument("--evals-per-level", type=int, default=3)
    p.add_argument("--patience", type=int, default=-1)
    p.add_argument("--beam", type=int, default=200)
    p.add_argument("--topk", type=int, default=200)
    p.add_argument("--post-processor", default="l3-hinge")
    p.add_argument("--label2vec", type=int, default=1)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    params = json.load(open(args.template))
    tp, pp = params["train_params"], params["pred_params"]
    info = json.load(open(os.path.join(args.data, "data_info.json")))
    n_train, nr_labels = info["docs_trn"], info["nodes"]

    for key in ("preliminary_indexer_params", "refined_indexer_params"):
        tp[key]["seed"] = args.seed
    if args.tree == "taxonomy":
        matcher_sizes = info["taxonomy_tree_level_sizes"]
        ranker_sizes = matcher_sizes
        tp["fix_clustering"] = True
        tp["is_label2vec"] = False
        tp["label2vec_dir"] = ""
    else:
        matcher_sizes = tree_depth(nr_labels, tp["preliminary_indexer_params"])
        ranker_sizes = tree_depth(nr_labels, tp["refined_indexer_params"])
        tp["fix_clustering"] = False
        tp["is_label2vec"] = bool(args.label2vec)
        tp["label2vec_dir"] = os.path.join(args.data, "label_embed.npy") if args.label2vec else ""
    L, R = len(matcher_sizes), len(ranker_sizes)

    tmpl_train, tmpl_pred = tp["matcher_params_chain"], pp["matcher_params_chain"]
    paper_steps = [m["max_steps"] for m in tmpl_train]
    steps, save, cap = step_budget(paper_steps, tmpl_train[0]["batch_size"], n_train, args.batch_size, L,
                                   args.max_epochs, args.total_steps, args.evals_per_level)
    train_chain, pred_chain = [], []
    for i in range(L):
        src = 2 if i == L - 1 else (0 if i == 0 else 1)  # single-level tree: only the last-level settings
        m = copy.deepcopy(tmpl_train[src])
        m.update(model_shortcut=args.encoder, batch_size=args.batch_size, batch_gen_workers=args.workers,
                 max_steps=steps[i], save_steps=save[i], logging_steps=min(50, save[i]),
                 max_no_improve_cnt=args.patience)
        train_chain.append(m)
        q = copy.deepcopy(tmpl_pred[src])
        q["truncate_length"] = args.max_len
        pred_chain.append(q)
    tp["matcher_params_chain"], pp["matcher_params_chain"] = train_chain, pred_chain

    hlm = tp["ranker_params"]["hlm_args"]
    hlm["neg_mining_chain"] = ["tfn"] * (R - 1) + ["tfn+man"]
    hlm["model_chain"] = [copy.deepcopy(hlm["model_chain"][0]) for _ in range(R)]
    pp["ranker_params"]["hlm_args"]["model_chain"] = (
        [{"__meta__": {"class_fullname": "pecos.xmc.base###MLModel.PredParams"},
          "only_topk": args.beam, "post_processor": "l3-hinge"} for _ in range(R - 1)]
        + [{"__meta__": {"class_fullname": "pecos.xmc.base###MLModel.PredParams"},
            "only_topk": args.topk, "post_processor": args.post_processor}])

    json.dump(params, open(args.out, "w"), indent=1)
    m0 = train_chain[-1]
    hparams = {
        "tree": args.tree, "matcher_tree_level_sizes": matcher_sizes,
        "ranker_tree_level_sizes": ranker_sizes if args.tree == "taxonomy" else "refined k-means tree, expected " + str(ranker_sizes),
        "encoder": args.encoder, "max_length": args.max_len, "batch_size": args.batch_size,
        "steps_per_level": steps, "validation_interval_steps": save, "total_steps": sum(steps),
        "passes_over_train": round(sum(steps) * args.batch_size / n_train, 3),
        "max_passes_allowed": args.max_epochs, "patience": args.patience,
        "learning_rate": m0["learning_rate"], "lr_emb": m0["lr_emb"], "weight_decay": m0["weight_decay"],
        "loss_function": m0["loss_function"], "negative_sampling": m0["negative_sampling"],
        "matcher_only_topk": pred_chain[-1]["only_topk"], "match_loss_last_level": m0["match_loss"],
        "tau": m0["tau"], "label2vec": tp["is_label2vec"], "fix_clustering": tp["fix_clustering"],
        "ranker_neg_mining": hlm["neg_mining_chain"], "ranker_beam": args.beam, "topk": args.topk,
        "post_processor": args.post_processor, "seed": args.seed,
    }
    json.dump(hparams, open(os.path.join(os.path.dirname(args.out), "hparams.json"), "w"), indent=2)
    print("make_params:", json.dumps(hparams))


if __name__ == "__main__":
    main()
