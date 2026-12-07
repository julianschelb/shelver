"""Train UniDEC (Kharbanda et al., WWW 2025) on a processed benchmark dataset and write node scores.

Uses from the original code (third_party/unidec at the pinned commit, patched, see README.md):
  models/unidec.py   UniDEC model: shared encoder, dual-encoder head, classifier head, losses (forward)
  models/losses.py   supcon / decoupled-supcon / balanced-supcon / bce
  data/datasets.py   QCDataset (pick-some-labels batches with hard negatives), MySampler, BatchSampler, DocDataset
  dense_clustering.py cluster_dense_embs (binary k-means tree over document embeddings = in-batch clustering)
The upstream entry point (main.py with a Hydra config) and trainer.py do not run at the pinned commit (the
config is nested while the code reads flat fields, main.py never imports the model class, trainer.py uses
`nn` without importing it, data/__init__.py imports names that do not exist). The epoch loop below follows
trainer.Runner (fit_one_epoch, update_clustered_batches, create_hard_negatives) for one GPU; differences
are listed in README.md.

Scores: see `node_scores` and README.md ("Scores").
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import types

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from hmc.devscore import DevScorer  # project root on PYTHONPATH (run.sh)


def import_unidec(src):
    """Import the UniDEC modules without running models/__init__.py (imports the LLM variant: peft,
    bitsandbytes) and data/__init__.py (imports names that do not exist at the pinned commit). The packages
    are registered as empty namespace modules, so `from models.losses import ...` inside unidec.py works.
    Registering 'data' also keeps Python from picking up the project's data/ folder."""
    src = os.path.abspath(src)
    if src not in sys.path:
        sys.path.insert(0, src)
    for pkg in ("models", "data"):
        mod = sys.modules.get(pkg)
        if mod is None or list(getattr(mod, "__path__", [])) != [os.path.join(src, pkg)]:
            mod = types.ModuleType(pkg)
            mod.__path__ = [os.path.join(src, pkg)]
            sys.modules[pkg] = mod
    import importlib
    unidec = importlib.import_module("models.unidec")
    datasets = importlib.import_module("data.datasets")
    dense_clustering = importlib.import_module("dense_clustering")
    return {"UniDEC": unidec.UniDEC, "QCDataset": datasets.QCDataset, "DocDataset": datasets.DocDataset,
            "MySampler": datasets.MySampler, "BatchSampler": datasets.BatchSampler,
            "cluster_dense_embs": dense_clustering.cluster_dense_embs}


# ----------------------------------------------------------------------------------------------- data
def read_taxonomy(path):
    """Node IDs in file order and the label text of every node: names along the path from the top level,
    joined by ' > ' (e.g. 'Fiction > Fantasy > Epic Fantasy')."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    nodes = [r[col["node"]] for r in rows]
    parent = {r[col["node"]]: r[col["parent"]] for r in rows}
    name = {r[col["node"]]: (r[col["name"]].strip() if len(r) > col["name"] else "") or r[col["node"]] for r in rows}
    texts = []
    for n in nodes:
        path, m = [], n
        while m != "ROOT" and m in parent:
            path.append(name[m])
            m = parent[m]
        texts.append(" > ".join(reversed(path)))
    return nodes, texts


def read_split(path):
    ids, texts, labels = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                ids.append(str(d["id"]))
                texts.append(d["text"])
                labels.append(d["labels"])
    return ids, texts, labels


def label_matrix(label_lists, index):
    rows, cols, unknown = [], [], 0
    for i, labs in enumerate(label_lists):
        for lab in set(labs):
            j = index.get(lab)
            if j is None:
                unknown += 1
            else:
                rows.append(i)
                cols.append(j)
    Y = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(label_lists), len(index)))
    Y.sort_indices()
    return Y, unknown


def tokenize(tokenizer, texts, max_length, batch=2048):
    """Pads to the longest text of the split (at most max_length); batches are trimmed again in collate."""
    ids, masks = [], []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i + batch], truncation=True, max_length=max_length, padding="max_length")
        ids.append(np.asarray(enc["input_ids"], dtype=np.int64))
        masks.append(np.asarray(enc["attention_mask"], dtype=np.int64))
    ids, masks = np.concatenate(ids), np.concatenate(masks)
    lengths = masks.sum(1)
    longest = max(1, int(lengths.max()))
    stats = {"max_length": max_length, "truncated": int((lengths >= max_length).sum()),
             "mean_tokens": round(float(lengths.mean()), 1), "longest": longest}
    return {"input_ids": torch.from_numpy(ids[:, :longest].copy()),
            "attention_mask": torch.from_numpy(masks[:, :longest].copy())}, stats


def trim(x):
    """Dynamic padding: cut a right-padded batch to its longest sequence (mean pooling over the attention
    mask gives the same embedding)."""
    longest = max(1, int(x["attention_mask"].sum(1).max()))
    return {"input_ids": x["input_ids"][:, :longest].contiguous(),
            "attention_mask": x["attention_mask"][:, :longest].contiguous()}


def trimmed(collate):
    def wrapped(batch):
        out = collate(batch)
        out["docs"] = trim(out["docs"])
        if "lbls" in out:
            out["lbls"] = trim(out["lbls"])
        return out
    return wrapped


# ----------------------------------------------------------------------------------------------- model use
def autocast(amp):
    # shelver: no autocast on the CPU
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(amp == "bf16" and torch.cuda.is_available()))


@torch.no_grad()
def embeddings(model, loader, amp, is_doc):
    """UniDEC.get_dataset_embeddings under bf16 autocast: DE embeddings (normalised), and for documents the
    normalised classifier embeddings."""
    with autocast(amp):
        return model.get_dataset_embeddings(loader, is_doc=is_doc, tqdm_disable=True)


def node_scores(doc_de, doc_clf, lbl_de, model):
    """Exact inner products of UniDEC's inference (upstream: FAISS GpuIndexFlatIP, also exact):
         de   = <N(Phi_D(x)), N(Phi_D(z_l))>          cosine of the dual-encoder embeddings
         clf  = <N(Phi_C(x)), N(Psi_l)>               cosine with the classifier weight of label l
         comb = de + clf                              concatenated embeddings (the paper's UniDEC inference)
       Written to the files (fixed map for all documents, no per-document normalisation):
         comb -> clip((de + clf) / 2, 0, 1), de -> clip(de, 0, 1), clf -> clip(clf, 0, 1)."""
    lbl_clf = F.normalize(model.ext_classif_embed.weight[:-1].detach().float())
    de = doc_de.float() @ lbl_de.float().T
    clf = doc_clf.float() @ lbl_clf.T
    return {"comb": ((de + clf) / 2).clamp_(0, 1), "de": de.clamp_(0, 1), "clf": clf.clamp_(0, 1)}


def write_predictions(scores, ids, nodes, path, topk):
    k = min(topk, scores.shape[1])
    vals, cols = scores.topk(k, dim=1)
    vals, cols = vals.cpu().numpy(), cols.cpu().numpy()
    n_written = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for doc_id, row_v, row_c in zip(ids, vals, cols):
            pairs = [[nodes[c], round(float(v), 6)] for v, c in zip(row_v, row_c) if v > 0]
            n_written += len(pairs)
            f.write(json.dumps({"id": doc_id, "scores": pairs}, ensure_ascii=False) + "\n")
    return {"docs": len(ids), "avg_scores_per_doc": round(n_written / max(1, len(ids)), 1),
            "score_min": float(vals.min()), "score_max": float(vals.max())}


def model_params(args, n_labels, device):
    """The flat parameter namespace that UniDEC and QCDataset read (also used by timing.py)."""
    return types.SimpleNamespace(
        dataset=args.dataset, num_proc=1, device=device, num_labels=n_labels, shortlist_size=args.shortlist_size,
        DE_loss=args.de_loss, CLF_loss=args.clf_loss, add_bce_loss=bool(args.add_bce_loss),
        add_dual_loss=bool(args.dual_loss), add_dual_clf_loss=bool(args.dual_loss), hidden_dims=args.hidden_dims,
        contrastive_dims=args.contrastive_dims, temp=args.temp, lr=args.lr, encoder_name=args.encoder,
        num_negs=args.num_negs, model_dir=args.work_dir, num_pos=args.num_pos, label_pool_size=args.label_pool_size,
        cl_update=args.cl_update, fill_batch_gap=args.fill_batch_gap)


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--taxonomy", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--work_dir", required=True, help="memmaps of the batch order, hard negatives (deleted by run.sh)")
    p.add_argument("--src", required=True, help="third_party/unidec")
    p.add_argument("--dataset", required=True)
    p.add_argument("--encoder", default="bert-base-uncased")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--label_max_length", type=int, default=128)
    p.add_argument("--max_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    # UniDEC settings (defaults: original argparse of main.py at 21f5f9d / the paper, see README.md)
    p.add_argument("--batch_size", type=int, default=32, help="largest number of documents per batch")
    p.add_argument("--lr", type=float, default=1e-4, help="encoder lr; heads 2x, classifier 1e-3 (model code)")
    p.add_argument("--temp", type=float, default=18.0)
    p.add_argument("--loss_lambda", type=float, default=0.5)
    p.add_argument("--de_loss", default="decoupled-supcon")
    p.add_argument("--clf_loss", default="decoupled-supcon")
    p.add_argument("--add_bce_loss", type=int, default=1)
    p.add_argument("--dual_loss", type=int, default=1, help="label->document direction for both losses")
    p.add_argument("--hidden_dims", type=int, default=384)
    p.add_argument("--contrastive_dims", type=int, default=384)
    p.add_argument("--num_pos", type=int, default=3)
    p.add_argument("--num_negs", type=int, default=6)
    p.add_argument("--shortlist_size", type=int, default=100)
    p.add_argument("--label_pool_size", type=int, default=3000)
    p.add_argument("--fill_batch_gap", type=int, default=100)
    p.add_argument("--cl_start", type=int, default=2, help="first epoch after which batches are clustered")
    p.add_argument("--cl_update", type=int, default=2, help="epochs between re-clustering / hard-negative mining")
    p.add_argument("--warmup", default="auto", help="steps, or auto = 10%% of all planned steps")
    p.add_argument("--score", default="comb", choices=["comb", "de", "clf"])
    p.add_argument("--amp", default="bf16", choices=["bf16", "off"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--topk", type=int, default=200)
    p.add_argument("--max_steps", type=int, default=0, help="smoke tests only: stop each epoch after N steps")
    # inference timing only (hmc/methods/unidec/timing.sh, docs/TIMING.md); the default keeps the normal run unchanged
    p.add_argument("--save_model", default=os.environ.get("UNIDEC_SAVE_MODEL", ""),
                   help="also save the selected weights + arguments to this path (torch.save)")
    args = p.parse_args()

    t_start = time.time()
    torch.multiprocessing.set_sharing_strategy("file_system")  # as upstream main.py
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # shelver: CPU fallback
    os.makedirs(args.work_dir, exist_ok=True)
    U = import_unidec(args.src)
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    nodes, label_texts = read_taxonomy(args.taxonomy)
    index = {n: i for i, n in enumerate(nodes)}
    split = {}
    for name, path in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        split[name] = read_split(path)
    dropped = [i for i, labs in enumerate(split["train"][2]) if not labs]
    if dropped:  # QCDataset samples positives per document: documents without labels cannot be used
        keep = [i for i in range(len(split["train"][0])) if i not in set(dropped)]
        split["train"] = tuple([x[i] for i in keep] for x in split["train"])
    Y_train, unknown = label_matrix(split["train"][2], index)
    print(f"taxonomy: {len(nodes)} nodes; train {Y_train.shape[0]} docs ({len(dropped)} without labels dropped, "
          f"{unknown} unknown label mentions), dev {len(split['dev'][0])}, test {len(split['test'][0])}", flush=True)
    print(f"label text examples: {label_texts[:2]} ... {label_texts[-1]!r}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    tok, tok_stats = {}, {}
    for name in ("train", "dev", "test"):
        tok[name], tok_stats[name] = tokenize(tokenizer, split[name][1], args.max_length)
    tok["labels"], tok_stats["labels"] = tokenize(tokenizer, label_texts, args.label_max_length)
    print(f"tokens: {json.dumps(tok_stats)}", flush=True)

    n_train = Y_train.shape[0]
    # Upstream: tree_depth = floor(log2(N / batch_size)) -> 2^depth balanced clusters of N/2^depth documents,
    # i.e. between batch_size and 2*batch_size documents per batch. We take the ceiling so that batch_size is
    # the largest batch (between batch_size/2 and batch_size documents), which bounds the GPU memory.
    tree_depth = max(1, math.ceil(math.log2(n_train / args.batch_size)))
    params = model_params(args, len(nodes), device)

    train_ds = U["QCDataset"](tok["train"], tok["labels"], Y_train, params)
    order_f, bs_f = os.path.join(args.work_dir, "train_order.dat"), os.path.join(args.work_dir, "train_batch_size.dat")
    # initial batches as upstream main.py: clusters of random 64-d vectors (= random balanced partition)
    cluster_mat = U["cluster_dense_embs"](torch.rand(n_train, 64, device=device), device=device, tree_depth=tree_depth)
    cmat = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
    train_bs = np.memmap(bs_f, dtype=np.int32, mode="w+", shape=(cmat.shape[0],))
    train_bs[:] = [b.nnz for b in cmat]
    train_order = np.memmap(order_f, dtype=np.int32, mode="w+", shape=(n_train,))
    train_order[:] = cmat.indices
    train_order.flush(); train_bs.flush()
    train_dl = DataLoader(train_ds, num_workers=args.workers, collate_fn=trimmed(train_ds.collate_fn), pin_memory=True,
                          batch_sampler=U["BatchSampler"](U["MySampler"](train_ds, order_f), bs_f, False))
    infer_bs = 4 * args.batch_size  # as upstream (test/doc loaders)

    def doc_loader(t, bs):
        # Embedding passes visit the documents from the longest to the shortest so that dynamic padding cuts
        # most of the padding. Order does not matter for the result: get_dataset_embeddings writes every
        # embedding to its row via batch["indices"].
        ds = U["DocDataset"](t)
        by_length = np.argsort(-t["attention_mask"].sum(1).numpy(), kind="stable").tolist()
        return DataLoader(ds, batch_size=bs, sampler=by_length, num_workers=args.workers,
                          collate_fn=trimmed(ds.collate_fn), pin_memory=True)

    doc_dl = doc_loader(tok["train"], infer_bs)
    dev_dl, test_dl = doc_loader(tok["dev"], infer_bs), doc_loader(tok["test"], infer_bs)
    label_dl = doc_loader(tok["labels"], 1024)

    model = U["UniDEC"](params)
    model.to(device)
    n_params = sum(t.numel() for t in model.parameters())
    n_enc = sum(t.numel() for t in model.bert.parameters())
    print(f"model: {n_params} parameters ({n_enc} in the encoder {args.encoder}); encoder {model.bert}", flush=True)
    # upstream: transformers.AdamW over model.dense_grouped_params (eps 1e-6 is that class's default)
    optimizer = torch.optim.AdamW(model.dense_grouped_params, lr=args.lr, eps=1e-6)
    steps_per_epoch = len(train_dl)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps = steps_per_epoch * args.max_epochs
    warmup = int(round(0.1 * total_steps)) if args.warmup == "auto" else int(args.warmup)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    warmup_end_epoch = max(1, -(-warmup // steps_per_epoch))
    print(f"settings: batches of {int(train_bs.min())}-{int(train_bs.max())} docs (tree depth {tree_depth}), "
          f"{steps_per_epoch} steps/epoch, warmup {warmup} of {total_steps} steps (ends in epoch {warmup_end_epoch}), "
          f"clustering from epoch {args.cl_start} every {args.cl_update}, patience {args.patience}", flush=True)

    dev_gold = split["dev"][2]
    scorer = DevScorer(args.taxonomy, nodes, gold=dev_gold, device=device, top_k=args.topk)
    lam = args.loss_lambda

    def evaluate(loader):
        doc_de, doc_clf = embeddings(model, loader, args.amp, True)
        lbl_de = embeddings(model, label_dl, args.amp, False)
        return node_scores(doc_de, doc_clf, lbl_de, model), lbl_de

    epochs, best = [], {"value": -1.0, "epoch": None, "state": None}
    waits = warmup_waits = 0
    step_times = []
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        t0 = time.time()
        sums = {"cnst": 0.0, "clf": 0.0, "docs": 0, "labels_in_pool": 0, "negatives_in_pool": 0}
        n_steps = 0
        torch.cuda.synchronize()
        t_step = time.time()
        for step, batch in enumerate(train_dl):
            if args.max_steps and step >= args.max_steps:
                break
            optimizer.zero_grad()
            docs = {k: v.to(device, non_blocking=True) for k, v in batch["docs"].items()}
            lbls = {k: v.to(device, non_blocking=True) for k, v in batch["lbls"].items()}
            target = {"target_cnst": batch["target"]["target_cnst"].to(device, non_blocking=True),
                      "cnst_labels": batch["target"]["cnst_labels"]}
            with autocast(args.amp):
                loss_cnst, _, loss_clf, _, _ = model(docs=docs, lbls=lbls, target=target, step=step)
            loss = lam * loss_cnst.float() + (1 - lam) * loss_clf.float()  # trainer.Runner.fit_one_epoch
            loss.backward()
            optimizer.step()
            scheduler.step()
            sums["cnst"] += float(loss_cnst.detach()) * lam
            sums["clf"] += float(loss_clf.detach()) * (1 - lam)
            sums["docs"] += docs["input_ids"].shape[0]
            sums["labels_in_pool"] += lbls["input_ids"].shape[0]
            # labels of the pool that are positive for no document of the batch (= mined hard negatives)
            sums["negatives_in_pool"] += int((batch["target"]["target_cnst"].sum(0) == 0).sum())
            n_steps += 1
            torch.cuda.synchronize()
            now = time.time()
            if step >= 3:  # wall time per step incl. data loading; the first steps include worker start-up
                step_times.append(now - t_step)
            t_step = now
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {float(loss):.4f} "
                      f"docs {tuple(docs['input_ids'].shape)} labels {tuple(lbls['input_ids'].shape)} "
                      f"peak mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)
        torch.cuda.synchronize()
        t1 = time.time()
        scores, lbl_de = evaluate(dev_dl)
        dev = {}
        for kind, s in scores.items():
            hf1, thr = scorer(s)
            dev[kind] = {"hf1": round(hf1, 5), "threshold": thr, "precision": round(scorer.last["precision"], 5),
                         "recall": round(scorer.last["recall"], 5)}
        t2 = time.time()
        value = dev[args.score]["hf1"]
        rec = {"epoch": epoch, "steps": n_steps, "train_seconds": round(t1 - t0, 1),
               "seconds_per_step": round((t1 - t0) / max(1, n_steps), 4), "dev_eval_seconds": round(t2 - t1, 1),
               "loss_de": round(sums["cnst"] / max(1, n_steps), 4), "loss_clf": round(sums["clf"] / max(1, n_steps), 4),
               "docs_per_batch": round(sums["docs"] / max(1, n_steps), 1),
               "labels_per_batch": round(sums["labels_in_pool"] / max(1, n_steps), 1),
               "negatives_per_batch": round(sums["negatives_in_pool"] / max(1, n_steps), 1),
               "lr": [round(x, 7) for x in scheduler.get_last_lr()], "dev_hf1": value, "dev": dev}
        if value > best["value"]:
            best = {"value": value, "epoch": epoch,
                    "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}
            waits = warmup_waits = 0
        elif epoch <= warmup_end_epoch:
            warmup_waits += 1  # no early stopping during the warmup
        else:
            waits += 1
        rec["patience_count"] = waits
        stop = waits >= args.patience
        # batches for the next epoch (trainer.Runner.update_clustered_batches / create_hard_negatives)
        t3 = time.time()
        if epoch < args.max_epochs and not stop:
            if epoch >= args.cl_start:
                if (epoch - args.cl_start) % args.cl_update == 0:
                    doc_embs = embeddings(model, doc_dl, args.amp, False)
                    if args.num_negs > 0:
                        sim = doc_embs @ lbl_de.T  # exact search over the label DE embeddings (upstream FAISS flat IP)
                        hard = sim.topk(min(args.shortlist_size, sim.shape[1]), dim=1)[1].cpu().numpy().astype(np.int32)
                        np.save(os.path.join(args.work_dir, "hard_negatives.npy"), hard)
                        train_ds.reload_negatives()
                        del sim
                    cluster_mat = U["cluster_dense_embs"](doc_embs, doc_embs.device, tree_depth=tree_depth).tocsr()
                    del doc_embs
                    rec["reclustered"] = True
                cm = cluster_mat[np.random.permutation(cluster_mat.shape[0])]
                train_order[:] = cm.indices
                train_bs[:] = [b.nnz for b in cm]
            else:
                train_order[:] = np.random.permutation(n_train)
            train_order.flush(); train_bs.flush()
            torch.cuda.empty_cache()
        rec["batching_seconds"] = round(time.time() - t3, 1)
        epochs.append(rec)
        print(f"epoch record: {json.dumps(rec)}", flush=True)
        if stop:
            print(f"early stopping after epoch {epoch} (best epoch {best['epoch']})", flush=True)
            break
    train_seconds = time.time() - t_start
    peak_train = torch.cuda.max_memory_allocated() / 2 ** 20

    model.load_state_dict(best["state"])
    if args.save_model:  # timing runs only
        torch.save({"state": best["state"], "args": vars(args), "n_labels": len(nodes), "best_epoch": best["epoch"],
                    "epochs_run": len(epochs), "steps": sum(e["steps"] for e in epochs),
                    "train_seconds": round(sum(e["train_seconds"] for e in epochs), 1)}, args.save_model)
    t4 = time.time()
    pred_stats = {}
    for name, loader, fname in (("dev", dev_dl, "predictions_dev.jsonl.gz"), ("test", test_dl, "predictions.jsonl.gz")):
        scores, _ = evaluate(loader)
        if name == "dev":
            hf1, thr = scorer(scores[args.score])
            pred_stats["dev_hf1_check"] = {"hf1": hf1, "threshold": thr}
        pred_stats[name] = write_predictions(scores[args.score], split[name][0], nodes,
                                             os.path.join(args.out_dir, fname), args.topk)
    predict_seconds = time.time() - t4
    print(f"predictions: {json.dumps(pred_stats)}", flush=True)

    sps = [e["seconds_per_step"] for e in epochs]
    import sentence_transformers
    import transformers
    hyper = {k: v for k, v in vars(args).items()
             if k not in ("train", "dev", "test", "taxonomy", "out_dir", "work_dir", "src")}
    hyper.update({"tree_depth": tree_depth, "warmup_steps": warmup, "total_steps_planned": total_steps,
                  "steps_per_epoch": steps_per_epoch, "head_lr": 2 * args.lr, "classifier_lr": 1e-3,
                  "weight_decay": 0.05, "optimizer": "torch AdamW eps 1e-6", "schedule": "linear warmup + decay",
                  "ext_drop": 0.1, "pooling": "mean (SentenceTransformer)", "inference_batch_size": infer_bs})
    info = {
        "params": n_params, "encoder_params": n_enc, "encoder": args.encoder,
        "epochs_run": len(epochs), "best_epoch": best["epoch"], "max_epochs": args.max_epochs,
        "selection_metric": f"dev_hF1_tuned ({args.score} scores, hmc/devscore.py)",
        "early_stopped": len(epochs) < args.max_epochs, "patience": args.patience,
        "patience_counts_from_epoch": warmup_end_epoch + 1,
        "dev_hf1_per_epoch": [e["dev_hf1"] for e in epochs], "epochs": epochs,
        "hyperparameters": hyper,
        "score_mapping": {"comb": "clip((cos_DE + cos_CLF) / 2, 0, 1)", "de": "clip(cos_DE, 0, 1)",
                          "clf": "clip(cos_CLF, 0, 1)", "written": args.score,
                          "note": "cos_DE = <N(Phi_D(x)), N(Phi_D(label text))>, cos_CLF = <N(Phi_C(x)), N(Psi_l)>; "
                                  "fixed map, no per-document normalisation; nodes with score 0 are not listed"},
        "train_seconds_incl_dev_eval": round(train_seconds, 1), "predict_seconds": round(predict_seconds, 1),
        "seconds_per_step_mean": round(float(np.mean(sps)), 4) if sps else None,
        "seconds_per_step_median_excl_first3": round(float(np.median(step_times)), 4) if step_times else None,
        "torch_peak_gpu_mem_mb_train": round(peak_train, 1),
        "torch_peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "tokens": tok_stats, "train_docs_dropped_without_labels": len(dropped), "predictions": pred_stats,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__},
    }
    with open(os.path.join(args.out_dir, "adapter_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
