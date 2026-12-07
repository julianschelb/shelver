"""Train HILL (Zhu et al., NAACL 2024) on a processed benchmark dataset and write node scores.

The model (model.contrast.StructureContrast with the HRLEncoder over the coding tree), the coding-tree
construction, the optimizers (model.optim.Adam, ScheduledOptim) and the configuration (config/hill.json,
utils.Configure) are the original code in third_party/hill (on PYTHONPATH). This script replaces only what is
dataset-specific or tied to fairseq in train.py:

- data: documents are tokenized with the encoder's tokenizer (truncation to 512 tokens, as data_wos.py does with
  tokenizer.encode(..., truncation=True)); labels are multi-hot over all nodes of taxonomy.tsv (file order); the
  label hierarchy file slot.pt (parent index -> set of child indices; level-1 nodes have no parent, as for WOS in
  data_wos.py) is written from taxonomy.tsv into <out_dir>/work/hmc/, where the model reads it. Batches are padded
  to their longest document, as in BertDataset.collate_fn of train.py.
- the training step is the one of train.py run_train (dual optimizer: BERT parameters with Adam + ScheduledOptim
  warmup, all other parameters with Adam at --learning_rate; loss = BCE + lamda * NT-Xent between the BERT [CLS]
  and the coding-tree representation; logits from the BERT [CLS] as with the default hrl_output=bert).
- selection and stopping: after every epoch the sigmoid outputs on the dev set give the benchmark's dev hF1 with
  the threshold tuned on the dev set (hmc/devscore.py); the epoch with the best value is kept (train.py keeps the
  best dev micro-F1 / macro-F1 at 0.5 and stops after config.train.early_stop = 10 epochs without improvement).
  Early stopping after --patience epochs without a new best value; epochs up to the end of the BERT learning-rate
  warmup do not count. The micro-/macro-F1 at 0.5 of eval.py are logged per epoch.
- mixed precision (--amp bf16): only the BERT encoder runs under bf16 autocast and returns float32 hidden states;
  the structure encoder, losses and optimizers stay in float32 (torch_scatter has no bf16 kernels in this version).
- predictions: sigmoid of the logits of the best epoch for every dev and test document, top --topk nodes.

Learning-rate schedule: as in the original, ScheduledOptim raises the BERT learning rate linearly over
config.train.warmup_steps (2000) steps and then keeps it constant (its "decay_factor" uses n_warmup_steps, not
n_steps, so there is no decay); the structure encoder learning rate is constant. The epoch cap therefore does not
change the schedule.
"""
import argparse
import csv
import gzip
import json
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

import utils  # third_party/hill
from model.contrast import StructureContrast
from model.optim import Adam, ScheduledOptim

from hmc.devscore import DevScorer  # project root on PYTHONPATH (run.sh)


def read_taxonomy(path):
    with open(path, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    nodes = [r["node"] for r in rows]
    index = {n: i for i, n in enumerate(nodes)}
    assert len(index) == len(nodes), "duplicate nodes in taxonomy.tsv"
    slot = defaultdict(set)  # parent index -> child indices, as slot.pt of data_wos.py
    for r in rows:
        if r["parent"] != "ROOT":
            slot[index[r["parent"]]].add(index[r["node"]])
    return nodes, index, slot


def read_split(path):
    ids, texts, labels = [], [], []
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                ids.append(str(d["id"]))
                texts.append(d["text"])
                labels.append(d["labels"])
    return ids, texts, labels


class TokenDataset(Dataset):
    """Same items as BertDataset of train.py (token ids cut to max_token, multi-hot label vector)."""

    def __init__(self, token_ids, label_lists, index, n_labels, max_token, pad_idx):
        self.data = [torch.tensor(t[:max_token], dtype=torch.long) for t in token_ids]
        self.labels = []
        unknown = 0
        for labels in label_lists:
            y = torch.zeros(n_labels, dtype=torch.long)
            for n in labels:
                if n in index:
                    y[index[n]] = 1
                else:
                    unknown += 1
            self.labels.append(y)
        if unknown:
            print(f"WARNING: {unknown} label mentions are not in the taxonomy", flush=True)
        self.max_token = max_token
        self.pad_idx = pad_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return {"data": self.data[item], "label": self.labels[item], "idx": item}

    def collate_fn(self, batch):  # BertDataset.collate_fn of train.py: pad to the longest document of the batch
        label = torch.stack([b["label"] for b in batch], dim=0)
        max_token = min(max(len(b["data"]) for b in batch), self.max_token)
        data = torch.full([len(batch), max_token], self.pad_idx, dtype=batch[0]["data"].dtype)
        for i, b in enumerate(batch):
            data[i][:len(b["data"])] = b["data"]
        return data, label, [b["idx"] for b in batch]


DUP_2D_MIN_LABELS = 8000   # --dup_2d auto: label spaces above this size use the 2-D label transform


def use_2d_label_transform(model):
    """Memory fix for large label spaces; the model and its parameters are unchanged.

    BertAndGraphModel.batch_duplicate applies trans_dup, two Linear(num_labels, num_labels) layers, to a transposed
    (non-contiguous) tensor of shape batch x hidden x labels. In the backward pass PyTorch 1.13 then builds a
    batch x labels x labels intermediate (18.2 GiB for the 14,263 PubMed nodes at batch 24) before it reduces it to
    the labels x labels weight gradient, which does not fit on a 46 GB GPU next to the rest of the model. The same
    layers on the tensor reshaped to (batch * hidden) x labels give bit-identical outputs and the same gradients up
    to float rounding (relative difference 1e-6 in a test), with a labels x labels intermediate only."""
    def batch_duplicate(text_embeds, repeats=None):
        b, n = text_embeds.shape[0], model.num_labels
        x = torch.repeat_interleave(text_embeds.unsqueeze(1), repeats=n, dim=1)
        x = torch.transpose(model.trans_proj(x), -1, -2)                 # batch x hidden x labels
        h = x.shape[1]
        x = model.trans_dup(x.reshape(b * h, n)).reshape(b, h, n)
        return torch.transpose(x, -1, -2)                                # batch x labels x hidden
    model.batch_duplicate = batch_duplicate


def add_bert_autocast(model, dtype):
    """BERT forward under autocast; float32 hidden states for everything after it."""
    forward = model.bert.forward

    def amp_forward(*a, **kw):
        with torch.autocast(device_type="cuda", dtype=dtype):
            out = forward(*a, **kw)
        out["last_hidden_state"] = out["last_hidden_state"].float()
        return out

    model.bert.forward = amp_forward


def f1_at_half(probs, gold):
    """micro-F1 and macro-F1 over all labels at threshold 0.5 (as eval.py: '> threshold', F1 0 if undefined)."""
    pred = probs > 0.5
    tp = (pred & gold).sum(0).astype(np.float64)
    npred = pred.sum(0).astype(np.float64)
    ngold = gold.sum(0).astype(np.float64)
    p = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
    r = np.divide(tp, ngold, out=np.zeros_like(tp), where=ngold > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    P = tp.sum() / npred.sum() if npred.sum() else 0.0
    R = tp.sum() / ngold.sum() if ngold.sum() else 0.0
    micro = 2 * P * R / (P + R) if P + R else 0.0
    return float(micro), float(f.mean())


@torch.no_grad()
def predict(model, loader, device, pad_id):
    model.eval()
    out = []
    for data, label, idx in loader:
        data = data.to(device)
        padding_mask = data != pad_id
        output = model(data, padding_mask, return_dict=True)
        out.append(torch.sigmoid(output["logits"].float()))
    return torch.cat(out)


def write_predictions(probs, ids, nodes, path, topk):
    k = min(topk, len(nodes))
    scores, cols = probs.topk(k, dim=1)
    scores, cols = scores.cpu().numpy(), cols.cpu().numpy()
    with gzip.open(path, "wt", encoding="utf8") as f:
        for i, (rs, rc) in enumerate(zip(scores, cols)):
            pairs = [[nodes[c], round(float(s), 6)] for s, c in zip(rs, rc)]
            f.write(json.dumps({"id": ids[i], "scores": pairs}, ensure_ascii=False) + "\n")
    print(f"wrote {len(ids)} documents to {path} (top {k} of {len(nodes)} nodes, "
          f"scores {float(scores.min()):.4f}..{float(scores.max()):.4f})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--taxonomy", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--code_dir", required=True)
    p.add_argument("--model_name", default="bert-base-uncased")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--amp", default="bf16", choices=["bf16", "off"])
    p.add_argument("--topk", type=int, default=200)
    # HILL hyperparameters: README example for WOS (python train.py -d wos -mn hill -s 0 -b 24 -lr 1e-3 -k 3
    # -l 1e-3 -hd 768 -tp sum) and paper section 4 (WOS: batch 24, structure-encoder lr 1e-3, lambda 0.001, K 3,
    # sum pooling, hidden size 768); the rest are the defaults of arg_parser.py and config/hill.json
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--learning_rate", type=float, default=1e-3, help="lr of all non-BERT parameters")
    p.add_argument("--bert_lr", type=float, default=None, help="default: config/hill.json train.bert_lr (3e-5)")
    p.add_argument("--warmup_steps", type=int, default=None, help="default: config/hill.json train.warmup_steps (2000)")
    p.add_argument("--lamda", type=float, default=1e-3)
    p.add_argument("--tree_depth", type=int, default=3)
    p.add_argument("--hidden_dim", type=int, default=768)
    p.add_argument("--hidden_dropout", type=float, default=0.5)
    p.add_argument("--tree_pooling_type", default="sum", choices=["root", "sum", "avg", "max"])
    p.add_argument("--hrl_output", default="bert", choices=["bert", "tree", "residual", "concat"])
    p.add_argument("--dup_2d", default="auto", choices=["auto", "on", "off"],
                   help="2-D label transform (use_2d_label_transform); auto = on above DUP_2D_MIN_LABELS labels")
    # inference timing only (hmc/methods/hill/timing.sh, docs/TIMING.md); the defaults keep the normal run unchanged
    p.add_argument("--max_steps", type=int, default=int(os.environ.get("HILL_MAX_STEPS", "0") or 0),
                   help="stop each epoch after N optimizer steps (0 = full epochs)")
    p.add_argument("--save_model", default=os.environ.get("HILL_SAVE_MODEL", ""),
                   help="also keep the best state_dict at this path (+ the arguments as <path>.json)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # shelver: CPU fallback
    work = os.path.join(args.out_dir, "work")
    ckpt_dir = os.path.join(args.out_dir, "ckpt")
    os.makedirs(os.path.join(work, "hmc"), exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    nodes, index, slot = read_taxonomy(args.taxonomy)
    torch.save(slot, os.path.join(work, "hmc", "slot.pt"))
    n_labels = len(nodes)
    config = make_config(args, work, ckpt_dir)
    config.device_setting.device = device.type  # shelver: read by the structure encoder
    run(args, config, device, work, ckpt_dir, nodes, index, n_labels)


def make_config(args, work, ckpt_dir):
    """configuration as in train.py: config/hill.json updated with the command-line arguments (vars(args)).
    Also used by timing.py to rebuild the model from a saved checkpoint."""
    config = utils.Configure(config_json_file=os.path.join(args.code_dir, "config", "hill.json"))
    if args.bert_lr is not None:
        config.train.bert_lr = args.bert_lr
    if args.warmup_steps is not None:
        config.train.warmup_steps = args.warmup_steps
    hill_args = {
        "dataset": "hmc", "model_name": "hill", "name": "hmc", "seed": args.seed, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "l2_rate": 0.01, "lamda": args.lamda, "freeze": False, "wandb": False,
        "tree_depth": args.tree_depth, "hidden_dim": args.hidden_dim, "hidden_dropout": args.hidden_dropout,
        "tree_pooling_type": args.tree_pooling_type, "hrl_output": args.hrl_output, "graph_conv": "GIN",
        "graph_pooling_type": "sum", "conv_layers": 3, "graph_output": "graph", "residual": False, "graph": True,
        "contrast_loss": True, "cls_loss": True, "multi_label": True, "data_dir": work, "ckpt_dir": ckpt_dir,
        "cfg_dir": os.path.join(args.code_dir, "config"), "begin_time": "",
        # read by BertAndGraphModel.__init__ but set nowhere in the released code (neither hill.json nor
        # arg_parser.py; the label-attention branch uses FusionLayer1, which is not defined): False = the branch
        # the released model can run
        "label": False,
    }
    config.update(hill_args)
    return config


def tokenize(tokenizer, texts, max_length):
    return tokenizer([t.strip() for t in texts], truncation=True, max_length=max_length)["input_ids"]


def run(args, config, device, work, ckpt_dir, nodes, index, n_labels):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    pad_id = tokenizer.pad_token_id
    splits = {}
    for name, path in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        ids, texts, labels = read_split(path)
        t0 = time.time()
        tok = tokenize(tokenizer, texts, args.max_length)
        lens = [len(t) for t in tok]
        splits[name] = (ids, labels, TokenDataset(tok, labels, index, n_labels, args.max_length, pad_id))
        print(f"{name}: {len(ids)} documents from {path}; tokens mean {np.mean(lens):.0f}, "
              f"{np.mean(np.array(lens) >= args.max_length):.1%} truncated; {time.time() - t0:.0f}s", flush=True)

    utils.seed_torch(args.seed)
    model = StructureContrast.from_pretrained(args.model_name, num_labels=n_labels, local_config=config)
    params = sum(t.numel() for t in model.parameters())
    bert_params = sum(t.numel() for n, t in model.named_parameters() if "bert" in n)
    print(f"model: {params} parameters ({bert_params} BERT); coding tree depth {args.tree_depth}, "
          f"tree node sizes {model.tree.treeNodeSize.tolist()[0]}; {n_labels} labels", flush=True)
    model.to(device)
    dup_2d = args.dup_2d == "on" or (args.dup_2d == "auto" and n_labels > DUP_2D_MIN_LABELS)
    if dup_2d:
        use_2d_label_transform(model)
        print("label transform (trans_dup) on the 2-D reshaped tensor: same outputs, less memory in backward",
              flush=True)
    if args.amp == "bf16" and device.type == "cuda":  # shelver: no autocast on the CPU
        add_bert_autocast(model, torch.bfloat16)

    train_set = splits["train"][2]
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=train_set.collate_fn,
                              pin_memory=True)
    dev_loader = DataLoader(splits["dev"][2], batch_size=args.batch_size, shuffle=False,
                            collate_fn=train_set.collate_fn, pin_memory=True)
    test_loader = DataLoader(splits["test"][2], batch_size=args.batch_size, shuffle=False,
                             collate_fn=train_set.collate_fn, pin_memory=True)

    # dual optimizer of run_train
    bert_param = [t for n, t in model.named_parameters() if "bert" in n]
    hill_param = [t for n, t in model.named_parameters() if "bert" not in n]
    if config.train.warmup:
        bert_optimizer = ScheduledOptim(Adam(bert_param, lr=config.train.bert_lr), config.train.bert_lr,
                                        n_warmup_steps=config.train.warmup_steps)
        warmup_steps = config.train.warmup_steps
    else:
        bert_optimizer = Adam(bert_param, lr=config.train.bert_lr)
        warmup_steps = 0
    hill_optimizer = Adam(hill_param, lr=config.learning_rate)

    steps_per_epoch = len(train_loader)
    warmup_end_epoch = -(-warmup_steps // steps_per_epoch)  # ceil: 1-based epoch in which the warmup ends
    print(f"settings: amp={args.amp} batch={args.batch_size} bert_lr={config.train.bert_lr} "
          f"lr={config.learning_rate} lamda={args.lamda} warmup_steps={warmup_steps} ({warmup_steps / steps_per_epoch:.2f} "
          f"epochs of {steps_per_epoch} steps) max_epochs={args.num_epochs} patience={args.patience} "
          f"(counts from epoch {warmup_end_epoch + 1})", flush=True)

    dev_ids, dev_labels, _ = splits["dev"]
    scorer = DevScorer(args.taxonomy, nodes, gold=dev_labels, device=device)
    dev_gold = torch.stack(splits["dev"][2].labels).numpy().astype(bool)

    epochs, best, wait, stop_epoch = [], -1.0, 0, None
    best_path = os.path.join(ckpt_dir, "best.pt")
    t_train = time.time()
    log_every = max(1, min(200, steps_per_epoch // 5))
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        torch.cuda.synchronize()
        t0 = time.time()
        loss_sum = 0.0
        for step, (data, label, idx) in enumerate(train_loader, 1):
            if args.max_steps and step > args.max_steps:  # timing runs only (default 0: full epochs)
                break
            data, label = data.to(device, non_blocking=True), label.to(device, non_blocking=True)
            padding_mask = data != pad_id
            output = model(data, padding_mask, labels=label, return_dict=True)
            loss_sum += output["loss"].item()
            bert_optimizer.zero_grad()
            hill_optimizer.zero_grad()
            output["loss"].backward()
            bert_optimizer.step()
            hill_optimizer.step()
            if step % log_every == 0:
                bert_lr_now = bert_optimizer.lr if isinstance(bert_optimizer, ScheduledOptim) else config.train.bert_lr
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {loss_sum / step:.5f} "
                      f"bert_lr {bert_lr_now:.2e} {(time.time() - t0) / step:.3f}s/step", flush=True)
        torch.cuda.synchronize()
        train_seconds = time.time() - t0
        steps_done = min(steps_per_epoch, args.max_steps) if args.max_steps else steps_per_epoch

        t1 = time.time()
        probs = predict(model, dev_loader, device, pad_id)
        hf1, thr = scorer(probs)
        micro, macro = f1_at_half(probs.cpu().numpy(), dev_gold)
        dev_seconds = time.time() - t1
        rec = {"epoch": epoch, "train_seconds": round(train_seconds, 1), "seconds_per_step": round(train_seconds / steps_done, 4),
               "train_loss": round(loss_sum / steps_done, 6), "dev_seconds": round(dev_seconds, 1),
               "dev_hf1": hf1, "dev_threshold": thr, "dev_micro_f1_at_0.5": round(micro, 5),
               "dev_macro_f1_at_0.5": round(macro, 5)}
        if hf1 > best:
            best, wait = hf1, 0
            torch.save(model.state_dict(), best_path)
            rec["new_best"] = True
        elif epoch > warmup_end_epoch:  # epochs up to the end of the warmup do not count towards the patience
            wait += 1
        rec["patience_count"] = wait
        epochs.append(rec)
        print("epoch record: " + json.dumps(rec), flush=True)
        if args.patience > 0 and wait >= args.patience:
            stop_epoch = epoch
            print(f"early stopping after epoch {epoch}", flush=True)
            break
    train_total = time.time() - t_train

    best_epoch = max(epochs, key=lambda e: e["dev_hf1"])["epoch"]  # first maximum = the saved checkpoint
    model.load_state_dict(torch.load(best_path, map_location=device))
    t2 = time.time()
    dev_probs = predict(model, dev_loader, device, pad_id)
    hf1_check, _ = scorer(dev_probs)
    print(f"best epoch {best_epoch}: dev hF1 {best:.5f} (recomputed {hf1_check:.5f})", flush=True)
    write_predictions(dev_probs, dev_ids, nodes, os.path.join(args.out_dir, "predictions_dev.jsonl.gz"), args.topk)
    test_probs = predict(model, test_loader, device, pad_id)
    write_predictions(test_probs, splits["test"][0], nodes, os.path.join(args.out_dir, "predictions.jsonl.gz"), args.topk)
    predict_seconds = time.time() - t2
    if args.save_model:  # timing runs only: keep the selected weights and the arguments to rebuild the model
        shutil.copy(best_path, args.save_model)
        with open(os.path.splitext(args.save_model)[0] + ".json", "w") as f:
            json.dump({"args": vars(args), "best_epoch": best_epoch, "steps_per_epoch": steps_done,
                       "epochs_run": len(epochs), "train_seconds": round(sum(e["train_seconds"] for e in epochs), 1)}, f)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)

    sps = [e["seconds_per_step"] for e in epochs]
    hyper = {"batch_size": args.batch_size, "bert_lr": config.train.bert_lr, "learning_rate": config.learning_rate,
             "lamda": args.lamda, "tree_depth": args.tree_depth, "hidden_dim": args.hidden_dim,
             "hidden_dropout": args.hidden_dropout, "tree_pooling_type": args.tree_pooling_type,
             "label_transform_2d": dup_2d,
             "hrl_output": args.hrl_output, "warmup": bool(config.train.warmup), "warmup_steps": warmup_steps,
             "lr_schedule": "BERT: linear warmup then constant (ScheduledOptim); structure encoder: constant",
             "optimizer": "model.optim.Adam (weight decay 0) for BERT and for the other parameters",
             "tau": config.contrast.tau, "proj_dim": config.contrast.proj_dim,
             "structure_output_dim": config.structure_encoder.output_dim,
             "trans_dp": config.structure_encoder.trans_dp, "link_input": config.structure_encoder.link_input,
             "drop_root": config.structure_encoder.drop_root, "contrast_loss": True, "cls_loss": True,
             "multi_label": True, "encoder": args.model_name, "max_length": args.max_length,
             "patience": args.patience, "amp": args.amp, "dynamic_padding": "pad to longest in batch (original collate_fn)"}
    info = {
        "params": params, "bert_params": bert_params, "epochs_run": len(epochs), "best_epoch": best_epoch,
        "max_epochs": args.num_epochs, "selection_metric": "dev_hF1_tuned", "best_dev_hf1": best,
        "dev_hf1_per_epoch": [e["dev_hf1"] for e in epochs],
        "dev_threshold_per_epoch": [e["dev_threshold"] for e in epochs],
        "dev_micro_f1_at_0.5_per_epoch": [e["dev_micro_f1_at_0.5"] for e in epochs],
        "dev_macro_f1_at_0.5_per_epoch": [e["dev_macro_f1_at_0.5"] for e in epochs],
        "epochs": epochs, "early_stopped": stop_epoch is not None, "early_stop_epoch": stop_epoch,
        "steps_per_epoch": steps_per_epoch, "warmup_epochs": warmup_steps / steps_per_epoch,
        "patience_counts_from_epoch": warmup_end_epoch + 1,
        "seconds_per_step_mean": round(float(np.mean(sps)), 4),
        "train_seconds_incl_dev_eval": round(train_total, 1), "predict_seconds": round(predict_seconds, 1),
        "torch_peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "torch_peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
        "nodes": n_labels, "coding_tree_node_sizes": model.tree.treeNodeSize.tolist()[0],
        "hyperparameters": hyper,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__,
                     "torch_geometric": __import__("torch_geometric").__version__,
                     "torch_scatter": __import__("torch_scatter").__version__,
                     "torch_sparse": __import__("torch_sparse").__version__},
    }
    with open(os.path.join(args.out_dir, "adapter_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
