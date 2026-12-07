"""Train RADAr (Younes, Galke and Scherp, ECAI 2024) on a processed benchmark dataset and write node scores.

Original code: third_party/radar (on PYTHONPATH). Used unchanged: the model (model.RADAr: pre-trained encoder +
2-layer transformer decoder over label tokens, focal loss with label smoothing), the label tokenizer
(label_tokenizer.LabelTokenizer) and the training batch iterator (utils.batch_iter). main.py cannot be imported
(its last line `if __name__ == main():` runs main() on import), so its train() loop is re-implemented here
step by step (AdamW with separate encoder/decoder learning rates, gradient accumulation 2, gradient clipping 1,
ReduceLROnPlateau on the dev loss with patience 3 and factor 0.1, encoder freezing when the encoder lr falls
below 5e-7). Changes to the original procedure:
  - checkpoint selection and early stopping on dev hF1 with a tuned threshold (hmc/devscore.py) instead of the
    dev loss; patience --patience (benchmark: 3) instead of 10; epoch cap --num_epochs. RADAr has no
    learning-rate warmup, so the patience counts from epoch 1. The dev loss is still computed every epoch and
    drives ReduceLROnPlateau as in the original.
  - bf16 autocast (--amp), torch seeded with --seed (the original seeds only python and numpy).
  - the best weights are kept in CPU memory instead of a checkpoint file per improvement.

Targets (as data_preparation/organize_labels_level_wise.py + utils.read_corpus): the labels of a document are
grouped by level (level 1 first, within a level in taxonomy.tsv order; the original keeps the order of the
source file), each level followed by the separator <unk>; read_corpus then reverses the sequence, drops the
leading <unk> and appends <unk>. So the decoder generates the deepest level first and level 1 last:
    <s> L3 <unk> L2a L2b <unk> L1a L1b <unk> </s>      (reversed within a level as well)
Every node of taxonomy.tsv is a label token (vocabulary = 4 special tokens + all nodes). Decoding is greedy and
not constrained by the hierarchy (the original generate(): argmax per step, </s> repeated after the first </s>).

Scores (--score):
  generated (default): score(node) = softmax probability of the node's token at the decoding step where greedy
                       decoding generated it (maximum if generated more than once), counting only steps before
                       the first </s>; 0 for nodes that were not generated (they are left out of the files).
  stepmax:             score(node) = maximum over the decoding steps before and including the first </s> of the
                       softmax probability of the node's token (generated nodes keep the value above).
The final dev pass also reports the dev hF1 of the other score and of the other generation mask (adapter_info:
dev_variants), for information only.
"""
import argparse
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from transformers import AutoTokenizer

from utils import AttrDict, batch_iter, set_random_seeds  # third_party/radar
from model import RADAr
from label_tokenizer import LabelTokenizer

from hmc.devscore import DevScorer  # project root on PYTHONPATH (run.sh)

SPECIAL = ["<pad>", "<s>", "</s>", "<unk>"]  # ids 0..3 as in the original topics.json files


def read_taxonomy(path):
    nodes, parent, level = [], {}, {}
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            n = parts[col["node"]]
            assert n not in parent, f"duplicate node {n!r}"
            nodes.append(n)
            parent[n] = parts[col["parent"]]
            level[n] = int(parts[col["level"]])
    return nodes, parent, level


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


def target_sequence(doc_labels, order, level, token):
    """Label tokens of one document in RADAr's target order (see module docstring), without <s> and </s>."""
    known = sorted((n for n in set(doc_labels) if n in order), key=lambda n: order[n])
    by_level = {}
    for n in known:
        by_level.setdefault(level[n], []).append(token[n])
    organized = []
    for lv in sorted(by_level):  # organize_labels_level_wise.organize_labels
        organized += by_level[lv] + ["<unk>"]
    seq = organized[::-1][1:]  # utils.read_corpus(text_type="tgt")
    seq.append("<unk>")
    return seq


def autocast(enabled):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def generate_with_scores(model, enc, src_mask, cfg, mask_mode):
    """The original Decoder.generate() (greedy, </s> repeated after the first </s>, stop when all rows ended),
    additionally returning the probabilities. Returns tokens (N x steps), generated scores and stepmax scores
    (N x nodes, float32)."""
    dec = model.decoder
    n = enc.size(0)
    v = cfg.tgt_vocab_size
    tgt = torch.full((n, 1), cfg.tgt_bos, dtype=torch.long, device=enc.device)
    gen = torch.zeros(n, v, dtype=torch.float32, device=enc.device)
    stepmax = torch.zeros(n, v, dtype=torch.float32, device=enc.device)
    for _ in range(cfg.tgt_max_length):
        if mask_mode == "original":
            tgt_mask = dec.make_tgt_mask(tgt)  # all ones with pre_train_mask=True (original configs)
        else:
            t = tgt.size(1)
            tgt_mask = torch.tril(torch.ones((t, t), device=enc.device)).expand(n, 1, t, t)
        logits = dec(tgt, enc, src_mask, tgt_mask)
        logp = F.log_softmax(logits.float(), dim=2)[:, -1, :]
        top, pred = logp.max(dim=1)
        alive = tgt[:, -1] != cfg.tgt_eos  # rows that have not produced </s> yet
        pred[~alive] = cfg.tgt_eos
        p = top.exp() * alive
        gen.scatter_reduce_(1, pred.unsqueeze(1), p.unsqueeze(1), reduce="amax", include_self=True)
        stepmax = torch.maximum(stepmax, logp.exp() * alive.unsqueeze(1))
        tgt = torch.cat([tgt, pred.unsqueeze(1)], dim=1)
        if (pred == cfg.tgt_eos).all():
            break
    return tgt[:, 1:], gen[:, len(SPECIAL):], stepmax[:, len(SPECIAL):]


@torch.no_grad()
def evaluate(model, enc_tok, dec_tok, cfg, texts, seqs, amp, masks, check_original=False):
    """One pass over a split in file order (batches of cfg.batch_size; the encoder runs once per batch).
    seqs given: also the original validation loss (sum of the batch-mean losses / number of documents, as
    main.validate). masks: generation masks to decode with. Returns dict."""
    model.eval()
    n = len(texts)
    out = {m: {"generated": [], "stepmax": [], "n_generated": 0} for m in masks}
    loss_sum = 0.0
    check = None
    t_dec = 0.0
    for start in range(0, n, cfg.batch_size):
        x = texts[start:start + cfg.batch_size]
        ctx = enc_tok(x, padding=True, truncation=True, max_length=cfg.src_max_length, return_tensors="pt").to(cfg.device)
        with autocast(amp):
            src_mask = model.make_src_mask(ctx["attention_mask"])
            enc = model.encoder(**ctx).last_hidden_state
            if seqs is not None:  # = RADAr.forward with tgt
                tgt = dec_tok.encode_labels(seqs[start:start + cfg.batch_size], cfg.tgt_max_length, padding=True,
                                            return_tensors="pt", preprocess=False).to(cfg.device)
                o = model.decoder(tgt[:, :-1], enc, src_mask, model.make_tgt_mask(tgt[:, :-1]))
                loss = model.criterion(o.reshape(-1, o.shape[2]).float(), tgt[:, 1:].reshape(-1))
                loss_sum += float(loss)
            t0 = time.time()
            for m in masks:
                tokens, gen, stepmax = generate_with_scores(model, enc, src_mask, cfg, m)
                out[m]["generated"].append(gen.cpu())
                out[m]["stepmax"].append(stepmax.cpu())
                out[m]["n_generated"] += int((gen > 0).sum())
                if check_original and check is None and m == "original":
                    ref = model.decoder.generate(enc, src_mask)  # original greedy decoding
                    k = min(ref.size(1), tokens.size(1))
                    same = (ref[:, :k] == tokens[:, :k]).all(dim=1)
                    tail_ok = (tokens[:, k:] == cfg.tgt_eos).all(dim=1) & (ref[:, k:] == cfg.tgt_eos).all(dim=1)
                    check = float((same & tail_ok).float().mean())
            torch.cuda.synchronize()
            t_dec += time.time() - t0
    res = {"loss": loss_sum / n if seqs is not None else None, "decode_seconds": t_dec, "check_original": check}
    for m in masks:
        res[m] = {"generated": torch.cat(out[m]["generated"]), "stepmax": torch.cat(out[m]["stepmax"]),
                  "labels_per_doc": out[m]["n_generated"] / n}
    return res


def write_predictions(path, ids, scores, nodes, topk):
    k = min(topk, len(nodes))
    vals, cols = scores.topk(k, dim=1)
    vals, cols = vals.numpy(), cols.numpy()
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, doc in enumerate(ids):
            pairs = [[nodes[c], round(float(s), 6)] for s, c in zip(vals[i], cols[i]) if s > 0]
            f.write(json.dumps({"id": doc, "scores": pairs}, ensure_ascii=False) + "\n")
    nz = (scores > 0).sum(dim=1).float()
    print(f"wrote {len(ids)} documents to {path} (nodes with score > 0 per document: mean {nz.mean():.2f}, "
          f"max {int(nz.max())}; written at most {k})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--taxonomy", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--encoder", default="bert-base-uncased")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", default="bf16", choices=["bf16", "off"])
    p.add_argument("--score", default="generated", choices=["generated", "stepmax"])
    p.add_argument("--gen_mask", default="original", choices=["original", "causal"])
    p.add_argument("--shuffle", type=int, default=0)
    p.add_argument("--topk", type=int, default=200)
    # original hyperparameters (wos_config.yaml; nyt/rcv differ only in label_smoothing 0.5 for nyt)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--accumulation_steps", type=int, default=2)
    p.add_argument("--enc_lr", type=float, default=5e-5)
    p.add_argument("--dec_lr", type=float, default=3e-4)
    p.add_argument("--lr_patience", type=int, default=3)
    p.add_argument("--embedding_size", type=int, default=768)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_decoder_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--forward_expansion", type=int, default=4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=2.0)
    # inference timing only (hmc/methods/radar/timing.sh, docs/TIMING.md); the default keeps the normal run unchanged
    p.add_argument("--save_model", default=os.environ.get("RADAR_SAVE_MODEL", ""),
                   help="also save the selected weights + config to this path (torch.save)")
    args = p.parse_args()
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"  # shelver: CPU fallback
    amp = args.amp == "bf16" and torch.cuda.is_available()  # shelver: no autocast on the CPU

    set_random_seeds(args.seed)  # original: python + numpy
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    nodes, parent, level = read_taxonomy(args.taxonomy)
    order = {n: i for i, n in enumerate(nodes)}
    token = {n: f"[l_{i}]" for i, n in enumerate(nodes)}  # lower-case, as encode_labels lower-cases
    work = os.path.join(args.out_dir, "ckpt")
    os.makedirs(work, exist_ok=True)
    label_file, hiera_file = os.path.join(work, "topics.json"), os.path.join(work, "pseudo_hiera.json")
    vocab = {s: i for i, s in enumerate(SPECIAL)}
    vocab.update({token[n]: len(SPECIAL) + i for i, n in enumerate(nodes)})
    hiera = {}
    for n in nodes:
        hiera.setdefault("Root" if parent[n] == "ROOT" else token[parent[n]], []).append(token[n])
    json.dump(vocab, open(label_file, "w"))
    json.dump(hiera, open(hiera_file, "w"))
    depth = max(level.values())
    print(f"taxonomy: {len(nodes)} nodes, {depth} levels", flush=True)

    splits = {}
    for name, path in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        ids, texts, labels = read_split(path)
        unknown = sum(1 for ls in labels for x in ls if x not in order)
        if unknown:
            print(f"WARNING: {unknown} label mentions in {path} are not in the taxonomy", flush=True)
        seqs = [target_sequence(ls, order, level, token) for ls in labels]
        splits[name] = (ids, texts, labels, seqs)
        print(f"{name}: {len(ids)} documents from {path}; target length (labels + level separators) "
              f"mean {np.mean([len(s) for s in seqs]):.2f} max {max(len(s) for s in seqs)}", flush=True)
    # <s> + sequence + </s> must fit (encode_labels pads to tgt_max_length and does not truncate); from train+dev
    tgt_max_length = max(len(s) for name in ("train", "dev") for s in splits[name][3]) + 2
    print(f"example target (train doc 0): {splits['train'][3][0]}", flush=True)

    cfg = AttrDict(dict(
        src_max_length=args.max_length, tgt_max_length=tgt_max_length, batch_size=args.batch_size, device=device,
        tgt_vocab_size=len(vocab), src_pad_idx=0, tgt_pad_idx=0, tgt_bos=1, tgt_eos=2,
        num_epochs=args.num_epochs, embedding_size=args.embedding_size, num_heads=args.num_heads,
        num_decoder_layers=args.num_decoder_layers, dropout=args.dropout, forward_expansion=args.forward_expansion,
        encoder_model=args.encoder, lr_patience=args.lr_patience, patience=args.patience, enc_lr=args.enc_lr,
        dec_lr=args.dec_lr, accumulation_steps=args.accumulation_steps, shuffle=bool(args.shuffle),
        pre_train_mask=True, label_smoothing=args.label_smoothing, gamma=args.gamma, random_seed=args.seed))
    print(f"config: {dict(cfg)}", flush=True)

    model = RADAr(config=cfg).to(device)
    params = sum(t.numel() for t in model.parameters())
    enc_params = sum(t.numel() for t in model.encoder.parameters())
    print(f"model: {params} parameters ({enc_params} encoder, {params - enc_params} decoder)", flush=True)
    enc_tok = AutoTokenizer.from_pretrained(args.encoder)
    dec_tok = LabelTokenizer(label_file, hiera_file, max_length=tgt_max_length)

    train_ids, train_texts, _, train_seqs = splits["train"]
    dev_ids, dev_texts, dev_labels, dev_seqs = splits["dev"]
    test_ids, test_texts, _, _ = splits["test"]
    train_data = list(zip(train_texts, train_seqs))
    scorer = DevScorer(args.taxonomy, nodes, gold=dev_labels, device=device)

    optimizer = optim.AdamW([
        {"params": model.encoder.parameters(), "lr": float(cfg.enc_lr)},
        {"params": model.decoder.parameters(), "lr": float(cfg.dec_lr)},
    ])
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=int(cfg.lr_patience))
    batches_per_epoch = math.ceil(len(train_data) / cfg.batch_size)
    print(f"settings: amp={args.amp} score={args.score} gen_mask={args.gen_mask} shuffle={cfg.shuffle} "
          f"batches/epoch={batches_per_epoch} tgt_max_length={tgt_max_length} patience={args.patience} "
          f"(no warmup in RADAr: counts from epoch 1)", flush=True)

    epochs, best = [], {"hf1": -1.0, "epoch": None, "state": None}
    waits, once_switch, frozen_at, stop_epoch = 0, True, None, None
    global_step = 0
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        train_loss = torch.zeros((), device=device)
        torch.cuda.synchronize()
        t0 = time.time()
        for step, (x, y) in enumerate(batch_iter(train_data, cfg.batch_size, cfg.shuffle)):
            contexts = enc_tok(x, padding=True, truncation=True, max_length=cfg.src_max_length, return_tensors="pt")
            labels = dec_tok.encode_labels(y, cfg.tgt_max_length, padding=True, return_tensors="pt", preprocess=False)
            contexts, labels = contexts.to(device), labels.to(device)
            with autocast(amp):
                loss, _ = model(contexts, labels)
            loss = loss.float() / cfg.accumulation_steps
            train_loss += loss.detach()
            loss.backward()
            if (step + 1) % cfg.accumulation_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
                optimizer.step()
                optimizer.zero_grad()
            global_step += 1
        torch.cuda.synchronize()
        t_epoch = time.time() - t0
        train_peak = torch.cuda.max_memory_allocated() / 2 ** 20

        t1 = time.time()
        ev = evaluate(model, enc_tok, dec_tok, cfg, dev_texts, dev_seqs, amp, [args.gen_mask],
                      check_original=(epoch == 1 and args.gen_mask == "original"))
        scores = ev[args.gen_mask][args.score]
        hf1, thr = scorer(scores)
        t_eval = time.time() - t1
        lr_before = [g["lr"] for g in optimizer.param_groups]
        scheduler.step(ev["loss"])
        rec = {"epoch": epoch, "train_seconds": round(t_epoch, 1), "train_batches": step + 1,
               "seconds_per_batch": round(t_epoch / (step + 1), 4),
               "seconds_per_optimizer_step": round(t_epoch / max(1, (step + 1) // cfg.accumulation_steps), 4),
               "train_loss": float(train_loss) / len(train_data), "dev_loss": ev["loss"],
               "enc_lr": lr_before[0], "dec_lr": lr_before[1],
               "enc_lr_next": optimizer.param_groups[0]["lr"], "dec_lr_next": optimizer.param_groups[1]["lr"],
               "dev_hf1": hf1, "dev_threshold": thr, "dev_precision": scorer.last["precision"],
               "dev_recall": scorer.last["recall"], "dev_labels_generated_per_doc": round(ev[args.gen_mask]["labels_per_doc"], 3),
               "dev_eval_seconds": round(t_eval, 1), "dev_decode_seconds": round(ev["decode_seconds"], 1),
               "dev_docs_per_second_eval": round(len(dev_texts) / t_eval, 1),
               "train_peak_gpu_mem_mb_torch": round(train_peak, 1)}
        if ev["check_original"] is not None:
            rec["generate_matches_original_first_batch"] = ev["check_original"]
        if hf1 > best["hf1"]:
            best = {"hf1": hf1, "epoch": epoch,
                    "state": {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}}
            waits = 0
            rec["improved"] = True
        else:
            waits += 1
            rec["improved"] = False
            if args.patience > 0 and waits >= args.patience:  # patience 0 = no early stopping
                stop_epoch = epoch
            # original: when the encoder lr fell below 5e-7, reload the best weights and freeze the encoder
            elif optimizer.param_groups[0]["lr"] < 0.0000005 and once_switch:
                once_switch = False
                model.load_state_dict(best["state"])
                for t in model.encoder.parameters():
                    t.requires_grad = False
                frozen_at = epoch
                print("encoder frozen (lr < 5e-7), best weights reloaded", flush=True)
        rec["patience_count"] = waits
        epochs.append(rec)
        print(f"epoch record: {json.dumps(rec)}", flush=True)
        if stop_epoch is not None:
            print(f"early stopping after epoch {epoch}: {waits} epochs without a better dev hF1", flush=True)
            break
    train_seconds = time.time() - t_train

    model.load_state_dict(best["state"])
    if args.save_model:  # timing runs only
        torch.save({"state": best["state"], "cfg": dict(cfg), "args": vars(args), "best_epoch": best["epoch"],
                    "epochs_run": len(epochs), "train_seconds": round(train_seconds, 1),
                    "label_file": label_file, "hiera_file": hiera_file}, args.save_model)
    t2 = time.time()
    other_mask = "causal" if args.gen_mask == "original" else "original"
    ev_dev = evaluate(model, enc_tok, dec_tok, cfg, dev_texts, None, amp, [args.gen_mask, other_mask])
    variants = {}
    for m in (args.gen_mask, other_mask):
        for s in ("generated", "stepmax"):
            h, t = scorer(ev_dev[m][s])
            variants[f"{m}_mask/{s}"] = {"dev_hf1": h, "dev_threshold": t, "labels_generated_per_doc": round(ev_dev[m]["labels_per_doc"], 3)}
    print(f"dev variants (best weights): {json.dumps(variants)}", flush=True)
    write_predictions(os.path.join(args.out_dir, "predictions_dev.jsonl.gz"), dev_ids, ev_dev[args.gen_mask][args.score], nodes, args.topk)
    t3 = time.time()
    ev_test = evaluate(model, enc_tok, dec_tok, cfg, test_texts, None, amp, [args.gen_mask])
    t_test = time.time() - t3
    write_predictions(os.path.join(args.out_dir, "predictions.jsonl.gz"), test_ids, ev_test[args.gen_mask][args.score], nodes, args.topk)
    predict_seconds = time.time() - t2

    score_def = {
        "generated": "softmax probability of the node's label token at the greedy decoding step that generated it "
                     "(max if generated more than once; steps before the first </s>); 0 (not written) for nodes "
                     "not generated",
        "stepmax": "max over greedy decoding steps (up to and including the first </s>) of the softmax probability "
                   "of the node's label token",
    }[args.score]
    hyper = {k: cfg[k] for k in ("batch_size", "accumulation_steps", "enc_lr", "dec_lr", "lr_patience",
                                 "embedding_size", "num_heads", "num_decoder_layers", "dropout", "forward_expansion",
                                 "label_smoothing", "gamma", "shuffle", "pre_train_mask", "src_max_length",
                                 "tgt_max_length", "tgt_vocab_size")}
    hyper.update({"optimizer": "AdamW (torch defaults besides lr)", "lr_scheduler": "ReduceLROnPlateau(dev loss, factor 0.1)",
                  "grad_clip": 1.0, "warmup": None, "loss": "focal loss gamma 2 on label-smoothed CE (original FocalLoss)"})
    info = {
        "params": params, "encoder_params": enc_params, "epochs_run": len(epochs), "best_epoch": best["epoch"],
        "max_epochs": args.num_epochs, "selection_metric": "dev_hF1_tuned",
        "dev_hf1_per_epoch": [e["dev_hf1"] for e in epochs],
        "dev_threshold_per_epoch": [e["dev_threshold"] for e in epochs],
        "dev_loss_per_epoch": [e["dev_loss"] for e in epochs], "epochs": epochs,
        "early_stopped": stop_epoch is not None, "early_stop_epoch": stop_epoch, "patience": args.patience,
        "patience_counts_from_epoch": 1, "encoder_frozen_after_epoch": frozen_at,
        "encoder": args.encoder, "max_length": args.max_length, "amp": args.amp, "score": args.score,
        "score_definition": score_def, "gen_mask": args.gen_mask, "decoding": "greedy, unconstrained (original generate)",
        "label_order": "deepest level first, level 1 last, <unk> after each level; within a level reversed taxonomy.tsv order",
        "dev_variants": variants, "hyperparameters": hyper, "seed": args.seed,
        "steps_per_epoch": batches_per_epoch, "optimizer_steps_per_epoch": batches_per_epoch // cfg.accumulation_steps,
        "train_seconds_incl_dev_eval": round(train_seconds, 1), "predict_seconds": round(predict_seconds, 1),
        "test_decode_docs_per_second": round(len(test_texts) / t_test, 1),
        "torch_peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "nodes": len(nodes), "levels": depth, "adapter_seconds": round(time.time() - t_start, 1),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__},
    }
    with open(os.path.join(args.out_dir, "adapter_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
