"""Train and predict with an out-of-process method, in the method's own environment (called by Shelver).

    python shelver_driver.py train   --method hill --code-dir C --data D --model-dir M
                                     [--encoder E] [--epochs N] [--patience P] [--seed S] [--option key=value ...]
    python shelver_driver.py predict --method hill --code-dir C --model-dir M --input docs.jsonl
                                     --output predictions.jsonl.gz [--batch-size 32]

D holds taxonomy.tsv, train.jsonl and dev.jsonl in the research format. M receives the model, a copy of
taxonomy.tsv and predictions_dev.jsonl.gz, the development scores of the selected model. Training runs the
research drivers (train_predict.py of HiLL, RADAr and UniDEC; the pipeline of MatchXML) with --save_model;
prediction rebuilds the saved model as their timing scripts do. C is a checkout of the original code at the
pinned commit. Python 3.8 compatible: MatchXML's environment is Python 3.8.
"""
import argparse
import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------------------------------------------
# helpers

def read_docs(path):
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                ids.append(str(r["id"]))
                texts.append(r["text"])
    return ids, texts


def write_rows(path, ids, rows, topk=200):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, row in zip(ids, rows):
            items = sorted(((n, float(s)) for n, s in row if s > 0), key=lambda x: -x[1])[:topk]
            f.write(json.dumps({"id": i, "scores": [[n, round(s, 6)] for n, s in items]}, ensure_ascii=False) + "\n")


def matrix_rows(matrix, nodes, topk=200):
    import numpy as np
    m = matrix.float().cpu().numpy() if hasattr(matrix, "cpu") else np.asarray(matrix, dtype=np.float64)
    out = []
    for row in m:
        idx = np.argsort(-row, kind="stable")[:topk]
        out.append([(nodes[j], float(row[j])) for j in idx])
    return out


def options(a):
    out = []
    for item in a.option:
        key, _, value = item.partition("=")
        out += ["--" + key, value]
    return out


def device_kind():
    import torch
    return "gpu" if torch.cuda.is_available() else "cpu"


def research_args(a, extra):
    d = a.data
    return ["train_predict.py", "--train", os.path.join(d, "train.jsonl"), "--dev", os.path.join(d, "dev.jsonl"),
            "--test", os.path.join(d, "dev.jsonl"), "--taxonomy", os.path.join(d, "taxonomy.tsv")] + extra + options(a)


def keep_dev_predictions(a, run_dir):
    shutil.copy(os.path.join(a.data, "taxonomy.tsv"), os.path.join(a.model_dir, "taxonomy.tsv"))
    shutil.move(os.path.join(run_dir, "predictions_dev.jsonl.gz"), os.path.join(a.model_dir, "predictions_dev.jsonl.gz"))
    shutil.rmtree(run_dir, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------
# HiLL

def hill_train(a):
    sys.path[:0] = [a.code_dir, os.path.join(HERE, "hill"), HERE]
    import train_predict as tp
    run_dir = os.path.join(a.model_dir, "run")
    os.makedirs(run_dir, exist_ok=True)  # the research run scripts created it
    model = os.path.join(a.model_dir, "model.pt")
    sys.argv = research_args(a, ["--out_dir", run_dir, "--code_dir", a.code_dir, "--model_name", a.encoder,
                                 "--num_epochs", str(a.epochs), "--patience", str(a.patience), "--seed", str(a.seed),
                                 "--save_model", model])
    tp.main()
    keep_dev_predictions(a, run_dir)
    meta_file = os.path.splitext(model)[0] + ".json"
    meta = json.load(open(meta_file))
    meta["args"]["taxonomy"] = os.path.join(a.model_dir, "taxonomy.tsv")
    json.dump(meta, open(meta_file, "w"))


def hill_predict(a):
    sys.path[:0] = [a.code_dir, os.path.join(HERE, "hill"), HERE]
    import torch
    from model.contrast import StructureContrast
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    import train_predict as tp
    model_path = os.path.join(a.model_dir, "model.pt")
    meta = json.load(open(os.path.splitext(model_path)[0] + ".json"))
    args = argparse.Namespace(**meta["args"])
    args.taxonomy, args.code_dir = os.path.join(a.model_dir, "taxonomy.tsv"), a.code_dir
    tmp = tempfile.mkdtemp()
    work, ckpt_dir = os.path.join(tmp, "work"), os.path.join(tmp, "ckpt")
    os.makedirs(os.path.join(work, "hmc"), exist_ok=True)
    nodes, index, slot = tp.read_taxonomy(args.taxonomy)
    torch.save(slot, os.path.join(work, "hmc", "slot.pt"))
    config = tp.make_config(args, work, ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.device_setting.device = device.type
    model = StructureContrast.from_pretrained(args.model_name, num_labels=len(nodes), local_config=config)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.to(device).eval()
    if device.type == "cuda" and args.amp == "bf16":
        tp.add_bert_autocast(model, torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    ids, texts = read_docs(a.input)
    tok = tp.tokenize(tokenizer, texts, args.max_length)
    ds = tp.TokenDataset(tok, [[] for _ in tok], index, len(nodes), args.max_length, tokenizer.pad_token_id)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, collate_fn=ds.collate_fn)
    probs = tp.predict(model, loader, device, tokenizer.pad_token_id)
    write_rows(a.output, ids, matrix_rows(probs, nodes))
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------
# RADAr

def radar_train(a):
    sys.path[:0] = [a.code_dir, os.path.join(HERE, "radar"), HERE]
    import torch
    import train_predict as tp
    run_dir = os.path.join(a.model_dir, "run")
    os.makedirs(run_dir, exist_ok=True)  # the research run scripts created it
    model = os.path.join(a.model_dir, "model.pt")
    sys.argv = research_args(a, ["--out_dir", run_dir, "--encoder", a.encoder, "--num_epochs", str(a.epochs),
                                 "--patience", str(a.patience), "--seed", str(a.seed), "--score", "stepmax",
                                 "--save_model", model])
    tp.main()
    ck = torch.load(model, map_location="cpu")
    for key in ("label_file", "hiera_file"):
        target = os.path.join(a.model_dir, os.path.basename(ck[key]))
        shutil.copy(ck[key], target)
        ck[key] = target
    keep_dev_predictions(a, run_dir)
    ck["args"]["taxonomy"] = os.path.join(a.model_dir, "taxonomy.tsv")
    torch.save(ck, model)


def radar_predict(a):
    sys.path[:0] = [a.code_dir, os.path.join(HERE, "radar"), HERE]
    import torch
    from transformers import AutoTokenizer
    from utils import AttrDict
    from model import RADAr
    from label_tokenizer import LabelTokenizer
    import train_predict as tp
    ck = torch.load(os.path.join(a.model_dir, "model.pt"), map_location="cpu")
    args = argparse.Namespace(**ck["args"])
    cfg = AttrDict(ck["cfg"])
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RADAr(config=cfg)
    model.load_state_dict(ck["state"])
    model.to(cfg.device).eval()
    enc_tok = AutoTokenizer.from_pretrained(args.encoder)
    dec_tok = LabelTokenizer(ck["label_file"], ck["hiera_file"], max_length=cfg.tgt_max_length)
    nodes, _, _ = tp.read_taxonomy(os.path.join(a.model_dir, "taxonomy.tsv"))
    ids, texts = read_docs(a.input)
    amp = cfg.device == "cuda" and args.amp == "bf16"
    ev = tp.evaluate(model, enc_tok, dec_tok, cfg, texts, None, amp, [args.gen_mask])
    write_rows(a.output, ids, matrix_rows(ev[args.gen_mask][args.score], nodes))


# ---------------------------------------------------------------------------------------------------------------
# UniDEC

def unidec_train(a):
    sys.path[:0] = [os.path.join(HERE, "unidec"), HERE]
    import torch
    import train_predict as tp
    run_dir = os.path.join(a.model_dir, "run")
    os.makedirs(run_dir, exist_ok=True)  # the research run scripts created it
    model = os.path.join(a.model_dir, "model.pt")
    work = os.path.join(a.model_dir, "work")
    sys.argv = research_args(a, ["--out_dir", run_dir, "--work_dir", work, "--src", a.code_dir, "--dataset", "shelver",
                                 "--encoder", a.encoder, "--max_epochs", str(a.epochs), "--patience", str(a.patience),
                                 "--seed", str(a.seed), "--save_model", model])
    tp.main()
    shutil.rmtree(work, ignore_errors=True)
    keep_dev_predictions(a, run_dir)
    ck = torch.load(model, map_location="cpu")
    ck["args"]["taxonomy"] = os.path.join(a.model_dir, "taxonomy.tsv")
    torch.save(ck, model)


def unidec_predict(a):
    sys.path[:0] = [os.path.join(HERE, "unidec"), HERE]
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    import train_predict as tp
    ck = torch.load(os.path.join(a.model_dir, "model.pt"), map_location="cpu")
    args = argparse.Namespace(**ck["args"])
    args.taxonomy, args.src = os.path.join(a.model_dir, "taxonomy.tsv"), a.code_dir
    U = tp.import_unidec(args.src)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = U["UniDEC"](tp.model_params(args, ck["n_labels"], device))
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    amp = args.amp if device.type == "cuda" else "off"
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    nodes, label_texts = tp.read_taxonomy(args.taxonomy)

    def doc_loader(t, bs):
        ds = U["DocDataset"](t)
        by_length = np.argsort(-t["attention_mask"].sum(1).numpy(), kind="stable").tolist()
        return DataLoader(ds, batch_size=bs, sampler=by_length, num_workers=0, collate_fn=tp.trimmed(ds.collate_fn))

    tok_labels, _ = tp.tokenize(tokenizer, label_texts, args.label_max_length)
    lbl_de = tp.embeddings(model, doc_loader(tok_labels, 1024), amp, False)
    ids, texts = read_docs(a.input)
    tok, _ = tp.tokenize(tokenizer, texts, args.max_length)
    doc_de, doc_clf = tp.embeddings(model, doc_loader(tok, a.batch_size), amp, True)
    scores = tp.node_scores(doc_de, doc_clf, lbl_de, model)[args.score]
    write_rows(a.output, ids, matrix_rows(scores, nodes))


# ---------------------------------------------------------------------------------------------------------------
# MatchXML

def matchxml_train(a):
    py, src, mx = sys.executable, a.code_dir, os.path.join(HERE, "matchxml")
    data = os.path.join(a.model_dir, "data")
    os.makedirs(os.path.join(a.model_dir, "model"), exist_ok=True)
    tmp = tempfile.mkdtemp()
    inputs = os.path.join(tmp, "inputs")  # convert.py also reads a test set: the dev documents stand in for it
    os.makedirs(inputs)
    for name, source in (("taxonomy.tsv", "taxonomy.tsv"), ("train.jsonl", "train.jsonl"),
                         ("dev.jsonl", "dev.jsonl"), ("test.jsonl", "dev.jsonl")):
        os.symlink(os.path.abspath(os.path.join(a.data, source)), os.path.join(inputs, name))
    env = dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    opts = dict(x.partition("=")[::2] for x in a.option)
    tree = opts.pop("tree", "taxonomy")
    workers = opts.pop("workers", "8")
    subprocess.run([py, os.path.join(mx, "convert.py"), "--data-dir", inputs, "--train-size", "full", "--out", data],
                   check=True, env=env, cwd=a.model_dir)
    code_path = ["--code-path", os.path.join(data, "taxonomy_chain")] if tree == "taxonomy" else []
    if tree == "learned":  # settings of label2vec_run/eurlex-4k.sh, as in the paper's runs
        n_labels = sum(1 for _ in open(os.path.join(data, "labels.txt"), encoding="utf-8"))
        subprocess.run([py, os.path.join(src, "label2vec.py"), "--train_path", os.path.join(data, "Y.trn.txt"),
                        "--save_path", os.path.join(data, "label_embed.npy"), "--mode", "1", "--sample", "0.1",
                        "--ns_exponent", "0.5", "--alpha", "2.5e-2", "--alpha_min", "1e-4", "--emb_size", "100",
                        "--negative", "20", "--epochs", "20", "--win_size", "24", "--seed", str(a.seed),
                        "--num_label", str(n_labels)], check=True, env=env, cwd=a.model_dir)
    params = os.path.join(a.model_dir, "params.json")
    subprocess.run([py, os.path.join(mx, "make_params.py"), "--template", os.path.join(src, "params", "eurlex-4k", "bert", "params.json"),
                    "--data", data, "--out", params, "--tree", tree, "--encoder", a.encoder, "--seed", str(a.seed),
                    "--max-epochs", str(a.epochs), "--patience", "-1", "--beam", "200", "--topk", "200",
                    "--post-processor", "l3-hinge", "--label2vec", "1", "--workers", workers]
                   + sum((["--" + k, v] for k, v in opts.items()), []), check=True, env=env, cwd=a.model_dir)
    subprocess.run([py, os.path.join(src, "train.py"),
                    "--trn-text-path", os.path.join(data, "X.trn.txt"), "--trn-feat-path", os.path.join(data, "tfidf", "X.trn.npz"),
                    "--trn-label-path", os.path.join(data, "Y.trn.npz"), "--tst-text-path", os.path.join(data, "X.dev.txt"),
                    "--tst-feat-path", os.path.join(data, "tfidf", "X.dev.npz"), "--tst-label-path", os.path.join(data, "Y.dev.npz"),
                    "--model-dir", os.path.join(a.model_dir, "model"), "--params-path", params, "--seed", str(a.seed),
                    "--verbose-level", "2"] + code_path, check=True, env=env, cwd=a.model_dir)
    json.dump({"topk": 200, "post_processor": "l3-hinge"}, open(os.path.join(a.model_dir, "hparams.json"), "w"))
    shutil.copy(os.path.join(a.data, "taxonomy.tsv"), os.path.join(a.model_dir, "taxonomy.tsv"))
    a.input, a.output = os.path.join(a.data, "dev.jsonl"), os.path.join(a.model_dir, "predictions_dev.jsonl.gz")
    matchxml_predict(a)
    shutil.rmtree(tmp, ignore_errors=True)
    for entry in os.listdir(data):  # prediction needs only the vectorizer and the label order
        if entry not in ("tfidf_model", "labels.txt", "data_info.json"):
            path = os.path.join(data, entry)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)


def matchxml_predict(a):
    """The inference of timing_infer.py: TF-IDF, XTransformer.predict, geometric mean over the ranker levels."""
    sys.path.insert(0, a.code_dir)
    import numpy as np
    import torch
    from model import XTransformer
    from pecos.utils.featurization.text.vectorizers import Tfidf
    gpu = torch.cuda.is_available()
    xtf = XTransformer.load(os.path.join(a.model_dir, "model"))
    vec = Tfidf.load(os.path.join(a.model_dir, "data", "tfidf_model"))
    nodes = open(os.path.join(a.model_dir, "data", "labels.txt"), encoding="utf-8").read().splitlines()
    hparams = json.load(open(os.path.join(a.model_dir, "hparams.json")))
    levels = len(glob.glob(os.path.join(a.model_dir, "model", "concat_model", "ranker", "*.model")))
    root = levels if hparams["post_processor"] == "l3-hinge" else 1
    if gpu:
        xtf.text_encoder.to_device(torch.device("cuda"), n_gpu=1)
    ids, raw = read_docs(a.input)
    texts = [WS.sub(" ", t).strip() or "empty" for t in raw]
    X = vec.predict(texts).astype(np.float32)
    X.sort_indices()
    P = xtf.predict(texts, X_feat=X, batch_size=a.batch_size, batch_gen_workers=0, use_gpu=gpu).tocsr()
    rows = []
    for i in range(P.shape[0]):
        idx = P.indices[P.indptr[i]:P.indptr[i + 1]]
        val = np.clip(P.data[P.indptr[i]:P.indptr[i + 1]].astype(np.float64), 0.0, 1.0) ** (1.0 / root)
        rows.append([(nodes[j], float(v)) for j, v in zip(idx, val)])
    write_rows(a.output, ids, rows, int(hparams["topk"]))


# ---------------------------------------------------------------------------------------------------------------

COMMANDS = {
    ("hill", "train"): hill_train, ("hill", "predict"): hill_predict,
    ("radar", "train"): radar_train, ("radar", "predict"): radar_predict,
    ("unidec", "train"): unidec_train, ("unidec", "predict"): unidec_predict,
    ("matchxml", "train"): matchxml_train, ("matchxml", "predict"): matchxml_predict,
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "predict"])
    p.add_argument("--method", required=True, choices=sorted({m for m, _ in COMMANDS}))
    p.add_argument("--code-dir", dest="code_dir", required=True)
    p.add_argument("--model-dir", dest="model_dir", required=True)
    p.add_argument("--data")
    p.add_argument("--encoder", default="bert-base-uncased")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--option", action="append", default=[], help="key=value, passed to the research driver")
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=32)
    a = p.parse_args(argv)
    os.makedirs(a.model_dir, exist_ok=True)
    COMMANDS[(a.method, a.command)](a)


if __name__ == "__main__":
    main()
