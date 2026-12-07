"""Convert data/processed/<dataset> into the inputs of MatchXML / PECOS.

Written to <out>/:
  labels.txt                node id per line, order of taxonomy.tsv = label index
  X.{trn,dev,tst}.txt       one document per line (tabs / line breaks replaced by a space)
  ids.{dev,tst}.txt         document ids, aligned with X.*.txt
  Y.{trn,dev,tst}.npz       CSR label matrices (docs x nodes), labels = all nodes of the document as given
  Y.trn.txt                 comma-separated label indices per training document (input of label2vec)
  tfidf/X.{trn,dev,tst}.npz PECOS TF-IDF features, vectorizer fitted on the training documents only
  taxonomy_chain/           cluster chain of the given taxonomy (see taxonomy_tree.py)
  data_info.json            sizes
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import scipy.sparse as smat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taxonomy_tree import read_taxonomy, save_chain, taxonomy_chain  # noqa: E402

TFIDF_CONFIG = {
    "ngram_range": [1, 2], "min_df_cnt": 2, "max_df_ratio": 0.98, "sublinear_tf": True,
    "analyzer": "word", "norm": "l2", "truncate_length": -1, "threads": -1,
}
WS = re.compile(r"\s+")


def read_split(path, label_index, limit=0):
    ids, texts, rows, cols = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            i = len(ids)
            ids.append(str(d["id"]))
            texts.append(WS.sub(" ", d["text"]).strip() or "empty")
            for lab in d["labels"]:
                rows.append(i)
                cols.append(label_index[lab])  # KeyError = label outside taxonomy.tsv (must not happen)
            if limit and len(ids) >= limit:
                break
    Y = smat.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                        shape=(len(ids), len(label_index)), dtype=np.float32)
    Y.sum_duplicates()
    Y.data[:] = 1.0
    return ids, texts, Y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--train-size", default="full")
    p.add_argument("--out", required=True)
    p.add_argument("--static-emb", default="", help="sentence-transformers model for static dense features")
    p.add_argument("--debug-limit", type=int, default=0, help="smoke tests only: use the first N train/dev docs")
    args = p.parse_args()

    from pecos.utils import smat_util
    from pecos.utils.featurization.text.vectorizers import Tfidf

    os.makedirs(os.path.join(args.out, "tfidf"), exist_ok=True)
    nodes, parent, level = read_taxonomy(os.path.join(args.data_dir, "taxonomy.tsv"))
    label_index = {v: i for i, v in enumerate(nodes)}
    with open(os.path.join(args.out, "labels.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(nodes) + "\n")

    if args.train_size == "full":
        files = {"trn": "train.jsonl", "dev": "dev.jsonl", "tst": "test.jsonl"}
    else:
        n = args.train_size              # "500", or "500_d2" for draw 2 of the 500-document subsets
        files = {"trn": f"subsets/train_{n}.jsonl", "dev": f"subsets/dev_{n}.jsonl", "tst": "test.jsonl"}

    texts, info = {}, {"nodes": len(nodes), "files": files}
    for split, name in files.items():
        limit = args.debug_limit if split != "tst" else 0
        ids, texts[split], Y = read_split(os.path.join(args.data_dir, name), label_index, limit)
        with open(os.path.join(args.out, f"X.{split}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(texts[split]) + "\n")
        if split != "trn":
            with open(os.path.join(args.out, f"ids.{split}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(ids) + "\n")
        smat_util.save_matrix(os.path.join(args.out, f"Y.{split}.npz"), Y)
        info[f"docs_{split}"] = len(ids)
        if split == "trn":
            info["nodes_with_train_docs"] = int((Y.sum(axis=0) > 0).sum())
            info["labels_per_doc_trn"] = round(Y.nnz / max(1, Y.shape[0]), 3)
            with open(os.path.join(args.out, "Y.trn.txt"), "w", encoding="utf-8") as f:
                for i in range(Y.shape[0]):
                    idx = Y.indices[Y.indptr[i]:Y.indptr[i + 1]]
                    if len(idx):  # label2vec cannot read empty lines
                        f.write(",".join(map(str, idx)) + "\n")

    vectorizer = Tfidf.train(texts["trn"], config=dict(TFIDF_CONFIG))
    feats = {s: vectorizer.predict(texts[s]).astype(np.float32) for s in texts}
    vectorizer.save(os.path.join(args.out, "tfidf_model"))  # shelver: kept for predicting new documents
    info["tfidf_features"] = int(feats["trn"].shape[1])
    info["tfidf_config"] = TFIDF_CONFIG

    if args.static_emb:
        # as MatchXML's sentence_embedding.py: [l2(tfidf), l2(static sentence embedding)], row-normalised again
        import torch
        from sentence_transformers import SentenceTransformer
        from sklearn.preprocessing import normalize
        model = SentenceTransformer(args.static_emb, device="cuda" if torch.cuda.is_available() else "cpu")
        for s in feats:
            emb = normalize(model.encode(texts[s], batch_size=64, show_progress_bar=False))
            cat = smat.hstack([normalize(feats[s]), smat.csr_matrix(emb)], format="csr", dtype=np.float32)
            feats[s] = normalize(cat).astype(np.float32)
        info["static_emb"] = args.static_emb
        del model
    for s in feats:
        feats[s].sort_indices()
        smat_util.save_matrix(os.path.join(args.out, "tfidf", f"X.{s}.npz"), feats[s])
    info["features"] = int(feats["trn"].shape[1])

    chain, sizes = taxonomy_chain(nodes, parent, level)
    save_chain(chain, os.path.join(args.out, "taxonomy_chain"))
    info["taxonomy_tree_level_sizes"] = sizes
    json.dump(info, open(os.path.join(args.out, "data_info.json"), "w"), indent=2)
    print("convert:", json.dumps(info))


if __name__ == "__main__":
    main()
