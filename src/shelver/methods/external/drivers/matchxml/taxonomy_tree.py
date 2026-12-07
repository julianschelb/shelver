"""Turn a taxonomy (tree of nodes, inner nodes are labels too) into a PECOS cluster chain.

PECOS / XR-Transformer / MatchXML need a hierarchical label tree in which
  * every label is a leaf, exactly once, and
  * all leaves have the same depth.
Our label space violates both: inner taxonomy nodes are labels, and branches end at different levels.

Mapping (D = number of taxonomy levels, level(v) in 1..D):

  tree level t (t = 1..D) holds one item for every taxonomy node v with level(v) <= t:
    level(v) == t : the item is the *cluster of v* (it stands for v and its whole subtree),
                    its parent is the cluster of parent(v) at tree level t-1
    level(v) <  t : the item is a *pass-through copy of v* (it stands for v alone),
                    its parent is the item of v at tree level t-1
  tree level D holds one item per taxonomy node = the labels (leaves), in label order.

So below the cluster of v hang the clusters of its child nodes plus one pass-through chain that carries
the label "v itself" down to the leaf level. Shallow branches are padded by the same pass-through
chains. Every label is a leaf exactly once and all leaves are at depth D.

The chain is returned as PECOS expects it: a list [C_1, ..., C_D] of CSC matrices,
C_t of shape (n_t, n_{t-1}) with n_0 = 1 and n_t = #nodes with level <= t; C_t[i, j] = 1 iff item i of
tree level t is a child of item j of tree level t-1.

Consequence for ancestor-closed label sets: the positives of a document at tree level t (Y * C_D^T ... )
are exactly its nodes with level <= t, i.e. tree level t is the taxonomy truncated to depth t.
"""
import csv

import numpy as np
import scipy.sparse as smat


def read_taxonomy(path):
    """Return (nodes, parent, level) with nodes in file order (= label index order)."""
    nodes, parent, level = [], {}, {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        assert header[:3] == ["node", "parent", "level"], header
        for row in reader:
            if not row:
                continue
            nodes.append(row[0])
            parent[row[0]] = row[1]
            level[row[0]] = int(row[2])
    assert len(set(nodes)) == len(nodes), "duplicate node ids in taxonomy.tsv"
    return nodes, parent, level


def taxonomy_chain(nodes, parent, level):
    """Build the cluster chain described in the module docstring. Returns (chain, items_per_level)."""
    depth = max(level.values())
    for v in nodes:
        p = parent[v]
        if level[v] == 1:
            assert p == "ROOT", (v, p)
        else:
            assert level[p] == level[v] - 1, f"level of {v} is not level of its parent + 1"
    # item index of node v at tree level t (only defined when level(v) <= t), in label order
    index = []
    for t in range(1, depth + 1):
        members = [v for v in nodes if level[v] <= t]
        index.append({v: i for i, v in enumerate(members)})
    assert list(index[-1]) == list(nodes)  # leaf level == label order
    chain = [smat.csc_matrix(np.ones((len(index[0]), 1), dtype=np.float32))]
    for t in range(2, depth + 1):
        cur, up = index[t - 1], index[t - 2]
        rows = np.arange(len(cur))
        cols = np.array([up[parent[v]] if level[v] == t else up[v] for v in cur])
        chain.append(smat.csc_matrix((np.ones(len(cur), dtype=np.float32), (rows, cols)),
                                     shape=(len(cur), len(up)), dtype=np.float32))
    check_chain(chain, len(nodes))
    return chain, [len(ix) for ix in index]


def check_chain(chain, nr_labels):
    """Every item has exactly one parent, every cluster has at least one child, leaves == labels."""
    assert chain[0].shape[1] == 1
    assert chain[-1].shape[0] == nr_labels
    for i, C in enumerate(chain):
        assert (np.asarray(C.sum(axis=1)).ravel() == 1).all(), f"level {i}: item without unique parent"
        assert (np.asarray(C.sum(axis=0)).ravel() >= 1).all(), f"level {i}: empty cluster"
        if i + 1 < len(chain):
            assert C.shape[0] == chain[i + 1].shape[1]


def save_chain(chain, folder):
    """Same layout as pecos.utils.cluster_util.ClusterChain.save (readable by ClusterChain.load)."""
    import json
    import os
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"len": len(chain)}))
    for i, C in enumerate(chain):
        smat.save_npz(os.path.join(folder, f"C{i}.npz"), C.tocsc(), compressed=False)


if __name__ == "__main__":
    import sys
    nodes, parent, level = read_taxonomy(sys.argv[1])
    chain, sizes = taxonomy_chain(nodes, parent, level)
    print("labels:", len(nodes), "tree level sizes:", sizes)
