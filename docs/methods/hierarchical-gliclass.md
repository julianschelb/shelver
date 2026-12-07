# The Hierarchical GLiClass

The hierarchical GLiClass is the method of the paper and the method Shelver recommends; its
settings may still change. It fine-tunes the zero-shot decision model GLiClass on the taxonomy, so
that one model scores nodes with many, few and no training documents.

```python
from shelver import HierarchicalGLiClass

model = HierarchicalGLiClass(taxonomy).fit(train, dev=dev)      # the recommended preset
model = HierarchicalGLiClass(taxonomy).fit(dev=dev)             # no training documents: zero-shot
```

## How It Works

GLiClass reads a document together with a list of label texts in one pass and gives each label a
probability.

- **Label texts.** The label text of a node is its path, such as "Science > Physics >
  Astrophysics". An inner node also lists names of its descendants, so that a decision near the
  root sees what lies below it.
- **The walk.** The model starts at the root and decides which of its children apply. Children
  whose score reaches the expand threshold are expanded the same way, at most a few per node. A node
  scores the product of the decisions along its path, so a child never scores above its parent and
  predictions are consistent.
- **Training.** Every training item pairs a document with the children of one node: the root, the
  gold nodes, and two wrong branches. The model learns which children are gold, with binary
  cross-entropy.
- **The bottom-up flow.** Before the product, a decision can be raised to a share of the best
  decision among its children. Strong evidence for a node then recovers a parent the model doubted.
- **Tuning.** The expand threshold, the number of children per node, the flow, a per-document
  normalisation and the decision threshold are tuned on the development documents.

A node added to the taxonomy after training is scored at once, since the model reads its name.

## Presets

| Preset | What it is |
|---|---|
| `"recommended"` | The recommended variant; at the moment `"relevance-2-bottom-up"` |
| `"paper"` | The paper's main runs: children in id order, 20 words |
| `"paper-bottom-up"` | The same with the bottom-up flow |
| `"relevance-1"`, `"relevance-2"` | Descendants chosen by their similarity to the document, one or two levels |
| `"relevance-2-bottom-up"` | Two levels by relevance, with the flow |
| `"relevance-2-direct"` | Two levels by relevance, with a direct score of the most similar nodes |
| `"relevance-2-entry-points"` | Two levels by relevance, with entry points deeper in the tree |
| `"random-walks"` | Random descendants, five walks averaged |
| `"rank-loss"`, `"logit-adjustment"` | Training with a ranking loss, or with logit adjustment |
| `"zero-shot"` | Plain path texts, as zero-shot GLiClass |

Every setting can also be changed one by one, such as `HierarchicalGLiClass(taxonomy,
label_children="relevance", label_depth=2, label_words=40)`.
`HierarchicalGLiClass.ensemble([m1, m2, m3])` averages several trained models.

## Findings of the Paper

With 500 training documents, the hierarchical GLiClass beats HYDRA, the best trained baseline, by
about 5 to 16 hF1 points on the development sets of the English taxonomies tested so far. GermEval
is the exception (50.7 against 60.4 dev hF1 for HYDRA in the error analysis), a weakness of the
multilingual GLiClass that the architecture pilot addresses. The method also finds nodes without any
training document, which every trained encoder misses. On large taxonomies,
descendants chosen by relevance helped most in the pilot: on zbMATH, 40.2 dev hF1 against 37.7 for
the paper recipe, both with the bottom-up flow. The final results follow with the paper.

## What It Needs

A GPU is recommended. The large model has 439M parameters; `model="base"` (187M) and `model="edge"`
(32M) run on a CPU. Relevance, entry points and the direct score also load bge-m3 (568M).
