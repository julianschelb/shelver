# Shelver: Design

Status: approved on 7 Dec 2026 with every recommendation of Section 1. Phases 2, 3 and 5 are done, and
Phase 4 is done except the training check on a GPU. Section 14 lists what changed during the work, and
Section 15 holds the parity checks.

Shelver turns the research code of *Multilabel Hierarchical Classification for Taxonomy Population* into a
library for practitioners. A practitioner has a taxonomy, documents and between zero and tens of thousands of
labelled documents. Shelver lets them train or tune every method of the paper through one API, assign nodes to
new documents, show a reviewer the best candidates, and keep working when the taxonomy grows.

This document has four parts:

1. Decisions to approve (Section 1).
2. The API from the user's side (Sections 2 and 3), which comes first.
3. The internals: methods, evaluation, layout and dependencies (Sections 4 to 10).
4. Tooling, tests and phases (Sections 11 to 13), changes during Phase 2 (Section 14) and parity (Section 15).

Numbers in example output are placeholders (`##.#`), not results.

---

## 1. Decisions (Approved on 7 Dec 2026)

Each item gives the recommendation that was approved. The rest of the document assumes it.

1. **Python 3.11 or newer, and `transformers` 5.** This departs from the template (Python 3.10, `transformers<5`).
   The research runs of GLiClass used `gliclass==0.1.22`, which requires `transformers>=5` and `numpy>=2`.
   The current releases of `transformers`, `torch`, `pandas`, Annif and vLLM need Python 3.11 or newer.
   Python 3.10 reached its end of life in October 2026. CI tests Python 3.11, 3.12 and 3.13: three versions,
   as in locisimiles.
2. **`gliclass`, `pandas` and `scikit-learn` in the base install.** The base install also holds `numpy`, `torch`,
   `transformers` and `tqdm`. The recommended method needs `gliclass`, which already pulls in `scikit-learn`.
   `pandas` makes `to_frame()` work out of the box. All of them are small next to `torch`. vLLM, Annif and
   everything else heavy stays in an extra.
3. **The four large third-party codebases run out of process.** MatchXML, HiLL, RADAr and UniDEC each pin an old
   stack (MatchXML: Python 3.8, `torch` 1.9 and `transformers` 4.11) and live only on GitHub. A pip extra
   cannot hold them. Their Shelver classes keep the common API. `shelver external setup <method>` clones the
   original repository at the pinned commit, applies our patches and builds a separate environment. Training
   and prediction then run in that environment, and the data passes through the files of `FORMAT.md`.
   Therefore no `xmc` extra exists. Annif is a normal extra (`lexical`), since it is on PyPI.
4. **No third-party code is vendored.** revisitingHTC, MatchXML and RADAr have no licence. UniDEC has none in
   the repository, although its README says MIT. Flat, conditional and HYDRA-style heads are written fresh from
   the papers, which is little code. Open point: our patch files for MatchXML (2 patches) and UniDEC (5 patches)
   quote a few context lines of unlicensed code. I suggest we ship them and ask the authors of RADAr, MatchXML
   and UniDEC to add a licence.
5. **`HierarchicalGLiClass(taxonomy)` uses the recommended settings, and `preset="paper"` reproduces the main
   runs.** One line in `shelver/recommended.py` names the recommended preset. Switching the highlighted variant
   after the pilot is therefore a one-line change, and `shelver.recommended()` and the class agree.
6. **`fit(train)` without `dev` holds out 10% of the training documents as the development set** (at most
   1,000, drawn with the config's seed), and logs it. An empty `dev` raises an error. The alternative is to
   require `dev` always.
7. **Docs deploy as in locisimiles:** the `docs-deploy` job in `ci.yml` pushes to the `gh-pages` branch after a
   green CI run. retexo's `pages.yml` builds a demo app that Shelver does not have.
8. **LLM backends:** vLLM, as in the paper, plus a `transformers` backend with the same answer grammar. The
   second backend serves small models and the CPU. OpenAI-compatible servers are not offered, since they do not
   return token probabilities under the grammar, which the decision scores need.
9. **Later, not in the first version:** a `review` module for automatic acceptance at a target precision, with
   Learn then Test thresholds (Appendix F.3), once the calibration results are in. A GUI (`shelver_gui`) comes
   later as well.

---

## 2. The API From the User's Side

### 2.1 Five Lines

```python
import shelver

data = shelver.load_dataset("my-data/")    # taxonomy.tsv, train.jsonl, dev.jsonl, test.jsonl
model = shelver.recommended(data.taxonomy).fit(data.train, dev=data.dev)
predictions = model.predict(["A study of the gaps between consecutive primes."])
print(predictions[0].top(5))               # candidates for a reviewer
print(shelver.evaluate(model, data.test))  # the readable report
```

### 2.2 Data

```python
from shelver import Corpus, Taxonomy

taxonomy = Taxonomy.from_tsv("taxonomy.tsv")
taxonomy                       # Taxonomy(1,234 nodes, 3 levels with 63 / 520 / 651 nodes)
taxonomy["11B05"]              # Node(id='11B05', name='Density, gaps, topology', parent='11B', level=3)
taxonomy.children("11B")       # ('11B05', '11B13', ...)
taxonomy.ancestors("11B05")    # ('11B', '11')
taxonomy.path_text("11B05")    # 'Number theory > Sequences and sets > Density, gaps, topology'
taxonomy.close(["11B05"])      # frozenset({'11', '11B', '11B05'})

# Other sources
Taxonomy.from_edges([("11", "11B"), ("11B", "11B05")], names={"11": "Number theory", ...})
Taxonomy.from_frame(df, node="node", parent="parent", name="name")
Taxonomy.from_paths(["Science > Mathematics > Number theory", ...])   # ids made from the paths

train = Corpus.from_jsonl("train.jsonl", taxonomy=taxonomy)
train                          # Corpus(500 labelled documents, 3.4 labels per document, 412 of 1,234 nodes seen)
train[0]                       # LabelledDocument(id='d1', text='A study of ...', labels={'11', '11B', '11B05'})
train.label_counts()           # Counter: training documents per node
train.sample(500, seed=13)     # the same 500 documents as the research subsets

Corpus.from_records([{"id": "d1", "text": "...", "labels": ["11", "11B"]}], taxonomy=taxonomy)
Corpus.from_frame(df, text="abstract", labels="msc", id="doi", taxonomy=taxonomy)
Corpus.from_texts(["...", "..."])                      # unlabelled, for prediction
```

`Corpus.sample(n, seed)` shuffles the documents with `random.Random(seed)` and takes the first `n`, exactly as
`hmc/data/subsets.py` does. Seed 13 gives the nested subsets, and draw k of the 500-document setting uses seed
12 + k.

`Corpus.from_jsonl` reads one file. `shelver.load_dataset(folder)` reads a dataset folder in the research format
and returns `Dataset(taxonomy, train, dev, test)`, with missing splits as `None`. The sketch in the brief read
three files in one call and returned a tuple. One file per call keeps one return type.

### 2.3 Training

```python
from shelver import HGLiClassConfig, HierarchicalGLiClass

model = HierarchicalGLiClass(taxonomy).fit(train, dev=dev)       # recommended preset
model = HierarchicalGLiClass(taxonomy, preset="paper")           # the main runs of the paper
model = HierarchicalGLiClass(taxonomy, children="relevance", depth=2, epochs=1)   # keyword shortcuts
model = HierarchicalGLiClass(taxonomy, config=HGLiClassConfig(children="relevance", depth=2))
model = HierarchicalGLiClass(taxonomy, device="cpu")             # runtime: device, precision, batch size

model                          # HierarchicalGLiClass(model='large', children='relevance', depth=2;
                               #   fitted on 500 documents; threshold 0.42 tuned on 500 dev documents)
model.settings                 # {'expand_threshold': 0.1, 'max_children': 5, 'per_doc_norm': True, ...}
model.history                  # per epoch: training loss, dev hF1, seconds
```

The rules for configuration:

- Every keyword shortcut is a field of the method's config. An unknown keyword raises an error that lists the
  close matches.
- `config=` takes a complete config, and `preset=` starts from a named preset. Keywords override either.
- The device, the precision and the inference batch size (`device`, `precision`, `inference_batch_size`) are
  runtime choices. They are not part of the config, are not saved with the model, and `load` takes them again.
  By default the device is the GPU if there is one, the precision is that of the paper's runs on a GPU (bf16,
  fp16 for bge-m3) and fp32 on a CPU, and each method has its own inference batch size. No config field shares
  a name with a runtime choice.
- The seed is in the config. Training keeps the caller's random state.

`fit` does the following, in this order:

1. It converts and validates the inputs (Section 2.8).
2. It holds out a development set if none is given (Section 1, item 6).
3. It stores the training documents per node, which the frequency bands of a report need.
4. It trains. Methods trained with early stopping evaluate dev hF1 after every epoch.
5. It calls `tune(dev)`, which chooses the inference settings and the decision threshold.

`fit` returns `self`. Progress bars are on by default (`progress=False` turns them off). The log gives the
training loss and the dev hF1 per epoch. Callbacks are optional:

```python
from shelver.callbacks import EarlyStopping, PrintMetrics
model.fit(train, dev=dev, callbacks=[EarlyStopping(patience=3)])
```

### 2.4 Zero-Shot and Tuning

```python
from shelver import ZeroShotGLiClass

zs = ZeroShotGLiClass(taxonomy)          # usable at once, with default settings and threshold
zs.predict(texts)                        # warns once: settings and threshold not tuned
zs.tune(dev)                             # chooses expand threshold, max children, normalisation, threshold
zs.fit(dev=dev)                          # the same; fit is optional for zero-shot methods

model = HierarchicalGLiClass(taxonomy).fit(dev=dev)   # no training documents: zero-shot with children texts
```

`tune(dev, **overrides)` also takes inference fields of the config. One trained model can therefore be tuned as
both variants of the paper:

```python
model = HierarchicalGLiClass(taxonomy, preset="paper").fit(train, dev=dev)        # top-down
model.tune(dev, bottom_up=(0.6, 0.8, 1.0))                                        # bottom-up flow
```

### 2.5 Prediction

```python
predictions = model.predict(["A study of the gaps between consecutive primes.", "..."])
predictions                    # Predictions(2 documents, threshold 0.42, 3.0 labels per document)
predictions[0]                 # by position; predictions["d17"] by document id
predictions[0].labels          # ('11', '11B', '11B05'): above the threshold, ancestors added
predictions[0].top(5)          # five Candidates, best first
predictions[0].scores          # {node: score}, the top 200 nodes
predictions.with_threshold(0.3)
predictions.to_frame()         # pandas: id, node, name, level, path, score, predicted
predictions.to_jsonl("predictions.jsonl.gz")        # the research format: {"id", "scores": [[node, score], ...]}
Predictions.read_jsonl("predictions.jsonl.gz", taxonomy)

model.predict_scores(texts)    # low level: one {node: score} dict per document
```

A `Prediction` prints as a small table for a reviewer:

```
Prediction('d17', 3 labels above 0.42)
  0.97  11      Number theory
  0.81  11B     Number theory > Sequences and sets
  0.55  11B05   Number theory > Sequences and sets > Density, gaps, topology
  0.31  11N05   Number theory > Multiplicative number theory > Distribution of primes
  0.12  11A41   Number theory > Elementary number theory > Primes
```

### 2.6 Evaluation

```python
from shelver import evaluate

report = evaluate(model, test)               # predicts test, uses the model's threshold
report = evaluate(predictions, test)         # predictions made elsewhere
report = evaluate(predictions, test, train=train)   # training counts for the frequency bands
print(report)
```

```
Report on 1,000 test documents, threshold 0.42 (tuned on dev)

             hP     hR    hF1   macro F1
overall    ##.#   ##.#   ##.#       ##.#

macro F1 per level              F1 per training-frequency band (precision / recall, AP)
  level 1  ##.#   (7 nodes)       0 documents    ##.#  (##.# / ##.#, AP ##.#)
  level 2  ##.#  (46 nodes)       1 to 9         ##.#  (##.# / ##.#, AP ##.#)
  level 3  ##.#  (77 nodes)       10 to 99       ##.#  (##.# / ##.#, AP ##.#)
                                  100 or more    ##.#  (##.# / ##.#, AP ##.#)

inconsistency ##.%, ##.# predicted nodes per document, ##.% documents without a prediction
```

Values are fractions in the object (`report.hf1`) and percentages in print. `report.per_level`,
`report.bands`, `report.nodes` (a DataFrame with tp, fp, fn, F1 and training documents per node) and
`report.to_dict()` give the details.

```python
other = evaluate(Hydra(taxonomy).fit(train, dev=dev), test)
print(report.compare(other))
```

```
HierarchicalGLiClass minus Hydra on 1,000 test documents
paired bootstrap over documents, 1,000 resamples, 95% intervals

                      difference   interval
hF1                        +##.#   [+##.#, +##.#]
macro F1                   +##.#   [+##.#, +##.#]
band 0 documents           +##.#   [+##.#, +##.#]
band 1 to 9                +##.#   [+##.#, +##.#]
...
```

Several methods in one table:

```python
table = shelver.compare([HierarchicalGLiClass(taxonomy), Hydra(taxonomy), ZeroShotGLiClass(taxonomy)],
                        train, dev, test)
print(table)              # one row per method; arrows mark significant differences to the first
table.to_frame()
```

The research protocol, with one threshold tuned on dev predictions and applied to test predictions:

```python
threshold, dev_hf1 = shelver.tune_threshold(dev_predictions, dev)
report = evaluate(test_predictions.with_threshold(threshold), test)
```

### 2.7 Saving, Loading and a Growing Taxonomy

```python
model.save("my-model/")
model = shelver.load("my-model/")                  # any method; or HierarchicalGLiClass.load(...)

model.taxonomy.add_node("11B99", parent="11B", name="Prime gaps, other")
model.predict(texts)                               # the new node is scored, without retraining

hydra.taxonomy.add_node(...)
hydra.predict(texts)   # warns once: Hydra cannot score the 1 node added after training (11B99), it scores 0;
                       # HierarchicalGLiClass and the zero-shot methods can
```

`Taxonomy.add_node` is the only change a taxonomy allows after it is built. It raises the taxonomy's version
number, and a model rebuilds its derived structures (label texts, chunks, token counts, node embeddings) the next
time it predicts. A saved model stores its taxonomy, including the added nodes.

### 2.8 Forgiving Inputs, Clear Errors

`fit`, `tune`, `predict` and `evaluate` accept a string, a list of strings, a list of dicts, a pandas
DataFrame, a path to a JSONL file, a `Document`, or a `Corpus`. One function, `shelver.inputs.as_corpus`,
converts them all, so method code only ever sees a `Corpus`. Validation happens there and in `Taxonomy`, before
any model is loaded. Examples of the messages:

```
LabelError: document 'd17' (train.jsonl, line 17) has label '11B05' without its parent '11B'.
Labels must include every ancestor of a node. Pass add_ancestors=True to Corpus.from_jsonl to add them.

UnknownNodeError: document 'd3' has label '11B5', which is not in the taxonomy. Did you mean '11B05'?

MissingExtraError: Annif needs the 'lexical' extra. Install it with: pip install "shelver[lexical]"

ExternalMethodError: HiLL runs in its own environment, which is not set up yet.
Run: shelver external setup hill

EmptyCorpusError: the development set is empty. Pass at least about 100 labelled documents as dev,
or leave dev out to hold out 10% of the training documents.

TaxonomyError: taxonomy.tsv, line 41: node '11B05' has level 2, but its parent '11B' has level 2.
```

### 2.9 For Researchers

The pieces of the training loop are importable and replaceable:

```python
from shelver.methods.hierarchical_gliclass import HierarchicalGLiClass, items, losses, label_texts

model = HierarchicalGLiClass(taxonomy, loss=losses.bce_with_rank(weight=1.0),
                             children=label_texts.RelevanceChildren(depth=2, words=40))
```

Plug-in objects like these are passed to the constructor. Config fields are strings and numbers, so that a
config can be saved. A saved model records the import path of a custom plug-in.

### 2.10 Command Line

```bash
shelver methods                                       # the method table
shelver train hierarchical-gliclass --data my-data/ --out my-model/ --set children=relevance --set depth=2
shelver train zero-shot-gliclass --dev my-data/dev.jsonl --taxonomy my-data/taxonomy.tsv --out zs/
shelver predict my-model/ new.jsonl --out predictions.jsonl.gz [--threshold 0.4] [--top 200]
shelver evaluate my-model/ my-data/test.jsonl
shelver evaluate predictions.jsonl.gz --gold test.jsonl --taxonomy taxonomy.tsv \
    --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl       # the research protocol
shelver external setup hill                           # environments of the out-of-process methods
```

### 2.11 What I Took From scikit-learn, transformers and locisimiles

- **From scikit-learn:** `fit` returns `self`, the same verbs for every method, and configs that are plain data.
  Not taken: the trailing underscores on fitted attributes and the bare arrays as results.
- **From `transformers` pipelines:** one call from raw text to a result, and automatic device and batch size.
  Not taken: the task strings and the loosely typed `**kwargs`.
- **From locisimiles:** the evaluator as an object with readable tables, and the preconfigured classes.
  Not taken: the many class aliases, the separate trainer and pipeline classes, and results cached on the
  pipeline (`to_csv` without arguments).

---

## 3. Core Data Model

| Object | Kind | Holds |
|---|---|---|
| `Node` | frozen dataclass | `id`, `name`, `parent`, `level` |
| `Taxonomy` | class, append-only | nodes, children, ancestors, descendants, levels, `path`, `path_text`, `close`, `is_closed`, `add_node`, `version`, `to_tsv`, `without(nodes)` for held-out nodes |
| `Document` | frozen dataclass | `id`, `text` |
| `LabelledDocument` | frozen dataclass, subclass of `Document` | adds `labels: frozenset[str]` |
| `Corpus` | immutable sequence | documents, `taxonomy`, `ids`, `texts`, `labels`, `label_counts`, `sample`, `split`, `subset`, `drop_labels`, `describe`, `to_jsonl`, `to_frame` |
| `Dataset` | named tuple | `taxonomy`, `train`, `dev`, `test` |
| `Candidate` | frozen dataclass | `node`, `name`, `path`, `level`, `score` |
| `Prediction` | frozen dataclass | `id`, `scores`, `threshold`, a reference to the taxonomy; `labels`, `raw_labels`, `top(k)`, `is_consistent` |
| `Predictions` | immutable sequence | `Prediction` objects, `threshold`; indexing by position or id, `with_threshold`, `to_frame`, `to_jsonl`, `read_jsonl` |
| `Report` | frozen dataclass | the metrics of Section 6, per-document counts for the bootstrap, `compare`, `to_dict` |
| `Comparison`, `ComparisonTable` | frozen dataclasses | differences with intervals |

`ROOT` is implicit and reserved as an id. Node ids are strings. A node without a name uses its id as its name, as
in `hmc/zeroshot/common.py`.

---

## 4. The Method Interface

```python
class Classifier(ABC):
    info: ClassVar[MethodInfo]              # registry entry (Section 7)
    config_class: ClassVar[type[Config]]
    presets: ClassVar[dict[str, dict]]      # at least "default"

    def __init__(self, taxonomy, config=None, *, preset="default", device="auto",
                 precision="auto", batch_size="auto", progress=True, **overrides): ...

    # The verbs, the same for every method
    def fit(self, train=None, dev=None, *, callbacks=()) -> Self: ...
    def tune(self, dev, **inference_overrides) -> Self: ...
    def predict(self, docs, *, threshold=None, top=200) -> Predictions: ...
    def predict_scores(self, docs, *, top=200) -> list[dict[str, float]]: ...
    def evaluate(self, test, **kwargs) -> Report: ...
    def save(self, path) -> Path: ...
    @classmethod
    def load(cls, path, *, device="auto") -> Self: ...

    # State after fit or tune
    taxonomy: Taxonomy
    config: Config
    threshold: float          # tuned, or the method's default before tuning
    settings: dict            # tuned inference settings
    label_counts: Counter     # training documents per node
    history: list[dict]

    # What a method implements
    def _train(self, train, dev, callbacks) -> None: ...      # trained methods only
    def _score(self, corpus, *, top) -> list[dict[str, float]]: ...
    def _tune(self, dev) -> dict: ...                         # default: threshold only
    def _save_state(self, folder) -> None: ...
    def _load_state(self, folder) -> None: ...
```

- **Threshold.** The decision threshold is one global score threshold, tuned on dev for hF1 over the research
  grid (Section 6). Before tuning, a method uses its documented default, and `predict` warns once.
- **Tuning by replay.** The GLiClass methods and the LLM traversal walk the development documents once with the
  loosest setting of the grid and record every decision. Every other setting is then evaluated exactly by
  replaying the walk on the recorded decisions, as in the research code.
- **Saved model folder.**
  - `shelver.json`: Shelver version, method name, config, preset, threshold, settings, training counts per node,
    history and the import paths of plug-ins;
  - `taxonomy.tsv`;
  - `model/`: the weights, with `save_pretrained` and safetensors;
  - optional caches, such as node embeddings as `.npy`.
- **New nodes.** A method declares `info.new_nodes`. Methods with one output per node score a node added after
  training as 0, and warn once.

---

## 5. The Hierarchical GLiClass

### 5.1 Modules

```
methods/hierarchical_gliclass/
  __init__.py       re-exports
  config.py         HGLiClassConfig and the presets
  label_texts.py    path texts; children: none, static, relevance (depth 1 or 2), random; ChildrenSelector
  tree.py           chunks of every inner node within the token budget (gliclass_zs.Tree)
  items.py          training items: the root, gold inner nodes, random wrong branches (hgli.build_items)
  losses.py         binary cross-entropy, rank loss (C), logit adjustment (D), prior logits
  training.py       the training loop: AdamW, warmup and linear decay, accumulation, clipping, bf16
  walk.py           the batched top-down walk, select and replay (gliclass_zs.traverse and replay)
  decoding.py       path product, bottom-up flow, per-document normalisation, decoders E and G
  extensions.py     entry points (H+), direct score (J), random walks averaged (K1), model ensemble (K2)
  tuning.py         the grid over walk settings by replay, with the exact threshold sweep
  model.py          HierarchicalGLiClass, the public class
```

The GLiClass scorer is shared with `ZeroShotGLiClass` and lives in `shelver/backbones/gliclass.py`. It wraps
`GLiClassModel` and `UniEncoderZeroShotClassificationPipeline.prepare_inputs`, which cut the text to the token
budget and run length-sorted batches. The bge-m3 encoder for relevance children, entry points and the direct
score is shared with `EmbeddingSimilarity` and lives in `shelver/backbones/embedder.py`.

### 5.2 Config Fields and Research Defaults

| Group | Field | Default (preset "paper") | Research flag or source |
|---|---|---|---|
| backbone | `model` | `"large"`; also `"base"`, `"edge"` or a Hub id | `--model`, revisions pinned per size |
| | `language` | `"en"`; `"multi"` picks the multilingual family | `MULTILINGUAL_DATASETS` |
| | `max_length`, `min_text_tokens`, `chunk_size` | 1,024, 256, 32 | `gliclass_zs.py` |
| label texts | `children` | `"static"`; `"none"`, `"relevance"`, `"random"` | `--labels` (pilot) |
| | `depth`, `words` | 1, 20 | `--depth`, `--words` |
| | `embedder` | `"BAAI/bge-m3"` at a pinned revision | wave-4 cache |
| training | `lr`, `weight_decay` | 1e-5, 0.01 | `hgli.py` |
| | `batch_size`, `grad_accum` | 4, 2 | |
| | `warmup`, `max_grad_norm` | 0.06, 1.0 | |
| | `epochs` | `None`: 3 up to 2,000 documents, else 1 | `--epochs 0` |
| | `max_items` | 400,000 per epoch above 2,000 documents | `--max_items` |
| | `negatives` | 2 | `--neg` |
| | `rank_weight` | 0.0 | C, `--rank_weight` |
| | `logit_adjustment` | 0.0 | D, `--tau` |
| | `seed` | 1 | `--seed` |
| tuning | `expand_thresholds` | (0.05, 0.1, 0.2, 0.3) | `GRID_T` |
| | `max_children` | (3, 5) | `GRID_K` |
| | `per_doc_norm` | (False, True) | |
| | `bottom_up` | (0.0,); the variant with flow uses (0.6, 0.8, 1.0) | `LAMS_BU` |
| | `entry_points` | 0; the pilot used 20 | H+, `--entries` |
| | `direct`, `direct_weights` | 0 and (0.5, 0.8, 1.0); the pilot used 48 | J, `--direct`, `BETAS` |
| | `walks` | 1; the pilot used 5 with random children | K1, `--k1` |
| | `decoder` | `"walk"`; `"relative"` (E, rho grid), `"expected_hf1"` (G, alpha grid) | `i31_decode.py` |
| | `dev_max` | 1,000 | `--dev_max` |

Presets: `"paper"` (the main runs), `"paper-bottom-up"`, and the pilot variants, such as `"relevance-2"`
(A2: relevance, depth 2, 40 words) and `"relevance-2-bottom-up"`. `"recommended"` points to one of them; until
the pilot is final I set it to `"relevance-2-bottom-up"`, the leader on zbMATH (seed 1). The model ensemble K2
is a classmethod, `HierarchicalGLiClass.ensemble([m1, m2, m3])`. It averages path probabilities and is tuned on
dev like a single model.

### 5.3 Faithful-Port Notes

These details decide whether Shelver reproduces the research numbers:

1. **Prediction replays the loosest walk.** `hgli.py` walks the test documents with the loosest setting of the
   grid and decodes with the tuned setting (`apply`). With the bottom-up flow, this differs from a direct walk
   with the tuned setting: the flow sees the decisions of the deeper nodes that the loose walk visited. Shelver
   keeps the replay.
2. **Out-of-memory batches are skipped and counted in training**, as in the research code, with a warning.
3. **Teacher-forced decisions** (`decisions_*.jsonl.gz` for the error analysis) are an option for
   researchers, `model.decisions(corpus)`. They are not part of `predict`.
4. **The threshold sweep is vectorised, with identical results.** A node is in the closed prediction if and only
   if the largest score in its subtree reaches the threshold. Therefore the counts for every threshold of the
   grid come from one sorted pass. Ties go to the smallest threshold, as in `tune_threshold`. The tuning grids
   of the pilot multiply to hundreds of settings, and the pure-Python loop would take minutes per setting on
   large taxonomies.

---

## 6. Evaluation

`shelver/evaluation/` ports `hmc/evaluate.py` line by line and keeps its function names inside the module:

- **Closure:** `close`, and `predicted_sets` with the `s >= threshold` rule and nodes outside the taxonomy
  ignored.
- **Hierarchical scores:** hP, hR and hF1 as micro scores over ancestor-closed sets.
- **Macro F1:** over the nodes in the test gold, overall and per level, with the node counts per level.
- **Inconsistency:** documents whose thresholded prediction misses a parent before closure.
- **Other counts:** predicted nodes per document, documents without a prediction, and tp, fp and fn per node.
- **The threshold grid:** 0.01 to 0.99 in steps of 0.01, plus 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3 and 7e-3.
  `tune_threshold` keeps the first best threshold in ascending order.

Frequency bands follow `explore/i30_errors.py`:

- Nodes are grouped by training documents per node: 0, 1 to 9, 10 to 99, and 100 or more.
- Precision, recall and F1 count the (document, node) pairs of a band at the report's threshold.
- Average precision is computed on the max-propagated scores, so it needs no threshold.

The research code takes the threshold from cross-fitting over two halves of dev. The library uses the report's
threshold. The definitions are otherwise the same.

The paired bootstrap follows `explore/i31_eval.py`:

- documents are resampled, 1,000 times with seed 13;
- the intervals are 95% percentile intervals;
- it covers hF1, the bands and macro F1 (the paper tests macro F1 as well).

**Parity test.** `tests/fixtures/tiny/expected_metrics.json` holds the output of `hmc/evaluate.py` on the
fixture predictions. A small script generates it once from a local research checkout, and the path to that
checkout is an argument, so no path enters the repository. The test compares every field to 1e-12. A second
test runs only when the environment variable `SHELVER_HMC_PATH` is set. It imports `hmc.evaluate` and compares
the two on random predictions.

---

## 7. Methods, Registry and the Recommended Method

### 7.1 Method Matrix

hF1 at 500 training documents comes from the paper's results once they are final; the column stays empty
until then.

| Family | Class | Registry name (research name) | Kind | Implementation | Extra | GPU | New nodes | Paper | hF1 at 500 |
|---|---|---|---|---|---|---|---|---|---|
| Ours | `HierarchicalGLiClass` | `hierarchical-gliclass` (`hgli`, `hgli_bu`) | trained, or zero-shot without training | native, our code | none | recommended | yes | Section 4.3 | pending |
| Zero-shot | `ZeroShotGLiClass` | `zero-shot-gliclass` (`gliclass`) | zero-shot | native, our code | none | recommended | yes | Stepanov et al. 2025 | pending |
| Zero-shot | `EmbeddingSimilarity` | `embedding-similarity` (`emb`) | zero-shot | native, our code | none | recommended | yes | Chen et al. 2024 (bge-m3) | pending |
| LLM | `LLMTraversal` | `llm-traversal` (`qwen`, `mistral`) | zero-shot | native, our code | `llm` | required | yes | Yang et al. 2025; Mistral AI 2025 | pending |
| LLM | `LLMRetrievalTraversal` | `llm-rag` (`qwen_rag`) | few-shot | native, our code | `llm` | required | yes | Lewis et al. 2020; Chen et al. 2024 | pending |
| LLM | `LLMAgent` | `llm-agent` (`qwen_agent`) | few-shot | native, our code | `llm` | required | yes | Yao et al. 2023 | pending |
| Flat | `FlatBert` | `flat` | trained | native, written from the paper | none | recommended | no | Plaud et al. 2024 | pending |
| Flat | `ConditionalBert` | `conditional` (`cond`) | trained | native, written from the paper | none | recommended | no | Plaud et al. 2024 | pending |
| Level-wise | `Hydra` | `hydra` | trained | native, written from the paper (MIT original) | none | recommended | no | Karl and Scherp 2025 | pending |
| Baseline | `LabelPrior` | `label-prior` | trained (counts only) | native | none | no | no | Section 4.2 | pending |
| Lexical | `NameMatch` | `name-match` | zero-shot | native, our code (`explore/common.py`) | none | no | yes | Appendix F.7 | n.a. |
| Lexical | `Annif` | `annif` | trained | wrapped, PyPI package | `lexical` | no | no | Suominen 2019 | pending |
| Combination | `Hybrid` | `hybrid` | combination | native, our code (`hmc/hybrid.py`) | as members | as members | partly | Section 4.2 | pending |
| Combination | `Fusion` | `fusion` | combination | native, our code (`explore/i01_stacking.py`) | as members | as members | partly | Appendix F.7 | pending |
| XMC | `MatchXML` | `matchxml`, `matchxml-learned` | trained | out of process, no licence | external | required | no | Ye et al. 2024 | pending |
| XMC | `UniDEC` | `unidec` | trained | out of process, no licence file | external | required | no | Kharbanda et al. 2025 | pending |
| Structure | `HiLL` | `hill` | trained | out of process, MIT, old pins | external | required | no | Zhu et al. 2024 | pending |
| Generative | `Radar` | `radar` | trained | out of process, no licence | external | required | no | Younes et al. 2024 | pending |

Why each method is native or wrapped:

- **Native, our code:** the logic is ours and small. This covers the GLiClass walk and our method, the
  embedding baseline, the LLM traversal with RAG and agent (about 1,800 lines on vLLM), the name match, the
  hybrid and the fusion.
- **Native, written from the paper:**
  - Flat and conditional are a BERT encoder with one output per node: a sigmoid, a conditional sigmoid, or a
    conditional softmax with logit adjustment.
  - HYDRA-style heads are one shared encoder with one sigmoid head per level, a separate learning rate for the
    heads, and early stopping on dev hF1.
  - Each is under 300 lines. revisitingHTC has no licence, and HYDRA's code is MIT but small enough to write
    fresh.
- **Wrapped, in process:** Annif is a maintained PyPI package with a CLI and a Python API.
- **Out of process:** MatchXML, UniDEC, HiLL and RADAr are large research codebases with old pins, on GitHub
  only (Section 1, items 3 and 4). Our drivers (`train_predict.py` for HiLL, RADAr and UniDEC, about 450 lines
  each) are our code and ship with Shelver.

### 7.2 Registry

```python
shelver.list_methods()                    # MethodTable: prints as a table, .to_frame()
shelver.get_method("hydra")          # the class; research names work as aliases ("hgli", "cond", ...)
shelver.create("hydra", taxonomy, epochs=5)
```

Every class registers itself with a decorator and a frozen `MethodInfo`. The fields are: name, aliases,
family, kind, training data ("none", "a few hundred documents or more", ...), GPU ("no", "recommended",
"required"), extras, new nodes, implementation, paper reference and status ("available" or "planned"). The CLI
command `shelver methods` prints the same table.

### 7.3 Recommended Method

```python
# shelver/recommended.py
RECOMMENDED = Recommendation(method="hierarchical-gliclass", preset="relevance-2-bottom-up",
                             note="recommended, settings may change")

def recommended(taxonomy, **overrides) -> Classifier: ...
```

`HierarchicalGLiClass` resolves its preset `"recommended"` through this constant. The README's quick start, the
docs' "Choosing a method" page and the `shelver methods` table all read it.

---

## 8. Out-of-Process Methods

`shelver/methods/external/` holds one class per method, a shared base class and the environments:

- **`shelver external setup <method>`** clones the original repository at the commit of the paper's runs
  into `~/.cache/shelver/external/<method>/code` (`SHELVER_EXTERNAL_HOME` moves it). It applies our
  patches, creates a virtual environment with the Python version and the pins of the paper's runs (with uv
  when it is installed), and records the repository, the commit and the licence status in
  `environment.json`. **`shelver external register`** records an existing checkout and Python instead.
- **The drivers** ship as package data (`methods/external/drivers/`): the research drivers of the paper's
  runs with a save mode and a CPU fallback, and `shelver_driver.py` with a `train` and a `predict`
  command. The original code is never shipped.
- **`fit`** writes `taxonomy.tsv`, `train.jsonl` and `dev.jsonl` to a temporary folder and runs
  `shelver_driver.py train` in the method's environment. The driver trains, keeps the epoch with the best
  dev hF1, saves the model and writes the dev scores, on which Shelver tunes the threshold. **`predict`**
  runs `shelver_driver.py predict` with the documents and reads `predictions.jsonl.gz`.
- **`save`** copies the model folder into `external/` of the Shelver folder; the output of every driver
  run goes to `driver.log` there.
- **Missing environment:** an `ExternalMethodError` names the setup command.
- **Commits, licences and Python versions** are listed on the docs page of the four methods.

## 9. Module Tree

The tree as built (revised after the code review of 8 Dec 2026):

```
src/shelver/
  __init__.py              public API; method classes load on first use (module __getattr__)
  _version.py              __version__, set by the release workflow
  taxonomy/                tree.py (Node, Taxonomy), readers.py (TSV, edges, DataFrames, paths),
                           validation.py (ROOT, ids, parents, cycles, levels)
  documents.py             Document, LabelledDocument
  corpus/                  corpus.py (Corpus), readers.py (JSONL, dicts, DataFrames),
                           validation.py (the label check)
  datasets.py              Dataset, load_dataset, load_example
  inputs.py                as_corpus: the one conversion layer
  predictions.py           Candidate, Prediction, Predictions, TOP_NODES, top_scores, top_columns
  io.py                    JSONL, TSV, gzip and UTF-8 JSON readers and writers
  config.py                Config, resolve_config, Runtime (device, precision, inference batch)
  callbacks.py             Callback, EarlyStopping, PrintMetrics, notify
  catalogue.py             MethodInfo and one entry per method, with the module of its class
  registry.py              MethodTable, methods, get_method, create, recommended
  recommended.py           RECOMMENDED: which method and preset are recommended (data only)
  errors.py                ShelverError and its subclasses
  cli.py                   shelver methods, train, predict, evaluate, external
  utils/
    device.py              the device, torch dtypes and autocast
    extras.py              require: MissingExtraError
    logging.py             the "shelver" logger and progress bars
    workdir.py             temporary work folders removed with their model
  backbones/
    gliclass.py            the GLiClass scorer (cut texts, passes, batches)
    embedder.py            the bge-m3 dense encoder, the Encoder protocol, NodeVectors
  evaluation/
    metrics.py             the port of hmc/evaluate.py, and the threshold grid
    thresholds.py          propagation and the exact sweep
    bands.py               training-frequency bands
    bootstrap.py           paired bootstrap
    report.py              Report, Comparison, ComparisonTable
    evaluate.py            evaluate, compare, tune_threshold
  methods/
    base.py                Classifier
    persistence.py         the saved model folder
    members.py             fitting, saving and loading the members of a combination
    schedules.py           the epoch cap and the patience of the paper's runs
    encoder.py             EncoderMethod: the trained baselines' encoder, heads and training loop
    baselines/label_prior.py
    zeroshot/embedding.py  (zero-shot GLiClass lives with the walk, below)
    hierarchical_gliclass/ walker.py (GLiClassWalker, WalkConfig), model.py, ensemble.py,
                           zero_shot.py, config.py, label_texts.py, tree.py, items.py,
                           losses.py, training.py, walk.py, decoding.py, extensions.py, tuning.py
    flat/flat.py, flat/conditional.py
    levelwise/hydra.py
    llm/engine.py (LLMMethod, LLMEngineConfig), llm/backends.py, llm/prompts.py,
      llm/traversal.py, llm/rag.py (RetrievalIndex), llm/agent.py
    lexical/name_match.py, lexical/annif.py
    combination/hybrid.py, combination/fusion.py
    external/base.py, external/methods.py, external/environments.py, external/drivers/
tests/
  conftest.py, fakes.py    the example data and fakes of the models
  fixtures/tiny/           taxonomy.tsv, train, dev and test JSONL, predictions, expected_metrics.json
  test_*.py                Section 12; test_contracts.py holds the package-wide contracts
docs/                      Section 11
examples/                  train_500.py, zero_shot.py, evaluate_dev.py, new_nodes.py
```

Files follow `AGENTS.md`, which copies retexo's conventions:

- the path comment on the first line, then the module docstring;
- full-width banners between sections;
- one concern per file, split at about 400 lines;
- Google-style docstrings with a runnable example for each public class;
- frozen dataclasses for configs;
- re-exports in `__init__.py`.

---

## 10. Dependencies and Extras

| Install | Contains | Notes |
|---|---|---|
| base | `numpy>=2`, `torch>=2.4`, `transformers>=5,<6`, `gliclass>=0.1.22,<0.2`, `scikit-learn`, `pandas>=2`, `tqdm` | `huggingface-hub` and `safetensors` come with `transformers` |
| `llm` | `vllm>=0.30` on Linux | vLLM 0.34 accepts `transformers` 5.16 to 5.22; the paper used vLLM 0.15.1 |
| `lexical` | `annif[omikuji]>=1.5,<2` | Python 3.11 or newer |
| `docs` | `mkdocs`, `mkdocs-material`, `mkdocstrings[python]` | |
| `dev` | `pytest`, `pytest-cov`, `poethepoet`, `ruff`, `mypy`, `pre-commit`, `python-semantic-release`, `build`, `twine`, and the docs packages | as in locisimiles |
| `gui` | later | `shelver_gui` |

The out-of-process methods have no extra (Section 8).

---

## 11. Tooling, CI/CD, Release and Docs

**Copied from locisimiles and retexo:**

- **Package build:** `pyproject.toml` with `poetry-core`, poe tasks (`test`, `test-cov`, `lint`, `format`,
  `format-check`, `typecheck`, `docs`, `docs-build`), ruff (line length 100, `target-version = "py310"` as in
  the conventions, the same select and ignore lists), mypy settings, and the semantic-release block.
- **Repository files:** `.pre-commit-config.yaml` from locisimiles (ruff, ruff-format, mypy, file hygiene,
  conventional commits) and `.python-version` 3.12.
- **`ci.yml` from locisimiles,** plus the CPU-torch step and the package job from retexo. Its jobs:
  - Lint and Format (ruff 0.15.1);
  - Type Check;
  - Test on Python 3.11, 3.12 and 3.13, with `-m "not slow and not gpu"`;
  - Slow Tests on 3.12, with the Hugging Face cache kept between runs;
  - Docs Build (`--strict`);
  - Package Build;
  - Deploy Docs to `gh-pages`.
- **`release.yml` from locisimiles:** semantic-release after a green CI run on `main`, then PyPI through
  trusted publishing.
  - The version starts at 0.0.0, so the first `feat:` commit releases 0.1.0.
  - The `pypi` environment requires Julian's approval, so nothing reaches PyPI without his go.
- **Commit messages** are conventional commits (`feat:`, `fix:`, `docs:`), as in locisimiles and retexo, which
  semantic-release needs. There are no AI traces anywhere.
- **Other files:** `AGENTS.md`, `README.md`, `DEVELOPMENT.md`, `DOCUMENTATION.md`, `CHANGELOG.md` and `LICENSE`
  (MIT, author line as in locisimiles).

**Settings Julian adds himself.** I never create or read tokens.

1. A repository secret `GH_TOKEN`: a fine-grained token with contents write access to `julianschelb/shelver`,
   for semantic-release.
2. A pending trusted publisher on pypi.org. Project `shelver`, owner `julianschelb`, repository `shelver`,
   workflow `release.yml`, environment `pypi`. A pending publisher does not reserve the name; the first upload
   does.
3. A GitHub environment `pypi`, with Julian as required reviewer.
4. GitHub Pages from the `gh-pages` branch, after the first docs deploy has created it.
5. Optionally, branch protection on `main` that requires the CI jobs.
6. The repository variable `RELEASE_ENABLED` set to `true` when releases should start (added on
   7 Dec 2026, so that a push of `feat:` commits releases nothing before Julian's go).

**Docs** use mkdocs-material with mkdocstrings, the theme and stylesheet of locisimiles. Their pages:

- **Home:** the problem and who it is for.
- **Getting Started:** the snippet of Section 2.1, run end to end on the fixture data.
- **Choosing a Method:** by the number of training documents and the taxonomy size, with the method matrix.
- **Methods:** one page per family, in plain words, with the paper's findings.
  - The hierarchical GLiClass;
  - the zero-shot methods;
  - the LLMs;
  - flat and conditional;
  - level-wise;
  - lexical;
  - combinations;
  - the out-of-process methods.
- **Reference pages:** Data Format, Evaluation (every metric explained), Growing Taxonomies, Examples and CLI.
- **API Reference:** Taxonomy and data, Predictions, Methods, Evaluation and Registry.
- **Development.**

---

## 12. Test Plan

**Fixture.** A synthetic library taxonomy, written by me, with no private data:

- 15 nodes on 3 levels: Science and Arts; five subjects; eight topics.
- Two topics have no training document.
- 30 short documents: 14 for training, 8 for dev and 8 for test.
- Hand-made prediction files cover ties, inconsistent predictions, unknown nodes and missing documents.

**Fast tests** run on every Python version and need no download:

- **Taxonomy:** loading, validation messages, closure, paths, `add_node` and its version, and
  `without(nodes)`.
- **Corpus and inputs:** every input form, the label errors, `add_ancestors`, and `sample` against a
  reimplementation of `subsets.py`.
- **Predictions:** thresholds, closure, `top`, `to_frame`, and the JSONL round trip in the research format.
- **Evaluation:** parity with `expected_metrics.json`, the exact sweep against the loop of `tune_threshold` on
  random scores, bands, the bootstrap with a fixed seed, and the report text.
- **Registry and configs:** every registered class, aliases, presets, keyword overrides and unknown keywords.
- **Our method and the zero-shot walk with a `FakeScorer`** (word overlap), so these run without a model:
  - label texts for every `children` option;
  - training items;
  - the walk, replay and bottom-up flow;
  - decoders E and G, the entry points, the direct score and the ensembles;
  - the tuning by replay against brute force.
- **Persistence:** save and load for every native method, with the fake backbones.
- **CLI:** every command on the fixture.
- **The LLM grammar and the score per item,** with a fake backend.

**Slow tests** (`slow`) run in CI on Python 3.12, on the CPU with tiny models:

- GLiClass edge (`knowledgator/gliclass-edge-v3.0`, 32M parameters) for `ZeroShotGLiClass` and one epoch of
  `HierarchicalGLiClass`;
- tiny random BERT test models from the Hugging Face Hub for flat, conditional and HYDRA;
- a tiny encoder in place of bge-m3 for the embedding method and the relevance children;
- a tiny causal language model through the `transformers` backend for the LLM traversal;
- Annif, skipped when the extra is missing;
- the getting-started snippet end to end.

**GPU tests** (`gpu`) never run in CI. They cover the real models, vLLM, and the out-of-process methods.

**Research parity (Phase 4).** On a free GPU of the server, I train with the 500-document subset of BGC or WOS,
seed 1:

- `HierarchicalGLiClass(preset="paper")`, tuned as both variants, and `Hydra`;
- their dev hF1 is compared with the research runs' `dev_hf1`, with a target within about 0.5 points;
- `shelver evaluate` on the research prediction files must reproduce their `metrics.json` exactly.

The comparison goes into the Phase 4 report.

---

## 13. Phases

1. **Read and design:** this document and the README draft. Approved on 7 Dec 2026.
   Phases 2, 3 and 5 followed on 7 Dec; Phase 4 waits only for the training check on a GPU.
2. **Scaffold:**
   - `pyproject.toml`, tooling, the workflows, the docs skeleton, `AGENTS.md`, `CHANGELOG.md`;
   - the data model, the evaluation and the registry, with their tests;
   - `poe lint`, `poe typecheck` and `poe test` green locally.
3. **Methods, with tests alongside each:**
   - the hierarchical GLiClass, with every pilot variant as an option, and the zero-shot GLiClass that shares
     its backbone;
   - the embedding baseline, the name match and the label prior;
   - the LLM traversal, RAG and the agent;
   - flat, conditional and HYDRA;
   - Annif, the hybrid and the fusion;
   - the out-of-process methods.
4. **Research parity:** the check of Section 12, on the server's free GPU only, never touching the running
   tmux sessions.
5. **Docs and examples,** then a report of what is ported, wrapped and missing.

Nothing is committed or pushed until Julian asks. Nothing is published to PyPI until his go.

---

## 14. Changes During the Work

### Phase 2

- **The registry is a catalogue, not class decorators.** `shelver/catalogue.py` holds one `MethodInfo`
  per method with the module of its class, and `shelver/registry.py` imports a class only when it is asked
  for. Decorators would need every method module imported, and so `torch` and `gliclass`, just to list the
  methods. A test checks that `import shelver` loads none of `torch`, `scipy`, `pandas` and `gliclass`.
- **The example dataset ships with the package** as `shelver.load_example()`: 15 nodes on 3 levels and 30
  synthetic documents, two nodes without a training document. It is the test fixture and the data of the
  docs' examples, so that every example runs without downloads.
- **The label prior is part of Phase 2.** It is the reference implementation of the `Classifier`
  interface: the tests run fit, tune, predict, save, load, evaluate, the warnings and the CLI through it,
  without any model.
- **Ruff is pinned to 0.15.1 in the `dev` extra,** the version of CI and pre-commit, since newer releases
  format differently and the format check would disagree between a laptop and CI.
- **`scipy` is a declared base dependency.** The paired bootstrap uses sparse matrices; `scipy` came with
  `scikit-learn` already.
- **Label order in a prediction** is by level, then by score, best first.
- **`taxonomy` and `corpus` are small packages** (the class, its readers, its validation), so that each
  file stays near the 400 lines of `AGENTS.md`; `from shelver.taxonomy import Taxonomy` and
  `from shelver.corpus import Corpus` work as before.

---

### Phase 3

- **The four out-of-process methods followed at the end of Phase 3.** Their research drivers trained and
  predicted in one run and deleted their checkpoints, so each got a save mode (`--save_model`) and
  `shelver_driver.py` a predict mode that rebuilds the saved model as the research timing scripts do.
  They also got a CPU fallback for tests (the research drivers asserted a GPU). The epoch cap and the
  patience follow the research queue, which set them for these four as for the encoder baselines;
  MatchXML keeps patience -1. The MatchXML driver reads the dev documents in place of a test set through
  links in its own temporary folder, and keeps only the vectorizer and the label order of its converted
  data, so a saved model holds no training text.
- **The registry function is `shelver.list_methods()`,** not `shelver.methods()`: the function shadowed
  the subpackage `shelver.methods`, which broke `import shelver.methods.external...` and monkeypatching
  by module path.
- **The seed ensemble K2 is a method of its own** (``hierarchical-gliclass-ensemble``), so that it
  saves and loads like every other method; the catalogue has 20 entries.
- **Few-shot methods and combinations use training documents:** ``fit`` holds out a development set
  for them and fits the members of a combination.
- **``load`` passes the config by keyword,** so that combinations, whose second argument is a member,
  load correctly.
- **Training items visit gold nodes in id order,** where the research code iterated a set, whose
  order changes with Python's hash randomisation; a seed now gives the same items in every process.
- **The torch random state is restored after bge-m3 loads,** so that the training randomness follows
  the loading of GLiClass, as in the research code.
- **Relevance similarities use fp16-rounded vectors,** as the research caches did, so that rankings
  agree.
- **The prior of the conditional softmax with logit adjustment** is the share of the parent's training
  documents with the node, with add-one smoothing; the original's prior vector was not ported.
- **Annif falls back to Omikuji alone** when MLLM cannot train, which happens on small data.
- **The transformers backend of the LLMs** decodes incrementally, since decoding tokens one by one
  drops the leading spaces of SentencePiece tokenizers, and trims its cache with negative values, the
  only ones that ``transformers`` 5 accepts.

### Code Review (8 Dec 2026)

Three independent reviews (structure, readability, elegance), benchmarks and API walk-throughs found
about 85 points. Every confirmed point was fixed; the parity checks were run again afterwards
(Section 15).

- **Bugs.**
  - Trained methods predicted nothing before ``fit`` and only warned; they now raise
    ``NotFittedError``.
  - The ``batch_size`` keyword reached the runtime instead of the config; the inference batch is
    now ``inference_batch_size``, and a test keeps config fields and runtime keywords apart.
  - ``precision`` was accepted and ignored; it now reaches every backbone, and ``"auto"`` keeps
    each component's precision of the paper's runs on a GPU.
  - ``ZeroShotGLiClass`` crashed with ``direct`` or the decoders, which it inherited without
    using; it now has its own config (``ZeroShotGLiClassConfig``).
  - Retuning with ``entry_points`` or ``direct`` crashed, as the cached label texts had no node
    embeddings; the cache key now includes whether they are needed.
  - ``tune`` changed the config before it checked the documents; a failed tuning now keeps the
    config, the settings and the threshold. A failed second ``fit`` of an encoder method keeps
    the previous weights.
  - A callback that stopped training kept the later callbacks from running.
  - Saved models depended on the locale's encoding; every file is UTF-8, ``shelver.json`` is
    written last, a folder of other files is refused, and the hybrid's ``inf`` became ``None``,
    since strict JSON readers reject ``Infinity``.
  - Ties of equal scores came out in hash order, so a fusion differed between processes;
    ``predict_scores`` now orders ties by node id.
  - A taxonomy changed its node order on a TSV round trip; ``to_tsv`` writes the taxonomy's own
    order.
  - Annif leaked a work folder per fit, forgot whether MLLM trained, and failed with a bare
    ``ModuleNotFoundError`` without the extra; the agent embedded every document twice; the
    transformers backend copied its cache twice per prompt.
  - ``epochs=0`` was read as "unset", and training changed the caller's random state.
- **Structure.**
  - ``import shelver`` no longer imports the method families (55 ms instead of 72 ms).
  - The registry, the catalogue and the recommendation no longer import each other in circles;
    ``MethodInfo`` lives in the catalogue, ``recommended()`` in the registry, and the method owns
    its ``"recommended"`` preset.
  - ``hierarchical_gliclass/model.py`` (541 lines, three classes) became ``walker.py`` (the base
    both GLiClass methods share), ``model.py``, ``ensemble.py`` and ``zero_shot.py``.
  - The LLM methods share ``LLMMethod``; the agent takes the training index as a mixin
    (``RetrievalIndex``) instead of inheriting the RAG walk.
  - Saving moved to ``methods/persistence.py``, with ``_state`` hooks for small state in
    ``shelver.json``; the member helpers, the epoch rules and the node embeddings
    (``NodeVectors``) each have one home.
  - The hooks of the encoder methods and the LLM helpers are private.
- **Readability.**
  - Names say what they hold: ``label_children``, ``label_depth`` and ``label_words`` (were
    ``children``, ``depth``, ``words``), ``min_train_docs`` (the hybrid's ``tau``),
    ``Taxonomy.nodes_per_level``, ``setting_grid``.
  - Research constants are named, and one constant (``TOP_NODES``) and one helper
    (``top_scores``, ``top_columns``, ``Corpus.gold``, ``Classifier._threshold_for``) replace
    a dozen copies each.
  - Protocols type the injected scorer, encoder and engine; mypy runs in strict mode.
  - Every deliberate error is a subclass of ``ShelverError`` that names what to do.
- **Speed** on 50,000 documents with 200 scores each: ``Predictions.to_frame`` 27 to 10 seconds,
  the evaluation with bands 21 to 12 seconds, the threshold tuning 8 to 6 seconds.
- **Kept as they are, on purpose.**
  - The unstable sort of the relevance ranking, which ``hmc/methods/hgli/pilot.py`` uses.
  - The tuning loop of the LLM walk, whose order and score powers differ from the GLiClass walk.
  - The setting keys of the research decision files (``t``, ``k``, ``rho``, ``alpha``, ``beta``).
  - A custom ``loss`` or ``scorer`` is not saved with a model; it is passed again after ``load``.

## 15. Parity

### Check 2: Evaluation Parity on the Pilot's Development Predictions (7 Dec 2026)

On the research server, CPU only, Python 3.11 with the package versions of the research GLiClass
environment. For every run of the architecture pilot with stored development predictions, the research
evaluator (`hmc/evaluate.py`) re-tuned the threshold, and Shelver did the same twice: with the port on plain
dicts, and through the public API (`Predictions.read_jsonl`, `shelver.tune_threshold`, `shelver.evaluate`).
Only development files were read.

| Taxonomy | Runs | Stored dev hF1 (range) | Same threshold | Same dev hF1 |
|---|---|---|---|---|
| Amazon-531 | 12 | 78.1 to 78.9 hF1 | 12 | 12 |
| BGC | 31 | 73.2 to 74.6 hF1 | 31 | 31 |
| GermEval | 10 | 39.9 to 63.2 hF1 | 10 | 10 |
| HWV | 16 | 82.3 to 84.2 hF1 | 16 | 16 |
| MultiEURLEX | 29 | 62.9 to 66.2 hF1 | 29 | 29 |
| PubMed | 29 | 60.8 to 64.0 hF1 | 29 | 29 |
| WOS | 31 | 77.0 to 82.1 hF1 | 31 | 31 |
| zbMATH | 39 | 34.5 to 41.1 hF1 | 39 | 39 |

- In all 197 runs, the threshold of Shelver equals the stored threshold, and Shelver's dev hF1 equals the
  stored dev hF1 exactly (for example, BGC `p_a2` seed 1: dev hF1 74.24 vs 74.24).
- The port on plain dicts returns the research evaluator's metrics bit for bit in all 197 runs: hF1, hP,
  hR, macro F1 overall and per level, inconsistency, and tp, fp and fn per node.
- Through the public API, all counts are equal and the largest float difference is 1.1e-16. Macro F1 sums
  the node F1 values in the iteration order of a set of strings, which Python's hash randomisation changes
  from process to process; the research evaluator itself differs by such last-bit amounts between two
  runs.
- Locally and on the server, the test suite also runs the research evaluator on 10 random cases (unknown
  nodes, duplicates, scores on the grid, missing documents) with identical results.
- Not yet compared: the frequency bands against `explore/i31_eval.py`, whose thresholds come from
  cross-fitting over two halves of the development set. The fixture test compares them against `band_prf`
  of `explore/i30_errors.py` at a fixed threshold. The cross-fitted comparison is still
  open.



### Check 1: Replay Parity of the Walk (7 Dec 2026)

On the research server, CPU only. The architecture pilot stores, per run, the decisions of its
loosest development walk and the tuned setting. Shelver's replay, bottom-up flow, decoders E and G,
seed ensemble K2 and tuning were run on these decisions, and the tuned dev hF1 and setting were
compared with the stored ones.

| Taxonomy | Runs | Largest difference |
|---|---|---|
| Amazon-531 | 6 | 0.0000 hF1 points |
| BGC | 10 | 0.0000 hF1 points |
| GermEval | 6 | 0.0000 hF1 points |
| HWV | 6 | 0.0000 hF1 points |
| MultiEURLEX | 10 | 0.0000 hF1 points |
| PubMed | 10 | 0.0000 hF1 points |
| WOS | 10 | 0.0000 hF1 points |
| zbMATH | 12 | 0.0000 hF1 points |

- The 70 runs are ``p_base`` and ``p_a2`` with the variants ``_bu``, ``_E``, ``_G`` and ``_K2``, every
  seed available. In every run the dev hF1 is identical and the chosen setting is the same.
- Examples: BGC ``p_a2`` seed 1, dev hF1 74.2440 vs 74.2440; WOS ``p_a2_bu`` seed 1, 81.9265 vs
  81.9265; zbMATH ``p_a2_bu`` seed 1, 40.3423 vs 40.3423.

### Check 3: Inference Parity of Zero-Shot GLiClass (7 Dec 2026)

On the research server, CPU only (fp32, 8 threads), against the research run of zero-shot GLiClass
large on BGC (GPU, bf16), with the research setting (expand threshold 0.05, three children,
normalisation per document, threshold 0.99), on the first 300 of its 1,000 development documents.

- The two runs scored 9,667 (document, node) pairs in common; 8 pairs appear only in one run and 8
  only in the other, where a decision near the expand threshold opened another branch.
- The scores differ by 0.0009 on average, 0.018 at the 99th percentile and 0.055 at most: the
  difference between bf16 on a GPU and fp32 on a CPU.
- dev hF1 on these documents: 46.76 (Shelver) vs 46.75 (research).

### Smoke Test of the Four Out-of-Process Methods on the CPU (7 Dec 2026)

HiLL, RADAr, UniDEC and MatchXML (taxonomy tree) each trained for one epoch on the example dataset
(14 training and 8 development documents, 15 nodes) with `bert-base-uncased`, on the CPU, in the
environments of the paper's runs and with copies of the patched original code. Each then scored three
development documents, was saved and loaded, and scored them again.

| Method | Time | Dev hF1 | Saved model | Scores after loading |
|---|---|---|---|---|
| HiLL | 12 s | 45.7 hF1 | 474 MB | identical |
| RADAr | 16 s | 38.6 hF1 | 486 MB | identical |
| UniDEC | 17 s | 52.9 hF1 | 440 MB | identical |
| MatchXML | 532 s | 65.3 hF1 | 439 MB | identical |

The run found three faults, all fixed: bf16 autocast was switched on without a GPU (HiLL, RADAr,
UniDEC), the output folder that the research run scripts created was missing (UniDEC), and the MatchXML
driver wrote a stand-in test file into the data folder it was given. The dev hF1 of one epoch on 14
documents says only that the scores are sensible. The parity of these methods with the paper's runs
needs a GPU and follows with Check 4.

### Reruns After the Code Review (8 Dec 2026)

Checks 1 to 3 were run again on the CPU after the changes of the review (Section 14):

- **Check 2:** 217 runs (the pilot had grown by 20), all identical: the same thresholds, the port bit
  for bit, the API within 1.1e-16.
- **Check 1:** 70 runs, the same dev hF1 and the same setting for every one.
- **Check 3:** the same scores as before the review, to the last digit (dev hF1 46.76 against 46.75
  for the research adapter).

### Check 4: Training Parity (open)

Training the hierarchical GLiClass (variant A2) and HYDRA on 500 documents of BGC and WOS needs a GPU
(about 15 minutes for BGC on an A40); both GPUs run the research queues. The check follows when a GPU
is free; its target is the pilot's ``p_a2`` dev hF1 within about 0.5 points. The same GPU slot trains
HiLL, RADAr, UniDEC and MatchXML on 500 BGC documents (seed 1) through Shelver; their target is the dev
hF1 of the paper's runs of the same subset, within about 1 point, since bf16 kernels and data order may
differ.
