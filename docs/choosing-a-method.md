# Choosing a Method

The right method depends on how many labelled documents you have, on the size of your taxonomy, on
whether you have a GPU, and on whether nodes will be added later.

| Your situation | Start with | Why |
|---|---|---|
| No labelled documents | `HierarchicalGLiClass` without training, or `ZeroShotGLiClass` | They recognise nodes by their names. Label about 200 documents to tune the threshold. |
| A few hundred labelled documents | `HierarchicalGLiClass` | One model covers nodes with many, few and no training documents. |
| Tens of thousands of labelled documents | `HierarchicalGLiClass` or `Hydra` | Both learn the frequent nodes well; only the first also scores unseen nodes. |
| No GPU | `Annif` or `EmbeddingSimilarity` | Annif trains on a CPU; the embedding method needs no training. |
| Nodes are added after training | `HierarchicalGLiClass` or a zero-shot method | Trained classifiers with one output per node cannot score a new node. |

The hierarchical GLiClass is the recommended method; its settings may still change. The pages on the
[method families](methods/index.md) summarise the paper's findings; the scores per method at 500
training documents will be added here when the paper's results are final.

## All Methods

`shelver methods` on the command line, or `shelver.list_methods()` in Python, prints this table with
the status of each method in the installed version. The last four run in an
[environment of their own](methods/external.md).

| Method | Family | Kind | GPU | New nodes | Extra |
|---|---|---|---|---|---|
| `hierarchical-gliclass` (recommended) | ours | trained or zero-shot | recommended | yes | |
| `hierarchical-gliclass-ensemble` | ours | combination | recommended | yes | |
| `zero-shot-gliclass` | zero-shot | zero-shot | recommended | yes | |
| `embedding-similarity` | zero-shot | zero-shot | recommended | yes | |
| `llm-traversal` | LLM | zero-shot | required | yes | `llm` |
| `llm-rag` | LLM | few-shot | required | yes | `llm` |
| `llm-agent` | LLM | few-shot | required | yes | `llm` |
| `flat` | flat | trained | recommended | no | |
| `conditional` | flat | trained | recommended | no | |
| `hydra` | level-wise | trained | recommended | no | |
| `label-prior` | baseline | trained | no | no | |
| `name-match` | lexical | trained or zero-shot | no | yes | |
| `annif` | lexical | trained | no | no | `lexical` |
| `hybrid` | combination | combination | as members | partly | |
| `fusion` | combination | combination | as members | partly | |
| `matchxml` | XMC | trained | required | no | own environment |
| `unidec` | XMC | trained | required | no | own environment |
| `hill` | structure | trained | required | no | own environment |
| `radar` | generative | trained | required | no | own environment |
