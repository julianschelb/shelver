# Methods

Every method in Shelver has the same interface: `fit`, `tune`, `predict`, `predict_scores`,
`evaluate`, `save` and `load`. Each one has a config dataclass whose fields are its settings, and
every field is also a keyword of the constructor.

```python
from shelver import Hydra

model = Hydra(taxonomy, epochs=5, encoder="bert-base-uncased")   # settings as keywords
model.fit(train, dev=dev)                  # train, then tune the threshold on dev
model.tune(dev)                            # tune again, for example on new documents
```

| Family | Methods | Page |
|---|---|---|
| Ours | `HierarchicalGLiClass`, its seed ensemble | [The hierarchical GLiClass](hierarchical-gliclass.md) |
| Zero-shot | `ZeroShotGLiClass`, `EmbeddingSimilarity` | [Zero-shot methods](zero-shot.md) |
| LLMs | `LLMTraversal`, `LLMRetrievalTraversal`, `LLMAgent` | [LLM methods](llm.md) |
| Trained baselines | `FlatBert`, `ConditionalBert`, `Hydra`, `LabelPrior` | [Trained baselines](trained.md) |
| Lexical | `NameMatch`, `Annif` | [Lexical methods](lexical.md) |
| Combinations | `Hybrid`, `Fusion` | [Combinations](combinations.md) |
| Out of process | MatchXML, UniDEC, HiLL, RADAr | [Own environments](external.md) |

[Choosing a Method](../choosing-a-method.md) says which method suits which situation.
