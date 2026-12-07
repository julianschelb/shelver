# Trained Baselines

These methods train a BERT encoder with one output per node. They need labelled documents and learn
the frequent nodes well, but cannot score a node that had no training document or was added later.

```python
from shelver import ConditionalBert, FlatBert, Hydra, LabelPrior

model = Hydra(taxonomy).fit(train, dev=dev)
```

- **`FlatBert`** has one sigmoid per node; it is the reference of the paper's experiments.
- **`ConditionalBert`** predicts the probability of each node given its parent, as a sigmoid or,
  for single-path taxonomies, as a softmax over siblings with logit adjustment. The score of a node
  is the product along its path, so predictions are consistent.
- **`Hydra`** shares one encoder across one multilabel head per taxonomy level.
- **`LabelPrior`** ignores the text and gives every document the share of training documents of each
  node. It shows the score reachable without reading the document.

Training keeps the epoch with the best dev hF1 and stops early when it no longer improves. The epoch
cap follows the paper's runs: about 400,000 training examples, between 10 and 20 epochs.

## Findings of the Paper

HILL and HYDRA populated a taxonomy best with the full training sets (mean 73.4 and 73.1 hF1 against
72.2 for the flat baseline), but their leads were small. HYDRA needed the least training data of the
trained methods: on MultiEURLEX it reached 90% of its full-data hF1 with 3,600 documents, the flat
baseline with 7,800. Every encoder scored zero on nodes without training documents.
