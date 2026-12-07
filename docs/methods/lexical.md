# Lexical Methods

```python
from shelver import Annif, NameMatch

model = NameMatch(taxonomy).fit(train, dev=dev)
model = Annif(taxonomy).fit(train, dev=dev)        # pip install "shelver[lexical]"
```

- **`NameMatch`** finds the names of the nodes in the text, with variants such as inverted names
  ("Neoplasms, Glandular"). With training documents, a match scores how often the name meant the
  node in training; without them, every match scores 1.
- **`Annif`** trains on a CPU. Its tree-based linear classifier Omikuji works alone or averaged with
  its lexical backend MLLM; the development set chooses between the two.

## Findings of the Paper

Annif was last on the five smaller datasets but second on PubMed (67.7 hF1 against 68.0 for HILL),
where its lexical backend matches MeSH descriptors that occur verbatim in the abstracts, even rare
ones. It labels about 3,000 documents per second on a CPU, by far the fastest method.
