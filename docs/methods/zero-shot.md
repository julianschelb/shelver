# Zero-Shot Methods

Zero-shot methods read the names of the nodes and need no training documents. Labelled documents
still help: about 200 of them tune the threshold.

```python
from shelver import EmbeddingSimilarity, ZeroShotGLiClass

model = ZeroShotGLiClass(taxonomy).tune(dev)
model = EmbeddingSimilarity(taxonomy).tune(dev)
```

## ZeroShotGLiClass

GLiClass walks down the taxonomy and decides at every node which children apply, with the path of
each child as its label text. A node scores the product of the decisions along its path. It is the
hierarchical GLiClass without training.

## EmbeddingSimilarity

Documents and the paths of the nodes are encoded with bge-m3. A node scores its cosine similarity to
the document, passed up the taxonomy, so that a parent scores at least as high as its best
descendant.

## Findings of the Paper

No zero-shot method replaced a trained classifier. All stayed far below the trained methods and
significantly below the flat baseline. With 500 training documents, every trained method beat all
zero-shot methods except Annif on BGC. For a new taxonomy, a few hundred labelled documents were
worth more than any zero-shot method. The zero-shot methods are useful where a node has no training
document at all.
