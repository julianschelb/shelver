# methods/zeroshot/__init__.py
"""Zero-shot methods: they read node names and need no training documents.

Exports:

- ``ZeroShotGLiClass``: GLiClass walks down the taxonomy (it shares the walk of the hierarchical
  GLiClass);
- ``EmbeddingSimilarity``, ``EmbeddingConfig``: cosine similarity of bge-m3 embeddings.
"""

from shelver.methods.hierarchical_gliclass.model import ZeroShotGLiClass
from shelver.methods.zeroshot.embedding import EmbeddingConfig, EmbeddingSimilarity

__all__ = ["EmbeddingConfig", "EmbeddingSimilarity", "ZeroShotGLiClass"]
