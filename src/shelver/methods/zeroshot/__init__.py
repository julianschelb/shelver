# methods/zeroshot/__init__.py
"""Zero-shot methods: they read node names and need no training documents.

Exports:

- ``ZeroShotGLiClass``, ``ZeroShotGLiClassConfig``: GLiClass walks down the taxonomy (it shares
  the walk of the hierarchical GLiClass, whose package holds it);
- ``EmbeddingSimilarity``, ``EmbeddingConfig``: cosine similarity of bge-m3 embeddings.
"""

from shelver.methods.hierarchical_gliclass.zero_shot import (
    ZeroShotGLiClass,
    ZeroShotGLiClassConfig,
)
from shelver.methods.zeroshot.embedding import EmbeddingConfig, EmbeddingSimilarity

__all__ = ["EmbeddingConfig", "EmbeddingSimilarity", "ZeroShotGLiClass", "ZeroShotGLiClassConfig"]
