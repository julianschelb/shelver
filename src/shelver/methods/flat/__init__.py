# methods/flat/__init__.py
"""Flat and conditional classifiers: a BERT encoder with one output per node.

Exports:

- ``FlatBert``, ``FlatConfig``: one sigmoid per node, binary cross-entropy;
- ``ConditionalBert``, ``ConditionalConfig``: the probability of a node given its parent, as a
  sigmoid or as a softmax over siblings with logit adjustment.
"""

from shelver.methods.flat.conditional import ConditionalBert, ConditionalConfig
from shelver.methods.flat.flat import FlatBert, FlatConfig

__all__ = ["ConditionalBert", "ConditionalConfig", "FlatBert", "FlatConfig"]
