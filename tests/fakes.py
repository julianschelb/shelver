"""Stand-ins for the models, so that the walk, tuning and persistence run without downloads."""

import hashlib
import math
import re

import numpy as np

WORD = re.compile(r"[a-z]+")


def words(text):
    return set(WORD.findall(text.lower()))


class FakeModel:
    def eval(self):
        return self

    def train(self, mode=True):
        return self


class FakeScorer:
    """Scores a label by the word overlap of its text with the document (deterministic, in (0, 1))."""

    max_length = 1024
    label_budget = 10_000
    device = "cpu"

    def __init__(self):
        self.model = FakeModel()
        self.calls = 0

    def label_tokens(self, text):
        return len(text.split()) + 1

    def cut_texts(self, texts):
        return list(texts), [len(t.split()) for t in texts]

    def score(self, items):
        self.calls += len(items)
        out = []
        for text, _, labels, _ in items:
            doc = words(text)
            row = []
            for label in labels:
                last = label.split(" (")[0].split(" > ")[-1]
                overlap = len(doc & words(last)) + 0.3 * len(doc & words(label))
                row.append(1 / (1 + math.exp(-(2.5 * overlap - 1.5))))
            out.append(row)
        return out


class FakeEncoder:
    """Bag-of-words vectors hashed into 64 dimensions, L2-normalised."""

    def encode(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, text in enumerate(texts):
            for w in words(text):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)
