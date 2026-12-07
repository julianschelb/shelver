# methods/lexical/name_match.py
"""The name match: which node names occur in the text.

Every node name gives one or more token sequences: the name lower-cased, without parenthetical
references, split at ";", "&", "/", "and" and "or", and inverted where it has the form "Neoplasms,
Glandular". Sequences of fewer than four letters are dropped. A document matches a node when one of
its sequences occurs in the text. A port of ``NameMatcher`` of ``explore/common.py``.

With training documents, a match scores its reliability: the share of training documents with the
name that carry the node, smoothed towards the pooled share of all matches, ``(hits + 2 * prior) /
(matches + 2)``. Without them, every match scores 1.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.methods.base import Classifier
from shelver.registry import method_info

TOKEN = re.compile(r"[0-9a-zà-öø-ÿß]+")
SPLIT = re.compile(r";|&|/| and | und | or | oder ")

# =============================================================================
# NameMatcher
# =============================================================================


def name_variants(name: str) -> set[tuple[str, ...]]:
    """The token sequences of a node name and its variants."""
    name = re.sub(r"\([^)]*\)", " ", name.replace("_", " ")).lower()
    candidates = {name} | set(SPLIT.split(name))
    out = set()
    for part in candidates:
        part = part.strip()
        if not part:
            continue
        tokens = TOKEN.findall(part)
        if tokens:
            out.add(tuple(tokens))
        if "," in part:
            a, b = part.split(",", 1)
            tokens = TOKEN.findall(b + " " + a)
            if tokens:
                out.add(tuple(tokens))
    return {v for v in out if sum(len(x) for x in v) >= 4}


class NameMatcher:
    """Finds the nodes whose names occur in a text.

    Args:
        names: Node to name.
    """

    def __init__(self, names: Mapping[str, str]):
        self.index: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for node, name in names.items():
            for v in name_variants(name):
                self.index[v].add(node)
        self.first = {v[0] for v in self.index}
        self.max_len = min(10, max((len(v) for v in self.index), default=1))

    def match(self, text: str) -> set[str]:
        """The nodes with a name in the text."""
        tokens = TOKEN.findall(text.lower())
        found: set[str] = set()
        for i, t in enumerate(tokens):
            if t not in self.first:
                continue
            for length in range(1, self.max_len + 1):
                if i + length > len(tokens):
                    break
                hit = self.index.get(tuple(tokens[i : i + length]))
                if hit:
                    found |= hit
        return found


# =============================================================================
# NameMatch
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class NameMatchConfig(Config):
    """The name match has no settings besides the seed."""


class NameMatch(Classifier):
    """Node names found in the text, scored by their reliability in the training documents."""

    info = method_info("name-match")
    config_class: ClassVar[type[Config]] = NameMatchConfig

    def __init__(self, taxonomy: Any, config: NameMatchConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.stats: dict[str, list[int]] = {}
        self._matcher: NameMatcher | None = None
        self._version = -1

    @property
    def matcher(self) -> NameMatcher:
        """The matcher of the current taxonomy, rebuilt when it grew."""
        if self._matcher is None or self._version != self.taxonomy.version:
            self._matcher = NameMatcher({n: self.taxonomy.name(n) for n in self.taxonomy.nodes})
            self._version = self.taxonomy.version
        return self._matcher

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # matches, hits
        for d in train:
            if isinstance(d, LabelledDocument):
                for n in self.matcher.match(d.text):
                    stats[n][0] += 1
                    stats[n][1] += n in d.labels
        self.stats = dict(stats)

    def reliability(self, node: str) -> float:
        """The smoothed share of training documents with the node's name that carry the node."""
        if not self.stats:
            return 1.0
        matches = sum(v[0] for v in self.stats.values()) or 1
        prior = sum(v[1] for v in self.stats.values()) / matches
        m, h = self.stats.get(node, [0, 0])
        return (h + 2 * prior) / (m + 2)

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        out = []
        for d in corpus:
            scores = {n: self.reliability(n) for n in self.matcher.match(d.text)}
            out.append(dict(sorted(scores.items(), key=lambda x: -x[1])[:top]))
        return out

    def _save_state(self, folder: Path) -> None:
        (folder / "name_match.json").write_text(json.dumps(self.stats))

    def _load_state(self, folder: Path) -> None:
        if (folder / "name_match.json").exists():
            self.stats = json.loads((folder / "name_match.json").read_text())
