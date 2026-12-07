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

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.methods.base import Classifier
from shelver.predictions import top_scores
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy

TOKEN = re.compile(r"[0-9a-zà-öø-ÿß]+")
SPLIT = re.compile(r";|&|/| and | und | or | oder ")
MIN_LETTERS = 4
"""Name variants with fewer letters are not matched: they occur by chance."""
MAX_TOKENS = 10
"""The longest name variant matched, in tokens."""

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
    return {v for v in out if sum(len(x) for x in v) >= MIN_LETTERS}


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
        self.max_len = min(MAX_TOKENS, max((len(v) for v in self.index), default=1))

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

    def __init__(self, taxonomy: Taxonomy, config: NameMatchConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.stats: dict[str, list[int]] = {}
        """Node to (training documents whose text has its name, of which carry the node)."""
        self._prior = 1.0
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
        self._set_stats(dict(stats))

    def _set_stats(self, stats: dict[str, list[int]]) -> None:
        self.stats = stats
        matches = sum(v[0] for v in stats.values()) or 1
        self._prior = sum(v[1] for v in stats.values()) / matches if stats else 1.0

    def reliability(self, node: str) -> float:
        """The smoothed share of training documents with the node's name that carry the node.

        Without training, every node has reliability 1.
        """
        if not self.stats:
            return 1.0
        m, h = self.stats.get(node, [0, 0])
        return (h + 2 * self._prior) / (m + 2)

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        return [
            top_scores({n: self.reliability(n) for n in self.matcher.match(d.text)}, top)
            for d in corpus
        ]

    def _state(self) -> dict[str, Any]:
        return {"stats": self.stats}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        self._set_stats({n: list(v) for n, v in dict(state.get("stats") or {}).items()})
