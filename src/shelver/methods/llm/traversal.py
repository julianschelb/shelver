# methods/llm/traversal.py
"""The LLM walks down the taxonomy: zero-shot, and as the base of the retrieval-augmented variant.

The walk is level-synchronous over a block of documents. At every expanded node, one prompt per chunk
of children; the named children get their decision scores, sorted by path score (parent's path score
times decision). Among the ``max_children`` best, those that reach the expand threshold and have
children are expanded. A node scores the product of the decisions along its path, raised to a power
(the decision probabilities pile up near 1, where the threshold grid ends), and optionally divided by
the document's best score.

Tuning walks the development documents once with the loosest setting and replays every other setting
from the cache of answers, without model calls. A port of ``Traversal`` of
``hmc/methods/llm/traverse.py`` and of the tuning of ``hmc/methods/llm/predict.py``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.llm import prompts
from shelver.methods.llm.engine import LLMEngineConfig, LLMMethod
from shelver.predictions import top_scores
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

Decisions = dict[str, float]

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class LLMConfig(LLMEngineConfig):
    """Settings of the LLM walk."""

    chunk_size: int = 50
    """The most options in one prompt."""
    chunk_chars: int = 12000
    """The most characters of options in one prompt."""
    option_chars: int = 300
    """The most characters of one option."""
    max_items: int = 10
    """The most options one answer may name."""
    expand_thresholds: tuple[float, ...] = (0.1, 0.3)
    """The grid of path scores at which a node is expanded."""
    max_children: tuple[int, ...] = (3, 5)
    """The grid of the most children expanded per node."""
    score_powers: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
    """The grid of powers applied to node scores."""
    per_doc_norm: tuple[bool, ...] = (False, True)
    """Whether scores are divided by the document's best score; both are tried."""

    def validate(self) -> None:
        """Check the tuning grids, the chunk size and the answer length."""
        super().validate()
        grids = (self.expand_thresholds, self.max_children, self.score_powers, self.per_doc_norm)
        if not all(grids):
            raise ConfigError(f"{type(self).__name__}: every tuning grid needs a value.")
        if self.chunk_size < 1 or self.max_items < 1:
            raise ConfigError(
                f"{type(self).__name__}: chunk_size and max_items must be at least 1."
            )


Messages = Callable[[str, str, str, Sequence[str], bool], tuple[Any, list[str], str]]
"""Builds the prompt of (document key, document text, node, chunk, allow none): the messages, the
option labels and the none label."""


# =============================================================================
# Traversal
# =============================================================================


class Traversal:
    """The walk over a block of documents, with a cache of answers per (document, node).

    Args:
        taxonomy: The taxonomy.
        config: The settings.
        messages: Builds the prompt of (document key, document text, node, chunk, allow none).
        option_length: The characters of an option, if the prompts show more than its path.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: LLMConfig,
        messages: Messages | None = None,
        option_length: Callable[[str], int] | None = None,
    ):
        self.taxonomy, self.config = taxonomy, config
        self._option_length = option_length
        self.cache: dict[tuple[str, str], Decisions] = {}
        self.prompts = 0
        self.messages = messages or (
            lambda key, text, node, chunk, allow_none: prompts.build_messages(
                taxonomy, text, node, chunk, allow_none=allow_none, option_chars=config.option_chars
            )
        )

    def option_length(self, node: str) -> int:
        """The characters of an option, which balance the chunks."""
        if self._option_length is not None:
            return int(self._option_length(node))
        return (
            len(prompts.option_text(self.taxonomy, node, self.config.option_chars))
            + prompts.OPTION_OVERHEAD
        )

    def run(self, backend: Any, docs: Mapping[str, str], t: float, k: int) -> dict[str, Decisions]:
        """Node scores (path products) of every document; ``backend=None`` replays from the cache."""
        out: dict[str, Decisions] = {}
        ids = list(docs)
        block = self.config.doc_block
        for b in range(0, len(ids), block):
            out.update(self._block(backend, {i: docs[i] for i in ids[b : b + block]}, t, k))
        return out

    def _block(
        self, backend: Any, docs: Mapping[str, str], t: float, k: int
    ) -> dict[str, Decisions]:
        tax = self.taxonomy
        decisions: dict[str, Decisions] = {d: {} for d in docs}
        path = {d: {ROOT: 1.0} for d in docs}
        frontier = [(d, ROOT) for d in docs]
        while frontier:
            todo = [(d, n) for d, n in frontier if (d, n) not in self.cache]
            if todo:
                if backend is None:
                    raise KeyError(f"replay needs answers that were never asked: {todo[:3]}")
                self._ask(backend, docs, todo)
            nxt = []
            for d, n in frontier:
                dec = self.cache[(d, n)]
                decisions[d].update(dec)
                ps = path[d][n]
                cand = sorted(
                    ((ps * s, i, c) for i, (c, s) in enumerate(dec.items())),
                    key=lambda x: (-x[0], x[1]),
                )
                for score, _, c in cand[:k]:
                    path[d][c] = score
                    if score >= t and tax.children(c):
                        nxt.append((d, c))
                for score, _, c in cand[k:]:
                    path[d][c] = score
            frontier = nxt
        return {d: path_product(tax, decisions[d]) for d in docs}

    def _ask(self, backend: Any, docs: Mapping[str, str], todo: Sequence[tuple[str, str]]) -> None:
        c = self.config
        requests, keys = [], []
        for d, n in todo:
            kids = list(self.taxonomy.children(n))
            parts = prompts.chunks(
                kids, c.chunk_size, [self.option_length(x) for x in kids], c.chunk_chars
            )
            # With one prompt at the root, some top-level label applies: no none answer.
            allow_none = n != ROOT or len(parts) > 1
            for chunk in parts:
                messages, labels, none = self.messages(d, docs[d], n, chunk, allow_none)
                requests.append(
                    (
                        messages,
                        prompts.answer_regex(labels, none, c.max_items, allow_none),
                        prompts.max_answer_tokens(labels, c.max_items),
                    )
                )
                keys.append((d, n, chunk, labels))
        results = backend.generate(requests)
        self.prompts += len(requests)
        for d, n in todo:
            self.cache[(d, n)] = {}
        for (d, n, chunk, labels), res in zip(keys, results):
            chosen = prompts.parse_answer(res["token_strs"], res["token_probs"], labels)
            by_label = dict(zip(labels, chunk))
            self.cache[(d, n)].update({by_label[lab]: s for lab, s in chosen.items()})


def path_product(taxonomy: Taxonomy, decisions: Mapping[str, float]) -> dict[str, float]:
    """The product of the decisions along the path of every decided node."""
    out: dict[str, float] = {}

    def score(n: str) -> float:
        if n not in out:
            p = taxonomy.parent(n)
            out[n] = decisions[n] * (score(p) if p != ROOT else 1.0)
        return out[n]

    for n in decisions:
        score(n)
    return out


def shaped(scores: Mapping[str, float], power: float, norm: bool) -> dict[str, float]:
    """Scores raised to ``power`` and, with ``norm``, divided by the best one."""
    out = {n: v**power for n, v in scores.items()}
    if norm:
        m = max(out.values(), default=0.0)
        if m > 0:
            out = {n: v / m for n, v in out.items()}
    return out


# =============================================================================
# LLMTraversal
# =============================================================================


class LLMTraversal(LLMMethod):
    """Zero-shot: an open LLM walks down the taxonomy and names the children that apply.

    Args:
        taxonomy: The taxonomy.
        config: An ``LLMConfig``; ``model="qwen"`` (Qwen3-30B-A3B, the paper's model) by default.
        backend: An engine to use instead of building one (for tests and shared engines).
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("llm-traversal")
    config_class: ClassVar[type[Config]] = LLMConfig
    summary_fields: ClassVar[tuple[str, ...]] = ("model",)
    tunable: ClassVar[frozenset[str]] = frozenset(
        {"expand_thresholds", "max_children", "score_powers", "per_doc_norm", "dev_max"}
    )
    config: LLMConfig

    def _traversal(self, texts: Mapping[str, str]) -> Traversal:
        """A new walk for these documents (their full texts, by id); the retrieval variant shows
        them examples."""
        return Traversal(self.taxonomy, self.config)

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        c = self.config
        texts = dict(zip(dev.ids, dev.texts))
        docs = self._truncate(texts)
        walk = self._traversal(texts)
        walk.run(self.backend, docs, min(c.expand_thresholds), max(c.max_children))
        gold = dev.gold()
        parent = self.taxonomy.parent_map()
        best: dict[str, Any] = {"dev_hf1": float("-inf")}
        # Stricter walks first, as the research script: a tie goes to the cheaper setting.
        for t, k in sorted(
            itertools.product(c.expand_thresholds, c.max_children), key=lambda x: (-x[0], x[1])
        ):
            raw = walk.run(None, docs, t, k)
            for power in c.score_powers:
                for norm in c.per_doc_norm:
                    preds = {d: shaped(s, power, norm).items() for d, s in raw.items()}
                    threshold, hf1 = best_threshold(preds, gold, parent)
                    if hf1 > best["dev_hf1"]:
                        best = {
                            "expand_threshold": t,
                            "max_children": k,
                            "score_power": power,
                            "per_doc_norm": norm,
                            "threshold": threshold,
                            "dev_hf1": hf1,
                        }
        best["prompts_per_doc"] = round(walk.prompts / max(1, len(docs)), 2)
        return best

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        c = self.config
        s: Mapping[str, Any] = (
            self.settings
            if self.threshold_tuned
            else {
                "expand_threshold": min(c.expand_thresholds),
                "max_children": max(c.max_children),
                "score_power": 1.0,
                "per_doc_norm": False,
            }
        )
        texts = dict(zip(corpus.ids, corpus.texts))
        walk = self._traversal(texts)
        raw = walk.run(
            self.backend, self._truncate(texts), s["expand_threshold"], s["max_children"]
        )
        return [
            top_scores(shaped(raw.get(i, {}), s["score_power"], s["per_doc_norm"]), top)
            for i in corpus.ids
        ]
