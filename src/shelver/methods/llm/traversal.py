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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ConfigError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.base import Classifier
from shelver.methods.llm import prompts
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

MODELS: dict[str, tuple[str, str | None, str]] = {
    "qwen": (
        "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
        "5a5a776300a41aaa681dd7ff0106608ef2bc90db",
        "qwen",
    ),
    "mistral": (
        "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
        "9bc507cf77b5045acd65c8c76b49cf081fe8e985",
        "mistral",
    ),
    "qwen-small": ("Qwen/Qwen3-1.7B", None, "qwen"),
}
"""Model presets: (Hub id, revision, family). The first two are the models of the paper's runs."""

Decisions = dict[str, float]

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class LLMConfig(Config):
    """Settings of the LLM walk."""

    model: str = "qwen"
    """A model preset (``"qwen"``, ``"mistral"``, ``"qwen-small"``) or a Hub id of an instruction model."""
    revision: str | None = None
    """The revision of a Hub id; presets pin their own."""
    family: str = "auto"
    """``"qwen"``, ``"mistral"``, or ``"auto"`` (from the model name)."""
    backend: str = "auto"
    """``"vllm"``, ``"transformers"``, or ``"auto"`` (vLLM on a GPU when installed)."""
    doc_tokens: int = 1500
    """Tokens of the document shown in a prompt."""
    chunk_size: int = 50
    """The most options in one prompt."""
    chunk_chars: int = 12000
    """The most characters of options in one prompt."""
    option_chars: int = 300
    """The most characters of one option."""
    max_items: int = 10
    """The most options one answer may name."""
    doc_block: int = 64
    """Documents walked together."""
    max_model_len: int = 8192
    """The context length of the engine."""
    gpu_memory_utilization: float = 0.9
    """The share of GPU memory vLLM may use."""
    tensor_parallel: int = 1
    """GPUs per model (vLLM)."""
    expand_thresholds: tuple[float, ...] = (0.1, 0.3)
    """The grid of path scores at which a node is expanded."""
    max_children: tuple[int, ...] = (3, 5)
    """The grid of the most children expanded per node."""
    score_powers: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
    """The grid of powers applied to node scores."""
    per_doc_norm: tuple[bool, ...] = (False, True)
    """Whether scores are divided by the document's best score; both are tried."""
    dev_max: int = 1000
    """The most development documents used for tuning."""

    def validate(self) -> None:
        if self.backend not in ("auto", "vllm", "transformers"):
            raise ConfigError(f"{type(self).__name__}: backend must be auto, vllm or transformers.")

    def resolved_model(self) -> tuple[str, str | None, str]:
        """(Hub id, revision, family) of the model."""
        if self.model in MODELS:
            repo, revision, family = MODELS[self.model]
            return repo, self.revision or revision, family if self.family == "auto" else self.family
        family = (
            self.family
            if self.family != "auto"
            else ("mistral" if "mistral" in self.model.lower() else "qwen")
        )
        return self.model, self.revision, family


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
        self, taxonomy: Taxonomy, config: LLMConfig, messages: Any = None, option_length: Any = None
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
        return len(prompts.option_text(self.taxonomy, node, self.config.option_chars)) + 5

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
            allow_none = (
                n != ROOT or len(parts) > 1
            )  # one prompt at the root: some top-level label applies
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


class LLMTraversal(Classifier):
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

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: LLMConfig | None = None,
        *,
        backend: Any = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self._backend = backend

    @property
    def backend(self) -> Any:
        """The engine, built on first use."""
        if self._backend is None:
            from shelver.methods.llm.backends import make_backend

            c = self.config
            repo, revision, family = c.resolved_model()
            device = self.runtime.resolved_device()
            extra = (
                {}
                if not device.startswith("cuda")
                else dict(
                    max_model_len=c.max_model_len,
                    gpu_memory_utilization=c.gpu_memory_utilization,
                    tensor_parallel=c.tensor_parallel,
                    seed=c.seed,
                )
            )
            self._backend = make_backend(
                c.backend, repo, revision, family=family, device=device, **extra
            )
        return self._backend

    def truncate(self, texts: Mapping[str, str]) -> dict[str, str]:
        """Every text cut to its first ``doc_tokens`` tokens of the model's tokenizer."""
        tok = self.backend.tokenizer
        out = {}
        for i, t in texts.items():
            ids = tok.encode(t, add_special_tokens=False)
            out[i] = (
                t
                if len(ids) <= self.config.doc_tokens
                else tok.decode(ids[: self.config.doc_tokens]).strip()
            )
        return out

    def traversal(self) -> Traversal:
        """A new walk; the retrieval variant shows examples and descriptions in its prompts."""
        return Traversal(self.taxonomy, self.config)

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        c = self.config
        dev = dev[: c.dev_max]
        docs = self.truncate(dict(zip(dev.ids, dev.texts)))
        walk = self.traversal()
        walk.run(self.backend, docs, min(c.expand_thresholds), max(c.max_children))
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        parent = self.taxonomy.parent_map()
        best: dict[str, Any] | None = None
        for t, k in sorted(
            itertools.product(c.expand_thresholds, c.max_children), key=lambda x: (-x[0], x[1])
        ):
            raw = walk.run(None, docs, t, k)
            for power in c.score_powers:
                for norm in c.per_doc_norm:
                    preds = {
                        d: sorted(shaped(s, power, norm).items(), key=lambda x: -x[1])
                        for d, s in raw.items()
                    }
                    threshold, hf1 = best_threshold(preds, gold, parent)
                    if best is None or hf1 > best["dev_hf1"]:
                        best = {
                            "expand_threshold": t,
                            "max_children": k,
                            "score_power": power,
                            "per_doc_norm": norm,
                            "threshold": threshold,
                            "dev_hf1": hf1,
                        }
        if best is None:  # pragma: no cover - the grid is never empty
            raise ConfigError("the tuning grid is empty.")
        best["prompts_per_doc"] = round(walk.prompts / max(1, len(docs)), 2)
        return best

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        c = self.config
        s: dict[str, Any] = (
            self.settings
            if self.threshold_tuned
            else {
                "expand_threshold": min(c.expand_thresholds),
                "max_children": max(c.max_children),
                "score_power": 1.0,
                "per_doc_norm": False,
            }
        )
        docs = self.truncate(dict(zip(corpus.ids, corpus.texts)))
        raw = self.traversal().run(self.backend, docs, s["expand_threshold"], s["max_children"])
        out = []
        for i in corpus.ids:
            scores = shaped(raw.get(i, {}), s["score_power"], s["per_doc_norm"])
            out.append(dict(sorted(scores.items(), key=lambda x: -x[1])[:top]))
        return out
