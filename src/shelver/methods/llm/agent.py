# methods/llm/agent.py
"""An LLM agent that explores the taxonomy with tools and submits its categories (few-shot).

The conversation uses the Qwen3 chat template with tools; every later turn is appended as text, so
each prompt extends the previous one and the engine's prefix cache reuses it. The tools list the
children of a node, show a node's path and description, search the node paths by meaning (bge-m3),
show the most similar training documents with their labels, and submit. After at most 12 turns, or
when the context is nearly full, one forced final answer follows under a JSON schema. Submitted nodes
score 1, and so do their ancestors. A port of ``hmc/methods/llm/agent.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from shelver.backbones.embedder import NodeVectors
from shelver.config import Config
from shelver.corpus import Corpus
from shelver.errors import ConfigError
from shelver.methods.llm import prompts
from shelver.methods.llm.backends import LLMBackend
from shelver.methods.llm.engine import LLMEngineConfig, LLMMethod
from shelver.methods.llm.rag import RESEARCH_SEED, RetrievalConfig, RetrievalIndex
from shelver.methods.llm.tools import (
    AGENT_SYSTEM,
    AGENT_USER,
    CALL_RE,
    FINAL_SCHEMA,
    FINAL_TOKENS,
    FORCE_MARGIN,
    FORCE_TEXT,
    MAX_QUERY_CHARS,
    NAME_CHARS,
    NUDGE_TEXT,
    PAGE,
    TOOLS,
    TURN_MARGIN,
)
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class AgentConfig(LLMEngineConfig, RetrievalConfig):
    """Settings of the agent."""

    seed: int = RESEARCH_SEED
    """Seed of the training texts shown when descriptions are written (13 in the research
    scripts), of a held-out development set and of the engine."""
    max_model_len: int = 16384
    """The context length of the engine."""
    max_turns: int = 12
    """The most turns before the forced final answer."""
    turn_tokens: int = 400
    """The token budget of one turn."""
    gpu_memory_utilization: float = 0.85
    """The share of GPU memory vLLM may use."""
    dev_max: int | None = 200
    """The most development documents used for tuning; ``None`` uses all."""
    search_k: int = 10
    """Categories returned by a search."""
    agent_example_tokens: int = 200
    """Tokens of a training document shown by ``get_examples``."""


# =============================================================================
# LLMAgent
# =============================================================================


class LLMAgent(RetrievalIndex, LLMMethod):
    """An LLM agent that browses the taxonomy and retrieves examples with tools (Qwen3 models).

    Args:
        taxonomy: The taxonomy.
        config: An ``AgentConfig``.
        backend: An engine to use instead of building one.
        encoder: A dense encoder to use instead of loading bge-m3.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.

    Raises:
        ConfigError: For a model that is not a Qwen model.
    """

    info = method_info("llm-agent")
    config_class: ClassVar[type[Config]] = AgentConfig
    summary_fields: ClassVar[tuple[str, ...]] = ("model",)
    tunable: ClassVar[frozenset[str]] = frozenset({"dev_max", "max_turns"})
    config: AgentConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: AgentConfig | None = None,
        *,
        backend: LLMBackend | None = None,
        encoder: Any = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, backend=backend, **kwargs)
        if self.config.resolved_model()[2] != "qwen":
            raise ConfigError(
                "LLMAgent follows the tool format of the Qwen3 chat template; use a Qwen model."
            )
        self._init_index(encoder)
        self._node_vectors = NodeVectors()

    # ---------- Tools ----------

    def _name(self, n: str) -> str:
        s = self.taxonomy.name(n)
        return s if len(s) <= NAME_CHARS else s[: NAME_CHARS - 1] + "…"

    def _list(self, node: str, offset: int = 0) -> str:
        kids = list(self.taxonomy.children(node))
        part = kids[offset : offset + PAGE]
        lines = [f"{c}: {self._name(c)}; {len(self.taxonomy.children(c))}" for c in part]
        more = len(kids) - offset - len(part)
        tail = f"\n({more} more; call get_children with offset {offset + PAGE})" if more > 0 else ""
        return "\n".join(lines) + tail if lines else "(no subcategories)"

    def _tool(self, state: dict[str, Any], name: str, args: dict[str, Any]) -> str | None:
        """One tool call; ``None`` for a search, which is answered later in one batch."""
        tax = self.taxonomy
        state["calls"][name] += 1
        if name == "get_children":
            n = str(args.get("node", ROOT))
            if n != ROOT and n not in tax:
                state["invalid_ids"] += 1
                return f"Unknown category id: {n}"
            try:
                offset = max(0, int(args.get("offset", 0) or 0))
            except (TypeError, ValueError):
                offset = 0
            head = (
                "Top level"
                if n == ROOT
                else f"Subcategories of {n} ({prompts.option_text(tax, n)})"
            )
            return head + ":\n" + self._list(n, offset)
        if name == "get_node":
            n = str(args.get("node", ""))
            if n not in tax:
                state["invalid_ids"] += 1
                return f"Unknown category id: {n}"
            desc = self.descriptions.get(n, "(none)")
            path = prompts.option_text(tax, n)
            return f"{n}\nPath: {path}\nDescription: {desc}\nSubcategories: {len(tax.children(n))}"
        if name == "get_examples":
            try:
                k = min(5, max(1, int(args.get("k", 5) or 5)))
            except (TypeError, ValueError):
                k = 5
            out = []
            for i, (j, sim) in enumerate(state["neighbours"][:k], 1):
                text = self._example_text(j, self.config.agent_example_tokens)
                paths = prompts.most_specific_paths(tax, self.train_labels[j], with_ids=True)
                out.append(
                    f'Example {i} (similarity {sim:.2f}):\n"""\n{text}\n"""\nCategories: {paths}'
                )
            return "\n\n".join(out) if out else "(no examples)"
        if name == "search_labels":
            return None
        if name == "submit":
            given: Any = args.get("labels", [])
            given = given if isinstance(given, list) else [given]
            ok = [str(x) for x in given if str(x) in tax]
            state["invalid_ids"] += len(given) - len(ok)
            state["submitted"] = ok
            return "Submitted."
        state["calls"]["unknown_tool"] += 1
        return f"Unknown tool: {name}"

    def _search(self, queries: Sequence[str]) -> list[list[str]]:
        """The ``search_k`` nodes whose paths are most similar to each query."""
        if not queries:
            return []
        nodes = list(self.taxonomy.nodes)
        matrix = self._node_vectors.matrix(self.taxonomy, self.encoder)
        sims = self.encoder.encode(list(queries)) @ matrix.T
        k = min(self.config.search_k, len(nodes))
        return [[nodes[j] for j in np.argsort(-row, kind="stable")[:k]] for row in sims]

    # ---------- Conversation ----------

    def _start(self, key: str, text: str, neighbours: list[tuple[int, float]]) -> dict[str, Any]:
        """The state of a new conversation about one document."""
        messages = [
            {"role": "system", "content": AGENT_SYSTEM.format(turns=self.config.max_turns)},
            {"role": "user", "content": AGENT_USER.format(document=text, top=self._list(ROOT))},
        ]
        prompt = self.backend.tokenizer.apply_chat_template(
            messages,
            tools=TOOLS,
            tokenize=False,
            add_generation_prompt=True,
            **self.backend.chat_kwargs,
        )
        return {
            "doc": key,
            "prompt": prompt,
            "turns": 0,
            "done": False,
            "forced": False,
            "submitted": None,
            "calls": Counter(),
            "invalid_ids": 0,
            "bad_calls": 0,
            "nudges": 0,
            "neighbours": neighbours,
            "pending": None,
        }

    def _run(
        self, docs: dict[str, str], neighbours: dict[str, list[tuple[int, float]]]
    ) -> dict[str, list[str]]:
        """The submitted nodes of every document."""
        out: dict[str, list[str]] = {}
        keys = list(docs)
        block = self.config.doc_block
        for b in range(0, len(keys), block):
            states = [self._start(k, docs[k], neighbours[k]) for k in keys[b : b + block]]
            self._block(states)
            out.update({s["doc"]: s["submitted"] or [] for s in states})
        return out

    def _block(self, states: list[dict[str, Any]]) -> None:
        c, tok = self.config, self.backend.tokenizer
        while True:
            active = [s for s in states if not s["done"]]
            if not active:
                return
            normal: list[dict[str, Any]] = []
            final: list[dict[str, Any]] = []
            for s in active:
                n_tok = len(tok.encode(s["prompt"], add_special_tokens=False))
                over = (
                    s["turns"] >= c.max_turns
                    or n_tok + c.turn_tokens + TURN_MARGIN > c.max_model_len
                )
                (final if over else normal).append(s)
            for s in final:
                s["prompt"] = _force(s["prompt"])
            outs = (
                self.backend.complete([s["prompt"] for s in normal], c.turn_tokens)
                if normal
                else []
            )
            outs += (
                self.backend.complete([s["prompt"] for s in final], FINAL_TOKENS, FINAL_SCHEMA)
                if final
                else []
            )
            forced = {id(s) for s in final}
            searches: list[tuple[dict[str, Any], int, str]] = []
            for s, o in zip(normal + final, outs):
                s["turns"] += 1
                text = o["text"]
                for end in ("<|im_end|>", "<|endoftext|>"):
                    text = text.split(end)[0]
                if id(s) in forced:
                    s["forced"] = s["done"] = True
                    try:
                        labels = json.loads(text).get("labels", [])
                    except (ValueError, AttributeError):
                        labels, s["bad_calls"] = [], s["bad_calls"] + 1
                    if s["submitted"] is None:
                        self._tool(s, "submit", {"labels": labels})
                    continue
                calls = CALL_RE.findall(text)
                s["prompt"] += text + "<|im_end|>\n"
                if not calls:
                    s["nudges"] += 1
                    s["prompt"] += (
                        f"<|im_start|>user\n{NUDGE_TEXT}<|im_end|>\n<|im_start|>assistant\n"
                    )
                    continue
                responses: list[str | None] = []
                for raw in calls:
                    try:
                        call = json.loads(raw)
                        name, args = call.get("name"), call.get("arguments") or {}
                        if isinstance(args, str):
                            args = json.loads(args)
                    except (ValueError, AttributeError):
                        s["bad_calls"] += 1
                        responses.append("Invalid tool call (not JSON).")
                        continue
                    args = args if isinstance(args, dict) else {}
                    r = self._tool(s, str(name), args)
                    if r is None:
                        query = str(args.get("query", ""))[:MAX_QUERY_CHARS]
                        searches.append((s, len(responses), query))
                    responses.append(r)
                s["pending"] = responses
                if s["submitted"] is not None:
                    s["done"] = True
            if searches:
                for (s, k, q), nodes in zip(searches, self._search([q for _, _, q in searches])):
                    lines = "\n".join(
                        f"{n}: {prompts.option_text(self.taxonomy, n)}" for n in nodes
                    )
                    s["pending"][k] = f'Categories matching "{q}":\n' + lines
            for s in active:
                if s.get("pending") is not None and not s["done"]:
                    responses_text = "\n".join(
                        f"<tool_response>\n{r}\n</tool_response>" for r in s["pending"]
                    )
                    block = (
                        "<|im_start|>user\n"
                        + responses_text
                        + "<|im_end|>\n<|im_start|>assistant\n"
                    )
                    s["prompt"] += self._fit(s, block)
                s["pending"] = None

    def _fit(self, state: dict[str, Any], block: str) -> str:
        """Cut a turn's tool responses so that the forced final answer still fits the context."""
        tok = self.backend.tokenizer
        used = len(tok.encode(state["prompt"], add_special_tokens=False))
        room = (
            self.config.max_model_len
            - used
            - len(tok.encode(FORCE_TEXT, add_special_tokens=False))
            - FORCE_MARGIN
        )
        ids = tok.encode(block, add_special_tokens=False)
        if len(ids) <= room:
            return block
        tail = " ... [cut: context limit]\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        keep = max(0, room - len(tok.encode(tail, add_special_tokens=False)))
        return str(tok.decode(ids[:keep])) + tail

    # ---------- Hooks ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        self._index(train)

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        neighbours = self._neighbours(corpus.ids, corpus.texts)
        submitted = self._run(self._truncate(dict(zip(corpus.ids, corpus.texts))), neighbours)
        return [dict.fromkeys(self.taxonomy.close(submitted.get(i, [])), 1.0) for i in corpus.ids]

    def _save_state(self, folder: Path) -> None:
        self._save_index(folder)
        self._node_vectors.save(folder)

    def _load_state(self, folder: Path) -> None:
        self._load_index(folder)
        self._node_vectors = NodeVectors.load(folder)


def _force(prompt: str) -> str:
    """Turn the open assistant turn into a user message with the force text, then reopen the turn."""
    tail = "<|im_start|>assistant\n"
    if prompt.endswith("<|im_end|>\n" + tail):
        return prompt[: -len("<|im_end|>\n" + tail)] + "\n" + FORCE_TEXT + "<|im_end|>\n" + tail
    return prompt + "<|im_end|>\n<|im_start|>user\n" + FORCE_TEXT + "<|im_end|>\n" + tail
