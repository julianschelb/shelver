# methods/llm/agent.py
"""An LLM agent that explores the taxonomy with tools and submits its categories (few-shot).

The conversation uses the Qwen3 chat template with tools; every later turn is appended as text, so
each prompt extends the previous one and the engine's prefix cache reuses it. The tools list the
children of a node, show a node's path and description, search the node paths by meaning (bge-m3),
show the most similar training documents with their labels, and submit. After at most 12 turns, or
when the context is nearly full, one forced final answer follows under a JSON schema. Submitted nodes
score 1, and the evaluation adds their ancestors. A port of ``hmc/methods/llm/agent.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ConfigError
from shelver.evaluation.thresholds import best_threshold
from shelver.methods.llm import prompts
from shelver.methods.llm.rag import LLMRetrievalTraversal, RAGConfig
from shelver.registry import method_info
from shelver.taxonomy import ROOT

AGENT_SYSTEM = (
    "You are an expert indexer. You assign a document to all categories of a hierarchical classification scheme "
    "that apply to it. Explore the scheme with the tools: list the subcategories of a category, look up a "
    "category's description, search categories by keywords, and look at similar documents from the training data "
    "with their categories. Choose categories as specific as the document supports; the ancestors of a chosen "
    "category are added automatically. Refer to categories by their ids. When you are done, call submit with the "
    "ids of all categories that apply. You have at most {turns} turns."
)
AGENT_USER = (
    'Document:\n"""\n{document}\n"""\n\n'
    "Top-level categories (id: name; number of subcategories):\n{top}\n\n"
    "Assign the document to all categories that apply, then call submit."
)
FORCE_TEXT = (
    'You have reached the limit of turns. Answer now with a JSON object {"labels": [...]} that lists the '
    "ids of all categories that apply to the document."
)
NUDGE_TEXT = "Call a tool, or call submit with the ids of all categories that apply."


def _function(
    name: str, description: str, properties: dict[str, Any], required: list[str] | None
) -> dict[str, Any]:
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required is not None:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


TOOLS = [
    _function(
        "get_children",
        "List the subcategories (id: name; number of their own subcategories) of a category. Use the id ROOT for "
        "the top level. At most 50 per call; use offset for more.",
        {
            "node": {"type": "string", "description": "category id, or ROOT"},
            "offset": {
                "type": "integer",
                "description": "skip this many subcategories (default 0)",
            },
        },
        ["node"],
    ),
    _function(
        "get_node",
        "Path, description and number of subcategories of a category.",
        {"node": {"type": "string", "description": "category id"}},
        ["node"],
    ),
    _function(
        "search_labels",
        "Search categories by meaning: the 10 categories whose paths are most similar to the query.",
        {"query": {"type": "string", "description": "a few words"}},
        ["query"],
    ),
    _function(
        "get_examples",
        "The training documents most similar to this document, with their categories (ids and paths).",
        {"k": {"type": "integer", "description": "number of examples, 1 to 5 (default 5)"}},
        None,
    ),
    _function(
        "submit",
        "Submit the final categories of the document. Ends the task.",
        {"labels": {"type": "array", "items": {"type": "string"}, "description": "category ids"}},
        ["labels"],
    ),
]
"""The tools, as in the paper's runs."""

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
PAGE = 50
NAME_CHARS = 120
FINAL_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {"type": "string"}, "maxItems": 30}},
    "required": ["labels"],
    "additionalProperties": False,
}

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class AgentConfig(RAGConfig):
    """Settings of the agent."""

    max_turns: int = 12
    """The most turns before the forced final answer."""
    turn_tokens: int = 400
    """The token budget of one turn."""
    gpu_memory_utilization: float = 0.85
    """The share of GPU memory vLLM may use."""
    dev_max: int = 200
    """The most development documents used for tuning."""
    search_k: int = 10
    """Categories returned by a search."""
    agent_example_tokens: int = 200
    """Tokens of a training document shown by ``get_examples``."""


# =============================================================================
# LLMAgent
# =============================================================================


class LLMAgent(LLMRetrievalTraversal):
    """An LLM agent that browses the taxonomy and retrieves examples with tools (Qwen3 models)."""

    info = method_info("llm-agent")
    config_class: ClassVar[type[Config]] = AgentConfig
    tunable: ClassVar[frozenset[str]] = frozenset({"dev_max", "max_turns"})
    config: AgentConfig

    def __init__(self, taxonomy: Any, config: AgentConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        if self.config.resolved_model()[2] != "qwen":
            raise ConfigError(
                "LLMAgent follows the tool format of the Qwen3 chat template; use a Qwen model."
            )
        self._node_vectors: np.ndarray | None = None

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

    def tool(self, state: dict[str, Any], name: str, args: dict[str, Any]) -> str | None:
        """One tool call; ``None`` for a search, which is answered later in one batch."""
        tax = self.taxonomy
        state["calls"][name] = state["calls"].get(name, 0) + 1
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
            tok = self.backend.tokenizer
            out = []
            for i, (j, sim) in enumerate(state["neighbours"][:k], 1):
                text = self.train_texts[j]
                ids = tok.encode(text, add_special_tokens=False)
                if len(ids) > self.config.agent_example_tokens:
                    text = tok.decode(ids[: self.config.agent_example_tokens]).strip() + " …"
                paths = prompts.leaf_paths(tax, self.train_labels[j], with_ids=True)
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
        state["calls"]["unknown_tool"] = state["calls"].get("unknown_tool", 0) + 1
        return f"Unknown tool: {name}"

    def search(self, queries: Sequence[str]) -> list[list[str]]:
        """The ``search_k`` nodes whose paths are most similar to each query."""
        if not queries:
            return []
        nodes = list(self.taxonomy.nodes)
        if self._node_vectors is None or len(self._node_vectors) != len(nodes):
            self._node_vectors = self.encoder.encode([self.taxonomy.path_text(n) for n in nodes])
        sims = self.encoder.encode(list(queries)) @ self._node_vectors.T
        k = min(self.config.search_k, len(nodes))
        return [[nodes[j] for j in np.argsort(-row, kind="stable")[:k]] for row in sims]

    # ---------- Conversation ----------

    def start(self, key: str, text: str, neighbours: list[tuple[int, float]]) -> dict[str, Any]:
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
            "calls": {},
            "invalid_ids": 0,
            "bad_calls": 0,
            "nudges": 0,
            "neighbours": neighbours,
            "pending": None,
        }

    def run(self, docs: dict[str, str]) -> dict[str, list[str]]:
        """The submitted nodes of every document."""
        nb = self.neighbours(list(docs), list(docs.values()))
        out: dict[str, list[str]] = {}
        keys = list(docs)
        block = self.config.doc_block
        for b in range(0, len(keys), block):
            states = [self.start(k, docs[k], nb[k]) for k in keys[b : b + block]]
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
                over = s["turns"] >= c.max_turns or n_tok + c.turn_tokens + 200 > c.max_model_len
                (final if over else normal).append(s)
            for s in final:
                s["prompt"] = _force(s["prompt"])
            outs = (
                self.backend.complete([s["prompt"] for s in normal], c.turn_tokens)
                if normal
                else []
            )
            outs += (
                self.backend.complete([s["prompt"] for s in final], 300, FINAL_SCHEMA)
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
                        self.tool(s, "submit", {"labels": labels})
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
                    r = self.tool(s, str(name), args)
                    if r is None:
                        searches.append((s, len(responses), str(args.get("query", ""))[:200]))
                    responses.append(r)
                s["pending"] = responses
                if s["submitted"] is not None:
                    s["done"] = True
            if searches:
                for (s, k, q), nodes in zip(searches, self.search([q for _, _, q in searches])):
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
            - 360
        )
        ids = tok.encode(block, add_special_tokens=False)
        if len(ids) <= room:
            return block
        tail = " ... [cut: context limit]\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        keep = max(0, room - len(tok.encode(tail, add_special_tokens=False)))
        return tok.decode(ids[:keep]) + tail

    # ---------- Hooks ----------

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        dev = dev[: self.config.dev_max]
        scores = self._score(dev, top=200)
        preds = {i: list(s.items()) for i, s in zip(dev.ids, scores)}
        gold = {d.id: set(d.labels) for d in dev if isinstance(d, LabelledDocument)}
        threshold, hf1 = best_threshold(preds, gold, self.taxonomy.parent_map())
        return {"threshold": threshold, "dev_hf1": hf1}

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        docs = LLMRetrievalTraversal.truncate(self, dict(zip(corpus.ids, corpus.texts)))
        submitted = self.run(docs)
        return [dict.fromkeys(self.taxonomy.close(submitted.get(i, [])), 1.0) for i in corpus.ids]


def _force(prompt: str) -> str:
    """Turn the open assistant turn into a user message with the force text, then reopen the turn."""
    tail = "<|im_start|>assistant\n"
    if prompt.endswith("<|im_end|>\n" + tail):
        return prompt[: -len("<|im_end|>\n" + tail)] + "\n" + FORCE_TEXT + "<|im_end|>\n" + tail
    return prompt + "<|im_end|>\n<|im_start|>user\n" + FORCE_TEXT + "<|im_end|>\n" + tail
