# methods/llm/tools.py
"""The prompts and the tools of the LLM agent, as in the paper's runs (``hmc/methods/llm/agent.py``).

The tools list the children of a node, show a node's path and description, search the node paths by
meaning, show the most similar training documents with their labels, and submit. The forced final
answer follows a JSON schema.
"""

from __future__ import annotations

import re
from typing import Any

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
"""Subcategories listed per call of ``get_children``."""
NAME_CHARS = 120
"""The most characters of a node name in a list."""
MAX_SUBMITTED = 30
"""The most categories of the forced final answer."""
FINAL_TOKENS = 300
"""The token budget of the forced final answer."""
TURN_MARGIN = 200
"""Tokens kept free besides a turn's budget; a prompt nearer the context length is forced."""
FORCE_MARGIN = 360
"""Tokens kept free for the forced final answer when tool responses are cut."""
MAX_QUERY_CHARS = 200
"""The most characters of a search query."""
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_SUBMITTED}
    },
    "required": ["labels"],
    "additionalProperties": False,
}
