# methods/llm/prompts.py
"""The prompts of the LLM methods, the answer grammar, and how an answer becomes decision scores.

At the root and at every expanded node, the model sees the document (cut to its first tokens) and a
numbered list of the node's children, each as its path ("A > B > C"). It answers with the numbers of
all children that apply, or with the none-number. Guided decoding with a regular expression over
the valid numbers makes only valid answers possible.

The decision score of a named child is the probability of its answer item: the product of the
probabilities of the tokens assigned to the item, under the distribution the grammar allows. A
child named twice keeps its highest score. Ports of ``hmc/methods/llm/traverse.py``, ``rag.py`` and
``wave4_prep.py``; the texts are those of the paper's runs.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

from shelver.taxonomy import ROOT, Taxonomy

SYSTEM = (
    "You are an expert indexer. You assign documents to the categories of a hierarchical classification "
    "scheme."
)
USER_TEMPLATE = (
    'Document:\n"""\n{document}\n"""\n\n'
    "{context}\n"
    "{options}\n\n"
    "Which of these categories apply to the document? Answer with the numbers of all categories that apply, "
    "separated by commas, the most relevant first (for example: {example}). "
    "{none_sentence}Answer with the numbers only."
)
RAG_TEMPLATE = (
    "Similar documents from the training data, with their categories:\n{examples}\n\n"
    + USER_TEMPLATE
)
EXAMPLE_TEMPLATE = 'Example {i}:\n"""\n{text}\n"""\nCategories: {labels}'
NONE_SENTENCE = "If none of them applies, answer {none}. "
CONTEXT_ROOT = "Categories:"
CONTEXT_NODE = 'The document belongs to the category "{path}". Its subcategories:'

DESC_SYSTEM = "You are an expert indexer who writes short scope notes for the categories of classification schemes."
DESC_TEMPLATE = (
    'Classification scheme category: "{path}"\n'
    "{examples}"
    'Write one sentence of at most 35 words that describes which documents belong to the category "{name}", so '
    "that an indexer can decide whether a document belongs to it. Do not repeat the category path. Answer with the "
    "sentence only."
)
DESC_EXAMPLES = "Beginnings of training documents in this category:\n{items}\n"
DESC_NONE = "(No training documents are in this category.)\n"
DESC_MAX_WORDS = 40

Messages = list[dict[str, str]]

# =============================================================================
# Options
# =============================================================================


def option_text(taxonomy: Taxonomy, node: str, limit: int = 300) -> str:
    """The path of a node, cut to ``limit`` characters: the ancestors first, then the node's name."""
    text = taxonomy.path_text(node)
    if len(text) <= limit:
        return text
    own = taxonomy.name(node)
    if len(own) + 6 >= limit:
        return own[: limit - 1] + "…"
    parent = taxonomy.parent(node)
    pre = taxonomy.path_text(parent) if parent != ROOT else ""
    return pre[: limit - len(own) - 4] + "… > " + own


OPTION_OVERHEAD = 5
"""Characters of an option besides its text: the number, the full stop, the space and the line
break."""


def labels_for(m: int) -> tuple[list[str], str]:
    """Fixed-width numbers 1 to m and the none-number of zeros, so that no number is a prefix of
    another: width 1 up to 9 options, 2 up to 99, as in the research code, and so on."""
    width = len(str(m))
    return [str(i).zfill(width) for i in range(1, m + 1)], "0" * width


def answer_regex(labels: Sequence[str], none: str, max_items: int, allow_none: bool = True) -> str:
    """``none | item(, item){0,R-1}``; without the none answer where every document has a label."""
    item = "(?:" + "|".join(labels) + ")"
    r = min(len(labels), max_items)
    items = item + ("(?:, " + item + "){0," + str(r - 1) + "}" if r > 1 else "")
    return none + "|" + items if allow_none else items


def max_answer_tokens(labels: Sequence[str], max_items: int) -> int:
    """A token budget that fits the longest valid answer."""
    return min(len(labels), max_items) * (len(labels[0]) + 2) + 4


def chunks(
    items: Sequence[str],
    size: int,
    lengths: Sequence[int] | None = None,
    max_chars: int | None = None,
) -> list[list[str]]:
    """Balanced chunks of at most ``size`` options; with lengths, borders balance the characters."""
    total = sum(lengths) if lengths else 0
    n = max(
        math.ceil(len(items) / size), math.ceil(total / max_chars) if lengths and max_chars else 1
    )
    if n <= 1:
        return [list(items)]
    if not lengths:
        k = math.ceil(len(items) / n)
        return [list(items[i : i + k]) for i in range(0, len(items), k)]
    out: list[list[str]] = []
    cur: list[str] = []
    acc, target = 0, total / n
    for item, length in zip(items, lengths):
        if cur and ((acc + length > target * 1.05 and len(out) < n - 1) or len(cur) >= size):
            out.append(cur)
            cur, acc = [], 0
        cur.append(item)
        acc += length
    out.append(cur)
    return out


# =============================================================================
# Messages
# =============================================================================


def build_messages(
    taxonomy: Taxonomy,
    document: str,
    node: str,
    chunk: Sequence[str],
    *,
    allow_none: bool = True,
    option_chars: int = 300,
    examples: str | None = None,
    descriptions: Mapping[str, str] | None = None,
    desc_chars: int = 300,
) -> tuple[Messages, list[str], str]:
    """The chat messages of one prompt, its option numbers and its none-number."""
    labels, none = labels_for(len(chunk))
    options = "\n".join(
        f"{lab}. {option_line(taxonomy, c, option_chars, descriptions, desc_chars)}"
        for lab, c in zip(labels, chunk)
    )
    context = (
        CONTEXT_ROOT
        if node == ROOT
        else CONTEXT_NODE.format(path=option_text(taxonomy, node, option_chars))
    )
    example = ", ".join(labels[:2]) if len(labels) > 1 else labels[0]
    fields = {
        "document": document,
        "context": context,
        "options": options,
        "example": example,
        "none_sentence": NONE_SENTENCE.format(none=none) if allow_none else "",
    }
    template = USER_TEMPLATE if examples is None else RAG_TEMPLATE
    if examples is not None:
        fields["examples"] = examples
    return (
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": template.format(**fields)},
        ],
        labels,
        none,
    )


def option_line(
    taxonomy: Taxonomy,
    node: str,
    option_chars: int,
    descriptions: Mapping[str, str] | None,
    desc_chars: int,
) -> str:
    """The option text of a node, with its description after a colon when there is one."""
    text = option_text(taxonomy, node, option_chars)
    if not descriptions:
        return text
    desc = (descriptions.get(node) or "").strip()
    if len(desc) > desc_chars:
        desc = desc[: desc_chars - 1] + "…"
    return text + (": " + desc if desc else "")


def most_specific_paths(
    taxonomy: Taxonomy,
    labels: Iterable[str],
    limit_each: int = 150,
    max_paths: int = 10,
    with_ids: bool = False,
) -> str:
    """The most specific labels of a document as paths, such as
    'Fiction > Mystery; Nonfiction > History'."""
    closed = taxonomy.close(n for n in labels if n in taxonomy)
    deepest = sorted(taxonomy.most_specific(closed), key=taxonomy.path_text)
    items = [
        f"{n}: {option_text(taxonomy, n, limit_each)}"
        if with_ids
        else option_text(taxonomy, n, limit_each)
        for n in deepest[:max_paths]
    ]
    more = len(deepest) - max_paths
    return "; ".join(items) + (f"; and {more} more" if more > 0 else "")


def description_messages(taxonomy: Taxonomy, node: str, snippets: Sequence[str]) -> Messages:
    """The prompt that asks for a one-sentence description of a node."""
    examples = (
        DESC_EXAMPLES.format(items="\n".join(f"- {s}" for s in snippets)) if snippets else DESC_NONE
    )
    name = taxonomy.name(node)
    name = name if len(name) <= 200 else name[:199] + "…"
    user = DESC_TEMPLATE.format(path=option_text(taxonomy, node), name=name, examples=examples)
    return [{"role": "system", "content": DESC_SYSTEM}, {"role": "user", "content": user}]


def clean_description(text: str) -> str:
    """One line, at most 40 words."""
    words = " ".join(text.strip().strip('"').split()).split()
    return " ".join(words[:DESC_MAX_WORDS]) + ("…" if len(words) > DESC_MAX_WORDS else "")


# =============================================================================
# Answers
# =============================================================================


def parse_answer(
    token_strs: Sequence[str], token_probs: Sequence[float], labels: Sequence[str]
) -> dict[str, float]:
    """Generated tokens (end of sequence as ``""``) to {option number: decision score}.

    The answer is a list of items with ", " between them; a token belongs to the item that contains
    its last character (the separator belongs to the item after it), and an item scores the product
    of the probabilities of its tokens.
    """
    text = "".join(token_strs)
    spans, pos = [], 0
    for k, part in enumerate(text.split(", ")):
        start = pos if k == 0 else pos - 2
        spans.append((start, pos + len(part), part.strip()))
        pos += len(part) + 2
    item_p = [1.0] * len(spans)
    pos = 0
    for s, p in zip(token_strs, token_probs):
        if not s:
            continue
        last = pos + len(s) - 1
        pos += len(s)
        for k, (a, b, _) in enumerate(spans):
            if a <= last < b:
                item_p[k] *= p
                break
    valid = set(labels)
    out: dict[str, float] = {}
    for (_, _, label), p in zip(spans, item_p):
        if label in valid:
            out[label] = max(out.get(label, 0.0), p)
    return out
