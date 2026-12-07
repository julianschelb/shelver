"""Stand-ins for the models, so that the walk, tuning and persistence run without downloads."""

import hashlib
import json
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


class FakeTokenizer:
    """Whitespace tokens; a chat template with the markers the agent expects."""

    def __init__(self):
        self.vocab, self.words = {}, []

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            out.append(self.vocab[w])
        return out

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


OPTION = re.compile(r"^(\d+)\. (.*)$", re.M)


class FakeLLM:
    """Names the options whose path shares a word with the document; records every prompt."""

    chat_kwargs = {}

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.prompts = []

    def generate(self, requests):
        out = []
        for messages, regex, _ in requests:
            user = messages[-1]["content"]
            self.prompts.append(user)
            document = user.split('Document:\n"""\n')[-1].split('\n"""')[0]
            doc = words(document)
            chosen = [
                num
                for num, text in OPTION.findall(user)
                if doc & words(text.split(":")[0].split(" > ")[-1])
            ]
            if not chosen:
                width = len(OPTION.findall(user)[0][0])
                none = "0" * width
                if regex.startswith(none + "|"):
                    out.append({"token_strs": [none, ""], "token_probs": [0.9, 1.0], "text": none})
                    continue
                chosen = [OPTION.findall(user)[0][0]]
            strs = [chosen[0]] + [", " + c for c in chosen[1:]] + [""]
            probs = [0.9 - 0.1 * k for k in range(len(chosen))] + [1.0]
            out.append({"token_strs": strs, "token_probs": probs, "text": "".join(strs)})
        return out

    def chat(self, messages, max_tokens):
        return [f"Documents about {m[-1]['content'].split(chr(34))[1]}." for m in messages]

    def complete(self, prompts, max_tokens, json_schema=None):
        out = []
        for prompt in prompts:
            if json_schema is not None:
                out.append({"text": '{"labels": ["S"]}'})
            elif "<tool_response>" not in prompt:
                out.append(
                    {
                        "text": '<tool_call>{"name": "search_labels", "arguments": {"query": "physics light"}}</tool_call>'
                    }
                )
            elif (
                "Categories matching" in prompt
                and '"submit"' not in prompt.split("<tool_response>")[-1]
            ):
                ids = re.findall(r"^(\w+): ", prompt.split("Categories matching")[-1], re.M)
                out.append(
                    {
                        "text": '<tool_call>{"name": "submit", "arguments": {"labels": '
                        + json.dumps(ids[:2])
                        + "}}</tool_call>"
                    }
                )
            else:
                out.append({"text": "thinking"})
        return out
