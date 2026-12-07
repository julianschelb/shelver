# methods/llm/transformers_backend.py
"""The transformers engine: greedy decoding under xgrammar, for small models and the CPU.

The key-value cache of the previous prompt is reused up to the common prefix, so the prompts of one
document share their document part. Token probabilities are taken from the distribution the grammar
allows at a step, the same masked log-softmax that vLLM computes. A port of ``HFEngine`` of
``hmc/methods/llm/traverse.py``.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from typing import Any

from shelver.methods.llm.backends import Completion, Generation, Request
from shelver.utils.extras import require

# =============================================================================
# transformers
# =============================================================================


class TransformersBackend:
    """transformers with greedy decoding under xgrammar; for small models and the CPU.

    The key-value cache of the previous prompt is reused up to the common prefix, so the prompts of
    one document share their document part.

    Args:
        model: A Hub id or a local folder.
        revision: The revision.
        family: ``"qwen"`` switches thinking off in the chat template.
        device: ``"cpu"`` or ``"cuda"``.
        precision: The weights' precision; ``"auto"`` gives bf16 on a GPU and fp32 elsewhere.
    """

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        *,
        family: str = "qwen",
        device: str = "cpu",
        precision: str = "auto",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from shelver.utils.device import torch_dtype

        self.xgr = require(
            "xgrammar", extra="llm", method="The transformers backend of the LLM methods"
        )
        self.device = torch.device(device)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model, revision=revision)
        if precision == "auto":
            precision = "fp32" if self.device.type == "cpu" else "bf16"
        loaded: Any = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=torch_dtype(precision)
        )
        self.model: Any = loaded.to(self.device).eval()
        gen = self.model.generation_config
        eos = gen.eos_token_id if isinstance(gen.eos_token_id, list) else [gen.eos_token_id]
        self.eos = {e for e in eos if e is not None} | ({self.tokenizer.eos_token_id} - {None})
        vocab = self.model.get_output_embeddings().weight.shape[0]
        self.info = self.xgr.TokenizerInfo.from_huggingface(
            self.tokenizer, vocab_size=vocab, stop_token_ids=sorted(self.eos)
        )
        self.compiler = self.xgr.GrammarCompiler(self.info)
        self.grammars: dict[str, Any] = {}
        self.chat_kwargs = {"enable_thinking": False} if family == "qwen" else {}
        self.prev: tuple[list[int], Any] | None = None

    def _ids(self, messages: list[dict[str, str]]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, **self.chat_kwargs
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return list(ids)

    def _grammar(self, regex: str | None, schema: dict[str, Any] | None) -> Any:
        key = regex if regex is not None else json.dumps(schema, sort_keys=True)
        if key not in self.grammars:
            self.grammars[key] = (
                self.compiler.compile_regex(regex)
                if regex is not None
                else self.compiler.compile_json_schema(json.dumps(schema))
            )
        return self.grammars[key]

    def _decode(self, ids: list[int], max_tokens: int, grammar: Any | None) -> Generation:
        import torch

        xgr = self.xgr
        matcher = xgr.GrammarMatcher(grammar) if grammar is not None else None
        bitmask = (
            xgr.allocate_token_bitmask(1, self.info.vocab_size) if grammar is not None else None
        )
        past, cached = None, 0
        if self.prev is not None:
            # The cache of the previous prompt serves up to the common prefix; it is replaced
            # after this prompt's first forward pass, so it is cropped in place.
            prev_ids, prev_cache = self.prev
            self.prev = None
            lcp = 0
            for a, b in zip(prev_ids, ids):
                if a != b:
                    break
                lcp += 1
            lcp = min(lcp, len(ids) - 1)
            if lcp > 0:
                past = prev_cache
                surplus = past.get_seq_length() - lcp
                if surplus > 0:
                    past.crop(-surplus)  # transformers 5 accepts only negative values
                cached = lcp
        strs: list[str] = []
        probs: list[float] = []
        generated = 0
        answer: list[int] = []
        decoded = ""
        with torch.no_grad():
            out = self.model(
                input_ids=torch.tensor([ids[cached:]], device=self.device),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            self.prev = (list(ids), copy.deepcopy(past))
            for _ in range(max_tokens):
                logits = out.logits[0, -1].float().unsqueeze(0)
                if matcher is not None and bitmask is not None:
                    matcher.fill_next_token_bitmask(bitmask)
                    xgr.apply_token_bitmask_inplace(logits, bitmask.to(logits.device))
                logp = torch.log_softmax(logits[0], dim=-1)
                t = int(torch.argmax(logp))
                generated += 1
                probs.append(math.exp(float(logp[t])))
                if t in self.eos:
                    strs.append("")
                else:
                    # A token's text is what it adds to the decoded answer; decoding tokens one by one
                    # loses the leading spaces of SentencePiece tokenizers.
                    answer.append(t)
                    text = self.tokenizer.decode(answer, skip_special_tokens=True)
                    strs.append(text[len(decoded) :])
                    decoded = text
                if matcher is not None:
                    matcher.accept_token(t)
                if t in self.eos or (matcher is not None and matcher.is_terminated()):
                    break
                out = self.model(
                    input_ids=torch.tensor([[t]], device=self.device),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
        return {
            "token_strs": strs,
            "token_probs": probs,
            "text": "".join(strs),
            "prompt_tokens": len(ids),
            "generated_tokens": generated,
        }

    def generate(self, requests: Sequence[Request]) -> list[Generation]:
        """Answers to chat prompts under their regular expressions, with token probabilities."""
        return [self._decode(self._ids(m), mt, self._grammar(rx, None)) for m, rx, mt in requests]

    def chat(self, messages: Sequence[list[dict[str, str]]], max_tokens: int) -> list[str]:
        """Free answers to chat prompts."""
        return [self._decode(self._ids(m), max_tokens, None)["text"] for m in messages]

    def complete(
        self, prompts: Sequence[str], max_tokens: int, json_schema: dict[str, Any] | None = None
    ) -> list[Completion]:
        """Continuations of raw prompts, optionally under a JSON schema."""
        out: list[Completion] = []
        for prompt in prompts:
            ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            res = self._decode(
                list(ids), max_tokens, self._grammar(None, json_schema) if json_schema else None
            )
            out.append(
                {
                    "text": res["text"],
                    "prompt_tokens": res["prompt_tokens"],
                    "generated_tokens": res["generated_tokens"],
                }
            )
        return out
