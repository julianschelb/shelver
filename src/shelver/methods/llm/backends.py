# methods/llm/backends.py
"""The engines that run the LLM: vLLM as in the paper, and transformers for small models and the CPU.

A backend has three calls:

- ``generate(requests)``: chat prompts answered under a regular expression, with the probability of
  every generated token (the traversal);
- ``chat(messages, max_tokens)``: free answers to chat prompts (the node descriptions);
- ``complete(prompts, max_tokens, json_schema)``: continuations of raw prompts, optionally under a
  JSON schema (the agent).

Both decode greedily. Token probabilities are taken from the distribution the grammar allows at a
step, as vLLM applies the grammar's bitmask before sampling; the transformers backend computes the
same masked log-softmax with xgrammar. Ports of ``VLLMEngine`` and ``HFEngine`` of
``hmc/methods/llm/traverse.py``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

from shelver.utils.extras import require

Request = tuple[list[dict[str, str]], str, int]
"""(chat messages, answer regex, token budget)."""

# =============================================================================
# vLLM
# =============================================================================


class VLLMBackend:
    """vLLM on GPUs: bf16, prefix caching, guided decoding.

    Args:
        model: A Hub id or a local folder.
        revision: The revision.
        family: ``"qwen"`` (thinking switched off) or ``"mistral"`` (Mistral format).
        max_model_len: The context length.
        gpu_memory_utilization: The share of GPU memory vLLM may use.
        tensor_parallel: GPUs per model.
        seed: The seed.
    """

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        *,
        family: str = "qwen",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.9,
        tensor_parallel: int = 1,
        seed: int = 0,
    ):
        vllm = require("vllm", extra="llm", method="The vLLM backend")
        kwargs: dict[str, Any] = dict(
            model=model,
            revision=revision,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel,
            enable_prefix_caching=True,
            max_model_len=max_model_len,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=256,
        )
        if family == "mistral":
            kwargs.update(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
        self.llm = vllm.LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.chat_kwargs = {"enable_thinking": False} if family == "qwen" else {}

    def _structured(self, regex: str | None = None, schema: dict | None = None) -> dict[str, Any]:
        try:
            from vllm.sampling_params import StructuredOutputsParams

            return {
                "structured_outputs": StructuredOutputsParams(regex=regex)
                if regex
                else StructuredOutputsParams(json=schema)
            }
        except ImportError:  # older vLLM
            from vllm.sampling_params import GuidedDecodingParams

            return {
                "guided_decoding": GuidedDecodingParams(regex=regex)
                if regex
                else GuidedDecodingParams(json=schema)
            }

    def generate(self, requests: Sequence[Request]) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        params = [
            SamplingParams(temperature=0.0, max_tokens=mt, logprobs=0, **self._structured(regex=rx))
            for _, rx, mt in requests
        ]
        kw = {"chat_template_kwargs": self.chat_kwargs} if self.chat_kwargs else {}
        outs = self.llm.chat([m for m, _, _ in requests], params, use_tqdm=False, **kw)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        results = []
        for o in outs:
            c = o.outputs[0]
            strs, probs = [], []
            for t, lp in zip(c.token_ids, c.logprobs or []):
                entry = lp.get(t) if lp else None
                s = (
                    entry.decoded_token
                    if entry is not None and entry.decoded_token is not None
                    else None
                )
                if s is None:
                    s = self.tokenizer.decode([t])
                if t == eos:
                    s = ""
                strs.append(s)
                probs.append(math.exp(entry.logprob) if entry is not None else 1.0)
            if "".join(strs) != c.text:
                strs = [s if s and c.text.find(s) >= 0 else "" for s in strs]
            results.append(
                {
                    "token_strs": strs,
                    "token_probs": probs,
                    "text": c.text,
                    "prompt_tokens": len(o.prompt_token_ids or []),
                    "generated_tokens": len(c.token_ids),
                }
            )
        return results

    def chat(self, messages: Sequence[list[dict[str, str]]], max_tokens: int) -> list[str]:
        from vllm import SamplingParams

        kw = {"chat_template_kwargs": self.chat_kwargs} if self.chat_kwargs else {}
        outs = self.llm.chat(
            list(messages),
            SamplingParams(temperature=0.0, max_tokens=max_tokens),
            use_tqdm=False,
            **kw,
        )
        return [o.outputs[0].text for o in outs]

    def complete(
        self, prompts: Sequence[str], max_tokens: int, json_schema: dict | None = None
    ) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        extra = self._structured(schema=json_schema) if json_schema else {}
        params = SamplingParams(
            temperature=0.0, max_tokens=max_tokens, skip_special_tokens=False, **extra
        )
        outs = self.llm.generate(list(prompts), params, use_tqdm=False)
        return [
            {
                "text": o.outputs[0].text,
                "prompt_tokens": len(o.prompt_token_ids or []),
                "generated_tokens": len(o.outputs[0].token_ids),
            }
            for o in outs
        ]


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
    """

    def __init__(
        self, model: str, revision: str | None = None, *, family: str = "qwen", device: str = "cpu"
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.xgr = require(
            "xgrammar", extra="llm", method="The transformers backend of the LLM methods"
        )
        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model, revision=revision)
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        loaded: Any = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=dtype)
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

    def _grammar(self, regex: str | None, schema: dict | None) -> Any:
        import json

        key = regex if regex is not None else json.dumps(schema, sort_keys=True)
        if key not in self.grammars:
            self.grammars[key] = (
                self.compiler.compile_regex(regex)
                if regex is not None
                else self.compiler.compile_json_schema(json.dumps(schema))
            )
        return self.grammars[key]

    def _decode(self, ids: list[int], max_tokens: int, grammar: Any | None) -> dict[str, Any]:
        torch, xgr = self.torch, self.xgr
        matcher = xgr.GrammarMatcher(grammar) if grammar is not None else None
        bitmask = (
            xgr.allocate_token_bitmask(1, self.info.vocab_size) if grammar is not None else None
        )
        past, cached = None, 0
        if self.prev is not None:
            prev_ids, prev_cache = self.prev
            lcp = 0
            for a, b in zip(prev_ids, ids):
                if a != b:
                    break
                lcp += 1
            lcp = min(lcp, len(ids) - 1)
            if lcp > 0:
                past = copy.deepcopy(prev_cache)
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

    def generate(self, requests: Sequence[Request]) -> list[dict[str, Any]]:
        return [self._decode(self._ids(m), mt, self._grammar(rx, None)) for m, rx, mt in requests]

    def chat(self, messages: Sequence[list[dict[str, str]]], max_tokens: int) -> list[str]:
        return [self._decode(self._ids(m), max_tokens, None)["text"] for m in messages]

    def complete(
        self, prompts: Sequence[str], max_tokens: int, json_schema: dict | None = None
    ) -> list[dict[str, Any]]:
        out = []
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


def make_backend(
    kind: str, model: str, revision: str | None, *, family: str, device: str, **vllm_kwargs: Any
) -> Any:
    """The backend of a config: ``"vllm"``, ``"transformers"``, or ``"auto"`` (vLLM on a GPU when installed)."""
    if kind == "auto":
        try:
            import vllm  # noqa: F401

            kind = "vllm" if device.startswith("cuda") else "transformers"
        except ImportError:
            kind = "transformers"
    if kind == "vllm":
        return VLLMBackend(model, revision, family=family, **vllm_kwargs)
    return TransformersBackend(model, revision, family=family, device=device)
