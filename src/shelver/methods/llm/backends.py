# methods/llm/backends.py
"""The engines that run the LLM: vLLM as in the paper, and transformers for small models and the CPU
(``transformers_backend.py``).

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

import importlib.util
import math
from collections.abc import Sequence
from typing import Any, Protocol, TypedDict

from shelver.utils.extras import require

Request = tuple[list[dict[str, str]], str, int]
"""(chat messages, answer regex, token budget)."""


class Generation(TypedDict):
    """The answer to one request of ``generate``."""

    token_strs: list[str]
    """What every generated token adds to the text."""
    token_probs: list[float]
    """The probability of every generated token under the grammar."""
    text: str
    prompt_tokens: int
    generated_tokens: int


class Completion(TypedDict):
    """The answer to one prompt of ``complete``."""

    text: str
    prompt_tokens: int
    generated_tokens: int


class LLMBackend(Protocol):
    """What the LLM methods need from an engine; ``VLLMBackend`` and ``TransformersBackend`` are
    two, and tests pass a fake one."""

    tokenizer: Any
    chat_kwargs: dict[str, Any]

    def generate(self, requests: Sequence[Request]) -> list[Generation]:
        """Answers to chat prompts under their regular expressions, with token probabilities."""

    def chat(self, messages: Sequence[list[dict[str, str]]], max_tokens: int) -> list[str]:
        """Free answers to chat prompts."""

    def complete(
        self, prompts: Sequence[str], max_tokens: int, json_schema: dict[str, Any] | None = None
    ) -> list[Completion]:
        """Continuations of raw prompts, optionally under a JSON schema."""


# =============================================================================
# vLLM
# =============================================================================


class VLLMBackend:
    """vLLM on GPUs: bf16, prefix caching, guided decoding.

    Args:
        model: A Hub id or a local folder.
        revision: The revision.
        family: ``"qwen"`` (thinking switched off) or ``"mistral"`` (Mistral format).
        precision: ``"bf16"`` (the paper's runs), ``"fp16"`` or ``"fp32"``.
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
        precision: str = "bf16",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.9,
        tensor_parallel: int = 1,
        seed: int = 0,
    ):
        vllm = require("vllm", extra="llm", method="The vLLM backend")
        kwargs: dict[str, Any] = dict(
            model=model,
            revision=revision,
            dtype={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[precision],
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

    def _structured(
        self, regex: str | None = None, schema: dict[str, Any] | None = None
    ) -> dict[str, Any]:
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

    def generate(self, requests: Sequence[Request]) -> list[Generation]:
        """Answers to chat prompts under their regular expressions, with token probabilities."""
        from vllm import SamplingParams

        params = [
            SamplingParams(temperature=0.0, max_tokens=mt, logprobs=0, **self._structured(regex=rx))
            for _, rx, mt in requests
        ]
        kw = {"chat_template_kwargs": self.chat_kwargs} if self.chat_kwargs else {}
        outs = self.llm.chat([m for m, _, _ in requests], params, use_tqdm=False, **kw)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        results: list[Generation] = []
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
                # Token strings that do not add up to the text (merged or special tokens) are
                # blanked where they do not occur in it, so that the parser never reads a label
                # the model did not write.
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
        """Free answers to chat prompts."""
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
        self, prompts: Sequence[str], max_tokens: int, json_schema: dict[str, Any] | None = None
    ) -> list[Completion]:
        """Continuations of raw prompts, optionally under a JSON schema."""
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


def make_backend(
    kind: str,
    model: str,
    revision: str | None,
    *,
    family: str,
    device: str,
    precision: str = "auto",
    **vllm_kwargs: Any,
) -> LLMBackend:
    """The backend of a config: ``"vllm"``, ``"transformers"``, or ``"auto"`` (vLLM on a GPU when
    installed)."""
    if kind == "auto":
        on_gpu = device.startswith("cuda")
        kind = "vllm" if on_gpu and importlib.util.find_spec("vllm") is not None else "transformers"
    if kind == "vllm":
        return VLLMBackend(
            model,
            revision,
            family=family,
            precision="bf16" if precision == "auto" else precision,
            **vllm_kwargs,
        )
    from shelver.methods.llm.transformers_backend import TransformersBackend

    return TransformersBackend(model, revision, family=family, device=device, precision=precision)
