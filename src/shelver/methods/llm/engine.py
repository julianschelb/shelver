# methods/llm/engine.py
"""What the LLM methods share: the model, the engine that runs it, and the cut documents.

``LLMMethod`` builds the engine on first use (vLLM on a GPU when installed, transformers
otherwise) and cuts every document to the first ``doc_tokens`` tokens of the model's tokenizer.
The walk (``LLMTraversal``) and the agent (``LLMAgent``) build on it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from shelver.config import Config
from shelver.errors import ConfigError
from shelver.methods.base import Classifier
from shelver.methods.llm.backends import LLMBackend
from shelver.taxonomy import Taxonomy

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

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class LLMEngineConfig(Config):
    """Settings every LLM method has: the model, its engine, and the documents it reads."""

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
    doc_block: int = 64
    """Documents handled together."""
    max_model_len: int = 8192
    """The context length of the engine."""
    gpu_memory_utilization: float = 0.9
    """The share of GPU memory vLLM may use."""
    tensor_parallel: int = 1
    """GPUs per model (vLLM)."""
    dev_max: int | None = 1000
    """The most development documents used for tuning; ``None`` uses all."""

    def validate(self) -> None:
        """Check the backend, the family and the document sizes."""
        super().validate()
        name = type(self).__name__
        if self.backend not in ("auto", "vllm", "transformers"):
            raise ConfigError(
                f"{name}: backend must be auto, vllm or transformers, not {self.backend!r}."
            )
        if self.family not in ("auto", "qwen", "mistral"):
            raise ConfigError(f"{name}: family must be auto, qwen or mistral, not {self.family!r}.")
        if self.doc_tokens < 1 or self.doc_block < 1:
            raise ConfigError(f"{name}: doc_tokens and doc_block must be at least 1.")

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
# LLMMethod
# =============================================================================


class LLMMethod(Classifier):
    """Base class of the LLM methods: the engine, built on first use, and the cut documents.

    Args:
        taxonomy: The taxonomy.
        config: The method's config.
        backend: An engine to use instead of building one (for tests and shared engines).
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    config: LLMEngineConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: LLMEngineConfig | None = None,
        *,
        backend: LLMBackend | None = None,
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
                c.backend,
                repo,
                revision,
                family=family,
                device=device,
                precision=self.runtime.precision_for("bf16"),
                **extra,
            )
        return self._backend

    def _truncate(self, texts: Mapping[str, str]) -> dict[str, str]:
        """Every text cut to its first ``doc_tokens`` tokens of the model's tokenizer."""
        tok = self.backend.tokenizer
        limit = self.config.doc_tokens
        out = {}
        for i, t in texts.items():
            ids = tok.encode(t, add_special_tokens=False)
            out[i] = t if len(ids) <= limit else tok.decode(ids[:limit]).strip()
        return out
