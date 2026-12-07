# backbones/gliclass.py
"""The GLiClass decision model: one pass scores a document against a list of label texts.

A port of the ``Classifier`` of ``hmc/methods/gliclass/gliclass_zs.py``. GLiClass is a uni-encoder:
the input is the label texts, a separator and the document, and every label gets an independent
sigmoid score. The label part is never cut; the text is cut so that labels and text fit
``max_length`` tokens. Passes are sorted by length and run in batches.

The models are the GLiClass v3.0 family at the revisions of the paper's runs, in three sizes, with
multilingual counterparts for German.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shelver.errors import ConfigError

# The revisions of the paper's runs (hmc/methods/gliclass/gliclass_zs.py).
GLICLASS_MODELS: dict[str, dict[str, tuple[str, str]]] = {
    "large": {
        "en": ("knowledgator/gliclass-large-v3.0", "e065d1844f913a9aa611cf33623a9538b8aa8841"),
        "multi": (
            "knowledgator/gliclass-multilang-ultra",
            "33c3ffec64056b0d37173d2dd90b885ac29b72c3",
        ),
    },
    "base": {
        "en": ("knowledgator/gliclass-base-v3.0", "77a70e6cd52e602ed18184ef37d18bdd3741e3d5"),
        "multi": (
            "knowledgator/gliclass-multilang-mini",
            "0bd888b6c3ef9fca5f0a9d407bddfbbc7623486b",
        ),
    },
    "edge": {
        "en": ("knowledgator/gliclass-edge-v3.0", "df03993a2ed98e5e4a0d2dd7efbbd105abe874cf"),
        "multi": (
            "knowledgator/gliclass-multilang-edge",
            "d16c08ef70547514081952104e6fc3d190d9ee39",
        ),
    },
}
"""Model size to language (``"en"`` or ``"multi"``) to (Hub id, revision)."""

Pass = tuple[str, int, Sequence[str], int]
"""One multi-label pass: (cut text, its tokens, label texts, label tokens)."""

# =============================================================================
# Model choice
# =============================================================================


def resolve_gliclass(
    model: str, language: str = "en", revision: str | None = None
) -> tuple[str, str | None]:
    """The Hub id and revision for a size (``"large"``, ``"base"``, ``"edge"``) or a Hub id.

    Raises:
        ConfigError: For an unknown language.
    """
    if model in GLICLASS_MODELS:
        if language not in ("en", "multi"):
            raise ConfigError(f"language must be 'en' or 'multi', not {language!r}.")
        repo, pinned = GLICLASS_MODELS[model][language]
        return repo, revision or pinned
    return model, revision


# =============================================================================
# GLiClassScorer
# =============================================================================


class GLiClassScorer:
    """One GLiClass uni-encoder; ``score(items)`` runs multi-label passes in length-sorted batches.

    Args:
        repo: A Hub id or a local folder.
        revision: The revision of a Hub model.
        device: ``"cpu"``, ``"cuda"`` or ``"cuda:1"``.
        precision: The autocast precision: ``"bf16"`` (the paper's runs on a GPU), ``"fp16"`` or
            ``"fp32"``; ``"auto"`` gives bf16 on a GPU and fp32 elsewhere. The weights stay fp32.
        batch_size: Passes per forward batch.
        max_length: Tokens per pass, labels and text.
        min_text_tokens: Text tokens every pass keeps at least; sets the label budget of a chunk.
    """

    def __init__(
        self,
        repo: str | Path,
        revision: str | None = None,
        *,
        device: str = "cpu",
        precision: str = "auto",
        batch_size: int = 32,
        max_length: int = 1024,
        min_text_tokens: int = 256,
    ):
        import torch
        from gliclass import GLiClassModel
        from gliclass.pipeline import UniEncoderZeroShotClassificationPipeline
        from transformers import AutoTokenizer

        self.repo, self.revision = str(repo), revision
        self.device = torch.device(device)
        self.gpu = self.device.type == "cuda"
        model = GLiClassModel.from_pretrained(str(repo), revision=revision)
        if model.config.architecture_type != "uni-encoder":
            raise ConfigError(
                f"{repo} is a {model.config.architecture_type}; Shelver needs a uni-encoder. "
                "Pick a uni-encoder GLiClass model, such as the default sizes."
            )
        if not self.gpu:
            model = model.float()  # fp32 weights on the CPU; autocast sets the compute precision
        if precision == "auto":
            precision = "bf16" if self.gpu else "fp32"
        self.precision = precision
        self.params = sum(p.numel() for p in model.parameters())
        self.tok = AutoTokenizer.from_pretrained(str(repo), revision=revision)
        self.pipe = UniEncoderZeroShotClassificationPipeline(
            model,
            self.tok,
            max_length=max_length,
            classification_type="multi-label",
            device=str(self.device),
            progress_bar=False,
        )
        self.model = self.pipe.model
        self.batch_size, self.max_length = batch_size, max_length
        # Fixed tokens per pass: the special tokens and the <<SEP>> token between labels and text.
        self.overhead = self.tok.num_special_tokens_to_add(False) + len(
            self.tok(self.pipe.sep_token, add_special_tokens=False)["input_ids"]
        )
        self.min_text_tokens = min_text_tokens
        self.label_budget = max_length - min_text_tokens - self.overhead
        self.passes = 0

    # ---------- Tokens ----------

    def label_tokens(self, text: str) -> int:
        """The tokens of one label text, with its label marker."""
        return len(self.tok(self.pipe.label_token + text, add_special_tokens=False)["input_ids"])

    def cut_texts(self, texts: Sequence[str]) -> tuple[list[str], list[int]]:
        """Every text cut after ``max_length`` tokens (it can never use more), and its token count."""
        enc = self.tok(
            list(texts),
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length + 1,
            return_offsets_mapping=True,
        )
        out, n = [], []
        for t, ids, offs in zip(texts, enc["input_ids"], enc["offset_mapping"]):
            if len(ids) > self.max_length:
                t = t[: offs[self.max_length - 1][1]]
            out.append(t)
            n.append(min(len(ids), self.max_length))
        return out, n

    # ---------- Scoring ----------

    def autocast(self) -> Any:
        """Autocast at the scorer's precision; nothing for fp32."""
        from shelver.utils.device import autocast

        return autocast(self.device.type, self.precision)

    def logits(self, texts: Sequence[str], labels: Sequence[Sequence[str]]) -> Any:
        """The logits of one batch, shape (passes, most labels in a pass); for training."""
        inputs = self.pipe.prepare_inputs(list(texts), [list(x) for x in labels], same_labels=False)
        n_cls = max(len(x) for x in labels)
        with self.autocast():
            return self.model(**inputs, max_num_classes=n_cls).logits.float()[:, :n_cls]

    def score(self, passes: Sequence[Pass]) -> list[list[float]]:
        """The sigmoid score of every label of every pass."""
        import torch

        if not passes:
            return []
        est = [min(self.max_length, nt + lt + self.overhead) for _, nt, _, lt in passes]
        order = sorted(range(len(passes)), key=lambda i: -est[i])
        out: list[list[float]] = [[] for _ in passes]
        with torch.inference_mode():
            for b in range(0, len(order), self.batch_size):
                idx = order[b : b + self.batch_size]
                labels = [passes[i][2] for i in idx]
                probs = (
                    torch.sigmoid(self.logits([passes[i][0] for i in idx], labels)).cpu().tolist()
                )
                for j, i in enumerate(idx):
                    out[i] = probs[j][: len(labels[j])]
        self.passes += len(passes)
        return out

    def save(self, folder: Path) -> None:
        """Save the weights and the tokenizer."""
        self.model.save_pretrained(folder)
        self.tok.save_pretrained(folder)
