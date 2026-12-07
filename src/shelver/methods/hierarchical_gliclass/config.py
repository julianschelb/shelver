# methods/hierarchical_gliclass/config.py
"""The settings of the hierarchical GLiClass and its presets.

The defaults are the recipe of the paper's main runs (``hmc/methods/hgli/hgli.py``). Every variant
of the architecture pilot (``hmc/methods/hgli/pilot.py``, ``explore/i31_decode.py``) is a setting:

| Pilot variant | Setting |
|---|---|
| static children, 20 words (the main runs) | ``children="static", depth=1, words=20`` |
| A1, A2: children chosen by relevance | ``children="relevance", depth=1`` or ``depth=2, words=40`` |
| A0, K1: random children, walks averaged | ``children="random", walks=5`` |
| C: rank loss | ``rank_weight=1.0`` |
| D: logit adjustment | ``logit_adjustment=0.5`` or ``1.0`` |
| bottom-up flow | ``bottom_up=(0.6, 0.8, 1.0)`` |
| H+: entry points | ``entry_points=20`` |
| J: direct score | ``direct=48`` |
| E, G: decoders | ``decoder="relative"`` or ``"expected_hf1"`` |
| K2: model ensemble | ``HierarchicalGLiClass.ensemble([...])`` |
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shelver.backbones.embedder import BGE_M3
from shelver.config import Config
from shelver.errors import ConfigError

BOTTOM_UP = (0.6, 0.8, 1.0)
"""The grid of the bottom-up weight lambda in the paper."""

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class HGLiClassConfig(Config):
    """Settings of the hierarchical GLiClass. The defaults are the paper's main runs."""

    # ---------- Backbone ----------

    model: str = "large"
    """GLiClass v3.0 size (``"large"``, ``"base"``, ``"edge"``) or a Hub id of a uni-encoder."""
    language: str = "en"
    """``"en"``, or ``"multi"`` for the multilingual GLiClass family (German and others)."""
    revision: str | None = None
    """The model revision; ``None`` pins the revision of the paper's runs for the three sizes."""
    max_length: int = 1024
    """Tokens per pass, label texts and document together."""
    min_text_tokens: int = 256
    """Document tokens every pass keeps; sets how many label tokens fit into one pass."""
    chunk_size: int = 32
    """The most children scored in one pass; a node with more children takes several passes."""

    # ---------- Label texts ----------

    children: str = "static"
    """What follows the path of an inner node in its label text: ``"none"``, ``"static"`` (the
    children in id order), ``"relevance"`` (the descendants most similar to the document) or
    ``"random"`` (a random order per document and walk)."""
    depth: int = 1
    """Descendants listed in a label text: 1 for children, 2 for children and grandchildren."""
    words: int = 20
    """The most words of descendant names in a label text."""
    embedder: str = BGE_M3[0]
    """The encoder for relevance, entry points and the direct score."""
    embedder_revision: str | None = BGE_M3[1]
    """Its revision."""
    embedder_max_tokens: int = 512
    """Document tokens the encoder reads."""

    # ---------- Training ----------

    lr: float = 1e-5
    """Learning rate of AdamW, for all parameters."""
    weight_decay: float = 0.01
    """Weight decay of AdamW."""
    batch_size: int = 4
    """Training items per batch."""
    grad_accum: int = 2
    """Batches per optimiser step."""
    warmup: float = 0.06
    """Share of the steps with a linear warmup; the learning rate then decays linearly to 0."""
    max_grad_norm: float = 1.0
    """Gradient clipping."""
    epochs: int | None = None
    """Training epochs; ``None`` gives 3 up to ``small_data`` training documents and 1 above."""
    small_data: int = 2000
    """Up to this many training documents, train ``epochs`` (3) epochs without an item cap."""
    max_items: int = 400_000
    """Items per epoch above ``small_data`` training documents."""
    negatives: int = 2
    """Wrong branches per document: inner children of gold nodes that are not gold, drawn at random."""
    rank_weight: float = 0.0
    """Weight of a pairwise loss that ranks gold children above their siblings (pilot variant C)."""
    logit_adjustment: float = 0.0
    """tau of the logit adjustment in training, logit + tau * log prior(node | parent) (variant D)."""
    eval_every_epoch: bool = False
    """Log the dev hF1 after every epoch (costs one development walk per epoch; the model is
    always the last epoch's)."""

    # ---------- Inference and tuning ----------

    expand_thresholds: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3)
    """The grid of path scores at which a node is expanded."""
    max_children: tuple[int, ...] = (3, 5)
    """The grid of the most children expanded per node."""
    per_doc_norm: tuple[bool, ...] = (False, True)
    """Whether the scores of a document are divided by its best score; both are tried."""
    bottom_up: tuple[float, ...] = (0.0,)
    """The grid of the bottom-up weight lambda; ``(0.0,)`` switches the flow off."""
    entry_points: int = 0
    """Entry points of the walk: the nodes of level 2 and deeper most similar to the document
    have their ancestors' children scored as well (variant H+; the pilot used 20)."""
    direct: int = 0
    """Nodes scored directly in one flat pass, by similarity to the document (variant J; the pilot
    used 48)."""
    direct_weights: tuple[float, ...] = (0.5, 0.8, 1.0)
    """The grid of the weight beta of the direct score."""
    walks: int = 1
    """Walks with random children averaged (variant K1); needs ``children="random"``."""
    decoder: str = "walk"
    """``"walk"``, ``"relative"`` (a child near the best sibling is raised to it; E) or
    ``"expected_hf1"`` (the node set with the best expected hF1; G)."""
    decoder_grid: tuple[float, ...] = ()
    """The grid of rho (relative) or alpha (expected_hf1); empty gives the pilot's grid."""
    dev_max: int = 1000
    """The most development documents used for tuning."""

    def validate(self) -> None:
        checks = [
            (
                self.children in ("none", "static", "relevance", "random"),
                "children must be none, static, relevance or random",
            ),
            (self.depth in (1, 2), "depth must be 1 or 2"),
            (
                self.decoder in ("walk", "relative", "expected_hf1"),
                "decoder must be walk, relative or expected_hf1",
            ),
            (self.walks == 1 or self.children == "random", "walks > 1 needs children='random'"),
            (
                self.words >= 0 and self.negatives >= 0 and self.walks >= 1,
                "words, negatives and walks must not be negative",
            ),
            (
                bool(
                    self.expand_thresholds
                    and self.max_children
                    and self.per_doc_norm
                    and self.bottom_up
                ),
                "every tuning grid needs a value",
            ),
            (
                not (self.direct and self.decoder != "walk"),
                "the direct score works with decoder='walk' only",
            ),
        ]
        for ok, message in checks:
            if not ok:
                raise ConfigError(f"HGLiClassConfig: {message}.")

    @property
    def needs_embeddings(self) -> bool:
        """Whether the dense encoder is needed (relevance, entry points or the direct score)."""
        return self.children == "relevance" or self.entry_points > 0 or self.direct > 0

    @property
    def grid(self) -> tuple[float, ...]:
        """The grid of the decoder's parameter."""
        if self.decoder_grid:
            return self.decoder_grid
        return {"walk": (), "relative": (0.5, 0.7, 0.9), "expected_hf1": (0.5, 1.0, 2.0)}[
            self.decoder
        ]


# =============================================================================
# Presets
# =============================================================================

_A2 = {"children": "relevance", "depth": 2, "words": 40}

PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    "paper": {},
    "paper-bottom-up": {"bottom_up": BOTTOM_UP},
    "relevance-1": {"children": "relevance", "depth": 1, "words": 20},
    "relevance-1-bottom-up": {
        "children": "relevance",
        "depth": 1,
        "words": 20,
        "bottom_up": BOTTOM_UP,
    },
    "relevance-2": dict(_A2),
    "relevance-2-bottom-up": {**_A2, "bottom_up": BOTTOM_UP},
    "relevance-2-direct": {**_A2, "direct": 48},
    "relevance-2-entry-points": {**_A2, "entry_points": 20, "bottom_up": BOTTOM_UP},
    "random-walks": {"children": "random", "walks": 5, "bottom_up": (0.0, *BOTTOM_UP)},
    "rank-loss": {"rank_weight": 1.0},
    "logit-adjustment": {"logit_adjustment": 0.5},
    "zero-shot": {"children": "none"},
}
"""Named settings: the paper's main runs and the variants of the architecture pilot."""


def presets() -> dict[str, dict[str, Any]]:
    """The presets with ``"recommended"``, which names the preset of ``shelver.RECOMMENDED``."""
    from shelver.recommended import RECOMMENDED

    return {**PRESETS, "recommended": dict(PRESETS[RECOMMENDED.preset])}
