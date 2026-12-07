# catalogue.py
"""The catalogue of methods: one ``MethodInfo`` per method of the paper.

``status="available"`` marks the methods of this version; the others are planned. The catalogue is
data: ``shelver.registry`` looks methods up in it and imports their classes on first use.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from shelver.errors import MethodNotAvailableError

if TYPE_CHECKING:
    from shelver.methods.base import Classifier

Kind = Literal["trained", "trained or zero-shot", "zero-shot", "few-shot", "combination"]
Gpu = Literal["no", "recommended", "required"]
Implementation = Literal["native", "wrapped", "external"]
Status = Literal["available", "planned"]

# =============================================================================
# MethodInfo
# =============================================================================


@dataclass(frozen=True)
class MethodInfo:
    """What a method is and what it needs.

    Attributes:
        name: The registry name, such as ``"hierarchical-gliclass"``.
        cls: The class name, such as ``"HierarchicalGLiClass"``.
        family: The family of the method, such as ``"zero-shot"`` or ``"level-wise"``.
        kind: Whether it trains, works zero-shot, uses examples without training (few-shot) or
            combines other methods.
        summary: One sentence on what it does.
        training_data: What it needs to work well.
        gpu: Whether it needs a GPU.
        implementation: ``native`` (in Shelver), ``wrapped`` (a package, through an extra) or
            ``external`` (original code in its own environment).
        new_nodes: Whether it scores nodes added to the taxonomy after training.
        paper: The reference.
        module: The module of the class.
        extras: The extras it needs.
        aliases: Other names, such as the research names.
        status: ``available``, or ``planned`` for a later version.
    """

    name: str
    cls: str
    family: str
    kind: Kind
    summary: str
    training_data: str
    gpu: Gpu
    implementation: Implementation
    new_nodes: bool
    paper: str
    module: str
    extras: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    status: Status = "planned"

    @property
    def trains(self) -> bool:
        """Whether ``fit`` passes training documents to the method: trained and few-shot methods
        learn from them, and combinations pass them to their members."""
        return self.kind != "zero-shot"

    @property
    def requires_training(self) -> bool:
        """Whether the method cannot predict before it is trained."""
        return self.kind == "trained"

    def load(self) -> type[Classifier]:
        """Import and return the class.

        Raises:
            MethodNotAvailableError: If the method is planned and not part of this version.
        """
        if self.status != "available":
            raise MethodNotAvailableError(
                f"{self.cls} ({self.name!r}) is planned and not part of this version of Shelver. "
                "`shelver methods` lists the available methods."
            )
        cls: type[Classifier] = getattr(importlib.import_module(self.module), self.cls)
        return cls


_TRAINED = "a few hundred labelled documents or more"
_ZERO = "none; about 200 labelled documents to tune the threshold"

# =============================================================================
# Catalogue
# =============================================================================

CATALOGUE: tuple[MethodInfo, ...] = (
    MethodInfo(
        name="hierarchical-gliclass",
        cls="HierarchicalGLiClass",
        family="ours",
        kind="trained or zero-shot",
        summary="GLiClass fine-tuned on the decisions of a top-down walk through the taxonomy.",
        training_data="none to tens of thousands of labelled documents",
        gpu="recommended",
        implementation="native",
        new_nodes=True,
        paper="Section 4.3 of the paper",
        module="shelver.methods.hierarchical_gliclass",
        aliases=("hgli", "hgli_bu", "hgli_new", "hgli_base", "hgli_edge"),
        status="available",
    ),
    MethodInfo(
        name="hierarchical-gliclass-ensemble",
        cls="HierarchicalGLiClassEnsemble",
        family="ours",
        kind="combination",
        summary="Several hierarchical GLiClass models whose path scores are averaged.",
        training_data="as its members",
        gpu="recommended",
        implementation="native",
        new_nodes=True,
        paper="Appendix F of the paper (pilot variant K2)",
        module="shelver.methods.hierarchical_gliclass",
        status="available",
    ),
    MethodInfo(
        name="zero-shot-gliclass",
        cls="ZeroShotGLiClass",
        family="zero-shot",
        kind="zero-shot",
        summary="GLiClass walks down the taxonomy and decides which children of a node apply.",
        training_data=_ZERO,
        gpu="recommended",
        implementation="native",
        new_nodes=True,
        paper="Stepanov et al. 2025",
        module="shelver.methods.zeroshot",
        aliases=("gliclass", "gliclass_base", "gliclass_edge"),
        status="available",
    ),
    MethodInfo(
        name="embedding-similarity",
        cls="EmbeddingSimilarity",
        family="zero-shot",
        kind="zero-shot",
        summary="Cosine similarity of bge-m3 embeddings of the document and of each node's path.",
        training_data=_ZERO,
        gpu="recommended",
        implementation="native",
        new_nodes=True,
        paper="Chen et al. 2024",
        module="shelver.methods.zeroshot",
        aliases=("emb",),
        status="available",
    ),
    MethodInfo(
        name="llm-traversal",
        cls="LLMTraversal",
        family="llm",
        kind="zero-shot",
        summary="An open LLM walks down the taxonomy and names the children that apply.",
        training_data=_ZERO,
        gpu="required",
        implementation="native",
        new_nodes=True,
        paper="Yang et al. 2025; Mistral AI 2025",
        module="shelver.methods.llm",
        extras=("llm",),
        aliases=("qwen", "mistral"),
        status="available",
    ),
    MethodInfo(
        name="llm-rag",
        cls="LLMRetrievalTraversal",
        family="llm",
        kind="few-shot",
        summary="The LLM walk, with similar training documents and node descriptions shown.",
        training_data="a few hundred labelled documents as examples, no training",
        gpu="required",
        implementation="native",
        new_nodes=True,
        paper="Lewis et al. 2020; Chen et al. 2024",
        module="shelver.methods.llm",
        extras=("llm",),
        aliases=("qwen_rag",),
        status="available",
    ),
    MethodInfo(
        name="llm-agent",
        cls="LLMAgent",
        family="llm",
        kind="few-shot",
        summary="An LLM agent that browses the taxonomy and retrieves examples with tools.",
        training_data="a few hundred labelled documents as examples, no training",
        gpu="required",
        implementation="native",
        new_nodes=True,
        paper="Yao et al. 2023",
        module="shelver.methods.llm",
        extras=("llm",),
        aliases=("qwen_agent",),
        status="available",
    ),
    MethodInfo(
        name="flat",
        cls="FlatBert",
        family="flat",
        kind="trained",
        summary="A BERT encoder with one sigmoid output per node.",
        training_data=_TRAINED,
        gpu="recommended",
        implementation="native",
        new_nodes=False,
        paper="Plaud et al. 2024",
        module="shelver.methods.flat",
        status="available",
    ),
    MethodInfo(
        name="conditional",
        cls="ConditionalBert",
        family="flat",
        kind="trained",
        summary="A BERT encoder with the probability of each node given its parent.",
        training_data=_TRAINED,
        gpu="recommended",
        implementation="native",
        new_nodes=False,
        paper="Plaud et al. 2024",
        module="shelver.methods.flat",
        aliases=("cond",),
        status="available",
    ),
    MethodInfo(
        name="hydra",
        cls="Hydra",
        family="level-wise",
        kind="trained",
        summary="One shared encoder with one multilabel head per taxonomy level.",
        training_data=_TRAINED,
        gpu="recommended",
        implementation="native",
        new_nodes=False,
        paper="Karl and Scherp 2025",
        module="shelver.methods.levelwise",
        aliases=("hydra_base", "hydra_large"),
        status="available",
    ),
    MethodInfo(
        name="label-prior",
        cls="LabelPrior",
        family="baseline",
        kind="trained",
        summary="Every document gets the same score per node: its share of the training documents.",
        training_data="labelled documents (counts only)",
        gpu="no",
        implementation="native",
        new_nodes=False,
        paper="Section 4.2 of the paper",
        module="shelver.methods.baselines",
        aliases=("prior",),
        status="available",
    ),
    MethodInfo(
        name="name-match",
        cls="NameMatch",
        family="lexical",
        kind="trained or zero-shot",
        summary="Finds the names of the nodes in the text.",
        training_data="none; training documents make the scores reliabilities",
        gpu="no",
        implementation="native",
        new_nodes=True,
        paper="Appendix F.7 of the paper",
        module="shelver.methods.lexical",
        status="available",
    ),
    MethodInfo(
        name="annif",
        cls="Annif",
        family="lexical",
        kind="trained",
        summary="Annif's tree-based linear Omikuji, alone or averaged with its lexical MLLM.",
        training_data=_TRAINED,
        gpu="no",
        implementation="wrapped",
        new_nodes=False,
        paper="Suominen 2019",
        module="shelver.methods.lexical",
        extras=("lexical",),
        status="available",
    ),
    MethodInfo(
        name="hybrid",
        cls="Hybrid",
        family="combination",
        kind="combination",
        summary="A trained method for nodes with enough examples, a zero-shot one for the rest.",
        training_data="as its members",
        gpu="recommended",
        implementation="native",
        new_nodes=True,
        paper="Section 4.2 of the paper",
        module="shelver.methods.combination",
        status="available",
    ),
    MethodInfo(
        name="fusion",
        cls="Fusion",
        family="combination",
        kind="combination",
        summary="A monotone boosted-tree model over the scores of several methods, fitted on dev.",
        training_data="as its members",
        gpu="recommended",
        implementation="native",
        new_nodes=True,
        paper="Appendix F.7 of the paper",
        module="shelver.methods.combination",
        status="available",
    ),
    MethodInfo(
        name="matchxml",
        cls="MatchXML",
        family="xmc",
        kind="trained",
        summary="A transformer trained along a label tree, with the taxonomy (or a learned tree).",
        training_data=_TRAINED,
        gpu="required",
        implementation="external",
        new_nodes=False,
        paper="Ye et al. 2024",
        module="shelver.methods.external",
        aliases=("matchxml_learned",),
        status="available",
    ),
    MethodInfo(
        name="unidec",
        cls="UniDEC",
        family="xmc",
        kind="trained",
        summary="A dual encoder and a classifier trained jointly; the taxonomy enters by name.",
        training_data=_TRAINED,
        gpu="required",
        implementation="external",
        new_nodes=False,
        paper="Kharbanda et al. 2025",
        module="shelver.methods.external",
        status="available",
    ),
    MethodInfo(
        name="hill",
        cls="HiLL",
        family="structure",
        kind="trained",
        summary="A structure encoder of the taxonomy, aligned with the text contrastively.",
        training_data=_TRAINED,
        gpu="required",
        implementation="external",
        new_nodes=False,
        paper="Zhu et al. 2024",
        module="shelver.methods.external",
        status="available",
    ),
    MethodInfo(
        name="radar",
        cls="Radar",
        family="generative",
        kind="trained",
        summary="A light transformer decoder that writes the label set level by level.",
        training_data=_TRAINED,
        gpu="required",
        implementation="external",
        new_nodes=False,
        paper="Younes et al. 2024",
        module="shelver.methods.external",
        status="available",
    ),
)
