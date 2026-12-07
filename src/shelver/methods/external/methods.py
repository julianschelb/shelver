# methods/external/methods.py
"""The four out-of-process methods of the paper.

- ``HiLL`` (Zhu et al. 2024): a structure encoder over the taxonomy, aligned with the text by
  contrastive learning; BERT plus a coding-tree encoder.
- ``Radar`` (Younes et al. 2024): a light transformer decoder that writes the label set level by level;
  a node scores its largest token probability over the decoding steps.
- ``UniDEC`` (Kharbanda et al. 2025): a dual encoder and a classifier trained jointly; the taxonomy
  enters through the label names with their paths. In-batch clustering is off, as in the paper's runs.
- ``MatchXML`` (Ye et al. 2024): a transformer trained along a label tree, the taxonomy by default
  (``tree="taxonomy"``) or a learned tree (``tree="learned"``).

Each needs its environment: ``shelver external setup <method>``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from shelver.config import Config
from shelver.errors import ConfigError
from shelver.methods.external.base import ExternalConfig, ExternalMethod
from shelver.registry import method_info

# =============================================================================
# Methods
# =============================================================================


class HiLL(ExternalMethod):
    """HiLL in its own environment (``shelver external setup hill``)."""

    info = method_info("hill")


class Radar(ExternalMethod):
    """RADAr in its own environment (``shelver external setup radar``)."""

    info = method_info("radar")


class UniDEC(ExternalMethod):
    """UniDEC in its own environment (``shelver external setup unidec``)."""

    info = method_info("unidec")
    default_options: ClassVar[tuple[str, ...]] = ("cl_start=999",)


@dataclass(frozen=True, kw_only=True)
class MatchXMLConfig(ExternalConfig):
    """Settings of MatchXML."""

    tree: str = "taxonomy"
    """``"taxonomy"``: the taxonomy as the label tree; ``"learned"``: a tree learned by clustering."""

    def validate(self) -> None:
        """Check the label tree."""
        super().validate()
        if self.tree not in ("taxonomy", "learned"):
            raise ConfigError(
                f"MatchXMLConfig: tree must be 'taxonomy' or 'learned', not {self.tree!r}."
            )


class MatchXML(ExternalMethod):
    """MatchXML in its own environment (``shelver external setup matchxml``)."""

    info = method_info("matchxml")
    config_class: ClassVar[type[Config]] = MatchXMLConfig
    config: MatchXMLConfig

    def driver_options(self) -> tuple[str, ...]:
        """The tree of the config, then the options of every method."""
        return (f"tree={self.config.tree}", *super().driver_options())
