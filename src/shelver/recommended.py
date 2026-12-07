# recommended.py
"""The one place that names the recommended method and its settings.

``shelver.recommended(taxonomy)`` and the ``shelver methods`` table read ``RECOMMENDED``. The method
owns the settings: its preset ``"recommended"`` names one of its variants, so switching the
highlighted variant is a change of that preset, and switching the method a change of this constant.

Example:
    ```python
    import shelver

    model = shelver.recommended(taxonomy)   # HierarchicalGLiClass with the recommended preset
    ```
"""

from __future__ import annotations

from dataclasses import dataclass

# =============================================================================
# Recommendation
# =============================================================================


@dataclass(frozen=True)
class Recommendation:
    """A method and the preset to use it with.

    Attributes:
        method: The registry name of the method.
        preset: The preset of the method.
        note: How settled the recommendation is.
    """

    method: str
    preset: str
    note: str


RECOMMENDED = Recommendation(
    method="hierarchical-gliclass",
    preset="recommended",
    note="recommended, settings may change",
)
"""The recommended method: the hierarchical GLiClass with its preset ``"recommended"`` (children chosen
by relevance over two levels and the bottom-up flow, variant A2 of the pilot), until the pilot's
final results."""
