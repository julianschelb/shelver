# recommended.py
"""The one place that names the recommended method and its settings.

The README's quick start, the docs' page on choosing a method, the ``shelver methods`` table and the
preset ``"recommended"`` of the hierarchical GLiClass all read ``RECOMMENDED``. Switching the
highlighted variant is a change of this one constant.

Example:
    ```python
    import shelver

    model = shelver.recommended(taxonomy)   # HierarchicalGLiClass with the recommended preset
    ```
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from shelver.registry import get_method

if TYPE_CHECKING:
    from shelver.methods.base import Classifier
    from shelver.taxonomy import Taxonomy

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
    preset="relevance-2-bottom-up",
    note="recommended, settings may change",
)
"""The recommended method: the hierarchical GLiClass with children chosen by relevance over two
levels and the bottom-up flow (variant A2 of the pilot), until the pilot's final results."""


def recommended(taxonomy: Taxonomy, **kwargs: Any) -> Classifier:
    """A new model of the recommended method with the recommended preset.

    Args:
        taxonomy: The taxonomy.
        **kwargs: Settings and runtime choices, as for the method's class.
    """
    cls = get_method(RECOMMENDED.method)
    kwargs.setdefault("preset", RECOMMENDED.preset)
    return cls(taxonomy, **kwargs)
