# utils/extras.py
"""Imports of optional dependencies, with an error that names the extra to install."""

from __future__ import annotations

import importlib
from types import ModuleType

from shelver.errors import MissingExtraError

# =============================================================================
# Extras
# =============================================================================


def require(module: str, *, extra: str, method: str) -> ModuleType:
    """Import an optional module, or raise an error that says how to install it.

    Args:
        module: The module to import, such as ``"vllm"``.
        extra: The extra of Shelver that installs it, such as ``"llm"``.
        method: The method that needs it, for the message.

    Raises:
        MissingExtraError: If the module is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise MissingExtraError(
            f"{method} needs the {extra!r} extra ({module} is not installed). Install it with: "
            f'pip install "shelver[{extra}]"'
        ) from error
