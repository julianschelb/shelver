# utils/device.py
"""The device and the precision a model runs with.

``torch`` is imported only when a choice is made, so that ``import shelver`` stays fast.
"""

from __future__ import annotations

# =============================================================================
# Device and precision
# =============================================================================


def resolve_device(device: str = "auto") -> str:
    """The device for ``"auto"``: the first GPU if there is one, else the CPU.

    Apple's ``"mps"`` is used only when asked for, since not every model runs well on it.
    """
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a base dependency
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_precision(precision: str, device: str) -> str:
    """The precision for ``"auto"``: bf16 on a GPU that supports it, fp32 otherwise."""
    if precision != "auto":
        return precision
    if not device.startswith("cuda"):
        return "fp32"
    import torch

    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
