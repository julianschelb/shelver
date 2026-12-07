# config.py
"""Configs of the methods, and the runtime choices that are not part of them.

Every method has a frozen config dataclass whose fields are its settings, each with a docstring.
Every field is also a keyword shortcut of the method's constructor:
``HierarchicalGLiClass(taxonomy, depth=2)`` equals
``HierarchicalGLiClass(taxonomy, config=HGLiClassConfig(depth=2))``. Unknown names raise an error
that lists the close matches.

The device, the precision and the inference batch size are runtime choices (``Runtime``). They
do not change what a model learns, so they are not part of the config and are not saved with a
model. No config field may share a name with a runtime choice, so that every keyword has one
meaning.
"""

from __future__ import annotations

import dataclasses
import re
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

from shelver.errors import ConfigError, did_you_mean

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class Config:
    """Base class of the method configs."""

    seed: int = 1
    """Seed of the random choices: the order of the training data, the documents held out as
    development set, the initialisation and the samples a method draws."""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Check the values; subclasses raise ``ConfigError`` for bad ones."""

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        """The names of all settings."""
        return tuple(f.name for f in dataclasses.fields(cls))

    def replace(self, **changes: Any) -> Self:
        """A copy with some settings changed.

        Raises:
            ConfigError: For a name that is not a setting of this config.
        """
        check_names(type(self), changes)
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """The settings as a dict of plain values (tuples become lists), for JSON."""
        return {
            k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Build a config from ``to_dict`` output; lists become tuples where a field is one."""
        check_names(cls, data)
        hints = typing.get_type_hints(cls)
        values: dict[str, Any] = {}
        for name, value in data.items():
            hint = str(hints.get(name, ""))
            values[name] = tuple(value) if isinstance(value, list) and "tuple" in hint else value
        return cls(**values)


def check_names(cls: type[Config], names: Mapping[str, Any]) -> None:
    """Raise a ``ConfigError`` for names that are not fields of ``cls``."""
    fields = cls.field_names()
    for name in names:
        if name not in fields:
            raise ConfigError(
                f"{cls.__name__} has no setting {name!r}.{did_you_mean(name, fields)} "
                f"Its settings are: {', '.join(fields)}."
            )


def resolve_config(
    config_class: type[Config],
    config: Config | None,
    presets: Mapping[str, Mapping[str, Any]],
    preset: str | None,
    overrides: Mapping[str, Any],
) -> Config:
    """The config a method uses: a full ``config`` or a named preset, with keyword overrides.

    Raises:
        ConfigError: For both a config and a preset, a config of the wrong class, an unknown
            preset or an unknown keyword.
    """
    if config is not None:
        if preset is not None:
            raise ConfigError("pass either config= or preset=, not both.")
        if not isinstance(config, config_class):
            raise ConfigError(f"expected a {config_class.__name__}, got a {type(config).__name__}.")
        base = config
    elif preset is None or preset not in presets:
        raise ConfigError(
            f"unknown preset {preset!r}.{did_you_mean(str(preset), presets)} "
            f"The presets are: {', '.join(presets)}."
        )
    else:
        base = config_class(**presets[preset])
    return base.replace(**overrides) if overrides else base


# =============================================================================
# Runtime
# =============================================================================


Precision = Literal["auto", "bf16", "fp16", "fp32"]
DEVICE = re.compile(r"auto|cpu|mps|cuda(:\d+)?")


@dataclass(frozen=True)
class Runtime:
    """Choices of where and how a model runs; none of them changes what it learns.

    Attributes:
        device: ``"auto"`` (the GPU if there is one), ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or
            ``"mps"``.
        precision: ``"auto"`` (each component's precision of the paper's runs on a GPU, fp32
            elsewhere), ``"bf16"``, ``"fp16"`` or ``"fp32"``.
        inference_batch_size: Documents per batch when scoring, or ``"auto"`` for the method's
            default.
        progress: Show progress bars.

    Raises:
        ConfigError: For an unknown device or precision, or a batch size below 1.
    """

    device: str = "auto"
    precision: Precision = "auto"
    inference_batch_size: int | Literal["auto"] = "auto"
    progress: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or not DEVICE.fullmatch(self.device):
            raise ConfigError(
                f"unknown device {self.device!r}. Use 'auto', 'cpu', 'cuda', 'cuda:1' or 'mps'."
            )
        if self.precision not in get_args(Precision):
            raise ConfigError(
                f"unknown precision {self.precision!r}. Use 'auto', 'bf16', 'fp16' or 'fp32'."
            )
        size = self.inference_batch_size
        if size != "auto" and (not isinstance(size, int) or isinstance(size, bool) or size < 1):
            raise ConfigError(f"inference_batch_size must be 'auto' or at least 1, not {size!r}.")

    def resolved_device(self) -> str:
        """The device to use, with ``"auto"`` resolved."""
        from shelver.utils.device import resolve_device

        return resolve_device(self.device)

    def precision_for(self, default: str) -> str:
        """The precision of a component: the runtime's choice, or for ``"auto"`` the component's
        own precision (``default``, that of the paper's runs) on a GPU and fp32 elsewhere."""
        if self.precision != "auto":
            return self.precision
        return default if self.resolved_device().startswith("cuda") else "fp32"

    def batch_size_for(self, default: int) -> int:
        """The inference batch size, with ``"auto"`` resolved to the method's ``default``."""
        size = self.inference_batch_size
        return default if size == "auto" else int(size)


RUNTIME_OPTIONS = ("device", "precision", "inference_batch_size", "progress")
"""The keywords of every constructor that are runtime choices, not settings."""
