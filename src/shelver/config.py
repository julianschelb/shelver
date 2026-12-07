# config.py
"""Configs of the methods, and the runtime choices that are not part of them.

Every method has a frozen config dataclass whose fields are its settings, each with a docstring.
Every field is also a keyword shortcut of the method's constructor:
``HierarchicalGLiClass(taxonomy, depth=2)`` equals
``HierarchicalGLiClass(taxonomy, config=HGLiClassConfig(depth=2))``. Unknown names raise an error
that lists the close matches.

The device, the precision and the inference batch size are runtime choices (``Runtime``). They
do not change what a model learns, so they are not part of the config and are not saved with a
model.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self

from shelver.errors import ConfigError, did_you_mean

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class Config:
    """Base class of the method configs."""

    seed: int = 1
    """Seed of every random choice: the order of the training data, the documents held out as
    development set, and the initialisation."""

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
    preset: str,
    overrides: Mapping[str, Any],
) -> Config:
    """The config a method uses: a full ``config``, or a named preset, with keyword overrides.

    Raises:
        ConfigError: For an unknown preset, a config of the wrong class, both ``config`` and a
            preset other than ``"default"``, or an unknown keyword.
    """
    if config is not None:
        if preset != "default":
            raise ConfigError("pass either config= or preset=, not both.")
        if not isinstance(config, config_class):
            raise ConfigError(f"expected a {config_class.__name__}, got a {type(config).__name__}.")
        base = config
    else:
        if preset not in presets:
            raise ConfigError(
                f"unknown preset {preset!r}.{did_you_mean(preset, presets)} "
                f"The presets are: {', '.join(presets)}."
            )
        base = config_class(**presets[preset])
    return base.replace(**overrides) if overrides else base


# =============================================================================
# Runtime
# =============================================================================


@dataclass(frozen=True)
class Runtime:
    """Choices of where and how a model runs; none of them changes what it learns.

    Attributes:
        device: ``"auto"`` (the GPU if there is one), ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or
            ``"mps"``.
        precision: ``"auto"`` (bf16 on a GPU, fp32 on a CPU), ``"bf16"``, ``"fp16"`` or
            ``"fp32"``.
        batch_size: Inference batch size, or ``"auto"`` for the method's default, halved after
            an out-of-memory error.
        progress: Show progress bars.
    """

    device: str = "auto"
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    batch_size: int | Literal["auto"] = "auto"
    progress: bool = True

    def resolved_device(self) -> str:
        """The device to use, with ``"auto"`` resolved."""
        from shelver.utils.device import resolve_device

        return resolve_device(self.device)

    def resolved_precision(self) -> str:
        """The precision to use, with ``"auto"`` resolved for the device."""
        from shelver.utils.device import resolve_precision

        return resolve_precision(self.precision, self.resolved_device())
