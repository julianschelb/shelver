"""Tests of configs, presets, keyword overrides and runtime choices."""

from dataclasses import dataclass

import pytest

from shelver import Config, ConfigError, Runtime
from shelver.config import resolve_config


@dataclass(frozen=True, kw_only=True)
class DemoConfig(Config):
    lr: float = 1e-5
    """Learning rate."""
    grid: tuple[float, ...] = (0.1, 0.2)
    """A tuning grid."""

    def validate(self):
        if self.lr <= 0:
            raise ConfigError("lr must be positive.")


PRESETS = {"default": {}, "fast": {"lr": 1e-3}}


def test_replace_and_unknown_names():
    c = DemoConfig().replace(lr=2e-5)
    assert c.lr == 2e-5
    with pytest.raises(ConfigError, match="no setting 'lrr'. Did you mean 'lr'"):
        c.replace(lrr=1)


def test_validation():
    with pytest.raises(ConfigError, match="positive"):
        DemoConfig(lr=0)


def test_dict_round_trip_restores_tuples():
    c = DemoConfig(grid=(0.5,))
    d = c.to_dict()
    assert d["grid"] == [0.5]
    assert DemoConfig.from_dict(d) == c


def test_presets_and_overrides():
    assert resolve_config(DemoConfig, None, PRESETS, "fast", {}).lr == 1e-3
    assert resolve_config(DemoConfig, None, PRESETS, "fast", {"seed": 3}).seed == 3
    assert resolve_config(DemoConfig, DemoConfig(lr=1), PRESETS, "default", {}).lr == 1
    with pytest.raises(ConfigError, match="unknown preset 'fats'. Did you mean 'fast'"):
        resolve_config(DemoConfig, None, PRESETS, "fats", {})
    with pytest.raises(ConfigError, match="either config= or preset="):
        resolve_config(DemoConfig, DemoConfig(), PRESETS, "fast", {})
    with pytest.raises(ConfigError, match="expected a DemoConfig"):
        resolve_config(DemoConfig, Config(), PRESETS, "default", {})


def test_runtime_resolves_auto(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runtime = Runtime()
    assert runtime.resolved_device() == "cpu" and runtime.resolved_precision() == "fp32"
    assert Runtime(device="cuda:1", precision="fp16").resolved_precision() == "fp16"
