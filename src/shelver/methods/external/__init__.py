# methods/external/__init__.py
"""Out-of-process methods: large research codebases in environments of their own.

Exports:

- ``HiLL``, ``Radar``, ``UniDEC``, ``MatchXML`` and ``ExternalConfig``, ``MatchXMLConfig``;
- ``setup``, ``register``, ``environment``, ``status``: the environments of these methods.
"""

from shelver.methods.external.base import ExternalConfig, ExternalMethod
from shelver.methods.external.environments import environment, register, setup, status
from shelver.methods.external.methods import HiLL, MatchXML, MatchXMLConfig, Radar, UniDEC

__all__ = [
    "ExternalConfig",
    "ExternalMethod",
    "HiLL",
    "MatchXML",
    "MatchXMLConfig",
    "Radar",
    "UniDEC",
    "environment",
    "register",
    "setup",
    "status",
]
