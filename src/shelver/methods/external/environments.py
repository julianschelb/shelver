# methods/external/environments.py
"""The environments of the out-of-process methods: the original code and a Python to run it.

``setup`` clones the original repository at the commit of the paper's runs, applies our patches,
creates a virtual environment with the Python version and the pinned requirements of the paper's
runs (with uv when it is installed), and records where everything is. ``register`` records an
existing checkout and Python instead, for example environments built for other work. Nothing of the
original code is shipped with Shelver: the user's own clone is used.

The environments live under ``~/.cache/shelver/external/<method>/`` (``SHELVER_EXTERNAL_HOME``
moves them).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path

from shelver.errors import ExternalMethodError, MethodNotAvailableError
from shelver.io import read_json, write_json

DRIVERS = Path(str(files("shelver") / "methods" / "external" / "drivers"))

# =============================================================================
# Specs
# =============================================================================


@dataclass(frozen=True)
class Spec:
    """The original code of a method and the environment of the paper's runs."""

    name: str
    repository: str
    commit: str
    python: str
    licence: str


SPECS = {
    spec.name: spec
    for spec in (
        Spec(
            "hill",
            "https://github.com/Rooooyy/HILL",
            "85e90ffb0c9ecdcab8d9da429342b29ddb55b368",
            "3.10",
            "MIT",
        ),
        Spec(
            "radar",
            "https://github.com/yousef-younes/RADAr",
            "5cb2b785dd488cab422ac1d3a2d7744ed925c648",
            "3.12",
            "none given",
        ),
        Spec(
            "unidec",
            "https://github.com/the-catalyst/UniDEC",
            "e7638515fe52003265e1a68c756dd11334161a02",
            "3.11",
            "MIT in the README, no licence file",
        ),
        Spec(
            "matchxml",
            "https://github.com/huiyegit/MatchXML",
            "9a61512369aab8da840f600010a5eb9ed0cf3150",
            "3.8",
            "none given",
        ),
    )
}
"""The four methods, with the repository, commit and Python version of the paper's runs."""


@dataclass(frozen=True)
class Environment:
    """Where the code of a method lives and which Python runs it."""

    method: str
    code_dir: str
    python: str
    repository: str = ""
    commit: str = ""
    licence: str = ""


def home() -> Path:
    """The folder of the environments."""
    return Path(
        os.environ.get("SHELVER_EXTERNAL_HOME", Path.home() / ".cache" / "shelver" / "external")
    )


def spec(method: str) -> Spec:
    """The original code and the environment of a method.

    Raises:
        MethodNotAvailableError: For a method that does not run out of process.
    """
    if method not in SPECS:
        raise MethodNotAvailableError(
            f"no out-of-process method {method!r}; the methods are {', '.join(SPECS)}."
        )
    return SPECS[method]


# =============================================================================
# Environments
# =============================================================================


def environment(method: str) -> Environment:
    """The environment of a method.

    Raises:
        ExternalMethodError: If it is not set up yet; the message gives the command.
    """
    record = home() / spec(method).name / "environment.json"
    if not record.exists():
        raise ExternalMethodError(
            f"{method} runs in its own environment, which is not set up yet. Run: shelver "
            f"external setup {method} (or shelver external register {method} --code-dir ... "
            "--python ... for an existing one)."
        )
    env = Environment(**read_json(record))
    if not Path(env.python).exists() or not Path(env.code_dir).is_dir():
        raise ExternalMethodError(
            f"the environment of {method} is broken ({record}). Run: shelver external setup "
            f"{method}"
        )
    return env


def register(method: str, code_dir: str | Path, python: str | Path) -> Environment:
    """Record an existing checkout of the original code and a Python that can run it."""
    s = spec(method)
    code, py = Path(code_dir).resolve(), Path(python)
    if not code.is_dir():
        raise ExternalMethodError(
            f"{code} is not a folder. Pass the checkout of the original code."
        )
    if not py.exists():
        raise ExternalMethodError(f"{py} does not exist. Pass the Python of the environment.")
    env = Environment(method, str(code), str(py), s.repository, s.commit, s.licence)
    folder = home() / s.name
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "environment.json", asdict(env))
    return env


def setup(method: str, *, python: str | None = None, uv: str | None = None) -> Environment:
    """Clone the original code at the pinned commit, apply our patches and build the environment.

    Args:
        method: ``"hill"``, ``"radar"``, ``"unidec"`` or ``"matchxml"``.
        python: A Python version (default: that of the paper's runs).
        uv: The ``uv`` executable; found on the PATH if not given, else ``python -m venv`` and pip.
    """
    s = spec(method)
    folder = home() / s.name
    code, venv = folder / "code", folder / "venv"
    folder.mkdir(parents=True, exist_ok=True)
    if not (code / ".git").exists():
        _run(["git", "clone", "--quiet", s.repository, str(code)])
    _run(["git", "-C", str(code), "checkout", "--quiet", s.commit])
    for patch in sorted((DRIVERS / "patches" / s.name).glob("*.patch")):
        applied = subprocess.run(
            ["git", "-C", str(code), "apply", "--reverse", "--check", str(patch)],
            capture_output=True,
        )
        if applied.returncode != 0:
            _run(["git", "-C", str(code), "apply", str(patch)])
    uv = uv or shutil.which("uv")
    version = python or s.python
    requirements = DRIVERS / "requirements" / f"{s.name}.txt"
    if uv:
        if not (venv / "bin" / "python").exists():
            _run([uv, "venv", str(venv), "--python", version])
        _run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(venv / "bin" / "python"),
                "-r",
                str(requirements),
            ]
        )
    else:
        if not (venv / "bin" / "python").exists():
            _run([f"python{version}", "-m", "venv", str(venv)])
        _run([str(venv / "bin" / "python"), "-m", "pip", "install", "-r", str(requirements)])
    return register(method, code, venv / "bin" / "python")


def status() -> dict[str, str]:
    """Method to the state of its environment."""
    out = {}
    for name in SPECS:
        try:
            env = environment(name)
            out[name] = f"ready ({env.python})"
        except ExternalMethodError:
            out[name] = "not set up"
    return out


def _run(cmd: list[str]) -> None:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise ExternalMethodError(
            f"{' '.join(cmd[:3])} ... failed:\n{(done.stderr or done.stdout)[-2000:]}"
        )


def driver_command(env: Environment, *args: str) -> list[str]:
    """The command that runs the driver in the method's environment."""
    return [env.python, str(DRIVERS / "shelver_driver.py"), *args]


__all__ = [
    "DRIVERS",
    "SPECS",
    "Environment",
    "Spec",
    "driver_command",
    "environment",
    "register",
    "setup",
    "status",
]
