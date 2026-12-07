# methods/persistence.py
"""The saved model folder: writing it, and building a model from it.

A folder holds:

- ``shelver.json``: the Shelver version, the method, the config, the threshold, the tuned settings,
  the training documents per node, the training history and the method's small state;
- ``taxonomy.tsv``: the taxonomy, including nodes added after training;
- what the method's ``_save_state`` writes, such as the weights in ``model/``.

A model is written to a new folder next to the target, which replaces the target only when it is
complete; ``shelver.json`` is written last, as the mark of a complete folder. The folder of a saved
model can be overwritten; any other folder that is not empty is refused, so that saving never
deletes files Shelver did not write.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shelver._version import __version__
from shelver.errors import ModelFolderError
from shelver.io import read_json, write_json
from shelver.taxonomy import Taxonomy

if TYPE_CHECKING:
    from shelver.methods.base import Classifier

FORMAT_VERSION = 1
STATE_FILE = "shelver.json"

# =============================================================================
# Saving
# =============================================================================


def save(model: Classifier, path: str | Path) -> Path:
    """Write a model to a folder; see ``Classifier.save``."""
    folder = Path(path)
    if folder.exists() and not folder.is_dir():
        raise ModelFolderError(f"{folder} is a file. Save the model into a folder.")
    if folder.is_dir() and any(folder.iterdir()) and not (folder / STATE_FILE).exists():
        raise ModelFolderError(
            f"{folder} is not empty and holds no saved model. Save into a new or empty folder, "
            "or into the folder of a saved model to replace it."
        )
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}-saving-", dir=folder.parent))
    try:
        model.taxonomy.to_tsv(staging / "taxonomy.tsv")
        model._save_state(staging)
        write_json(staging / STATE_FILE, _state(model))
        if folder.exists():
            old = folder.with_name(f".{folder.name}-old-{uuid.uuid4().hex[:8]}")
            folder.rename(old)
            staging.rename(folder)
            shutil.rmtree(old, ignore_errors=True)
        else:
            staging.rename(folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return folder


def _state(model: Classifier) -> dict[str, Any]:
    counts = model.label_counts
    known = model._known_nodes
    return {
        "format": FORMAT_VERSION,
        "shelver_version": __version__,
        "method": model.info.name,
        "preset": model.preset,
        "config": model.config.to_dict(),
        "threshold": model.threshold,
        "threshold_tuned": model.threshold_tuned,
        "settings": model.settings,
        "label_counts": dict(counts) if counts is not None else None,
        "trained_on": model.trained_on,
        "tuned_on": model.tuned_on,
        "known_nodes": sorted(known) if known is not None else None,
        "history": model.history,
        "state": model._state(),
    }


# =============================================================================
# Loading
# =============================================================================


def load(cls: type[Classifier], path: str | Path, **runtime: Any) -> Classifier:
    """Build a model from a saved folder; see ``Classifier.load``."""
    from shelver.methods.base import Classifier
    from shelver.registry import get_method

    folder = Path(path)
    state_file = folder / STATE_FILE
    if not state_file.exists():
        raise ModelFolderError(
            f"{folder} holds no saved model (no {STATE_FILE}). Pass the folder given to model.save."
        )
    state = read_json(state_file)
    method = get_method(state["method"])
    if cls is not Classifier and not issubclass(method, cls):
        raise ModelFolderError(
            f"{folder} holds a {method.__name__} model, not a {cls.__name__}. Load it with "
            f"{method.__name__}.load or shelver.load."
        )
    taxonomy = Taxonomy.from_tsv(folder / "taxonomy.tsv")
    config = method.config_class.from_dict(state["config"])
    model = method(taxonomy, config=config, **runtime)
    model.preset = state.get("preset")
    model.threshold = float(state["threshold"])
    model.threshold_tuned = bool(state["threshold_tuned"])
    model.settings = dict(state["settings"])
    counts = state.get("label_counts")
    model.label_counts = Counter(counts) if counts is not None else None
    model.trained_on = state.get("trained_on")
    model.tuned_on = state.get("tuned_on")
    known = state.get("known_nodes")
    model._known_nodes = frozenset(known) if known is not None else None
    model.history = list(state.get("history") or [])
    model._set_state(dict(state.get("state") or {}))
    model._load_state(folder)
    return model
