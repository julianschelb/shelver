# utils/workdir.py
"""Work folders of methods that train in files: created on demand, removed with the model.

Annif and the out-of-process methods write their trained models into a temporary folder that
``save`` copies into the model folder. The folder is removed when the model object goes away, so
that every ``fit`` does not leave a folder behind.
"""

from __future__ import annotations

import shutil
import tempfile
import weakref
from pathlib import Path

# =============================================================================
# Work folders
# =============================================================================


def temporary_workdir(owner: object, prefix: str) -> Path:
    """A new temporary folder that is removed when ``owner`` is garbage-collected."""
    folder = Path(tempfile.mkdtemp(prefix=prefix))
    weakref.finalize(owner, shutil.rmtree, folder, True)
    return folder
