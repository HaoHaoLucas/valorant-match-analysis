"""Load repository win-probability modules without colliding with pip LightGBM.

The repository's source directory is also named ``lightgbm``. Training must
load the third-party package under that public name, while the API still needs
the repository's replay parsing modules. This loader gives the latter a stable
private package name so import order cannot change serving behavior.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import threading
from pathlib import Path
from types import ModuleType


SRC = Path(__file__).resolve().parents[1]
LOCAL_DIR = SRC / "lightgbm"
PACKAGE_NAME = "_vlr_winprob_local"
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LOCK = threading.RLock()


def _ensure_package() -> None:
    if PACKAGE_NAME in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        LOCAL_DIR / "__init__.py",
        submodule_search_locations=[str(LOCAL_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load repository winprob package from {LOCAL_DIR}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = package
    try:
        spec.loader.exec_module(package)
    except Exception:
        sys.modules.pop(PACKAGE_NAME, None)
        raise


def local_lightgbm_module(name: str) -> ModuleType:
    """Return one repository module under the private win-probability package."""
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid local module name: {name!r}")
    with _LOCK:
        _ensure_package()
        return importlib.import_module(f"{PACKAGE_NAME}.{name}")
