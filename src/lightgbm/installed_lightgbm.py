"""Keep serving and training import paths usable after loading the installed LightGBM."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def load_installed():
    """Reserve the public name for the distribution, but never drop sibling source roots."""
    previous = sys.modules.get("lightgbm")
    if previous is not None and hasattr(previous, "Booster") and hasattr(previous, "Dataset"):
        return previous
    here = Path(__file__).resolve().parent
    original = sys.path[:]
    filtered = []
    for item in original:
        try:
            if Path(item).resolve() in {here, here.parent}:
                continue
        except OSError:
            pass
        filtered.append(item)
    sys.path[:] = filtered
    sys.modules.pop("lightgbm", None)
    try:
        return importlib.import_module("lightgbm")
    except BaseException:
        if previous is not None:
            sys.modules["lightgbm"] = previous
        raise
    finally:
        sys.path[:] = original
