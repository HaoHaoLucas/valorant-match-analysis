import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def data_root():
    return Path(os.environ.get("VLR_DATA_ROOT", PROJECT))


def export_dir(name, root=None):
    local = PROJECT / "exports" / name
    default = local if local.is_dir() else (root or data_root()) / "exports" / name
    return Path(os.environ.get(f"VLR_{name.upper()}_DIR", default))


def output_dir(name, root, explicit=None):
    # An external data root supplies read-only inputs. Builds default to the checkout.
    target = Path(
        explicit
        or os.environ.get(f"VLR_{name.upper()}_DIR")
        or PROJECT / "exports" / name
    )
    if root.resolve() != PROJECT and target.resolve().is_relative_to(
        (root / "exports").resolve()
    ):
        raise ValueError("Build destination must be outside the external data root")
    return target


def database(root=None, *, immutable=None):
    path = (root or data_root()) / "exports/vlr/vct_2026.sqlite"
    if immutable is None:
        immutable = os.environ.get("VLR_SQLITE_FROZEN") == "1"
    options = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    conn = sqlite3.connect(path.resolve().as_uri() + options, uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("BEGIN")
    conn.row_factory = sqlite3.Row
    return conn


@lru_cache(maxsize=1)
def _read(path, stamp):
    return json.loads(path.read_bytes())


def load():
    path = export_dir("crosswalk") / "vlr_rib_crosswalk.json"
    return _read(path, path.stat().st_mtime_ns) if path.exists() else {}
