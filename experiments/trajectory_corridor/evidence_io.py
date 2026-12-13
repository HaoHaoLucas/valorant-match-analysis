"""Publish a complete receipt without exposing partially written review evidence."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.vod_enrichment.locking import artifact_lock


def publish(path, content, *, resume=False):
    """Never replace an existing receipt, even when a run is interrupted."""
    path = Path(path)
    with artifact_lock(path.parent):
        if path.exists():
            if not resume:
                raise FileExistsError(path)
            if path.read_bytes() != content:
                raise ValueError("Changed evidence in " + path.name)
            return hashlib.sha256(content).hexdigest()
        temp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
        pending = Path(temp.name)
        try:
            with temp:
                temp.write(content)
                temp.flush()
                os.fsync(temp.fileno())
            if pending.read_bytes() != content:
                raise OSError("Incomplete receipt " + path.name)
            pending.rename(path)
        finally:
            pending.unlink(missing_ok=True)
    return hashlib.sha256(content).hexdigest()
