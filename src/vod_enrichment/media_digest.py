"""SHA-256 receipts for immutable batch inputs. The manifest is a trusted parent input."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from threading import Lock

_lock = Lock()
_cache = {}


def receipt(path, manifest=None):
    path = Path(path).resolve()
    key = str(path)
    with _lock:
        while True:
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            cached = _cache.get(key)
            if cached and cached[:2] == stamp:
                value = cached[2]
                break
            supplied = (manifest or {}).get(key, {})
            if (supplied.get("size"), supplied.get("mtime_ns")) == stamp:
                value = supplied.get("sha256")
                if not isinstance(value, str) or not re.fullmatch(
                    "[0-9a-f]{64}", value
                ):
                    raise ValueError("Invalid media SHA-256 in batch manifest")
            else:
                with path.open("rb") as stream:
                    value = hashlib.file_digest(stream, "sha256").hexdigest()
            after = path.stat()
            if stamp == (after.st_size, after.st_mtime_ns):
                _cache[key] = (*stamp, value)
                break
    return dict(size=stamp[0], mtime_ns=stamp[1], sha256=value)


def media_sha256(path, manifest=None):
    return receipt(path, manifest)["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = {str(path.resolve()): receipt(path) for path in args.video}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream)


if __name__ == "__main__":
    main()
