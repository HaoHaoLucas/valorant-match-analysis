"""Stage pinned observer inputs on fast storage with one bounded sequential reader.

The source directories are immutable. Completed files survive an interruption.
The cache contains only capture inputs, never the reference coordinates.
"""

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

import orjson

from src.vod_enrichment.store import locked

from .replay_archive import _manifest

_BLOCK = 1024 * 1024
_ARCHIVE = ("receipt.json", "feed.json", "routes.json.gz", "final-raw.json.gz")
_CAPTURE = ("context.json", "raw.json.gz")


def _check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Cache digest mismatch for {path}")


def _transfer(source, stream, rate):
    digest = hashlib.sha256()
    with source.open("rb", buffering=0) as reader:
        while True:
            start = time.monotonic()
            block = reader.read(_BLOCK)
            if not block:
                break
            stream.write(block)
            digest.update(block)
            delay = len(block) / rate - (time.monotonic() - start)
            if delay > 0:
                time.sleep(delay)
    return digest.hexdigest()


def _stage(root, relative, cache, group, expected, rate):
    target = cache / group / relative
    if target.resolve() != target:
        raise ValueError(f"Redirected cache path {target}")
    if target.exists():
        _check(target, expected)
        return target, 0
    source = root / relative
    if source.resolve(strict=True) != source or not source.is_file():
        raise ValueError(f"Unexpected source path {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False)
    path = Path(temp.name)
    try:
        with temp:
            if _transfer(source, temp, rate) != expected:
                raise ValueError(f"Source digest mismatch for {source}")
            temp.flush()
            os.fsync(temp.fileno())
        _check(path, expected)
        if target.exists():
            raise FileExistsError(target)
        path.rename(target)
    finally:
        path.unlink(missing_ok=True)
    return target, target.stat().st_size


def _inputs(done, pin):
    for group, required in (("files", _ARCHIVE), ("inputs", _CAPTURE)):
        table = done.get(group)
        if not isinstance(table, dict) or any(
            not isinstance(table.get(name), str)
            or not re.fullmatch("[0-9a-f]{64}", table[name])
            for name in required
        ):
            raise ValueError("Incomplete file digests in done.json")
    for name in ("receipt", "feed", "context"):
        group = "inputs" if name == "context" else "files"
        if done[group][name + ".json"] != pin[name]:
            raise ValueError("Selection disagrees with done.json for " + name)


def stage(archive, capture, media, selection, cache, *, mib_per_second=8.0):
    """Verify each local copy before publication, reusing files across selections."""
    if not math.isfinite(mib_per_second) or mib_per_second <= 0:
        raise ValueError("Use a positive finite transfer rate")
    rate = mib_per_second * _BLOCK
    archive, capture, media, cache = (
        Path(p).resolve() for p in (archive, capture, media, cache)
    )
    for root in (archive, capture, media):
        if cache.is_relative_to(root) or root.is_relative_to(cache):
            raise ValueError("Keep cache and source trees separate")
    pins = _manifest(Path(selection).read_bytes())
    videos = {}
    for pin in pins.values():
        name = pin["video"]
        if videos.setdefault(name, pin["media"]) != pin["media"]:
            raise ValueError("Conflicting video digests for " + name)
    copied = 0
    cache.mkdir(parents=True, exist_ok=True)
    with locked(cache):
        for key, pin in pins.items():
            receipt, count = _stage(
                archive, Path(key, "done.json"), cache, "out", pin["done"], rate
            )
            copied += count
            done = orjson.loads(receipt.read_bytes())
            _inputs(done, pin)
            for root, group, section, names in (
                (archive, "out", "files", _ARCHIVE),
                (capture, "initial", "inputs", _CAPTURE),
            ):
                for name in names:
                    _, count = _stage(
                        root, Path(key, name), cache, group, done[section][name], rate
                    )
                    copied += count
        for video, digest in videos.items():
            _, count = _stage(media, Path(video), cache, "clips", digest, rate)
            copied += count
    return dict(rounds=len(pins), videos=len(videos), bytes_copied=copied)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "capture", "media", "selection", "cache"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--mib-per-second", type=float, default=8.0)
    print(orjson.dumps(stage(**vars(parser.parse_args()))).decode())
