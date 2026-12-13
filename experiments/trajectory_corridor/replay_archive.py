"""Replay a pinned observer cohort one round at a time, without position labels.

The source archive is read-only. One immutable checkpoint per round allows a
long run to resume without replaying completed videos. The final manifest
is consumed by matched_archive and countdown_audit.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import gzip
import hashlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
import re
from tempfile import NamedTemporaryFile

import cv2
import orjson

from src.vod_enrichment import trajectory_video_recovery as recovery
from src.vod_enrichment.media_digest import media_sha256
from src.vod_enrichment.store import atomic_json, locked
from src.vod_enrichment.trajectory_observer_paths import OBSERVER_CONTINUITY
from src.vod_enrichment.trajectory_pipeline import Options
from src.vod_enrichment.trajectory_v2 import minimap_players

from .adaptive import _load
from .archive_contract import unique_rounds
from .expanded import sha
from .matched_archive import check_timeline, frozen_candidate

_REQUIRED = ("raw", "route", "receipt", "context", "feed", "done", "replay", "media")


def _manifest(payload):
    entries = orjson.loads(payload)
    unique_rounds(entries)
    for key, pin in entries.items():
        if (
            not isinstance(pin, dict)
            or "candidate" in pin
            or any(
                not isinstance(pin.get(name), str)
                or not re.fullmatch("[a-f0-9]{64}", pin[name])
                for name in _REQUIRED
            )
        ):
            raise ValueError("Invalid input pin for " + key)
        video = pin.get("video")
        if not isinstance(video, str) or not re.fullmatch(
            r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", video
        ):
            raise ValueError("Use a video filename inside the media directory")
    return entries


def _source_digest():
    digest = hashlib.sha256()
    root = Path(recovery.__file__).parent
    files = sorted(root.glob("*.py")) + [
        Path(__file__).with_name(name + ".py")
        for name in (
            "replay_archive",
            "archive_contract",
            "evidence_io",
            "matched_archive",
            "adaptive",
            "expanded",
            "paired",
        )
    ]
    for path in files:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _protocol(selection):
    libraries = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "opencv": cv2.__version__,
    }
    for name in ("av", "numpy", "orjson", "ortools", "scipy"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    return dict(
        selection=sha(selection),
        code=_source_digest(),
        libraries=libraries,
        experiments=sorted(OBSERVER_CONTINUITY),
    )


def _publish_json(path, value):
    if path.exists():
        if orjson.loads(path.read_bytes()) != value:
            raise ValueError("Inconsistent checkpoint " + path.name)
    else:
        atomic_json(path, value)


def _publish_route(output, key, body):
    """An interrupted write leaves no completed checkpoint."""
    dst = output / (key + ".gz")
    if dst.exists():
        if gzip.decompress(dst.read_bytes()) != body:
            raise ValueError("Conflicting candidate " + key)
        return
    temporary = NamedTemporaryFile(dir=output, delete=False, suffix=".tmp")
    path = Path(temporary.name)
    try:
        with temporary as f:
            f.write(gzip.compress(body, compresslevel=1, mtime=0))
        if gzip.decompress(path.read_bytes()) != body:
            raise ValueError("Unverified candidate " + key)
        path.replace(dst)
    finally:
        path.unlink(missing_ok=True)


def _encode(value):
    # OpenCV statistics and transition fits may contain numpy scalars.
    return orjson.dumps(
        value, option=orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY
    )


def _predict(archive, capture, video, key, pin):
    if sha((archive / key / "done.json").read_bytes()) != pin["done"]:
        raise ValueError("Capture manifest changed for " + key)
    original, _, _, raw = _load(archive, capture, key, pin)
    context = orjson.loads((capture / key / "context.json").read_bytes())
    receipt = orjson.loads((archive / key / "receipt.json").read_bytes())
    source = context["source"]
    if (
        context["scope"] is not None
        or minimap_players(raw) is not None
        or source.get("minimap_team_uid") is not None
        or context["feed"].get("unresolved_aliases")
        or context["pins"]["media_sha256"] != pin["media"]
        or source.setdefault("media_sha256", pin["media"]) != pin["media"]
        or any(receipt.get(k) != v for k, v in context["pins"].items())
        or raw["provenance"]["media_sha256"] != pin["media"]
    ):
        raise ValueError("Mismatched observer capture " + key)
    source["media_path"] = str(video)
    samples = {float(k): v for k, v in raw["spike_carrier_samples"].items()}
    trial, events, stats = recovery.recover_positions(
        raw,
        source=source,
        scope=None,
        colors=context["colors"],
        feed=context["feed"],
        returns=context["returns"],
        bundle={"spike_carrier_samples": samples},
        options=Options(**context["options"]),
        pins=context["pins"],
        experiments=OBSERVER_CONTINUITY,
        baseline=original,
    )
    check_timeline(key, original, trial)

    def death_clock(rows):
        return [(e["player_uid"], e["video_ms"], e.get("dead_from_ms")) for e in rows]

    if death_clock(events) != death_clock(original["death_events"]):
        raise ValueError("Changed death timeline " + key)
    # Include the same evidence in a batch route as in a single-round export.
    # Keep the receipt separate from the file digest it will eventually name.
    trial["death_events"] = events
    trial["provenance"]["video_recovery"] = stats
    details = {
        k: stats[k]
        for k in (
            "weak_track_history",
            "static_marks",
            "alternative_decisions",
            "continuity",
            "decoy_reviews",
            "disputed_death_locations",
        )
        if k in stats
    }
    return (None if original == trial else _encode(trial)), orjson.loads(
        _encode(details)
    )


def _resume(output, key, pin, protocol_id):
    path = output / (key + ".json")
    if not path.exists():
        return None
    record = orjson.loads(path.read_bytes())
    checksum = record.pop("checksum", None)
    if checksum != sha(orjson.dumps(record, option=orjson.OPT_SORT_KEYS)):
        raise ValueError("Corrupt round checkpoint " + key)
    candidate = record["pin"]["candidate"]
    if (
        record["protocol"] != protocol_id
        or record["pin"] != dict(pin, candidate=candidate)
        or not re.fullmatch("[0-9a-f]{64}", candidate)
    ):
        raise ValueError("Mismatched checkpoint " + key)
    frozen_candidate(output, key, record["pin"], None)
    return record["pin"]


def _run_media(job):
    """Keep one video's rounds together, including its verified file digest."""
    archive, capture, media, output, protocol_id, total, rows, selection = job

    def check_worker():
        actual = _protocol(selection.read_bytes())
        if sha(orjson.dumps(actual, option=orjson.OPT_SORT_KEYS)) != protocol_id:
            raise ValueError("Selection, code or environment changed during replay")

    # Spawned interpreters import their own copy of the implementation.
    check_worker()
    completed = {}
    for i, key, pin in rows:
        video = (media / pin["video"]).resolve(strict=True)
        if video.parent != media or media_sha256(video) != pin["media"]:
            raise ValueError("Wrong video " + key)
        print(f"{i}/{total} {key}", flush=True)
        blob, details = _predict(archive, capture, video, key, pin)
        if media_sha256(video) != pin["media"]:
            raise ValueError("Video changed during replay " + key)
        check_worker()
        if blob is not None:
            _publish_route(output, key, blob)
        frozen = dict(pin, candidate=sha(blob) if blob is not None else pin["route"])
        record = dict(protocol=protocol_id, pin=frozen, actions=details)
        record["checksum"] = sha(orjson.dumps(record, option=orjson.OPT_SORT_KEYS))
        _publish_json(output / (key + ".json"), record)
        completed[key] = frozen
    return completed


def run(archive, capture, media, selection, output, *, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    payload = selection.read_bytes()
    pins = _manifest(payload)
    protocol = _protocol(payload)
    protocol_id = sha(orjson.dumps(protocol, option=orjson.OPT_SORT_KEYS))
    media = media.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    completed = {}
    with locked(output):
        _publish_json(output / "protocol.json", protocol)
        pending = defaultdict(list)
        for i, (key, pin) in enumerate(pins.items(), 1):
            saved = _resume(output, key, pin, protocol_id)
            if saved is not None:
                completed[key] = saved
                continue
            pending[pin["video"]].append((i, key, pin))
        jobs = [
            (archive, capture, media, output, protocol_id, len(pins), rows, selection)
            for rows in pending.values()
        ]
        if workers == 1 or len(jobs) < 2:
            for job in jobs:
                completed.update(_run_media(job))
        else:
            # Decode in child processes. The parent holds the destination lock
            # and only receives hashes, never decoded frames or route payloads.
            with ProcessPoolExecutor(
                max_workers=min(workers, len(jobs)),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=cv2.setNumThreads,
                initargs=(1,),
            ) as pool:
                for group in pool.map(_run_media, jobs):
                    completed.update(group)
        completed = {key: completed[key] for key in pins}
        if _protocol(selection.read_bytes()) != protocol:
            raise ValueError("Selection, code or environment changed during replay")
        _publish_json(output / "predictions.json", completed)
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "capture", "media", "selection", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel videos, use one for a shared or removable disk",
    )
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))
