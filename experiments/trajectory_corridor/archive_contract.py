"""Validate identity, native measurement times and prediction receipts."""

from collections import defaultdict
from itertools import pairwise
from math import isfinite
import re

import orjson

from .expanded import sha


def unique_rounds(entries):
    """Different padding must never make one round eligible twice."""
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Empty or invalid selection")
    seen = set()
    for key in entries:
        match = re.fullmatch(r"([1-9][0-9]*)-m([1-9][0-9]*)-r([0-9]+)", key)
        if not match or int(match[3]) < 1:
            raise ValueError("Invalid input pin for " + key)
        identity = (match[1], match[2], int(match[3]))
        if identity in seen:
            raise ValueError("Duplicate round " + key)
        seen.add(identity)


def check_grid(key, left, right):
    """Enforce the actual decoded PTS and cuts, including invalid frames."""
    fields = ("frame_id", "cut", "view_valid", "validity")
    previous = None
    if not left or len(left) != len(right):
        raise ValueError("Mismatched native grid for " + key)
    for a, b in zip(left, right, strict=True):
        t = a["video_ms"]
        if (
            not isfinite(t)
            or (previous is not None and t <= previous)
            or t != b["video_ms"]
            or a["round_uid"] != key
            or b["round_uid"] != key
            or any(a.get(k) != b.get(k) for k in fields)
        ):
            raise ValueError("Mismatched native grid for " + key)
        previous = t


def check_windows(rows):
    """Only disjoint windows from the same video can count as distinct rounds."""
    by_video = defaultdict(list)
    for key, media, start, end in rows:
        by_video[media].append((start, end, key))
    for windows in by_video.values():
        for a, b in pairwise(sorted(windows)):
            if a[1] >= b[0]:
                raise ValueError(f"Overlapping video rounds {a[2]} and {b[2]}")


def verify_predictions(predictions, selection, config, *, expected_code=None):
    """Match all frozen outputs to the independent pre-replay selection."""
    from .replay_archive import _manifest, _resume

    payload = selection.read_bytes()
    pins = _manifest(payload)
    manifest = orjson.loads(config)
    protocol = orjson.loads((predictions / "protocol.json").read_bytes())
    if protocol["selection"] != sha(payload):
        raise ValueError("Selection changed since replay")
    if expected_code is not None and protocol["code"] != expected_code:
        raise ValueError("Unexpected replay code")
    if not isinstance(manifest, dict) or manifest.keys() != pins.keys():
        raise ValueError("Prediction set differs from selection")
    protocol_id = sha(orjson.dumps(protocol, option=orjson.OPT_SORT_KEYS))
    for key, pin in pins.items():
        saved = _resume(predictions, key, pin, protocol_id)
        if saved is None or saved != manifest[key]:
            raise ValueError("Unverified prediction " + key)
    return protocol_id, protocol
