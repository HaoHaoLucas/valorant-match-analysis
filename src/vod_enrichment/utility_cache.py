"""Exact-input numeric caches; old unversioned caches are never evidence."""
from __future__ import annotations

import json
from pathlib import Path

from .store import atomic_json, digest

VERSION = 'utility-cache-1'


def read(path: Path, fingerprint: str):
    if not path.exists():
        return None
    try:
        packet = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError):
        return None
    if not isinstance(packet, dict) or packet.get('cache_version') != VERSION:
        return None
    if packet.get('fingerprint') != fingerprint or 'data' not in packet:
        return None
    return packet['data']


def write(path: Path, fingerprint: str, data):
    atomic_json(path, {'cache_version': VERSION, 'fingerprint': fingerprint, 'data': data})


def track_key(track: dict) -> str:
    # Include every source PTS/geometry and feature input, not a list index.
    # Reordering unrelated tracks is safe; altered tracks must be refined anew.
    return digest(track)


def native_fingerprint(scan_fingerprint, alignment, tracks):
    return digest({'scan': scan_fingerprint, 'alignment': alignment,
                   'tracks': sorted(track_key(t) for t in tracks)})


def pack_native(tracks, refined):
    expected = {str(i) for i in range(len(tracks))}
    if set(refined) != expected:
        raise ValueError('Native boundaries do not match the current tracks')
    return {track_key(t): refined[str(i)] for i, t in enumerate(tracks)}


def unpack_native(tracks, packed):
    if not isinstance(packed, dict) or set(packed) != {track_key(t) for t in tracks}:
        return None
    return {str(i): packed[track_key(t)] for i, t in enumerate(tracks)}
