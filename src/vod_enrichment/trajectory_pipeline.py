"""Frozen V2 inputs, solver decisions and per-stage position changes."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import shutil
from pathlib import Path

from .trajectory_reconstruction import sha


@dataclass(frozen=True)
class Options:
    deaths: bool
    hud_only_deaths: bool
    movements: bool
    team_groups: bool
    team_color_chain: bool
    lookback: bool
    overlap_arcs: bool
    speed_window: float
    scoring: str
    bridge_dropouts: bool


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def freeze(stage, raw, options, source, colors, feed, returns, pins, *, observer_experiments=()):
    """Snapshot before any scoped pruning, displacement or synthetic observation."""
    folder = stage / "evidence"
    folder.mkdir()
    initial = stage / "raw.json"
    with initial.open("rb") as reader, gzip.open(folder / "initial.json.gz", "wb", compresslevel=2) as out:
        shutil.copyfileobj(reader, out)
    meta = dict(schema="trajectory-evidence-1", options=asdict(options), source=source,
                colors=colors, feed=feed, returns=returns, pins=pins, raw_sha256=sha(initial),
                round_uid=raw["frames"][0]["round_uid"])
    if observer_experiments:
        meta["observer_experiments"] = sorted(observer_experiments)
    native = stage / "native-evidence" / "manifest.json"
    if native.exists():
        meta["native_manifest_sha256"] = sha(native)
    (folder / "context.json").write_bytes(encode(meta))
    return sha(folder / "context.json")


def thaw(folder, expected):
    folder = Path(folder)
    data = (folder / "context.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Evidence context digest mismatch")
    meta = json.loads(data)
    if meta["schema"] != "trajectory-evidence-1":
        raise ValueError("Unsupported evidence format")
    if "native_manifest_sha256" in meta and (
            sha(folder.parent / "native-evidence" / "manifest.json") != meta["native_manifest_sha256"]):
        raise ValueError("Native manifest digest mismatch")
    with gzip.open(folder / "initial.json.gz", "rb") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != meta["raw_sha256"]:
        raise ValueError("Native observations digest mismatch")
    raw = json.loads(data)
    rid = meta["round_uid"]
    if (raw["map_uid"] != meta["source"]["map_id"] or meta["colors"]["round_uid"] != rid
            or any(f["round_uid"] != rid for f in raw["frames"])
            or raw["provenance"]["media_sha256"] != meta["pins"]["media_sha256"]):
        raise ValueError("Evidence round or media mismatch")
    return raw, meta


class Audit:
    """Stream decisions to disk. Retain only the previous snapshot in memory."""

    def __init__(self, stream):
        self.stream = stream
        self.previous = {}
        self.solve = 0

    def emit(self, kind, **fields):
        self.stream.write(encode(dict(kind=kind, solve=self.solve, **fields)) + b"\n")

    def assignment(self, tracks, roster, epochs, candidates, chosen):
        self.solve += 1
        utilities = [{} for _ in tracks]
        for k, uid, utility in candidates:
            utilities[k][uid] = float(utility)
        for k, track in enumerate(tracks):
            a, b = track.samples[0], track.samples[-1]
            rejected = {}
            for uid in roster:
                if uid in utilities[k]:
                    continue
                if a.eligible_uids is not None and uid not in a.eligible_uids:
                    reason = "ineligible"
                elif epochs[uid][a.index] is None or epochs[uid][a.index] != epochs[uid][b.index]:
                    reason = "life_or_view_boundary"
                elif a.members and uid not in a.scores:
                    reason = "shared_slot"
                else:
                    reason = "insufficient_evidence"
                rejected[uid] = reason
            winner, margin = chosen.get(k, (None, None))
            self.emit("assignment", track=k, ids=[s.did for s in track.samples],
                      start_ms=a.time, end_ms=b.time, utilities=utilities[k],
                      support=track.support, rejected=rejected, owner=winner, margin=margin)

    def snapshot(self, stage, routes):
        changed = 0
        for frame in routes["frames"]:
            for p in frame["players"]:
                key = frame["video_ms"], p["player_uid"]
                value = encode(p)
                if self.previous.get(key) != value:
                    self.emit("state", stage=stage, video_ms=key[0], player=p)
                    self.previous[key] = value
                    changed += 1
        self.emit("stage", stage=stage, changed=changed)


@contextmanager
def audit_log(stage, raw, enabled):
    if not enabled:
        yield None
        return
    from .trajectory_continuity import input_quality
    with gzip.open(stage / "decisions.jsonl.gz", "wb", compresslevel=2) as stream:
        trace = Audit(stream)
        trace.emit("input", quality=input_quality(raw))
        yield trace
