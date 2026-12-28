"""Sealed visual observations, independent of subsequent trajectory estimates.

An archive contains the initial V2 input and an ordered observation stream.
Only the latter exposes pre-binding distributions. Never substitute probabilities
derived from roster scores or read a recovered raw export as detector evidence.
"""

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .alignment import valid_minimap_frame
from .trajectory_pipeline import encode, thaw
from .trajectory_reconstruction import read, sha


SCHEMA = "trajectory-visual-observations-v1"


def _entry(name):
    entry = ZipInfo(name)
    entry.compress_type = ZIP_DEFLATED
    return entry


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _unit(x):
    return _number(x) and 0 <= x <= 1


def _distribution(values):
    if (not isinstance(values, dict) or not values or
            not all(isinstance(k, str) and k and _unit(v) for k, v in values.items()) or
            abs(sum(values.values()) - 1) > 1e-4):
        raise ValueError("Expected an unmodified class distribution")
    return values


def _measurement(det, original, pts, provenance):
    if not _unit(det["detector_score"]):
        raise ValueError("Invalid detector confidence")
    for key in ("center_px", "center_plot"):
        if len(det[key]) != 2 or not all(map(_number, det[key])):
            raise ValueError("Invalid measured center")
    agent = color = readability = None
    if original is not None:
        for field, pin in (("portrait", "agent_sha256"), ("team_color", "color_sha256")):
            if (pin in provenance and
                    original[field].get("checkpoint_sha256") != provenance[pin]):
                raise ValueError("Classifier checkpoint differs from the initial capture")
        for key in ("detection_id", "center_px", "center_plot", "detector_score"):
            if original[key] != det[key]:
                raise ValueError("Native measurement differs from initial detection")
        agent = _distribution(original["portrait"]["identity_probabilities"])
        color = _distribution(original["team_color"]["probabilities"])
        readability = original["portrait"].get("readability_probability")
        if readability is not None and not _unit(readability):
            raise ValueError("Invalid readability probability")
    return dict(
        detection_id=det["detection_id"], video_pts_ms=pts,
        center_px=det["center_px"], center_plot=det["center_plot"],
        confidence=det["detector_score"], agent_probabilities=agent,
        team_probabilities=color, readability=readability, visibility=None,
        identity_candidates=det.get("visual_identity_scores", {}),
        visual_team_uid=det.get("visual_team_uid"),
    )


def _timed(rows, rid, times, *, require_round=False):
    result = defaultdict(list)
    for row in rows:
        if (row.get("round_uid", None if require_round else rid) != rid or
                not _number(row["video_ms"]) or row["video_ms"] not in times):
            raise ValueError("Evidence outside the native round timeline")
        result[row["video_ms"]].append(row)
    return result


def _rows(initial, feed, native):
    provenance = initial["provenance"]
    upstream = provenance["upstream"]
    if (provenance.get("matched_replay_positions_used") is not False or
            upstream.get("old_positions_used") is not False or
            upstream.get("method") != "visual_evidence" or
            any(k in initial for k in ("visual_relocations", "killfeed_evidence",
                                      "possible_visual_relocations", "death_events"))):
        raise ValueError("Expected initial V2 visual evidence")
    frames = initial["frames"]
    if not frames:
        raise ValueError("Empty native timeline")
    rid = frames[0]["round_uid"]
    if (not rid or feed.get("round_uid", rid) != rid or
            feed.get("media_sha256", provenance["media_sha256"]) != provenance["media_sha256"] or
            feed.get("asset_id", initial.get("asset_id")) != initial.get("asset_id")):
        raise ValueError("Killfeed belongs to a different round or asset")
    roster = {p["player_uid"] for p in initial["roster"]}
    if not roster or len(roster) != len(initial["roster"]):
        raise ValueError("Duplicate or empty roster")
    times = {f["video_ms"] for f in frames}
    observations = initial["observations"]
    samples = _timed(observations, rid, times, require_round=True)
    if (len(samples) != len(observations) or list(samples) != sorted(samples)):
        raise ValueError("Duplicate or unordered detector samples")
    hud = _timed(initial.get("route_hud", ()), rid, times)
    events = _timed(feed.get("events", ()), rid, times)
    previous = -math.inf
    seen = set()
    iterator = None if native is None else iter(native)
    for frame in frames:
        pts = frame["video_ms"]
        if frame["round_uid"] != rid or not _number(pts) or pts <= previous:
            raise ValueError("Duplicate, unordered or mixed native frame")
        previous = pts
        if (len(frame["players"]) != len(roster) or
                {p["player_uid"] for p in frame["players"]} != roster):
            raise ValueError("Incomplete native roster")
        valid = valid_minimap_frame(frame)
        obs = samples[pts][0] if pts in samples else None
        if obs is not None and (obs["view_valid"] is not valid or
                                (not valid and obs["detections"])):
            raise ValueError("Invalid detector view")
        measured = obs["detections"] if obs else ()
        original = [None] * len(measured)
        if iterator is not None and obs and valid:
            row = next(iterator, None)
            if (not isinstance(row, dict) or any(row.get(k) != obs.get(k) for k in (
                    "video_ms", "round_uid", "roi_px", "segment_id", "view_valid", "cut"))):
                raise ValueError("Native detector sample does not match frame")
            original = row["detections"]
        detections = []
        by_id = {}
        for det, before in zip(measured, original, strict=True):
            if iterator is not None and not isinstance(before, dict):
                raise ValueError("Missing native detection in pre-binding measurements")
            did = det["detection_id"]
            if (not isinstance(did, str) or not did or did in seen or
                    did.startswith("last-portrait:")):
                raise ValueError("Invalid, duplicate or derived detection ID")
            seen.add(did)
            by_id[did] = det
            scores = det.get("visual_identity_scores", {})
            if not isinstance(scores, dict) or not set(scores) <= roster:
                raise ValueError("Unknown roster candidate")
            if any(not _number(v) or v < 0 for v in scores.values()):
                raise ValueError("Invalid roster score")
            detections.append(_measurement(det, before, pts, provenance))
        claimed = set()
        for player in frame["players"]:
            if player.get("position") is not None:
                ids = player.get("observation_ids") or []
                if (player.get("position_source") != "observed" or
                        not isinstance(ids, (list, tuple)) or len(ids) != 1 or not isinstance(ids[0], str) or
                        ids[0] not in by_id or player["position"] != by_id[ids[0]]["center_plot"]):
                    raise ValueError("Inferred position in initial evidence")
                if ids[0] in claimed:
                    raise ValueError("Multiple players claim the same detection")
                claimed.add(ids[0])
        yield dict(
            round_uid=rid, video_pts_ms=pts, view_valid=valid, sampled=obs is not None,
            roi_px=obs.get("roi_px") if obs else None,
            segment_id=obs.get("segment_id") if obs else None,
            detections=detections, hud_states=hud.get(pts, []), killfeed_events=events.get(pts, []),
        )
    end = object()
    if iterator is not None and next(iterator, end) is not end:
        raise ValueError("Unexpected extra native sample")


def seal(output, initial, feed, *, native=None, source_hashes=None):
    """Publish a new private round atomically. Return its external SHA-256 pin."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / "observations.zip"
        count = sampled = boxes = 0
        with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=2) as archive:
            with archive.open(_entry("observations.jsonl"), "w") as stream:
                for row in _rows(initial, feed, native):
                    stream.write(encode(row) + b"\n")
                    count += 1
                    sampled += int(row["sampled"] and row["view_valid"])
                    boxes += len(row["detections"])
            # Preserve the complete initial solver input outside the observation rows.
            archive.writestr(_entry("initial.json"), encode(initial))
            archive.writestr(_entry("feed.json"), encode(feed))
            archive.writestr(_entry("manifest.json"), encode(dict(
                schema=SCHEMA, round_uid=initial["frames"][0]["round_uid"],
                media_sha256=initial["provenance"]["media_sha256"],
                models_sha256=initial["provenance"]["upstream"]["models_sha256"],
                sampling=initial["provenance"]["upstream"].get("sampling"),
                fps=initial["provenance"]["upstream"].get("fps"),
                pre_binding=native is not None, source_hashes=source_hashes or {},
                frames=count, valid_samples=sampled, detections=boxes,
            )))
        digest = sha(path)
        # Exclusive publication also protects an archive created by another writer.
        if os.name == "nt":
            path.rename(output)  # Exclusive on Windows, including non-NTFS drives.
        else:
            output.hardlink_to(path)
    return digest


def seal_capture(run, output, expected_context_sha256):
    """Adapt a captured pipeline round without consulting mutable raw.json or video."""
    run = Path(run)
    initial, meta = thaw(run / "evidence", expected_context_sha256)
    native = None
    pins = dict(context=expected_context_sha256, initial=meta["raw_sha256"])
    if "native_manifest_sha256" in meta:
        from .trajectory_native_evidence import load_native_evidence

        root = run / "native-evidence"
        manifest = read(root / "manifest.json")
        if manifest["raw_sha256"] != meta["raw_sha256"]:
            raise ValueError("Native measurements belong to a different initial input")
        native = load_native_evidence(root)
        pins["native"] = meta["native_manifest_sha256"]
    return seal(output, initial, meta["feed"], native=native, source_hashes=pins)


@contextmanager
def _verified(path, expected):
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("Visual observation digest mismatch")
        source.seek(0)
        with ZipFile(source) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["schema"] != SCHEMA:
                raise ValueError("Unsupported visual observation archive")
            yield archive, manifest


def frames(path, expected):
    """Read detached JSON values. Mutating a returned row cannot alter the evidence."""
    with _verified(path, expected) as (archive, manifest):
        count = 0
        with archive.open("observations.jsonl") as stream:
            for line in stream:
                count += 1
                yield json.loads(line)
        if count != manifest["frames"]:
            raise ValueError("Incomplete visual observation stream")


def solver_input(path, expected):
    """A fresh working copy for every run. No image networks or video access."""
    with _verified(path, expected) as (archive, manifest):
        data = json.loads(archive.read("initial.json"))
        feed = json.loads(archive.read("feed.json"))
        if "spike_carrier_samples" in data:
            data["spike_carrier_samples"] = {
                float(k): v for k, v in data["spike_carrier_samples"].items()
            }
        return data, feed, manifest
