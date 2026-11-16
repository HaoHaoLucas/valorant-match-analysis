"""Resample a stationary smoke ROI without promoting visibility to activation.

Old circles are search priors only. Native source pixels are decoded again and
must satisfy the unchanged ring/grey/portrait/static criteria. Every action
timestamp is derived from current alignment and source PTS. Ownership and
obstruction start/end are deliberately outside this independent overlay.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .alignment import map_time, segments_from, refinement_windows
from .attribution_features import overview_edges, player_pixels
from .media import frames
from .pipeline import round_header_visible
from .replay import REPO, context, load_replay
from .schema import Evidence, Geometry, GeometryFrame, Interval, LifecycleEvent
from .smoke_transition import marker_features, transition
from .storage import cache_root
from .store import ROOT, asset_path, atomic_json, digest, locked, round_dir, visual_base, reviewed_alignment, journal

VERSION = "fixed-smoke-native-1"


def _development_scope(map_id, role):
    # The original second match predates the independent 272-m1 holdout and
    # retains its old validation label. Only these named development maps may
    # use that legacy role; no future validation/holdout map is admitted.
    return role in {"calibration", "regression"} or (
        role == "validation" and map_id in {"274-m1", "274-m2"})


def _active_review(changes):
    disabled = set()
    for item in reversed(changes):
        if item["revision"] not in disabled and item["operation"] == "revert":
            disabled.add(item["revert_revision"])
    return next((item for item in reversed(changes) if item["revision"] not in disabled
                 and item["operation"] == "review_alignment"), None)


def _state(map_id, round_num, root, *, already_locked=False):
    directory = round_dir(map_id, round_num, root)
    config = json.loads((root / "configs" / f"{map_id}.json").read_text(encoding="utf-8"))
    automatic = json.loads((directory / "automatic.json").read_text(encoding="utf-8"))
    effective = visual_base(automatic, directory)
    reviewed = _active_review(journal(directory)) if already_locked else reviewed_alignment(map_id, round_num, root)
    if reviewed:
        effective["alignment"] = reviewed["alignment"]
    return directory, config, automatic, effective


def _file_signature(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _code_signature():
    files = ("smoke_stationary.py", "smoke_transition.py", "attribution_features.py", "alignment.py",
             "pipeline.py", "media.py", "replay.py", "vision.py", "rings.py")
    return digest({name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in files})


def _fingerprint(map_id, round_num, config, automatic, effective, targets, root):
    catalog_row, _ = load_replay(map_id)
    return digest({"version": VERSION, "code": _code_signature(), "map_id": map_id, "round_num": round_num,
        "config": config, "automatic_generation": digest(automatic), "targets": targets,
        "alignment": effective["alignment"], "coordinate_version": effective["coordinate_version"],
        "source": _file_signature(asset_path(config["video"]["asset_id"], root)),
        "rib": _file_signature(REPO / "exports" / "vct_2026" / catalog_row["rel_path"])})


def select_targets(automatic, ids):
    targets = []
    for item in automatic["utility_instances"]:
        if item["id"] not in ids or item.get("category") != "smoke":
            continue
        geometry_frames = item.get("geometry_frames", [])
        if not geometry_frames or any(g["geometry"]["kind"] != "circle" for g in geometry_frames):
            continue
        geometry = geometry_frames[0]["geometry"]
        # A moving/overlapping prior does not define one fixed ROI. No merging
        # by owner, cast ID, or temporal proximity is permitted here.
        if any(math.dist(g["geometry"]["center"], geometry["center"]) > .75
               or abs(g["geometry"]["radius"]-geometry["radius"]) > .75 for g in geometry_frames):
            continue
        source_pts = [float(g["evidence"]["video_ms"]) for g in geometry_frames]
        targets.append({"id": item["id"], "geometry_prior": geometry,
                        "source_pts": [min(source_pts), max(source_pts)],
                        "search_video_ms": [max(0, min(source_pts)-8000), max(source_pts)+1500]})
    return targets


def archived_target_ids(directory):
    """Archives supply only IDs of ROIs worth searching, never evidence/identity."""
    ids = set()
    for path in (directory / "attribution-generations").glob("*.json"):
        try:
            overlay = json.loads(path.read_text(encoding="utf-8"))
            for uid, patch in overlay.get("updates", {}).items():
                features = (patch.get("attribution") or {}).get("features", {})
                if any(features.get(key, {}).get("status") == "supported"
                       for key in ("smoke_transition", "archived_native_transition")):
                    ids.add(uid)
        except (ValueError, TypeError):
            continue
    return sorted(ids)


def _strict_grey(sample):
    return bool(sample.get("live") and not sample.get("marker_colour") and sample.get("accepted")
                and sample.get("dark_disc") and sample.get("core_std", 100) <= 6
                and sample.get("radial_support", 0) >= .75)


def observed_runs(samples, predicate, max_gap_ms=125):
    runs = []
    for sample in sorted(samples, key=lambda s: s["video_ms"]):
        if not predicate(sample):
            continue
        if (not runs or sample["video_ms"]-runs[-1][-1]["video_ms"] > max_gap_ms
                or sample.get("live_segment") != runs[-1][-1].get("live_segment")):
            runs.append([])
        runs[-1].append(sample)
    return [r for r in runs if len(r) >= 3 and r[-1]["video_ms"]-r[0]["video_ms"] >= 200]


def _segment_continuity(samples):
    """Rebuild continuity after native samples are inserted; never bridge HUD loss."""
    continuity = 0
    rows = []
    for sample in sorted(samples, key=lambda s: s["video_ms"]):
        row = dict(sample)
        if not row.get("live"):
            continuity += 1
        row["live_segment"] = f'{row["source_segment"]}:{continuity}'
        rows.append(row)
    return rows


def _measure_frame(pts, frame, *, segments, config, rnd, ctx, static, target):
    if frame.shape[:2] != (config["video"]["height"], config["video"]["width"]):
        raise ValueError("Native dimensions differ from calibrated source")
    mapped = map_time(segments, pts)
    sid = next((i for i, s in enumerate(segments) if s.video_start_ms <= pts < s.video_end_ms), -1)
    live = mapped is not None and round_header_visible(frame, rnd)
    if not live:
        return {"video_ms": pts, "action_ms": None, "live": False, "source_segment": sid}
    players = player_pixels(ctx, mapped[0], config["minimap"])
    features = marker_features(frame, target["geometry_prior"], config["minimap"], players, static)
    return {"video_ms": pts, "action_ms": mapped[0], "alignment_error_ms": mapped[1],
            "live": True, "source_segment": sid, **features}


def summarize_samples(target, samples, config, alignment):
    usable = [s for s in samples if s.get("live")]
    result = transition(usable)
    grey_runs = observed_runs(samples, _strict_grey)
    marker_runs = observed_runs(samples, lambda s: s.get("live") and bool(s.get("marker_colour")))
    frame_ms = 1000 / config["video"]["fps"]
    asset_id = config["video"]["asset_id"]
    geometry_frames = []
    for run in grey_runs:
        for index, sample in enumerate(run):
            end = run[index+1]["action_ms"] if index+1 < len(run) else sample["action_ms"] + frame_ms
            geometry_frames.append({"action_ms": sample["action_ms"], "valid_until_ms": end,
                "geometry": target["geometry_prior"],
                "evidence": {"asset_id": asset_id, "video_ms": sample["video_ms"], "frame_ms": frame_ms},
                "quality": {"status": "candidate", "method": "inferred", "score": .5,
                    "time_error_ms": sample["alignment_error_ms"]+frame_ms, "spatial_error_percent": None,
                    "reason": "Original circle used as fixed ROI and rechecked on native pixels; radius/outline remain inferred"}})
    intervals = [{"start_ms": r[0]["action_ms"], "end_ms": r[-1]["action_ms"]} for r in grey_runs]
    events = []
    if result.get("status") == "supported":
        marker = next(s for s in usable if s["video_ms"] == result["marker_video_ms"][0])
        events.append({"id": target["id"]+"-fixed-marker", "kind": "marker",
            "window": {"earliest_ms": marker["action_ms"]-marker["alignment_error_ms"],
                       "latest_ms": marker["action_ms"]+marker["alignment_error_ms"]},
            "video_window_ms": {"earliest_ms": marker["video_ms"], "latest_ms": marker["video_ms"]},
            "alignment_error_ms": marker["alignment_error_ms"], "observation_error_ms": frame_ms,
            "evidence": [{"asset_id": asset_id, "video_ms": marker["video_ms"], "frame_ms": frame_ms}],
            "quality": {"status": "candidate", "method": "observed", "score": .5,
                "time_error_ms": marker["alignment_error_ms"]+frame_ms, "spatial_error_percent": None,
                "reason": "Observed coloured minimap marker; does not establish deployment or blocking"}})
    evidence_pts = sorted({s["video_ms"] for run in [*marker_runs, *grey_runs]
                           for s in (run[0], run[len(run)//2], run[-1])})
    return {"id": target["id"], "status": result["status"], "geometry_prior": target["geometry_prior"],
        "transition": result, "observed_colour": result.get("colour"), "samples": samples,
        "geometry_frames": geometry_frames, "observed_intervals": intervals,
        "active_intervals": [], "lifecycle_events": events, "alignment_version": digest(alignment),
        "evidence": [{"asset_id": asset_id, "video_ms": t, "frame_ms": frame_ms} for t in evidence_pts],
        "identity_status": "unassigned", "obstruction_status": "unknown",
        "limitations": ["Fixed geometry is a prior, not independent outline validation",
                        "Grey-disc visibility does not establish obstruction or activation",
                        "First/last readable evidence is not ability start/end"]}


def matching_candidates(target, effective):
    """Return evidence-backed possible duplicates without merging IDs."""
    candidates = []
    shape = target["geometry_prior"]
    for item in effective["utility_instances"]:
        if item.get("category") != "smoke" or item["id"] == target["id"]:
            continue
        matched = [g for g in item.get("geometry_frames", []) if g["geometry"]["kind"] == "circle"
                   and target["search_video_ms"][0] <= g["evidence"]["video_ms"] <= target["search_video_ms"][1]
                   and math.dist(g["geometry"]["center"], shape["center"]) <= .5
                   and abs(g["geometry"]["radius"]-shape["radius"]) <= .5]
        if len(matched) >= 3:
            candidates.append({"id": item["id"], "matching_frames": len(matched), "merge_status": "review_required",
                               "reason": "Overlapping native PTS and close circles; owner equality alone is not evidence"})
    return candidates


def read_stationary_overlay(map_id, round_num, root=ROOT, *, already_locked=False):
    directory, config, automatic, effective = _state(map_id, round_num, root, already_locked=already_locked)
    path = directory / "smoke-stationary.json"
    if not path.exists():
        return {"status": "not_processed", "records": {}, "fingerprint": None}
    try:
        overlay = json.loads(path.read_text(encoding="utf-8"))
        if (overlay.get("map_id") != map_id or overlay.get("round_num") != round_num
                or not isinstance(overlay.get("target_ids"), list)
                or any(not isinstance(uid, str) for uid in overlay["target_ids"])):
            raise ValueError("Invalid fixed-ROI map/round/target binding")
        targets = select_targets(automatic, overlay["target_ids"])
        expected = _fingerprint(map_id, round_num, config, automatic, effective, targets, root)
        if overlay.get("version") != VERSION or overlay.get("fingerprint") != expected:
            return {"status": "stale", "records": {}, "fingerprint": None, "reason": "Source/geometry/alignment/code changed"}
        _validate_records(overlay, targets, config, effective)
        return {"status": "processed", "records": overlay["records"], "fingerprint": expected,
                "coverage": overlay["coverage"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "stale", "records": {}, "fingerprint": None, "reason": "Invalid fixed-ROI overlay"}


def _validate_records(overlay, targets, config, effective):
    records = overlay.get("records")
    target_index = {target["id"]: target for target in targets}
    if not isinstance(records, dict) or set(records) != set(target_index):
        raise ValueError("Fixed-ROI records do not match selected priors")
    if (overlay.get("alignment_version") != digest(effective["alignment"])
            or overlay.get("coordinate_version") != effective["coordinate_version"]
            or overlay.get("source_asset_id") != config["video"]["asset_id"]):
        raise ValueError("Fixed-ROI source/alignment/coordinates mismatch")
    segments = segments_from(effective["alignment"])
    for uid, record in records.items():
        if (record.get("id") != uid or record.get("status") not in {"supported", "unknown"}
                or record.get("identity_status") != "unassigned" or record.get("obstruction_status") != "unknown"
                or record.get("active_intervals") != [] or record.get("geometry_prior") != target_index[uid]["geometry_prior"]):
            raise ValueError("Fixed-ROI record introduces unverified identity, effect, or shape")
        Geometry.model_validate(record["geometry_prior"])
        samples = record.get("samples")
        if not isinstance(samples, list):
            raise ValueError("Fixed-ROI source samples missing")
        previous = -1
        for sample in samples:
            pts = sample.get("video_ms")
            if not isinstance(pts, (int, float)) or not math.isfinite(pts) or pts <= previous:
                raise ValueError("Source PTS must be unique and increasing")
            previous = pts
            if sample.get("live"):
                mapped = map_time(segments, pts)
                if mapped is None or abs(mapped[0]-sample["action_ms"]) > 1e-5 or mapped[1] != sample["alignment_error_ms"]:
                    raise ValueError("Fixed-ROI sample was not mapped from current source PTS")
        for row in record.get("geometry_frames", []):
            GeometryFrame.model_validate(row)
        for row in record.get("observed_intervals", []):
            Interval.model_validate(row)
        for row in record.get("lifecycle_events", []):
            event = LifecycleEvent.model_validate(row)
            if event.kind != "marker":
                raise ValueError("Fixed-ROI layer cannot publish deployment/effect boundaries")
        for row in record.get("evidence", []):
            evidence = Evidence.model_validate(row)
            if evidence.asset_id != config["video"]["asset_id"]:
                raise ValueError("Fixed-ROI evidence uses the wrong source")
        if record["status"] == "supported" and (record.get("observed_colour") not in {"red", "teal"}
                                               or not record.get("evidence") or not record.get("geometry_frames")):
            raise ValueError("Supported transition needs native ring and grey geometry evidence")


def process_round(map_id, round_num, root=ROOT, *, ids=None, force=False):
    directory, config, automatic, effective = _state(map_id, round_num, root)
    if not _development_scope(map_id, config.get("role")):
        raise ValueError("Fixed-ROI recovery requires explicit development/regression scope")
    target_ids = sorted(set(ids if ids is not None else archived_target_ids(directory)))
    targets = select_targets(automatic, target_ids)
    fingerprint = _fingerprint(map_id, round_num, config, automatic, effective, targets, root)
    existing = read_stationary_overlay(map_id, round_num, root)
    if not force and existing["status"] == "processed" and existing["fingerprint"] == fingerprint:
        return {"map_id": map_id, "round_num": round_num, "status": "cached", **existing["coverage"]}
    ctx = context(map_id, round_num)
    rnd = next(r for r in config["rounds"] if r["round_num"] == round_num)
    alignment = effective["alignment"]
    segments = segments_from(alignment)
    static = overview_edges(ctx["map_name"], config["minimap"], REPO)
    source = asset_path(config["video"]["asset_id"], root)
    records = {}
    for target in targets:
        samples = []
        for sid, segment in enumerate(segments):
            start = max(segment.video_start_ms, target["search_video_ms"][0])
            end = min(segment.video_end_ms, target["search_video_ms"][1])
            if segment.kind != "live" or end <= start:
                continue
            for pts, frame in frames(source, start, end, 10):
                samples.append(_measure_frame(pts, frame, segments=segments, config=config, rnd=rnd,
                                              ctx=ctx, static=static, target=target))
        samples = _segment_continuity(samples)
        coarse = transition([s for s in samples if s.get("live")])
        native_points = []
        if coarse.get("status") == "supported":
            native_points = [coarse["marker_video_ms"][0], coarse["marker_video_ms"][-1], *coarse["grey_video_ms"]]
        refined_samples = []
        for start, end in refinement_windows(native_points, *target["search_video_ms"], pad=150):
            for pts, frame in frames(source, start, end, None):
                refined_samples.append(_measure_frame(pts, frame, segments=segments, config=config, rnd=rnd,
                                                       ctx=ctx, static=static, target=target))
        if refined_samples:
            indexed = {round(s["video_ms"], 5): s for s in [*samples, *refined_samples]}
            samples = _segment_continuity(indexed.values())
        record = summarize_samples(target, samples, config, alignment)
        record["native_refined_samples"] = len(refined_samples)
        record["merge_candidates"] = matching_candidates(target, effective)
        records[target["id"]] = record
    coverage = {"requested_targets": len(target_ids), "eligible_stationary_rois": len(targets),
                "supported_transitions": sum(r["status"] == "supported" for r in records.values()),
                "active_intervals": 0, "identity_assignments": 0, "research_confirmed": 0,
                "decoded_samples": sum(len(r["samples"]) for r in records.values())}
    overlay = {"version": VERSION, "fingerprint": fingerprint, "map_id": map_id, "round_num": round_num,
               "target_ids": target_ids, "records": records, "coverage": coverage,
               "source_asset_id": config["video"]["asset_id"], "alignment_version": digest(alignment),
               "coordinate_version": effective["coordinate_version"], "targets": targets}
    with locked(directory):
        _, current_config, current_auto, current_effective = _state(map_id, round_num, root, already_locked=True)
        current_targets = select_targets(current_auto, target_ids)
        if _fingerprint(map_id, round_num, current_config, current_auto, current_effective, current_targets, root) != fingerprint:
            raise ValueError("Fixed-ROI inputs changed while decoding; rerun")
        atomic_json(directory / "smoke-stationary-generations" / f"{digest(overlay)}.json", overlay)
        atomic_json(directory / "smoke-stationary.json", overlay)
    atomic_json(cache_root(root) / "smoke-stationary" / map_id / f"r{round_num:03d}-{fingerprint[:20]}.json", overlay)
    return {"map_id": map_id, "round_num": round_num, "status": "processed", **coverage}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(process_round(args.map, args.round, ids=args.ids, force=args.force)), flush=True)


if __name__ == "__main__":
    main()
