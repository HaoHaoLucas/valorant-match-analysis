"""Conservative source-video paths for calibrated, moving minimap markers.

These are partial observed paths, not RIB facing rays or complete physical
trajectories.  Disappearance and rejected/occluded frames leave gaps; neither
means that the ability ended.  The native glyph templates were calibrated on
match 270.  No holdout predictions are used to select them or thresholds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .alignment import map_time, segments_from
from .attribution_features import colour_masks, colour_votes, player_pixels, resolve_colours
from .media import frames
from .pipeline import round_header_visible
from .replay import REPO, context, load_replay
from .schema import AbilityVisualSpatial
from .store import ROOT, asset_path, atomic_json, digest, locked, round_dir
from .vision import project

VERSION = "native-skill-marker-3"
TEMPLATE_PATH = Path(__file__).with_name("skill_marker_templates.json")


def template_manifest():
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


def _signature(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _code_signature():
    names = ("skill_visual.py", "skill_events.py", "alignment.py", "attribution_features.py", "rings.py",
             "pipeline.py", "media.py", "replay.py", "vision.py", "schema.py")
    return digest({name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in names})


def visual_input_fingerprint(map_id, round_num, config, alignment, root=ROOT):
    manifest = template_manifest()
    catalog_row, _ = load_replay(map_id)
    sources = {}
    for template in manifest["templates"]:
        source_config = json.loads((root / "configs" / f'{template["map_id"]}.json').read_text(encoding="utf-8"))
        sources[template["id"]] = {
            "video": source_config["video"], "minimap": source_config["minimap"],
            "source": _signature(asset_path(source_config["video"]["asset_id"], root)),
        }
    return digest({"version": VERSION, "code": _code_signature(), "map_id": map_id, "round_num": round_num,
                   "config": config, "alignment": alignment, "templates": manifest,
                   "template_sources": sources,
                   "rib_source": _signature(REPO / "exports" / "vct_2026" / catalog_row["rel_path"]),
                   "source": _signature(asset_path(config["video"]["asset_id"], root))})


def read_visual_overlay(map_id, round_num, config, alignment, root=ROOT):
    """Read only a current visual generation; producer reruns preserve this file."""
    path = round_dir(map_id, round_num, root) / "skill-visual.json"
    if not path.exists():
        return {"status": "not_processed", "by_cast": {}, "reason": "No native marker scan", "fingerprint": None}
    try:
        overlay = json.loads(path.read_text(encoding="utf-8"))
        expected = visual_input_fingerprint(map_id, round_num, config, alignment, root)
        if (overlay.get("version") != VERSION or overlay.get("fingerprint") != expected
                or overlay.get("map_id") != map_id or overlay.get("round_num") != round_num):
            return {"status": "stale", "by_cast": {}, "reason": "Source, alignment, calibration, or algorithm changed", "fingerprint": None}
        values = overlay.get("by_cast")
        if not isinstance(values, dict):
            raise ValueError("Invalid visual cast index")
        for cast_id, records in values.items():
            if not isinstance(cast_id, str) or not isinstance(records, list):
                raise ValueError("Invalid visual cast entry")
            for record in records:
                parsed = AbilityVisualSpatial.model_validate(record)
                if cast_id not in parsed.association.candidate_cast_ids:
                    raise ValueError("Cast index contradicts visual association")
        return {"status": "processed", "by_cast": values, "reason": "Native marker paths available",
                "fingerprint": expected, "coverage": overlay.get("coverage", {})}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "stale", "by_cast": {}, "reason": f"Visual overlay unavailable: {error}", "fingerprint": None}


def _white(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 1] < 110) & (hsv[:, :, 2] > 145)).astype(np.uint8) * 255


def glyph_template(image):
    glyph = _white(image)
    # Outer highlights are native map lines, not part of the white glyph.
    glyph[:3] = glyph[-3:] = 0
    glyph[:, :3] = glyph[:, -3:] = 0
    if np.count_nonzero(glyph) < 8:
        raise ValueError("Native marker glyph is not readable")
    return glyph


def load_template(spec, root=ROOT):
    config = json.loads((root / "configs" / f'{spec["map_id"]}.json').read_text(encoding="utf-8"))
    found = next(frames(asset_path(config["video"]["asset_id"], root), spec["source_video_ms"] - .001,
                        spec["source_video_ms"] + 100, None), None)
    if found is None:
        raise ValueError("Missing template source PTS")
    pts, image = found
    if abs(pts - spec["source_video_ms"]) > 1000 / config["video"]["fps"] + .01:
        raise ValueError("Template source PTS changed")
    x, y, _, _ = config["minimap"]["rect"]
    cx, cy = spec["crop_center"]
    half = spec["half_size"]
    template = image[y + cy - half:y + cy + half + 1, x + cx - half:x + cx + half + 1]
    return glyph_template(template)


def marker_candidates(roi, glyph, *, min_score=.62, players=()):
    """Require glyph, coloured circular rim, dark centre, and no player overlap."""
    half = glyph.shape[0] // 2
    result = cv2.matchTemplate(_white(roi), glyph, cv2.TM_CCOEFF_NORMED)
    candidates = []
    for _ in range(12):
        _, score, _, xy = cv2.minMaxLoc(result)
        if score < min_score:
            break
        x, y = xy[0] + half, xy[1] + half
        result[max(0, xy[1]-half):xy[1]+half+1, max(0, xy[0]-half):xy[0]+half+1] = -1
        if min(x, y) < 10 or x+10 >= roi.shape[1] or y+10 >= roi.shape[0]:
            continue
        if any(math.hypot(x-px, y-py) <= 15 for px, py in players):
            continue
        image = roi[y-10:y+11, x-10:x+11]
        masks = colour_masks(image)
        yy, xx = np.ogrid[-10:11, -10:11]
        radius = xx * xx + yy * yy
        ring = (radius >= 49) & (radius <= 100)
        counts = sorted(((float(mask[ring].mean()), colour) for colour, mask in masks.items()), reverse=True)
        # An avatar can have a team rim; its textured/bright face is rejected.
        value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
        dark_fraction = float((value[radius < 36] < 100).mean())
        if counts[0][0] < .26 or counts[0][0] < 2 * max(.01, counts[1][0]) or dark_fraction < .50:
            continue
        candidates.append({"x": x, "y": y, "score": float(score), "colour": counts[0][1],
                           "ring_support": counts[0][0], "dark_fraction": dark_fraction})
    return candidates


def track_candidates(observations, *, max_speed_px_s=180, max_gap_ms=250):
    """Keep fragments separate across an observation gap or competing objects."""
    tracks = []
    for observation in observations:
        pts = observation["video_ms"]
        candidates = observation["candidates"]
        edges = []
        for ci, candidate in enumerate(candidates):
            for ti, track in enumerate(tracks):
                last = track[-1]
                dt = pts - last["video_ms"]
                if (dt <= 0 or dt > max_gap_ms or candidate["colour"] != last["colour"]
                        or observation.get("segment_id") != last.get("segment_id")):
                    continue
                distance = math.hypot(candidate["x"]-last["x"], candidate["y"]-last["y"])
                if distance <= max_speed_px_s * dt / 1000 + 2:
                    edges.append((ci, ti))
        for ci, candidate in enumerate(candidates):
            compatible = [ti for cj, ti in edges if cj == ci]
            # Crossing/overlapping tracks cannot be disambiguated by nearest distance.
            unique = len(compatible) == 1 and sum(ti == compatible[0] for _, ti in edges) == 1
            row = {**candidate, "video_ms": pts, "segment_id": observation.get("segment_id")}
            if unique:
                tracks[compatible[0]].append(row)
            else:
                tracks.append([row])
    return [track for track in tracks if len(track) >= 3 and track[-1]["video_ms"]-track[0]["video_ms"] >= 350
            and max(math.hypot(p["x"]-track[0]["x"], p["y"]-track[0]["y"]) for p in track) >= 5]


def _merge_windows(windows):
    result = []
    for start, end in sorted(windows):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def _search_windows(casts, segments):
    windows = []
    for cast in casts:
        at = cast.get("cast_video_ms")
        if at is None:
            continue
        error = cast.get("alignment_error_ms") or 0
        for segment in segments:
            if segment.kind == "live" and segment.video_start_ms <= at < segment.video_end_ms:
                windows.append((max(segment.video_start_ms, at-2000-error), min(segment.video_end_ms, at+10000+error)))
    return _merge_windows(windows)


def _associate(track, casts, calibration, player_teams):
    colour = track[0]["colour"]
    mapping = calibration.get("team_to_colour", {}) if calibration.get("status") == "calibrated" else {}
    candidates = []
    for cast in casts:
        at = cast.get("cast_video_ms")
        if at is None:
            continue
        error = cast.get("alignment_error_ms") or 0
        if track[-1]["video_ms"] < at-2000-error or track[0]["video_ms"] > at+15000+error:
            continue
        team = player_teams.get(cast["player_id"])
        if mapping and mapping.get(team) != colour:
            continue
        candidates.append(cast["cast_id"])
    status = "inferred" if len(candidates) == 1 and mapping else "ambiguous" if candidates else "unknown"
    return {"status": status, "candidate_cast_ids": candidates,
            "reason": "Calibrated native glyph, cross-frame motion and compatible RIB casts; "
                      + ("roster-bound team colour checked" if mapping else "team colour unknown; identity not confirmed")}


def _assert_scan_inputs_current(map_id, round_num, expected, coordinate_version, root):
    from .skill_events import _base_without_skills
    current_config = json.loads((root / "configs" / f"{map_id}.json").read_text(encoding="utf-8"))
    current_base = _base_without_skills(map_id, round_num, root)
    current_fingerprint = visual_input_fingerprint(map_id, round_num, current_config, current_base["alignment"], root)
    if current_fingerprint != expected or current_base["coordinate_version"] != coordinate_version:
        raise ValueError("Visual inputs changed during scan; rerun against the current alignment")


def process_round(map_id, round_num, root=ROOT, *, force=False):
    from .skill_events import _base_without_skills, _round_events
    config = json.loads((root / "configs" / f"{map_id}.json").read_text(encoding="utf-8"))
    if config.get("role") not in {"calibration", "regression"}:
        raise ValueError("Unfrozen marker scanner is restricted to development/regression maps")
    base = _base_without_skills(map_id, round_num, root)
    alignment = base["alignment"]
    directory = round_dir(map_id, round_num, root)
    fingerprint = visual_input_fingerprint(map_id, round_num, config, alignment, root)
    existing = read_visual_overlay(map_id, round_num, config, alignment, root)
    if not force and existing["status"] == "processed":
        return {"map_id": map_id, "round_num": round_num, "status": "cached", **existing.get("coverage", {})}
    segments = segments_from(alignment)
    round_config = next(r for r in config["rounds"] if r["round_num"] == round_num)
    ctx = context(map_id, round_num)
    all_casts = _round_events(map_id, round_num, config, alignment=alignment)
    source = asset_path(config["video"]["asset_id"], root)
    x, y, w, h = config["minimap"]["rect"]
    specs = template_manifest()["templates"]
    records, diagnostics, unassociated = {}, {}, []
    for spec in specs:
        casts = [c for c in all_casts if c["ability_id"] == spec["ability_id"]]
        windows = _search_windows(casts, segments)
        if not windows:
            diagnostics[spec["ability_id"]] = {"casts": len(casts), "status": "no_mapped_casts"}
            continue
        template = load_template(spec, root)
        observations, votes, decoded, excluded_header, continuity = [], [], 0, 0, 0
        for start, end in windows:
            continuity += 1
            for pts, frame in frames(source, start, end, 5):
                mapped = map_time(segments, pts)
                if mapped is None:
                    continuity += 1
                    continue
                if frame.shape[:2] != (config["video"]["height"], config["video"]["width"]):
                    raise ValueError("Source dimensions changed from native template layout")
                if not round_header_visible(frame, round_config):
                    continuity += 1
                    excluded_header += 1
                    continue
                at, error = mapped
                # Multiple RIB samples around coarse alignment enlarge exclusions,
                # never manufacture the ability position.
                players = set()
                for candidate_at in (at-error, at, at+error):
                    players.update((round(px-x), round(py-y)) for px, py, _ in player_pixels(ctx, candidate_at, config["minimap"]))
                candidates = marker_candidates(frame[y:y+h, x:x+w], template,
                                                min_score=spec["min_score"], players=players)
                segment_index = next(i for i, segment in enumerate(segments)
                                     if segment.kind == "live" and segment.video_start_ms <= pts < segment.video_end_ms)
                observations.append({"video_ms": pts, "candidates": candidates, "segment_id": f"{segment_index}:{continuity}"})
                if decoded % 10 == 0:
                    votes.append({"votes": colour_votes(frame, config, ctx, at)})
                decoded += 1
        calibration = resolve_colours(votes)
        tracks = track_candidates(observations, max_speed_px_s=spec["max_speed_px_s"])
        diagnostics[spec["ability_id"]] = {"casts": len(casts), "scan_windows": windows,
            "decoded_samples": decoded, "accepted_fragments": len(tracks), "colour_calibration": calibration,
            "excluded_header_samples": excluded_header,
            "native_candidate_tracks": tracks,
            "limitations": ["Observed fragments only; missing frames are not interpolated", "First/last visibility are not lifecycle endpoints",
                            "Native icon-template calibration has no independent accuracy measurement"]}
        for index, track in enumerate(tracks):
            association = _associate(track, casts, calibration, {p["player_id"]: p["team"] for p in ctx["players"]})
            samples = []
            for item in track:
                point = project([[item["x"]+x, item["y"]+y]], config["minimap"]["homography"])
                if point is None:
                    continue
                mapped = map_time(segments, item["video_ms"])
                samples.append({"video_ms": item["video_ms"], "action_ms": mapped[0] if mapped else None,
                                "alignment_error_ms": mapped[1] if mapped else None,
                                "observation_error_ms": 1000 / config["video"]["fps"], "point": point[0]})
            if len(samples) < 3:
                continue
            identity = digest({"map_id": map_id, "round": round_num, "template": spec["id"],
                               "first_pts": samples[0]["video_ms"], "point": samples[0]["point"]})[:18]
            record = {"id": f"marker-{identity}", "kind": "path", "coordinate_space": "plot_percent",
                "map_asset_version": base["coordinate_version"], "samples": samples,
                "alignment_version": digest(alignment),
                "evidence": [{"asset_id": config["video"]["asset_id"], "video_ms": sample["video_ms"],
                              "frame_ms": 1000 / config["video"]["fps"]} for sample in samples[::max(1, len(samples)//10)]],
                "quality": {"status": "candidate", "method": "observed", "score": min(p["score"] for p in track),
                            "time_error_ms": max((s["alignment_error_ms"] or 0)+s["observation_error_ms"] for s in samples),
                            "spatial_error_percent": None,
                            "reason": "Native moving minimap glyph observed; partial icon-centre path, not impact or full flight trajectory. "
                                      "Team identity is separate; spatial error has not been independently measured; disappearance is loss of observation."},
                "association": association}
            AbilityVisualSpatial.model_validate(record)
            if not association["candidate_cast_ids"]:
                unassociated.append(record)
            for cast_id in association["candidate_cast_ids"]:
                records.setdefault(cast_id, []).append(record)
    unique = {r["id"]: r for values in records.values() for r in values}
    coverage = {"visual_path_fragments": len(unique), "associated_casts": len(records),
                "inferred_paths": sum(r["association"]["status"] == "inferred" for r in unique.values()),
                "unassociated_paths": len(unassociated), "research_confirmed": 0,
                "observed_path_samples": sum(len(r["samples"]) for r in unique.values())}
    overlay = {"version": VERSION, "map_id": map_id, "round_num": round_num, "fingerprint": fingerprint,
               "alignment_version": digest(alignment), "by_cast": records, "unassociated": unassociated,
               "coverage": coverage, "diagnostics": diagnostics,
               "inputs": {"template_version": template_manifest()["version"], "source_asset_id": config["video"]["asset_id"]}}
    with locked(directory):
        _assert_scan_inputs_current(map_id, round_num, fingerprint, base["coordinate_version"], root)
        atomic_json(directory / "skill-visual-generations" / f"{digest(overlay)}.json", overlay)
        atomic_json(directory / "skill-visual.json", overlay)
    return {"map_id": map_id, "round_num": round_num, "status": "processed", **coverage}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", required=True)
    parser.add_argument("--rounds", nargs="+", type=int, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for map_id in args.maps:
        for round_num in args.rounds:
            print(json.dumps(process_round(map_id, round_num, force=args.force)), flush=True)


if __name__ == "__main__":
    main()
