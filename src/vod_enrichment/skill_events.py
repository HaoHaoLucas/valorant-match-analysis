"""Align every RIB ability event to the source VOD without inventing impacts.

RIB exposes an ability event position and the actor's facing on nearby
snapshots.  It does not expose projectile targets, impact points, or paths.  A
record therefore always carries ``cast_pos_rib`` and, when a nearby facing is
readable, a direction/ray that is explicitly marked as inferred.  A ray is a
direction cue for review, not a claim that the projectile travelled there.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .alignment import segments_from
from .replay import REPO, load_replay
from .store import ROOT, asset_path, digest, round_dir, write_skills
from .utility_temporal import inverse_time

VERSION = "ability-alignment-4"

# This is a visual-search taxonomy only.  It never changes the RIB event
# semantics.  Unknown/new ability IDs deliberately fall back to point.
FAMILIES = {
    "poison-cloud": "point", "cove": "point", "snake-bite": "point",
    "hot-hands": "point", "cyber-cage": "point", "trapwire": "trap",
    "trademark": "trap", "spycam": "point", "rendezvous": "point",
    "barrier-orb": "point", "healing-orb": "point", "slow-orb": "point",
    "toxic-screen": "directional", "high-tide": "directional",
    "fast-lane": "directional", "blaze": "directional",
    "curveball": "projectile", "guiding-light": "projectile",
    "relay-bolt": "projectile", "shock-bolt": "projectile",
    "recon-bolt": "projectile", "prowler": "projectile",
    "haunt": "projectile", "seize": "projectile", "paranoia": "projectile",
    "trailblazer": "projectile", "owl-drone": "projectile",
    "hunter's-fury": "ultimate", "nightfall": "ultimate", "seekers": "ultimate",
    "neural-theft": "ultimate", "reckoning": "ultimate",
    "storm-surge": "ultimate", "viper's-pit": "ultimate",
    "high-gear": "movement", "shrouded-step": "movement",
    "from-the-shadows": "movement", "resurrection": "self",
    "regrowth": "self", "headhunter": "self",
}

# A facing vector is useful for these abilities when a broadcast does not show
# a reliable projectile/beam marker.  It is still only a direction cue.
FACING_FAMILIES = {"projectile", "directional", "movement"}
# Movement samples can retain the player's observed facing as context, but a
# ray to the map edge says nothing about their movement path or destination.
RAY_FAMILIES = {"projectile", "directional"}


def family(ability_id: str) -> str:
    return FAMILIES.get(ability_id, "point")


def _finite_pair(value) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        return None
    try:
        x, y = float(value["x"]), float(value["y"])
    except (KeyError, TypeError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _normalise(value, bounds):
    pair = _finite_pair(value)
    if pair is None:
        return None
    lo, hi = bounds["min"], bounds["max"]
    dx, dy = float(hi["x"]) - float(lo["x"]), float(hi["y"]) - float(lo["y"])
    if dx <= 0 or dy <= 0:
        return None
    return {"x": pair[0], "y": pair[1]}


def _ray_endpoint(start: tuple[float, float], direction: tuple[float, float], bounds: dict):
    """Intersect a positive ray with the replay planar bounding box."""
    lo, hi = bounds["min"], bounds["max"]
    candidates = []
    for coordinate, vector, low, high in ((start[0], direction[0], float(lo["x"]), float(hi["x"])),
                                          (start[1], direction[1], float(lo["y"]), float(hi["y"]))):
        if abs(vector) < 1e-9:
            continue
        for edge in (low, high):
            t = (edge - coordinate) / vector
            if t > 0:
                candidates.append(t)
    if not candidates:
        return None
    t = min(candidates)
    return {"x": start[0] + direction[0] * t, "y": start[1] + direction[1] * t}


def _facing(snapshots: dict[str, list[dict]], actor: str, action_ms: float):
    rows = snapshots.get(str(actor), [])
    if not rows:
        return None
    valid = []
    for row in rows:
        vector = _finite_pair(row.get("viewVector"))
        if vector is None:
            continue
        norm = math.hypot(*vector)
        if norm <= 1e-6:
            continue
        delta = float(row["action_ms"]) - action_ms
        valid.append((abs(delta), delta, vector, row))
    if not valid:
        return None
    _, delta, vector, row = min(valid, key=lambda item: item[0])
    if abs(delta) > 1500:
        return None
    norm = math.hypot(*vector)
    return {"dx": vector[0] / norm, "dy": vector[1] / norm,
            "snapshot_id": row["id"], "snapshot_dt_ms": delta}


def _video_window(segments, action_ms, error_ms):
    segment = next((s for s in segments if s.kind == "live"
                    and s.action_start_ms <= action_ms < s.action_end_ms), None)
    if segment is None:
        return None, None
    video = inverse_time([segment], action_ms)
    # Uncertainty that reaches past a live segment is censored, not narrowed
    # to its other endpoint or mapped across an inserted replay/pause.
    return video, {
        "earliest_ms": inverse_time([segment], action_ms - error_ms),
        "latest_ms": inverse_time([segment], action_ms + error_ms),
    }


def _assign_repeat_groups(observations: list[dict], map_id: str, round_num: int) -> None:
    """Annotate repeated RIB rows without collapsing the original events.

    Neon ``high-gear`` is a movement stream, while the other short duplicate
    bursts are retained as one canonical group with all source event IDs.  A
    group is never used to claim that two visual effects are one object.
    """
    groups: list[list[dict]] = []
    latest_group: dict[tuple[str, str], list[dict]] = {}
    movement_groups: dict[tuple[str, str], list[dict]] = {}
    for observation in sorted(observations, key=lambda row: row["cast_action_ms"]):
        key = (observation["player_id"], observation["ability_id"])
        if observation["ability_id"] == "high-gear":
            # High Gear is a sustained state stream.  Keep one group per
            # round/player even when snapshots have long gaps.
            movement_groups.setdefault(key, []).append(observation)
            continue
        previous_group = latest_group.get(key)
        previous = previous_group[-1] if previous_group else None
        current_pos = observation.get("cast_pos_rib")
        ability = observation["ability_id"]
        gap = None if previous is None else observation["cast_action_ms"] - previous["cast_action_ms"]
        distance = None
        if previous and current_pos and previous.get("cast_pos_rib"):
            distance = math.hypot(current_pos["x"] - previous["cast_pos_rib"]["x"],
                                  current_pos["y"] - previous["cast_pos_rib"]["y"])
        max_gap = 500.0
        max_distance = 350.0
        same = bool(previous and previous["ability_id"] == ability
                    and previous["player_id"] == observation["player_id"]
                    and gap is not None and 0 <= gap <= max_gap
                    and (distance is None or distance <= max_distance))
        if not same:
            current_group = [observation]
            groups.append(current_group)
            latest_group[key] = current_group
        else:
            previous_group.append(observation)
    groups.extend(movement_groups.values())
    for group in groups:
        source_ids = [row["cast_id"] for row in group]
        canonical = source_ids[0]
        repeat_id = f"{map_id}-r{round_num}-ability-group-{canonical.rsplit('-e', 1)[-1]}"
        for index, row in enumerate(group):
            row["repeat_group_id"] = repeat_id
            row["canonical_cast_id"] = canonical
            row["source_event_ids"] = source_ids
            if row["ability_id"] == "high-gear":
                row["event_role"] = "movement_sample"
            else:
                row["event_role"] = "cast_source" if index == 0 else "repeat_observation"


def _round_events(map_id: str, round_num: int, config: dict, *, alignment: list[dict] | None = None):
    row, replay = load_replay(map_id, REPO)
    raw_round = next(r for r in replay["rounds"] if r["roundNum"] == round_num)
    freeze = float(raw_round["freezetimeEndT"])
    round_config = next(r for r in config["rounds"] if r["round_num"] == round_num)
    alignment_rows = round_config["segments"] if alignment is None else alignment
    segments = segments_from(alignment_rows)
    snapshots: dict[str, list[dict]] = {}
    for index, event in enumerate(raw_round.get("events", [])):
        if event.get("type") != "snapshot":
            continue
        action_ms = float(event["t"]) - freeze
        snapshots.setdefault(str(event["actorId"]), []).append({
            "id": f"{map_id}-r{round_num}-snapshot-{index}",
            "action_ms": action_ms,
            "viewVector": event.get("viewVector"),
        })
    observations = []
    for index, event in enumerate(raw_round.get("events", [])):
        if event.get("type") != "ability" or not event.get("ability"):
            continue
        ability_id = str(event["ability"])
        actor = str(event["actorId"])
        action_ms = float(event["t"]) - freeze
        cast_pos = _finite_pair(event.get("pos"))
        segment = next((s for s in segments if s.kind == "live"
                        and s.action_start_ms <= action_ms < s.action_end_ms), None)
        error_ms = segment.error_ms if segment is not None else None
        cast_video, video_window = _video_window(segments, action_ms, error_ms or 0)
        facing = _facing(snapshots, actor, action_ms)
        direction = None
        trajectory = []
        if facing is not None and cast_pos is not None and family(ability_id) in FACING_FAMILIES:
            direction = dict(facing)
            if family(ability_id) in RAY_FAMILIES:
                endpoint = _ray_endpoint(cast_pos, (direction["dx"], direction["dy"]), replay["bounds"])
                if endpoint is not None:
                    trajectory = [{"x": cast_pos[0], "y": cast_pos[1]}, endpoint]
        reason = "RIB ability event cast position; visual impact is not present in replay JSON"
        if direction is not None:
            reason += "; direction is inferred from nearest same-actor snapshot viewVector"
        if cast_video is None:
            reason += "; cast is outside a usable live video segment"
        observations.append({
            "id": f"{map_id}-r{round_num}-ability-{index}",
            "cast_id": f"{map_id}-r{round_num}-e{index}",
            "player_id": actor,
            "agent": replay["agents"].get(actor),
            "ability_id": ability_id,
            "family": family(ability_id),
            "cast_action_ms": action_ms,
            "cast_video_ms": cast_video,
            "cast_video_window_ms": video_window,
            "alignment_error_ms": error_ms if cast_video is not None else None,
            "cast_pos_rib": None if cast_pos is None else {"x": cast_pos[0], "y": cast_pos[1]},
            "direction_rib": direction,
            "trajectory_rib": trajectory,
            "evidence": [] if cast_video is None else [
                {"asset_id": config["video"]["asset_id"], "video_ms": cast_video,
                 "frame_ms": 1000 / float(config["video"]["fps"])}],
            "quality": {"status": "candidate", "method": "inferred", "score": 0.0,
                        "time_error_ms": error_ms if cast_video is not None else None,
                        "spatial_error_percent": None,
                        "reason": reason},
            "provenance": "rib_cast",
            "visual_status": "unobserved",
            "alignment_version": digest(alignment_rows),
            "reason": reason,
        })
    _assign_repeat_groups(observations, map_id, round_num)
    return observations


def _base_without_skills(map_id: str, round_num: int, root: Path):
    from .store import attributed_base, visual_base
    directory = round_dir(map_id, round_num, root)
    automatic = json.loads((directory / "automatic.json").read_text(encoding="utf-8"))
    return attributed_base(visual_base(automatic, directory), directory)


def _visual_overlay(config: dict, base: dict, root: Path) -> dict:
    path = round_dir(base["map_id"], base["round_num"], root) / "skill-visual.json"
    generic = {"status": "not_processed", "by_cast": {}, "fingerprint": None,
               "reason": "No native visual spatial scan artifact"}
    if path.exists():
        from .skill_visual import read_visual_overlay
        generic = read_visual_overlay(base["map_id"], base["round_num"], config, base["alignment"], root=root)
    omen_path = path.with_name("omen-flight.json")
    if not omen_path.exists():
        return generic
    from .omen_flight import read_overlay
    omen = read_overlay(base["map_id"], base["round_num"], config, base, root)
    by_cast = {key: list(rows) for key, rows in generic.get("by_cast", {}).items()}
    for key, rows in omen.get("by_cast", {}).items():
        by_cast.setdefault(key, []).extend(rows)
    stages = {"generic": generic["status"], "omen": omen["status"]}
    processed = "processed" in stages.values()
    return {"status": "processed" if processed else "stale", "by_cast": by_cast,
            "fingerprint": digest({"generic": [generic["status"], generic.get("fingerprint")],
                                   "omen": [omen["status"], omen.get("fingerprint")]}),
            "reason": f"Native visual stages: {stages}"}


def _fingerprint(config: dict, base: dict, root: Path, *, visual: dict | None = None) -> str:
    """Same upstream/material check for resumable writes and quality reports."""
    try:
        source_path = asset_path(config['video']['asset_id'], root)
        source_signature = {"path": str(source_path), "size": source_path.stat().st_size,
                            "mtime_ns": source_path.stat().st_mtime_ns}
    except (FileNotFoundError, ValueError, KeyError):
        source_signature = {}
    visual = _visual_overlay(config, base, root) if visual is None else visual
    return digest({"version": VERSION, "config": config, "source": source_signature,
                   "base_digest": digest(base), "visual": {"status": visual.get("status"),
                                                            "fingerprint": visual.get("fingerprint")}})


def process_round(map_id: str, round_num: int, root: Path = ROOT):
    config = json.loads((root / "configs" / f"{map_id}.json").read_text(encoding="utf-8"))
    directory = round_dir(map_id, round_num, root)
    base = _base_without_skills(map_id, round_num, root)
    visual = _visual_overlay(config, base, root)
    fingerprint = _fingerprint(config, base, root, visual=visual)
    existing = directory / "skills.json"
    if existing.exists():
        old = json.loads(existing.read_text(encoding="utf-8"))
        if old.get("fingerprint") == fingerprint and old.get("base_digest") == digest(base):
            return {"map_id": map_id, "round_num": round_num, "status": "cached", "observations": len(old.get("ability_observations", []))}
    observations = _round_events(map_id, round_num, config, alignment=base["alignment"])
    if visual.get("status") == "processed":
        by_cast = visual.get("by_cast", {})
        known_casts = {row["cast_id"] for row in observations}
        if set(by_cast) - known_casts:
            raise ValueError("Native visual scan references absent RIB source events")
        from .schema import AbilityVisualSpatial
        for row in observations:
            spatial = [AbilityVisualSpatial.model_validate(item) for item in by_cast.get(row["cast_id"], [])]
            if any(item.alignment_version != digest(base["alignment"])
                   or item.map_asset_version != base.get("coordinate_version", "rib-overview-v1") for item in spatial):
                raise ValueError("Native visual geometry refers to a different alignment or coordinate version")
            if spatial:
                row["visual_spatial"] = [item.model_dump(mode="json") for item in spatial]
                row["visual_status"] = "candidate"
    grouped = {}
    for row in observations:
        grouped[row["repeat_group_id"]] = True
    overlay = {"map_id": map_id, "round_num": round_num, "base_digest": digest(base),
               "version": VERSION, "fingerprint": fingerprint,
               "ability_observations": observations,
               "source": {"ability_algorithm": VERSION, "coordinate_space": "rib", "trajectory_semantics": "directional cue only",
                          "ability_visual_fingerprint": visual.get("fingerprint")},
               "coverage": {"ability_events": len(observations), "repeat_groups": len(grouped), "visual_impacts": 0,
                            "target_points": 0, "trajectory_visual_confirmed": 0,
                            "ability_visual_stage": visual.get("status", "not_processed"),
                            "ability_visual_reason": visual.get("reason"),
                            "visual_spatial_candidates": len({item["id"] for row in observations for item in row.get("visual_spatial", [])}),
                            "direction_from_snapshot": sum(bool(o["direction_rib"]) for o in observations),
                            "unknown_reasons": ["RIB replay has no projectile target/impact/path geometry"]}}
    write_skills(map_id, round_num, overlay, root)
    return {"map_id": map_id, "round_num": round_num, "status": "processed", "observations": len(observations),
            "direction_observations": sum(bool(o["direction_rib"]) for o in observations)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="*", default=None)
    parser.add_argument("--rounds", nargs="*", type=int, default=None)
    args = parser.parse_args()
    maps = args.maps or [p.stem.replace(".json", "") for p in (ROOT / "configs").glob("*.json")]
    for map_id in maps:
        # The holdout map is intentionally frozen for independent validation
        # and may have no automatic artifact yet.  Do not turn that expected
        # absence into a failed batch; it remains a source-only review task.
        if not any((ROOT / "maps" / map_id).glob("r*/automatic.json")):
            print(json.dumps({"map_id": map_id, "status": "skipped_no_automatic_artifact"}, ensure_ascii=False), flush=True)
            continue
        config = json.loads((ROOT / "configs" / f"{map_id}.json").read_text(encoding="utf-8"))
        rounds = [r["round_num"] for r in config["rounds"] if not args.rounds or r["round_num"] in args.rounds]
        for round_num in rounds:
            print(json.dumps(process_round(map_id, round_num), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
