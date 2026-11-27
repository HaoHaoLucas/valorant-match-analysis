"""Build human-reviewed player-icon training supplements from RIB snapshots."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random

from . import store
from . import player_icon_rib_review as review
from .alignment import inverse_map_time, map_time, segments_from
from .discovery import read_catalog
from .media import nearest_frame
from .replay import context, load_replay
from .smoke_dataset import read, sha256

VERSION = "rib-snapshot-training-1"
DEFAULT_SOURCE_BATCH = store.ROOT / "trajectory/stage0/2d2f65234768e1b6f05b"
ROOT = review.ROOT / "snapshot-sampled"
DEFAULT_ROUNDS = (2, 13, 17)
MAX_RIB_DELTA_MS = 100.0
MAX_FRAME_DELTA_MS = 50.0
MIN_ANCHOR_GAP_MS = 2000.0
BOX_SIZE_PX = 18.0
# RIB snapshots are normally about one second apart. The spatial limit is above
# the observed 99th-percentile one-second displacement (~678 map units) for 270-m1.
MAX_INTERPOLATION_GAP_MS = 1500.0
MAX_INTERPOLATION_DISTANCE_UNITS = 750.0
INTERPOLATION_LIMITS = {
    "method": "linear_between_bracketing_snapshots",
    "max_bracket_gap_ms": MAX_INTERPOLATION_GAP_MS,
    "max_snapshot_displacement_units": MAX_INTERPOLATION_DISTANCE_UNITS,
    "nearest_snapshot_fallback_ms": MAX_RIB_DELTA_MS,
    "extrapolation": False,
}
SAMPLING_POLICY = "max_live_player_cues_then_min_snapshot_delta_and_span_v3"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _norm_name(value) -> str:
    return " ".join(str(value or "").casefold().split())


def _roster_signature(rows: list[dict]) -> list[tuple]:
    return sorted((str(row.get("player_uid")), str(row.get("team_uid")), _norm_name(row.get("name")),
                   _norm_name(row.get("agent"))) for row in rows)


def _verified_roster_input(video_input: dict, map_id: str) -> dict:
    if video_input.get("roster_verified") is True:
        return {"method": "video_input_verified"}
    receipt = video_input.get("roster_confirmation") or {}
    confirmation_path = Path(receipt.get("confirmation_path", ""))
    source_review_path = Path(receipt.get("source_review_path", ""))
    if not confirmation_path.is_file() or not source_review_path.is_file():
        raise ValueError("Source batch needs a verified roster or intact human confirmation receipt")
    confirmation_hash = _file_sha256(confirmation_path)
    source_review_hash = _file_sha256(source_review_path)
    if confirmation_hash != receipt.get("confirmation_sha256"):
        raise ValueError("Roster confirmation receipt digest changed")
    if source_review_hash != receipt.get("source_review_sha256"):
        raise ValueError("Original human review digest changed")
    confirmation = read(confirmation_path)
    original = read(source_review_path)
    original_input = (original.get("inputs") or {}).get(map_id) or {}
    if (receipt.get("status") != "human_roster_confirmation_received"
            or receipt.get("reviewer_type") != "human"
            or map_id not in receipt.get("applies_to", [])
            or confirmation.get("status") != receipt.get("status")
            or confirmation.get("source_review_sha256") != receipt.get("source_review_sha256")
            or map_id not in confirmation.get("applies_to", [])
            or confirmation.get("video_frame_evidence_added") is not False
            or original.get("reviewer_type") != "human"
            or _roster_signature(video_input.get("roster", []))
            != _roster_signature(original_input.get("roster", []))):
        raise ValueError("Human roster confirmation does not bind this map and roster")
    roster = video_input.get("roster", [])
    if len(roster) != 10 or len({row.get("player_uid") for row in roster}) != 10:
        raise ValueError("Confirmed roster must contain ten unique stable player IDs")
    return {"method": "hashed_human_roster_confirmation", "confirmation_sha256": confirmation_hash,
            "source_review_sha256": source_review_hash}


def _alive_at(ctx: dict, player_id: str, action_ms: float) -> bool | None:
    state = None
    for row in sorted(ctx["life_states"], key=lambda item: item["action_ms"]):
        if row["player_id"] == player_id and row["action_ms"] <= action_ms:
            state = row["alive"]
    return state


def _has_life_transition(ctx: dict, player_id: str, a: float, b: float) -> bool:
    low, high = sorted((a, b))
    return any(row["player_id"] == player_id and low < row["action_ms"] <= high
               for row in ctx["life_states"])


def _position_at_action(ctx: dict, player_id: str, action_ms: float):
    """Interpolate only between close, continuous snapshots; otherwise use a strict nearby sample."""
    rows = sorted((row for row in ctx["positions"] if str(row["player_id"]) == player_id),
                  key=lambda row: row["action_ms"])
    if not rows:
        return None, None, "no_player_snapshots"

    exact = [row for row in rows if abs(float(row["action_ms"]) - action_ms) < 0.001]
    if exact:
        first = exact[0]
        if any(math.dist((row["x"], row["y"]), (first["x"], first["y"])) > 1 for row in exact[1:]):
            return None, None, "ambiguous_equal_time_snapshots"
        row = first
        return row, {"position_method": "snapshot", "source_snapshot_action_ms": [row["action_ms"]],
                     "snapshot_source_deltas_ms": [row["action_ms"] - action_ms]}, None

    before = [row for row in rows if row["action_ms"] < action_ms]
    after = [row for row in rows if row["action_ms"] > action_ms]
    rejection = None
    if before and after:
        left, right = before[-1], after[0]
        gap = float(right["action_ms"]) - float(left["action_ms"])
        if gap > MAX_INTERPOLATION_GAP_MS:
            rejection = "interpolation_gap_too_large"
        elif float(left["valid_until_ms"]) <= action_ms:
            rejection = "interpolation_left_snapshot_expired"
        elif (_alive_at(ctx, player_id, float(left["action_ms"])) is not True
              or _alive_at(ctx, player_id, float(right["action_ms"])) is not True
              or _has_life_transition(ctx, player_id, float(left["action_ms"]), float(right["action_ms"]))):
            rejection = "interpolation_crosses_life_transition"
        else:
            distance = math.dist((left["x"], left["y"]), (right["x"], right["y"]))
            if distance > MAX_INTERPOLATION_DISTANCE_UNITS:
                rejection = "interpolation_displacement_too_large"
            else:
                fraction = (action_ms - float(left["action_ms"])) / gap
                position = {**left, "action_ms": action_ms,
                            "x": float(left["x"]) + fraction * (float(right["x"]) - float(left["x"])),
                            "y": float(left["y"]) + fraction * (float(right["y"]) - float(left["y"]))}
                return position, {"position_method": "linear_interpolation",
                                  "source_snapshot_action_ms": [left["action_ms"], right["action_ms"]],
                                  "snapshot_source_deltas_ms": [left["action_ms"] - action_ms,
                                                                 right["action_ms"] - action_ms],
                                  "interpolation_gap_ms": gap, "interpolation_fraction": fraction,
                                  "interpolation_distance_units": distance}, None

    nearby = [row for row in rows if float(row["valid_until_ms"]) > action_ms
              and abs(float(row["action_ms"]) - action_ms) <= MAX_RIB_DELTA_MS]
    if nearby:
        nearby.sort(key=lambda row: (abs(float(row["action_ms"]) - action_ms), row["action_ms"]))
        row = nearby[0]
        tied = [item for item in nearby
                if abs(abs(float(item["action_ms"]) - action_ms)
                       - abs(float(row["action_ms"]) - action_ms)) < 0.001]
        if any(math.dist((item["x"], item["y"]), (row["x"], row["y"])) > 1 for item in tied[1:]):
            return None, None, "ambiguous_equal_time_snapshots"
        metadata = {"position_method": "nearest_snapshot",
                    "source_snapshot_action_ms": [row["action_ms"]],
                    "snapshot_source_deltas_ms": [row["action_ms"] - action_ms]}
        if rejection:
            metadata["interpolation_rejected_reason"] = rejection
        return row, metadata, None
    return None, None, rejection or "no_bracketing_or_nearby_snapshot"


def snapshot_cues(ctx: dict, action_ms: float, video_action_ms: float,
                  calibration: dict, crop: list[int], width: int, height: int,
                  roster: list[dict], hud_row: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Project per-player interpolated positions or strict nearby RIB snapshots."""
    from .attribution_features import inverse_points
    from src.team_analysis.minimap import rib_to_broadcast_plot

    roster_by_name: dict[str, list[dict]] = defaultdict(list)
    for row in roster:
        roster_by_name[_norm_name(row.get("name"))].append(row)
    hud_life = {}
    for slot in (hud_row or {}).get("slots") or []:
        player_uid = slot.get("player_uid")
        if player_uid:
            hud_life[str(player_uid).removeprefix("rib:")] = (slot.get("video_life") or {}).get("value")

    cues, skipped = [], []
    for player in ctx["players"]:
        pid = str(player["player_id"])
        position, position_meta, position_failure = _position_at_action(ctx, pid, video_action_ms)
        if position is None:
            skipped.append({"player_id": pid, "reason": position_failure})
            continue
        source_snapshot_times = [float(value) for value in position_meta["source_snapshot_action_ms"]]
        if (abs(float(position["action_ms"]) - action_ms) > MAX_RIB_DELTA_MS
                or abs(float(position["action_ms"]) - video_action_ms) > MAX_RIB_DELTA_MS):
            skipped.append({"player_id": pid, "reason": "anchor_video_action_delta_over_100ms"})
            continue
        if any(_alive_at(ctx, pid, snapshot_ms) is not True for snapshot_ms in source_snapshot_times):
            skipped.append({"player_id": pid, "reason": "rib_life_state_not_alive_at_source_snapshot"})
            continue
        if any(_has_life_transition(ctx, pid, snapshot_ms, video_action_ms)
               for snapshot_ms in source_snapshot_times):
            skipped.append({"player_id": pid, "reason": "rib_life_transition_between_snapshot_and_video"})
            continue

        alive_anchor = _alive_at(ctx, pid, action_ms)
        alive_video = _alive_at(ctx, pid, video_action_ms)
        if alive_anchor is not True or alive_video is not True:
            skipped.append({"player_id": pid, "reason": "rib_life_state_not_alive"})
            continue
        if _has_life_transition(ctx, pid, action_ms, video_action_ms):
            skipped.append({"player_id": pid, "reason": "rib_life_transition_between_anchor_and_video"})
            continue
        matched_roster = roster_by_name.get(_norm_name(player.get("name")), [])
        if len(matched_roster) != 1 or not matched_roster[0].get("player_uid"):
            skipped.append({"player_id": pid, "reason": "identity_binding_ambiguous"})
            local = None
        else:
            local = matched_roster[0]
            if local.get("agent") and player.get("agent") and _norm_name(local["agent"]) != _norm_name(player["agent"]):
                skipped.append({"player_id": pid, "reason": "identity_agent_conflict"})
                local = None
        if local and hud_life.get(pid) in ("alive", "dead"):
            rib_value = "alive" if alive_video else "dead"
            if hud_life[pid] != rib_value:
                skipped.append({"player_id": pid, "reason": "video_rib_life_conflict"})
                continue

        plot = rib_to_broadcast_plot(position["x"], position["y"], ctx["geometry"]["bounds"], ctx["map_name"])
        full_x, full_y = inverse_points([plot], calibration)[0]
        px, py = float(full_x) - crop[0], float(full_y) - crop[1]
        if not (0 <= px < width and 0 <= py < height):
            skipped.append({"player_id": pid, "reason": "projected_position_outside_crop"})
            continue
        cues.append({**player, "player_id": pid, "pixel": [px, py], "rib_xy": [position["x"], position["y"]],
                     "snapshot_action_ms": min(source_snapshot_times,
                                                key=lambda value: abs(value - video_action_ms)),
                     "anchor_delta_ms": min(source_snapshot_times,
                                             key=lambda value: abs(value - action_ms)) - action_ms,
                     "snapshot_delta_ms": min(source_snapshot_times,
                                               key=lambda value: abs(value - action_ms)) - action_ms,
                     "video_delta_ms": min(source_snapshot_times,
                                           key=lambda value: abs(value - video_action_ms)) - video_action_ms,
                     "position_action_ms": video_action_ms,
                     "position_time_residual_ms": float(position["action_ms"]) - video_action_ms,
                     **position_meta,
                     "player_uid": local.get("player_uid") if local else None,
                     "local_slot": local.get("player_uid", "").rsplit("p", 1)[-1] if local else None,
                     "identity_status": "candidate" if local else "needs_review",
                     "observed": False})
    return cues, skipped


def _sample_quotas(rounds: tuple[int, ...], count: int) -> dict[int, int]:
    if not rounds or count < 1:
        raise ValueError("At least one round and a positive sample count are required")
    ordered = tuple(sorted(set(rounds)))
    if len(ordered) != len(rounds):
        raise ValueError("Round numbers must be unique")
    quotient, remainder = divmod(count, len(ordered))
    return {number: quotient + (index < remainder) for index, number in enumerate(ordered)}


def _snapshot_anchor_score(ctx: dict, action_ms: float,
                           positions_by_player: dict[str, list[dict]]) -> tuple[int, float, float, float]:
    """Rank anchors by live-player coverage, nearest snapshot gaps, then interpolation span."""
    spans, nearest_deltas, distances = [], [], []
    for player in ctx["players"]:
        player_id = str(player["player_id"])
        if _alive_at(ctx, player_id, action_ms) is not True:
            continue
        player_ctx = {**ctx, "positions": positions_by_player.get(player_id, [])}
        position, metadata, _ = _position_at_action(player_ctx, player_id, action_ms)
        if position is None:
            continue
        source_times = [float(value) for value in metadata["source_snapshot_action_ms"]]
        nearest_deltas.append(min(abs(value - action_ms) for value in source_times))
        spans.append(float(metadata.get("interpolation_gap_ms", 0.0)))
        distances.append(float(metadata.get("interpolation_distance_units", 0.0)))
    return (-len(spans), sum(nearest_deltas), sum(spans), sum(distances))


def _in_intervals(video_ms: float, intervals: list[dict]) -> bool:
    return any(float(row["start_ms"]) <= video_ms < float(row["end_ms"])
               for row in intervals if row.get("start_ms") is not None and row.get("end_ms") is not None)


def _hud_life_row(rows: list[dict], video_ms: float, max_delta_ms: float = 250.0):
    near = [row for row in rows if row.get("phase") == "live"
            and abs(float(row["video_ms"]) - video_ms) <= max_delta_ms]
    return min(near, key=lambda row: abs(float(row["video_ms"]) - video_ms)) if near else None


def _protected_windows(map_id: str, round_num: int) -> tuple[bool, list[dict]]:
    """Read sealed avatar-evaluation intervals; challenge-train clips are not sealed."""
    path = store.ROOT / "yolo/circle-trial/windows.json"
    manifest = read(path, {"windows": []}) or {"windows": []}
    windows, whole_round = [], False
    for row in manifest.get("windows", []):
        if row.get("map_id") != map_id or int(row.get("round_num", -1)) != round_num:
            continue
        segments = row.get("segments") or []
        for segment in segments:
            windows.append({"start_ms": segment["video_start_ms"],
                            "end_ms": segment["video_end_ms"]})
        if not segments and row.get("start_ms") is not None and row.get("end_ms") is not None:
            windows.append({"start_ms": row["start_ms"], "end_ms": row["end_ms"]})
        elif not segments:
            whole_round = True
    return whole_round, windows


def _percentile(values: list[float], fraction: float):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high-position) + ordered[high] * (position-low)


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(source_batch: Path = DEFAULT_SOURCE_BATCH, *, map_id: str = "270-m1",
            rounds=DEFAULT_ROUNDS, count: int = 40, seed: int = 42,
            root: Path | None = None, hud_analysis: Path | None = None) -> dict:
    source_batch = Path(source_batch).resolve()
    manifest_path = source_batch / "run-manifest.json"
    source_manifest = read(manifest_path)
    if not source_manifest or source_manifest.get("version") != "trajectory-stage0-5":
        raise ValueError("A trajectory-stage0-5 source batch is required")
    source = next((row for row in source_manifest["sources"] if row.get("map_id") == map_id), None)
    if not source or source.get("split") != "train":
        raise ValueError("Requested map must be an admitted training source")
    input_path = source_batch / "inputs" / f"{map_id}.json"
    video_input = read(input_path)
    if (not video_input or video_input.get("mode") != "video_only"
            or video_input.get("asset_id") != source.get("asset_id")):
        raise ValueError("Source batch needs a video-only input bound to this video")
    roster_receipt = _verified_roster_input(video_input, map_id)
    round_records = {int(row["round_num"]): row for row in source.get("rounds", [])}
    round_numbers = tuple(int(value) for value in rounds)
    quotas = _sample_quotas(round_numbers, count)
    if any(number not in round_records for number in round_numbers):
        raise ValueError("Requested round is outside the frozen source batch")

    video_path = Path(source["media_path"]).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    registered_video = store.asset_path(source["asset_id"]).resolve()
    if registered_video != video_path:
        raise ValueError("Source video path does not match the frozen asset registry")
    video_sha = _file_sha256(video_path)
    if video_path.stat().st_size <= 0:
        raise ValueError("Empty source video")
    catalog, replay = load_replay(map_id)
    replay_path = (Path(__file__).resolve().parents[2] / "exports/vct_2026" / catalog["rel_path"]).resolve()
    replay_sha = sha256(replay_path)
    sealed_windows_path = store.ROOT / "yolo/circle-trial/windows.json"
    sealed_windows_sha = _file_sha256(sealed_windows_path) if sealed_windows_path.is_file() else None
    if replay["map"] != video_input["map_name"]:
        raise ValueError("RIB map and video input map differ")
    if source.get("registration_candidate", {}).get("status") not in ("candidate", "reviewed", "independently_checked"):
        raise ValueError("No usable frozen spatial registration")

    from . import trajectory_assisted as assisted
    analysis = assisted._find_hud_analysis(source_batch, hud_analysis)
    hud = assisted._Context(source_batch, analysis)
    selection = read(source_batch / "selection.json", {"rows": []})
    source_roster = video_input["roster"]
    roi = source["roi_px"]
    _, _, width, height = roi
    calibration = source["registration_candidate"]
    all_rows, retained_pixels, retained_pts = [], set(), set()
    rejection_counts: Counter[str] = Counter()
    per_round_counts = {}
    effective_alignment_sources = {}
    rib_config_sha256 = {}

    for round_num, quota in quotas.items():
        raw = hud.raw(map_id, round_num)
        round_hud = hud.round(map_id, round_num)
        alignment_rows = (round_hud.get("alignment") or {}).get("segments") or []
        if not alignment_rows:
            rib_payload, _ = store.load(map_id, round_num)
            if (rib_payload and (rib_payload.get("source") or {}).get("asset_id") == source["asset_id"]
                    and rib_payload.get("alignment")):
                alignment_rows = rib_payload["alignment"]
                effective_alignment_sources[str(round_num)] = "rib_config:" + ",".join(
                    sorted({row.get("alignment_source", "unknown") for row in alignment_rows}))
                config_path = store.ROOT / "configs" / f"{map_id}.json"
                if config_path.is_file():
                    rib_config_sha256[str(round_num)] = sha256(config_path)
            else:
                effective_alignment_sources[str(round_num)] = "unavailable"
        else:
            effective_alignment_sources[str(round_num)] = (round_hud.get("alignment") or {}).get("status", "candidate")
        segments = segments_from(alignment_rows)
        if not segments:
            per_round_counts[str(round_num)] = {"requested": quota, "selected": 0, "shortfall": quota}
            rejection_counts["no_alignment_segments"] += 1
            continue
        replay_round = next(row for row in replay["rounds"] if int(row["roundNum"]) == round_num)
        freeze_ms = float(replay_round["freezetimeEndT"])
        anchors = sorted({float(event["t"]) - freeze_ms for event in replay_round.get("events", [])
                          if event.get("type") == "snapshot" and event.get("pos") is not None
                          and event.get("actorId") is not None})
        rng = random.Random(f"{seed}:{map_id}:r{round_num}")
        rng.shuffle(anchors)

        old_frames = [row for row in selection.get("rows", [])
                      if row.get("map_id") == map_id and int(row.get("round_num", -1)) == round_num
                      and row.get("kind") == "frame"]
        blind_times = [float(row["video_ms"]) for row in old_frames if row.get("review_group") == "blind"]
        existing_pts = [float(row["video_ms"]) for row in old_frames]
        sealed_round, protected = _protected_windows(map_id, round_num)
        source_round = next(row for row in video_input["rounds"] if int(row["round_num"]) == round_num)
        if source_round.get("verified") is not True:
            raise ValueError(f"R{round_num}: source video boundaries are not human verified")
        invalid_intervals = (source_round.get("invalid_views") or []) + (source_round.get("registration_interruptions") or [])
        _, replay_data = load_replay(map_id)
        rib_ctx = context(map_id, round_num)
        positions_by_player: dict[str, list[dict]] = defaultdict(list)
        for position in rib_ctx["positions"]:
            positions_by_player[str(position["player_id"])].append(position)
        anchors.sort(key=lambda value: _snapshot_anchor_score(rib_ctx, value, positions_by_player))
        picked_actions, accepted = [], []
        round_rejections: Counter[str] = Counter()

        for anchor_ms in anchors:
            if len(accepted) >= quota:
                break
            if sealed_round:
                round_rejections["sealed_evaluation_round"] += 1
                continue
            if any(abs(anchor_ms - prior) < MIN_ANCHOR_GAP_MS for prior in picked_actions):
                round_rejections["anchor_too_close"] += 1
                continue
            inverse = inverse_map_time(segments, anchor_ms)
            if inverse is None:
                round_rejections["unmapped_or_ambiguous_action_time"] += 1
                continue
            target_video_ms, alignment_error_ms = inverse
            if not float(source_round["video_start_ms"]) <= target_video_ms < float(source_round["video_end_ms"]):
                round_rejections["outside_human_verified_round"] += 1
                continue
            if _in_intervals(target_video_ms, protected):
                round_rejections["reserved_review_window"] += 1
                continue
            if _in_intervals(target_video_ms, invalid_intervals):
                round_rejections["invalid_view_or_registration"] += 1
                continue
            if any(abs(target_video_ms - blind) < 1000 for blind in blind_times):
                round_rejections["near_blind_reference"] += 1
                continue

            segment = next((row for row in alignment_rows if row.get("kind") == "live"
                            and float(row["video_start_ms"]) <= target_video_ms < float(row["video_end_ms"])
                            and float(row["action_start_ms"]) <= anchor_ms < float(row["action_end_ms"])), None)
            if segment is None:
                round_rejections["inverse_segment_unresolved"] += 1
                continue
            bounds = (float(segment["video_start_ms"]), float(segment["video_end_ms"]))
            decoded = nearest_frame(video_path, target_video_ms, *bounds, MAX_FRAME_DELTA_MS)
            if decoded is None:
                round_rejections["no_frame_within_50ms"] += 1
                continue
            video_ms, full_frame = decoded
            if not float(source_round["video_start_ms"]) <= video_ms < float(source_round["video_end_ms"]):
                round_rejections["decoded_frame_outside_human_verified_round"] += 1
                continue
            if any(abs(video_ms - pts) <= 0.001 for pts in existing_pts):
                round_rejections["duplicate_parent_pts"] += 1
                continue
            if any(abs(video_ms - pts) <= 0.001 for pts in retained_pts):
                round_rejections["duplicate_selected_pts"] += 1
                continue
            mapped_actual = map_time(segments, video_ms)
            if mapped_actual is None:
                round_rejections["actual_frame_not_live"] += 1
                continue
            mapped_video = {"action_ms": mapped_actual[0], "error_ms": mapped_actual[1]}
            if abs(mapped_video["action_ms"] - anchor_ms) > MAX_RIB_DELTA_MS:
                round_rejections["alignment_residual_over_100ms"] += 1
                continue
            crop = full_frame[roi[1]:roi[1]+height, roi[0]:roi[0]+width]
            if crop.shape[:2] != (height, width):
                round_rejections["invalid_crop"] += 1
                continue

            life_row = assisted._nearest_frame(hud.timelines.get(f"{map_id}-r{round_num:03d}", []), video_ms)[0]
            cues, player_skips = snapshot_cues(rib_ctx, anchor_ms, mapped_video["action_ms"],
                                               calibration, roi, width, height, source_roster, life_row)
            if not cues:
                round_rejections["no_valid_player_cues"] += 1
                for row in player_skips:
                    rejection_counts[f"player:{row['reason']}"] += 1
                continue

            import cv2
            ok, encoded = cv2.imencode(".png", crop)
            if not ok:
                round_rejections["image_encode_failed"] += 1
                continue
            payload = encoded.tobytes()
            image_sha = hashlib.sha256(payload).hexdigest()
            if image_sha in retained_pixels:
                round_rejections["duplicate_pixels"] += 1
                continue
            item_id = f"{map_id}-r{round_num:03d}-s{len(accepted)+1:02d}"
            annotations = review.rib_proposals(cues, width, height, BOX_SIZE_PX)
            cue_by_id = {row["player_id"]: row for row in cues}
            for annotation in annotations:
                cue = cue_by_id[annotation["rib_player_id"]]
                annotation.update(identity_candidates=[{
                    "player_id": cue["player_id"], "distance_px": 0.0,
                    "snapshot_delta_ms": cue["anchor_delta_ms"],
                    "player_uid": cue["player_uid"],
                    "position_method": cue["position_method"],
                    "interpolation_gap_ms": cue.get("interpolation_gap_ms"),
                    "interpolation_distance_units": cue.get("interpolation_distance_units"),
                    "snapshot_source_deltas_ms": cue["snapshot_source_deltas_ms"],
                }], proposed_player_uid=cue["player_uid"],
                    proposed_local_slot=cue["local_slot"], identity_prefill_pending=True,
                    prefill_conflict=cue["identity_status"] != "candidate")
            all_players = []
            rib_ids = {row["player_id"] for row in cues}
            for player in rib_ctx["players"]:
                roster_matches = [row for row in source_roster
                                  if _norm_name(row.get("name")) == _norm_name(player.get("name"))]
                all_players.append({**player,
                                    "player_uid": roster_matches[0].get("player_uid") if len(roster_matches) == 1 else None,
                                    "local_slot": roster_matches[0].get("player_uid", "").rsplit("p", 1)[-1]
                                    if len(roster_matches) == 1 else None})
            image_path = f"images/{item_id}.png"
            row = {"id": item_id, "map_id": map_id, "round_num": round_num, "split": "train",
                   "series_id": str(source["series_id"]), "source_video_id": source["source_video_id"],
                   "asset_id": source["asset_id"], "image_path": image_path, "image_sha256": image_sha,
                   "width": width, "height": height, "roi_px": roi, "crop": roi,
                   "video_ms": video_ms, "snapshot_action_ms": anchor_ms,
                   "target_video_ms": target_video_ms,
                   "frame_delta_ms": video_ms - target_video_ms,
                   "alignment_residual_ms": mapped_video["action_ms"] - anchor_ms,
                   "alignment_error_ms": alignment_error_ms,
                   "snapshot_cues": cues, "players": all_players, "rib_cues": cues,
                   "snapshot_skips": player_skips, "action_ms": mapped_video["action_ms"],
                   "source_covered": True, "calibration_status": calibration.get("status"),
                   "registration_candidate_sha256": store.digest(calibration),
                   "annotations": annotations,
                   "initial_status": "positive" if annotations else "uncertain",
                   "initial_note": "", "base_revision": None,
                   "clip_path": str(video_path),
                   "clip": {"source_start_s": 0.0, "anchor_s": video_ms / 1000,
                            "frame_times": [], "source_frame_times": [], "preview_only": False},
                   "prefill_conflicts": [skip for skip in player_skips if skip["reason"] in {
                       "ambiguous_equal_time_snapshots", "rib_life_transition_between_anchor_and_video",
                       "rib_life_state_not_alive_at_source_snapshot",
                       "rib_life_transition_between_snapshot_and_video",
                       "interpolation_crosses_life_transition",
                       "identity_binding_ambiguous", "identity_agent_conflict",
                       "video_rib_life_conflict", "projected_position_outside_crop"}],
                   "review_hint": "RIB 位置可能来自前后快照线性插值，仅为待核验候选。逐框确认身份，检查整张图并补漏、删错；来源冲突或身份不明时留空。"}
            row["image_path"] = image_path
            accepted.append((row, payload))
            retained_pixels.add(image_sha)
            retained_pts.add(video_ms)
            picked_actions.append(anchor_ms)
            round_rejections["selected"] += 1

        per_round_counts[str(round_num)] = {"requested": quota, "selected": len(accepted),
                                            "shortfall": max(0, quota - len(accepted)),
                                            "rejected": dict(sorted(round_rejections.items()))}
        all_rows.extend(row for row, _ in accepted)
        for row, payload in accepted:
            row["_encoded_png"] = payload

    run_inputs = {"source_batch_manifest_sha256": sha256(manifest_path),
                  "source_selection_sha256": sha256(source_batch / "selection.json"),
                  "source_input_sha256": sha256(input_path), "roster_receipt": roster_receipt,
                  "video_sha256": video_sha,
                  "rib_replay_sha256": replay_sha,
                  "hud_analysis_manifest_sha256": sha256(analysis["manifest_path"]),
                  "sealed_windows_sha256": sealed_windows_sha, "hud_round_sha256": {},
                  "rib_config_sha256": rib_config_sha256,
                  "alignment_sources": effective_alignment_sources,
                  "registration_sha256": store.digest(calibration)}
    # The analysis input files are content addressed by the HUD manifest. Keep per-round
    # analysis digests in the sample records and aggregate below.
    run_inputs["hud_round_sha256"] = {
        f"r{number:03d}": _file_sha256(analysis["rounds"][f"{map_id}-r{number:03d}"])
        for number in round_numbers}
    plan = {"version": VERSION, "source_batch": str(source_batch), "map_id": map_id,
            "rounds": list(round_numbers), "quotas": {str(k): v for k, v in quotas.items()},
            "seed": seed, "min_anchor_gap_ms": MIN_ANCHOR_GAP_MS,
            "max_rib_delta_ms": MAX_RIB_DELTA_MS, "max_frame_delta_ms": MAX_FRAME_DELTA_MS,
            "max_interpolation_gap_ms": MAX_INTERPOLATION_GAP_MS,
            "max_interpolation_distance_units": MAX_INTERPOLATION_DISTANCE_UNITS,
            "interpolation_limits": INTERPOLATION_LIMITS,
            "box_size_px": BOX_SIZE_PX, "sampling_policy": SAMPLING_POLICY, "inputs": run_inputs,
            "samples": [{k: v for k, v in row.items() if k not in ("_encoded_png", "image_path", "clip_path")}
                        for row in all_rows]}
    batch_id = store.digest(plan)[:20]
    batch_root = Path(root or ROOT / batch_id).resolve()
    if batch_root.name != batch_id and root is None:
        raise AssertionError("Unreachable batch digest mismatch")
    selection = {"version": VERSION, "batch_id": batch_id, "plan_sha256": store.digest(plan),
                 "source_batch": str(source_batch), "map_id": map_id, "split": "train",
                 "rounds": list(round_numbers), "quotas": plan["quotas"], "seed": seed,
                 "sampling_policy": SAMPLING_POLICY,
                 "interpolation_limits": INTERPOLATION_LIMITS,
                 "inputs": run_inputs, "rows": []}
    for row in all_rows:
        clean = {k: v for k, v in row.items() if k != "_encoded_png"}
        clean["image_path"] = str(batch_root / row["image_path"])
        clean["clip_path"] = row["clip_path"]
        selection["rows"].append(clean)
    selection_path = batch_root / "selection.json"
    old = read(selection_path)
    if old and old != selection:
        raise ValueError("Frozen input batch changed; use the digest-derived batch root")
    batch_root.mkdir(parents=True, exist_ok=True)
    for row in all_rows:
        destination = batch_root / row["image_path"]
        payload = row.pop("_encoded_png")
        if destination.exists() and sha256(destination) != row["image_sha256"]:
            raise ValueError("Cached sampled frame changed")
        if not destination.exists():
            _atomic_bytes(destination, payload)
    store.atomic_json(selection_path, selection)
    store.atomic_json(batch_root / "run-manifest.json", plan)
    proposals = {"version": VERSION, "initial_box_source": "rib_snapshot",
                 "box_size_px": BOX_SIZE_PX, "interpolation_policy": INTERPOLATION_LIMITS,
                 "rows": selection["rows"]}
    store.atomic_json(batch_root / "proposals.json", proposals)
    page_summary = pages(batch_root)
    snapshot_video_deltas = [cue["video_delta_ms"] for row in all_rows for cue in row["snapshot_cues"]]
    snapshot_anchor_deltas = [abs(cue["anchor_delta_ms"]) for row in all_rows for cue in row["snapshot_cues"]]
    interpolation_cues = [cue for row in all_rows for cue in row["snapshot_cues"]
                          if cue["position_method"] == "linear_interpolation"]
    direct_cues = [cue for row in all_rows for cue in row["snapshot_cues"]
                   if cue["position_method"] != "linear_interpolation"]
    skipped_interpolation = Counter(skip["reason"] for row in all_rows for skip in row["snapshot_skips"]
                                    if str(skip.get("reason", "")).startswith("interpolation_"))
    fallback_interpolation = Counter(cue["interpolation_rejected_reason"] for row in all_rows
                                     for cue in row["snapshot_cues"]
                                     if cue.get("interpolation_rejected_reason"))
    report_data = {"version": VERSION, "batch_id": batch_id, "requested": count,
                   "selected": len(all_rows), "shortfall": max(0, count-len(all_rows)),
                   "sampling_policy": SAMPLING_POLICY,
                   "interpolation_limits": INTERPOLATION_LIMITS,
                   "per_round": per_round_counts, "rejected_players": dict(sorted(rejection_counts.items())),
                   "frame_delta_ms": [row["frame_delta_ms"] for row in all_rows],
                   "alignment_residual_ms": [row["alignment_residual_ms"] for row in all_rows],
                   "snapshot_delta_ms": [cue["anchor_delta_ms"] for row in all_rows for cue in row["snapshot_cues"]],
                   "snapshot_video_delta_ms": snapshot_video_deltas,
                   "nearest_source_snapshot_to_video_delta_ms": snapshot_video_deltas,
                   "candidate_cues_by_frame": {row["id"]: len(row["snapshot_cues"]) for row in all_rows},
                   "position_methods": {"linear_interpolation": len(interpolation_cues),
                                        "nearest_or_exact_snapshot": len(direct_cues)},
                   "interpolation_gap_ms": [cue["interpolation_gap_ms"] for cue in interpolation_cues],
                   "interpolation_distance_units": [cue["interpolation_distance_units"]
                                                     for cue in interpolation_cues],
                   "position_time_residual_ms": [cue["position_time_residual_ms"]
                                                  for row in all_rows for cue in row["snapshot_cues"]],
                   "interpolation_rejected_players": dict(sorted(skipped_interpolation.items())),
                   "interpolation_rejected_but_nearby_snapshot_used": dict(sorted(fallback_interpolation.items())),
                   "frame_delta_ms_p50": _percentile([abs(row["frame_delta_ms"]) for row in all_rows], .5),
                   "frame_delta_ms_p95": _percentile([abs(row["frame_delta_ms"]) for row in all_rows], .95),
                   "snapshot_anchor_delta_abs_ms_p50": _percentile(snapshot_anchor_deltas, .5),
                   "snapshot_anchor_delta_abs_ms_p95": _percentile(snapshot_anchor_deltas, .95),
                   "snapshot_video_delta_abs_ms_p50": _percentile([abs(value) for value in snapshot_video_deltas], .5),
                   "snapshot_video_delta_abs_ms_p95": _percentile([abs(value) for value in snapshot_video_deltas], .95),
                   "nearest_source_snapshot_to_video_delta_abs_ms_p50": _percentile(
                       [abs(value) for value in snapshot_video_deltas], .5),
                   "nearest_source_snapshot_to_video_delta_abs_ms_p95": _percentile(
                       [abs(value) for value in snapshot_video_deltas], .95),
                   "position_time_residual_abs_ms_p95": _percentile([
                       abs(cue["position_time_residual_ms"]) for row in all_rows for cue in row["snapshot_cues"]], .95),
                   "interpolation_gap_ms_p95": _percentile([cue["interpolation_gap_ms"] for cue in interpolation_cues], .95),
                   "interpolation_distance_units_p95": _percentile([
                       cue["interpolation_distance_units"] for cue in interpolation_cues], .95),
                   "alignment_residual_ms_p50": _percentile([abs(row["alignment_residual_ms"]) for row in all_rows], .5),
                   "alignment_residual_ms_p95": _percentile([abs(row["alignment_residual_ms"]) for row in all_rows], .95),
                   "pages": page_summary, "manual_metrics": None}
    store.atomic_json(batch_root / "report.json", report_data)
    return {"root": str(batch_root), "batch_id": batch_id, "selected": len(all_rows),
            "shortfall": report_data["shortfall"], "per_round": per_round_counts,
            "report": report_data}


def pages(root: Path) -> dict:
    root = Path(root)
    # Assistance is an additive sidecar, not part of the frozen RIB source packet.
    if not (root/'visual-assistance.json').exists():
        from .player_icon_refinement import prepare as prepare_assistance
        prepare_assistance(root)
    return review.write_pages(root)


def import_reviews(path: Path, root: Path) -> dict:
    return review.import_review(Path(path), Path(root))


def freeze(root: Path) -> dict:
    """Export reviewed training labels only; this supplement has no validation split."""
    import shutil
    root = Path(root)
    data = read(root / "proposals.json")
    if data.get("version") != VERSION:
        raise ValueError("Not a RIB snapshot training batch")
    selected = []
    review_path = root / "train-human-reviews.json"
    reviews = (read(review_path, {"rows": {}}) or {}).get("rows", {})
    for source in data["rows"]:
        record = reviews.get(source["id"])
        if not record or record["status"] not in ("confirmed", "negative"):
            continue
        review.validate_record(record, source, "train")
        if sha256(Path(source["image_path"])) != source["image_sha256"]:
            raise ValueError("Source pixels changed after review")
        selected.append({"source": source, "review": record})
    if not selected:
        raise ValueError("No complete human-reviewed training frames")
    manifest = {"version": VERSION, "classes": ["player_icon"], "split": "train_only",
                "selection_sha256": sha256(root / "selection.json"), "rows": selected}
    destination = root / "snapshots" / store.digest(manifest)[:20]
    already_frozen = (destination / "manifest.json").is_file()
    if already_frozen and read(destination / "manifest.json") != manifest:
        raise ValueError("Training snapshot conflict")
    for item in selected:
        source, record = item["source"], item["review"]
        image = destination / "images/train" / f"{source['id']}.png"
        label = destination / "labels/train" / f"{source['id']}.txt"
        lines = []
        for annotation in record["annotations"]:
            x1, y1, x2, y2 = annotation["box"]
            width, height = source["width"], source["height"]
            lines.append(f"0 {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} "
                         f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
        if already_frozen:
            if sha256(image) != source["image_sha256"] or label.read_text(encoding="utf-8") != "\n".join(lines):
                raise ValueError("Frozen training artifact changed")
        else:
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source["image_path"], image)
            label.write_text("\n".join(lines), encoding="utf-8")
    if not already_frozen:
        (destination / "data.yaml").write_text(
            f"path: {destination.resolve().as_posix()}\ntrain: images/train\nnames: [player_icon]\n",
            encoding="utf-8")
        store.atomic_json(destination / "manifest.json", manifest)
    return {"snapshot": str(destination.resolve()), "frames": len(selected), "splits": {"train": len(selected)}}


def _metrics(root: Path) -> dict:
    from .player_icon_refinement import annotation_id
    data = read(root / "proposals.json")
    human = (read(root / "train-human-reviews.json", {"rows": {}}) or {}).get("rows", {})
    movements, candidate_count, deleted, added, durations = [], 0, 0, 0, []
    reviewed_frames = 0
    final_box_count = 0
    unresolved_legacy_frames = 0
    active_durations = []
    rib_movements = []
    for source in data["rows"]:
        record = human.get(source["id"])
        if not record or record.get("status") not in ("confirmed", "negative"):
            continue
        reviewed_frames += 1
        initial = source["annotations"]
        final = record["annotations"]
        candidate_count += len(initial)
        final_box_count += len(final)
        before_by_id = {annotation_id(source, a, i): a for i, a in enumerate(initial)}
        # Old drafts have no stable object IDs. Do not turn a delete+add into a move.
        ids = [a.get('annotation_id') for a in final]
        if any(not value for value in ids) or len(set(ids)) != len(ids):
            unresolved_legacy_frames += 1
        else:
            after_by_id = {a['annotation_id']: a for a in final}
            deleted += len(before_by_id.keys() - after_by_id.keys())
            added += len(after_by_id.keys() - before_by_id.keys())
            for key in before_by_id.keys() & after_by_id.keys():
                before, after = before_by_id[key], after_by_id[key]
                def center(box):
                    return ((box[0]+box[2])/2, (box[1]+box[3])/2)
                rib_movements.append(math.dist(center(before['box']), center(after['box'])))
                baseline = before['box']
                refinement = after.get('visual_refinement') or {}
                if refinement.get('applied') and refinement.get('source_sha256'):
                    digest = refinement['source_sha256']
                    # Use the saved proposal, never a client-supplied baseline coordinate.
                    if len(digest) == 64 and all(c in '0123456789abcdef' for c in digest):
                        assistance = read(root/'visual-assistance'/f'{digest}.json', {})
                        candidates = assistance.get('rows', {}).get(source['id'], {}).get('annotations', [])
                        match = next((a for a in candidates if a['annotation_id'] == key), None)
                        if match and match['original_box'] == before['box'] and match['status'] == 'adjusted':
                            baseline = match['box']
                movements.append(math.dist(center(baseline), center(after['box'])))
        if record.get("review_duration_ms") is not None:
            durations.append(record["review_duration_ms"])
            if record.get('review_duration_method') == 'active_visible_v1':
                active_durations.append(record['review_duration_ms'])
    measured = reviewed_frames > 0 and unresolved_legacy_frames == 0
    return {"reviewed_frames": reviewed_frames, "candidate_boxes": candidate_count,
            "removed_boxes": deleted if measured else None,
            "removed_rate": deleted/candidate_count if measured and candidate_count else None,
            "added_boxes": added if measured else None,
            "added_rate": added/final_box_count if measured and final_box_count else None,
            "unresolved_legacy_frames": unresolved_legacy_frames,
            "matching_method": "stable_annotation_ids_no_inferred_pairs",
            "box_center_movement_px": movements,
            "rib_to_final_center_movement_px": rib_movements,
            "active_review_duration_ms": active_durations or None,
            "review_duration_ms": durations or None}


def report(root: Path) -> dict:
    root = Path(root)
    base = read(root / "report.json", {})
    base["manual_metrics"] = _metrics(root)
    store.atomic_json(root / "report.json", base)
    return base


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--source-batch", type=Path, default=DEFAULT_SOURCE_BATCH)
    prepare_parser.add_argument("--map-id", default="270-m1")
    prepare_parser.add_argument("--rounds", type=int, nargs="+", default=list(DEFAULT_ROUNDS))
    prepare_parser.add_argument("--count", type=int, default=40)
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.add_argument("--root", type=Path)
    prepare_parser.add_argument("--hud-analysis", type=Path)
    for name in ("pages", "freeze", "report"):
        subparsers.add_parser(name).add_argument("--root", type=Path, required=True)
    import_parser = subparsers.add_parser("import")
    import_parser.add_argument("review_json", type=Path)
    import_parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.source_batch, map_id=args.map_id, rounds=args.rounds,
                         count=args.count, seed=args.seed, root=args.root,
                         hud_analysis=args.hud_analysis)
    elif args.command == "pages":
        result = pages(args.root)
    elif args.command == "import":
        result = import_reviews(args.review_json, args.root)
    elif args.command == "freeze":
        result = freeze(args.root)
    else:
        result = report(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
