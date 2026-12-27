"""Offline identity supervision on a single aligned native minimap frame.

Geometry describes nearby *snapshots*. A visible identity needs separate
evidence. Never turn an unassigned crop or a missing player into background.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import re

from .agent_names import agent_key
from .alignment import valid_minimap_frame
from .trajectory_clock import MAX_FRAME_ERROR_MS
from .trajectory_compact_identity import native_square_crop
from .trajectory_round_team_mapping import mapped_detail


def independent_team_colors(observation, report):
    """Use the existing round-local HUD policy, excluding minimap predictions."""
    if report.get("reference_labels_read") is not False or not valid_minimap_frame(observation):
        return {}, None
    pts = observation["video_ms"]
    intervals = [row for row in report["intervals"] if row["start_ms"] <= pts <= row["end_ms"]]
    if len(intervals) != 1 or intervals[0]["round_uid"] != observation["round_uid"]:
        return {}, None
    bindings = mapped_detail(observation, {}, report)["team_bindings"]
    if set(bindings) != {"red", "teal"}:
        return {}, None
    methods = {entry.get("method") for entry in bindings.values()}
    if len(methods) != 1 or not methods <= {
        "offline_round_named_hud", "single_side_named_hud_continuation", "named_killfeed", "sidebar_ocr"
    }:
        return {}, None
    colors = {entry.get("team_uid"): color for color, entry in bindings.items()}
    return (colors, methods.pop()) if len(colors) == 2 and all(colors) else ({}, None)


def _xy(row):
    point = row["x"], row["y"]
    if not all(math.isfinite(v) for v in point):
        raise ValueError("Non-finite center")
    return point


def _unique(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows) or not all(result):
        raise ValueError(f"Unique non-empty {key} required")
    return result


def _hero(value):
    return agent_key(value.casefold()) if isinstance(value, str) and value.strip() else None


def _rib_pid(row):
    """Accept explicit RIB identifiers or the canonical map-scoped player UID."""
    ids = {str(row[key]) for key in ("pid", "rib_player_id") if row.get(key) is not None}
    match = re.fullmatch(r"\d+-m\d+-(\d+)", row["player_uid"])
    if match:
        ids.add(match[1])
    if len(ids) != 1 or not all(ids):
        raise ValueError("Missing or conflicting roster RIB player ID")
    return ids.pop()


def _check_snapshots(frame, events, roster):
    t = frame["t"]
    if not math.isfinite(t):
        raise ValueError("Finite RIB timestamp required")
    people = _unique(frame["players"], "player_uid")
    bindings = {_rib_pid(row): uid for uid, row in roster.items()}
    if len(bindings) != len(roster):
        raise ValueError("Duplicate RIB player ID in roster")
    supplied = set()
    for uid, player in people.items():
        index = player["event_index"]
        if type(index) is not int or not 0 <= index < len(events):
            raise ValueError("Invalid RIB event index")
        event = events[index]
        if (event["type"] != "snapshot" or event["t"] != t
                or str(event["actorId"]) != str(player["pid"]) or event["pos"] != player["pos"]):
            raise ValueError("Snapshot must match the original RIB event exactly")
        _xy(event["pos"])
        _xy(player)
        if (bindings.get(str(player["pid"])) != uid or player["team"] != roster[uid]["team_uid"]
                or not _hero(player["agent"]) or _hero(player["agent"]) != _hero(roster[uid]["agent"])):
            raise ValueError("Snapshot identity conflicts with the roster")
        supplied.add((str(player["pid"]), _xy(player["pos"])))
    # A new actor or a conflicting second snapshot prevents an apparently
    # isolated player from receiving a label, even if the caller marked it complete.
    observed = {(str(e["actorId"]), _xy(e["pos"])) for e in events
                if e["type"] == "snapshot" and e["t"] == t}
    return people, observed == supplied


def _quality(frame):
    bracket = frame.get("bracket_ms")
    target, pts = frame.get("target_ms"), frame.get("pts")
    if (not bracket or len(bracket) != 2 or
            any(v is None or not math.isfinite(v) for v in (*bracket, target, pts))):
        return "missing_native_bracket"
    left, right = bracket
    # FrameIndex resolves an exact tie to the later decoded time.
    if (left >= right or not left <= target <= right
            or pts != (left if target - left < right - target else right)):
        return "invalid_nearest_pts"
    if abs(pts - target) > MAX_FRAME_ERROR_MS or right - left > 2 * MAX_FRAME_ERROR_MS:
        return "native_frame_gap"
    if not valid_minimap_frame(frame):
        return "invalid_view"
    if frame["strict"] is not True:
        return "outside_anchors"
    if (frame["complete"] is not True or frame.get("unknown_life") or frame.get("missing_alive")
            or frame.get("excluded_snapshot_pids") or any(p["alive"] is not True for p in frame["players"])
            or set(frame["alive"]) != {p["pid"] for p in frame["players"]}):
        return "uncertain_life"


def _neighbors(p, people, diameter):
    x, y = _xy(p)
    peers = sorted(
        (math.dist((x, y), _xy(q)), uid) for uid, q in people.items() if uid != p["player_uid"]
    )
    nearby = []
    for distance, uid in peers:
        if distance >= 1.5 * diameter:
            break
        q = people[uid]
        nearby.append(dict(pid=q["pid"], team=q["team"], agent=q["agent"], distance_px=distance,
                           dx=q["x"]-x, dy=q["y"]-y))
    nearest = peers[0][0] if peers else None
    geometry = "isolated" if not nearby else "overlap" if nearest < diameter else "near"
    return geometry, nearest, nearby


def _read_votes(votes, digest, pts, colors, roster):
    """Bind only unanimous independent reads of the same pixels to a unique role."""
    _unique(votes, "reader")
    if any(v["crop_sha256"] != digest or v["pts"] != pts for v in votes):
        raise ValueError("Stale review pixels or PTS")
    answers = {(_hero(v.get("agent")), v.get("team_color")) for v in votes}
    if len(votes) < 2 or len(answers) != 1 or any(v["status"] != "readable" for v in votes):
        return None, "unresolved_read"
    agent, color = answers.pop()
    if not agent or color not in ("red", "teal"):
        return None, "unresolved_read"
    matches = [uid for uid, p in roster.items()
               if colors.get(p["team_uid"]) == color and _hero(p["agent"]) == agent]
    if len(matches) != 1:
        return None, "no_unique_team_agent"
    return matches[0], None


def frame_supervision(frame, events, image_bgr, *, roster, avatar_diameter_px, measurement_id,
                      crop_margin=1.1, reviews=(), timing_uncertainty_ms=None):
    """Build per-snapshot slots and separate review outcomes. Inputs are never edited.

    Supply one round's raw RIB events, the decoded BGR ROI and its aligned
    metadata. Each player has the original event_index and pos, projected x/y,
    pid, player_uid, team, agent and alive. Bind roster entries by pid,
    rib_player_id or a canonical <series>-m<map>-<pid> player_uid.
    Optional pixels.color_support is
    independent colour evidence for the isolated weak-label baseline only.

    A review has reader, detection_id, pts, crop_sha256 (native BGR bytes),
    status and, if readable, agent and team_color. Pass all reads, including
    abstentions. identity_weight is a binary loss mask, not a probability.
    """
    diameter = avatar_diameter_px
    if not math.isfinite(diameter) or diameter <= 0:
        raise ValueError("Positive measured avatar diameter required")
    if timing_uncertainty_ms is None:
        timing_uncertainty_ms = frame.get("timing_uncertainty_ms")
    if timing_uncertainty_ms is not None and (
        not math.isfinite(timing_uncertainty_ms) or timing_uncertainty_ms < 0
    ):
        raise ValueError("Invalid timing uncertainty")
    roster = _unique(roster, "player_uid")
    people, complete_events = _check_snapshots(frame, events, roster)
    life_veto = {uid for uid, person in people.items() if person.get("same_life", True) is not True}
    detections = _unique(frame["detections"], "id")
    if detections and frame.get("has_observation") is False:
        raise ValueError("Detections without a native observation")
    centers = {key: _xy(d) for key, d in detections.items()}
    colors = frame["team_colors"]
    if (len(colors) != 2 or set(colors) != {row["team_uid"] for row in roster.values()}
            or set(colors.values()) != {"red", "teal"}):
        colors = {}
    blocked = _quality(frame) or (None if complete_events else "snapshot_set_conflict")
    target, pts = frame.get("target_ms"), frame.get("pts")
    if not blocked and (
        image_bgr is None or frame.get("roi_sha256") is not None
        and frame["roi_sha256"] != hashlib.sha256(image_bgr.tobytes()).hexdigest()
    ):
        raise ValueError("Missing or mismatched native ROI")

    def native(xy):
        height, width = image_bgr.shape[:2]
        if not (0 <= xy[0] < width and 0 <= xy[1] < height):
            return None, False
        crop, meta = native_square_crop(image_bgr, xy, avatar_diameter_px=diameter,
                                        margin=crop_margin, measurement_id=measurement_id)
        return hashlib.sha256(crop.tobytes()).hexdigest(), meta["geometry_eligible"]

    grouped = defaultdict(list)
    for review in reviews:
        if review["detection_id"] not in detections:
            raise ValueError("Review references an unknown detection")
        grouped[review["detection_id"]].append(review)
    reads = []
    for key, votes in grouped.items():
        uid, reason, digest = None, blocked, None
        if not reason:
            digest, complete = native(centers[key])
            if not complete:
                reason = "padded_crop"
            else:
                uid, reason = _read_votes(votes, digest, pts, colors, roster)
        if not reason:
            if uid not in people:
                reason = "no_live_snapshot"
            elif uid in life_veto:
                reason = "life_boundary"
            elif math.dist(_xy(people[uid]), centers[key]) > diameter/2:
                reason = "outside_avatar_radius"
        reads.append(dict(detection_id=key, visual_uid=uid, crop_sha256=digest, ignore_reason=reason,
                          readers=sorted(v["reader"] for v in votes)))
    claims = Counter(r["visual_uid"] for r in reads if not r["ignore_reason"])
    # An unresolved read of identical pixels cannot be bypassed by giving
    # a duplicate proposal a different detection ID.
    crop_claims = Counter(r["crop_sha256"] for r in reads if r["crop_sha256"])
    review_by_uid = {}
    for r in reads:
        if not r["ignore_reason"] and (
            claims[r["visual_uid"]] > 1 or crop_claims[r["crop_sha256"]] > 1
        ):
            r["ignore_reason"] = "competing_detections"
        if not r["ignore_reason"]:
            review_by_uid[r["visual_uid"]] = r["detection_id"]

    slots = []
    for uid, p in people.items():
        xy = _xy(p)
        geometry, distance, nearby = _neighbors(p, people, diameter)
        color = colors.get(p["team"])
        candidates = [key for key, center in centers.items() if math.dist(xy, center) <= diameter*3/8]
        key, reason, source = review_by_uid.get(uid), blocked, None
        if uid in life_veto and not reason:
            reason = "life_boundary"
        if key is not None:
            source = "review_agreement"
        elif not reason:
            if geometry != "isolated":
                reason = "needs_visual_review"
            # A rejected read can mask the crop that was inspected. It has
            # no authority over an unrelated crop of that hero elsewhere.
            elif any(math.dist(xy, centers[r["detection_id"]]) <= diameter / 2 for r in reads):
                reason = "unresolved_review"
            elif (not color or p.get("expected_color", color) != color
                    or p.get("pixels", {}).get("color_support") is not True):
                reason = "no_color_support"
            else:
                if len(candidates) == 1 and math.dist(xy, centers[candidates[0]]) <= diameter/4:
                    key = candidates[0]
                source = "rib_isolated_weak"
        crop_xy = centers.get(key, xy)
        digest = None
        if source:
            digest, usable = native(crop_xy)
            if not usable:
                reason, source, key = "padded_crop", None, None
        slots.append(dict(
            pid=p["pid"], player_uid=uid, event_index=p["event_index"], pos=dict(p["pos"]),
            x=xy[0], y=xy[1], team=p["team"], agent=p["agent"], expected_color=color,
            t=frame["t"], target_ms=target, pts=pts,
            dt=pts-target if pts is not None and target is not None else None,
            strict=frame["strict"], timing_uncertainty_ms=timing_uncertainty_ms,
            geometry=geometry, nearest_px=distance, nearby=nearby,
            detection_id=key, detection_xy=centers.get(key), crop_sha256=digest,
            visibility="readable" if source == "review_agreement" else "unknown",
            identity_source=source, identity_weight=int(source is not None),
            identity_target=uid if source else None,
            ignore_reason=reason, negative_supervision=False, human_confirmed=False,
        ))
    return dict(slots=slots, reviews=reads)
