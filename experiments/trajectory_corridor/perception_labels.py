"""Join snapshot geometry and independent crop evidence for one training frame.

Pass the complete original round events, the two adjacent decoded timestamps
and the *unmodified* registered BGR image. With no detector sample the returned
positions still carry supervision. A candidate edge is never a visible owner.
"""

from __future__ import annotations

import hashlib
import math

from src.team_analysis.minimap import rib_to_broadcast_plot
from src.vod_enrichment.agent_names import agent_key
from src.vod_enrichment.occlusion_supervision import _quality, frame_supervision
from src.vod_enrichment.trajectory_compact_identity import native_square_crop
from src.vod_enrichment.trajectory_visual_trials import transform


def _verify_frame(frame, image, replay, registration, time_base):
    if type(frame.get("has_observation")) is not bool or not frame["players"]:
        raise ValueError("Require a sampling decision and at least one reference")
    if reason := _quality(frame):
        raise ValueError(f"Excluded frame: {reason}")
    if tuple(registration["rect"][2:]) != image.shape[1::-1]:
        raise ValueError("Registered image size changed")
    if hashlib.sha256(image.tobytes()).hexdigest() != frame["roi_sha256"]:
        raise ValueError("Native image changed")
    num, den = time_base
    ticks = frame["bracket_ticks"]
    if (any(type(x) is not int or x <= 0 for x in (num, den))
            or len(ticks) != 2 or not all(type(x) is int for x in ticks)
            or type(frame["pts_ticks"]) is not int or frame["pts_ticks"] not in ticks):
        raise ValueError("Missing native timestamp or invalid time base")
    pairs = [*zip(ticks, frame["bracket_ms"], strict=True), (frame["pts_ticks"], frame["pts"])]
    if any(abs(tick * num * 1000 / den - ms) > 1e-5 for tick, ms in pairs):
        raise ValueError("Native ticks do not match PTS")
    for person in frame["players"]:
        pos = person["pos"]
        plot = rib_to_broadcast_plot(pos["x"], pos["y"], replay["bounds"], replay["map"])
        xy = transform(plot, registration, inverse=True)
        if not math.dist(xy, (person["x"], person["y"])) < 1e-5:
            raise ValueError("Projection changed from the original snapshot")


def _note(note, digest, pts):
    if note is None:
        return None, None
    if note["crop_sha256"] != digest or note["pts"] != pts:
        raise ValueError("Wrong appearance crop or PTS")
    visibility, readable = note["visibility"], note["readability"]
    if (visibility not in (None, "clear", "partial", "severe", "no_portrait")
            or readable not in (None, "readable", "unreadable")
            or (visibility == "no_portrait" and readable == "readable")):
        raise ValueError("Invalid appearance consensus")
    return visibility, readable


def label_frame(frame, events, image_bgr, *, replay, source, time_base, reviews=(), appearance=()):
    """Return references, visibility, identity targets and position support.

    The caller supplies verified appearance consensus rows with detection_id,
    crop_sha256, pts, visibility and readability. Such rows never create
    identity labels. Use the independent reader format of frame_supervision
    for identity votes. Missing or ambiguous evidence stays masked. Weak labels
    remain separate from observed ownership even on isolated crops.
    """
    if source.get("map_name", replay["map"]) != replay["map"]:
        raise ValueError("Wrong source map")
    _verify_frame(frame, image_bgr, replay, source["registration"], time_base)
    # A timestamp at the end of a life may round to the first frame after
    # death. Missing life evidence must not authorize a positive match.
    frame = dict(frame, players=[dict(p, same_life=p.get("same_life") is True) for p in frame["players"]])
    diameter = source["avatar_diameter_px"]
    options = dict(avatar_diameter_px=diameter, measurement_id=source["measurement_id"])
    margin = source.get("crop_margin", 1.1)
    supervision = frame_supervision(
        frame, events, image_bgr, roster=source["roster"], reviews=reviews, crop_margin=margin, **options
    )
    slots = supervision["slots"]
    if any(s["ignore_reason"] == "snapshot_set_conflict" for s in slots):
        raise ValueError("Incomplete or conflicting original events")
    notes = {}
    for item in appearance:
        key = item["detection_id"]
        if key in notes:
            raise ValueError("Duplicate appearance consensus")
        notes[key] = item
    selected = {s["detection_id"]: s for s in slots if s["detection_id"]}
    if len(selected) != sum(bool(s["detection_id"]) for s in slots):
        raise ValueError("Multiple owners of a detection")
    positions = []
    for p in frame["players"]:
        positions.append(dict(
            player_uid=p["player_uid"], pid=p["pid"], team=p["team"], event_index=p["event_index"],
            pos=dict(p["pos"]), xy=[p["x"], p["y"]], same_life=p["same_life"],
        ))

    labels = []
    for det in frame["detections"]:
        key = det["id"]
        xy = [det["x"], det["y"]]
        crop, info = native_square_crop(image_bgr, xy, margin=margin, **options)
        digest = hashlib.sha256(crop.tobytes()).hexdigest()
        note = notes.pop(key, None)
        visibility, readability = _note(note, digest, frame["pts"])
        support = []
        for p in positions:
            distance = math.dist(p["xy"], xy)
            if distance <= diameter / 2:
                support.append(dict(player_uid=p["player_uid"], event_index=p["event_index"],
                                    distance_px=distance, same_life=p["same_life"]))
        support.sort(key=lambda row: (row["distance_px"], row["player_uid"]))
        slot = selected.get(key)
        if slot and slot["crop_sha256"] != digest:
            raise ValueError("Reviewed pixels differ from the detection")
        if (not info["geometry_eligible"] or visibility == "no_portrait" or readability == "unreadable"
                or (note and slot and slot["identity_source"] != "review_agreement")):
            slot = None
        uid = slot["identity_target"] if slot else None
        if uid and uid not in {p["player_uid"] for p in support if p["same_life"]}:
            raise ValueError("Target has no same-life support")
        owner = uid if slot and slot["identity_source"] == "review_agreement" else None
        labels.append(dict(
            detection_id=key, center_px=xy, crop_sha256=digest, geometry_eligible=info["geometry_eligible"],
            native_size_px=info["native_size_px"],
            visibility=visibility, readability="readable" if owner else readability,
            position_candidates=support, visual_owner=owner,
            identity_source=slot["identity_source"] if slot else None, identity_target=uid,
            agent=agent_key(slot["agent"]) if slot else None, identity_weight=int(uid is not None),
            negative_supervision=False,
        ))
    if notes:
        raise ValueError("Appearance evidence without a matching detection")
    return dict(
        t=frame["t"], pts=frame["pts"], pts_ticks=frame["pts_ticks"], time_base=list(time_base),
        target_ms=frame["target_ms"], bracket_ms=list(frame["bracket_ms"]), bracket_ticks=list(frame["bracket_ticks"]),
        roi_sha256=frame["roi_sha256"], sampled=frame["has_observation"], positions=positions, detections=labels,
    )
