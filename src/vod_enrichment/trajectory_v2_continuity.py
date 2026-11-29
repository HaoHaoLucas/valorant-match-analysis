"""Reconcile held locations with subsequent measurements on the native grid."""

from collections import Counter
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from .trajectory_reconstruction_review import _inverse
from .trajectory_route_displacements import BIND_OVERVIEW, BIND_PORTALS
from .trajectory_v2 import SPEED

MEASURED = {"observed", "tracked", "group_shared"}


def _edge_approach(start, end, duration, surface):
    """Allow localization error at an artwork edge only while approaching its interior."""
    length = math.dist(start, end)
    if surface is None or length > duration * SPEED:
        return False
    offsets = [
        surface.distance_at(xy)
        for xy in np.linspace(start, end, math.ceil(2 * length) + 1)
    ]
    if offsets[0] < offsets[-1]:
        offsets.reverse()
    return (
        0.75 < offsets[0] <= 1.5
        and offsets[-1] <= 0.55
        and all(b <= max(0.75, a) for a, b in zip(offsets, offsets[1:]))
    )


def _portal_trace(frames, states, a, b, source, entry, exit_xy):
    """Follow the assigned exit portrait backwards to a simultaneous two-mouth switch."""
    reg = source["registration"]
    x0, y0, _, _ = reg["rect"]
    inverse = _inverse(reg["homography"])

    def pixel(xy):
        x, y = visual.project(inverse, xy)
        return round(x - x0), round(y - y0)

    def plot(x, y):
        return list(visual.project(reg["homography"], (x + x0, y + y0)))

    dia = source["avatar_diameter_px"]
    radius = max(3, round(0.32 * dia))
    drift = max(2, round(0.18 * dia))
    # Include the frames after the destination anchor to verify persistent arrival.
    if b + 2 >= len(frames):
        return
    times = [f["video_ms"] for f in frames[a : b + 3]]
    images = [
        roi for _, roi in visual._crops_at(source["media_path"], reg["rect"], times)
    ]
    x, y = pixel(states[b]["position"])
    path = {}
    for j in range(b - a, 1, -1):
        core = visual._patch(images[j], x, y, radius)
        search = visual._patch(images[j - 1], x, y, radius + drift)
        if core is None or search is None or core.std() < 12:
            return
        _, score, _, (dx, dy) = cv2.minMaxLoc(
            cv2.matchTemplate(search, core, cv2.TM_CCOEFF_NORMED)
        )
        xy = plot(x, y)
        path[a + j] = xy
        if score >= 0.42:
            x, y = x + dx - drift, y + dy - drift
            continue
        if score > 0.35 or math.dist(xy, exit_xy) > 4.5:
            return
        if any(
            cv2.minMaxLoc(cv2.matchTemplate(tile, core, cv2.TM_CCOEFF_NORMED))[1] < 0.52
            for tile in [
                visual._patch(im, x, y, radius + drift) for im in images[j + 1 : j + 3]
            ]
        ):
            return
        # A stationary door, nearby teammate, or camera cut cannot establish a
        # portal. Both mouths must change by an icon-sized area on the same PTS.
        counts = []
        for cx, cy in (pixel(entry), (x, y)):
            patches = [
                visual._patch(im, cx, cy, round(dia)) for im in images[j - 2 : j + 3]
            ]
            if any(p is None for p in patches):
                return
            change = [
                int(np.count_nonzero(cv2.absdiff(p, q).max(axis=2) > 45))
                for p, q in zip(patches, patches[1:])
            ]
            if change[1] < max(0.45 * dia**2, 1.8 * max(change[0], change[2])):
                return
            counts.append(change)
        return (
            a + j,
            path,
            dict(
                exit_match_before=round(score, 4),
                mouth_changed_pixels=counts,
                entry_position=list(entry),
                arrival_position=xy,
                radius_percent=max(
                    math.dist(xy, plot(x + dia / 2, y)),
                    math.dist(xy, plot(x, y + dia / 2)),
                ),
            ),
        )


def _assigned_flank(frames, states, anchor, direction):
    t = frames[anchor]["video_ms"]
    root = states[anchor]
    for j in range(anchor + direction, len(states) if direction > 0 else -1, direction):
        dt = abs(frames[j]["video_ms"] - t)
        p = states[j]
        if (
            dt > 350
            or not visual.valid(frames[j])
            or p["life_state"] == "dead"
            or frames[j].get("validity", {}).get("broadcast_replay")
            or p.get("life_segment_id") != root.get("life_segment_id")
            or p.get("verified_displacement")
            or p.get("identity_conflict")
        ):
            break
        if (
            dt >= 85
            and p["position_source"] in ("observed", "tracked")
            and p["identity_status"] == "assigned"
        ):
            return math.dist(p["position"], root["position"]) <= 1 + SPEED * dt
    return False


def reconcile(routes, source, surface, *, movements=True):
    """Refine only held priors. Preserve all measured positions and life states."""
    frames = routes["frames"]
    events = []
    candidates = []
    if not frames:
        return events
    bind = (
        movements
        and source.get("registration", {}).get("overview_sha256") == BIND_OVERVIEW
    )
    for slot in range(len(frames[0]["players"])):
        states = [f["players"][slot] for f in frames]
        for b, right in enumerate(states):
            if (
                b < 2
                or right["position_source"] not in MEASURED
                or states[b - 1]["position_source"] != "prior_only"
            ):
                continue
            end = right["position"]
            if math.dist(states[b - 1]["position"], end) <= 1 + SPEED * (
                frames[b]["video_ms"] - frames[b - 1]["video_ms"]
            ):
                continue
            a = b - 1
            while a > 0 and states[a]["position_source"] == "prior_only":
                a -= 1
            left = states[a]
            if "native_neighbor_ids" in left or "native_neighbor_ids" in right:
                continue
            if left["position_source"] not in MEASURED or any(
                p["position"] != left["position"] for p in states[a + 1 : b]
            ):
                continue
            window = frames[a : b + 1]
            if (
                any(
                    not visual.valid(f) or f.get("validity", {}).get("broadcast_replay")
                    for f in window
                )
                or any(
                    y["video_ms"] - x["video_ms"] > 150
                    for x, y in zip(window, window[1:])
                )
                or any(
                    p["life_state"] == "dead"
                    or p.get("verified_displacement")
                    or p.get("identity_conflict")
                    for p in states[a : b + 1]
                )
                or len(
                    {
                        p.get("life_segment_id")
                        for p in states[a : b + 1]
                        if p.get("life_segment_id")
                    }
                )
                > 1
                or any(p.get("break_before") for p in states[a + 1 : b])
            ):
                continue
            start = left["position"]
            t0 = frames[a]["video_ms"]
            dt = frames[b]["video_ms"] - t0
            support = left.get("observation_ids", []) + right.get("observation_ids", [])
            if _edge_approach(start, end, dt, surface):
                for j in range(a + 1, b):
                    alpha = (frames[j]["video_ms"] - t0) / dt
                    states[j].update(
                        position=[x + (y - x) * alpha for x, y in zip(start, end)],
                        support_ids=support,
                        position_source="interpolated",
                        method="v2_registered_edge_approach",
                    )
                right["break_before"] = False
                continue
            right.update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
            if (
                not bind
                or dt > 3500
                or not all(p["identity_status"] == "assigned" for p in (left, right))
            ):
                continue
            for portal, entry, exit_xy in BIND_PORTALS:
                if math.dist(start, entry) > 4 or math.dist(end, exit_xy) > 10:
                    continue
                if not (
                    _assigned_flank(frames, states, a, -1)
                    and _assigned_flank(frames, states, b, 1)
                ):
                    continue
                result = _portal_trace(frames, states, a, b, source, entry, exit_xy)
                if result is None:
                    continue
                i, path, pixels = result
                uid = right["player_uid"]
                t = frames[i]["video_ms"]
                eid = (
                    f"video-portal-reacquisition:{frames[i]['round_uid']}:{uid}:{t:.6f}"
                )
                event = dict(
                    kind="map_teleporter",
                    portal=portal,
                    source="registered_portal_and_native_icon_relocation",
                    verified=True,
                    human_confirmed=False,
                    asset_id=routes["asset_id"],
                    player_uid=uid,
                    video_ms=t,
                    previous_video_ms=frames[i - 1]["video_ms"],
                    round_uid=frames[i]["round_uid"],
                    overview_sha256=BIND_OVERVIEW,
                    evidence_id=eid,
                    observation_ids=support,
                    native_evidence=pixels,
                )
                candidates.append((states, b, i, path, event, support))
                break
    # One simultaneous switch at a mouth cannot certify two competing owners.
    counts = Counter((e["portal"], i) for _, _, i, _, e, _ in candidates)
    for states, b, i, path, event, support in candidates:
        portal, eid = event["portal"], event["evidence_id"]
        if counts[portal, i] != 1 or any(
            (p.get("verified_displacement") or {}).get("portal") == portal
            for p in frames[i]["players"]
        ):
            continue
        right = states[b]
        events.append(event)
        for j in range(i, b):
            states[j].update(
                position=path[j],
                position_source="tracked",
                method="v2_native_portal_exit",
                observation_ids=[eid],
                support_ids=support,
                uncertainty={
                    "radius_percent": event["native_evidence"]["radius_percent"]
                },
            )
        right.pop("boundary_reason")
        right["break_before"] = False
        states[i].update(
            verified_displacement=dict(evidence_id=eid, portal=portal),
            break_before=True,
        )
    return events
