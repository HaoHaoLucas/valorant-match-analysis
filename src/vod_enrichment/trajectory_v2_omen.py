"""Verify teleport boundaries between named portraits on the native broadcast grid."""

import math

import cv2
import numpy as np

from .alignment import nonlive_frame
from .trajectory_teleport import (
    bind_portal,
    competing_portal_switches,
    continuous_speed_limit,
    teleport_agent,
)
from .trajectory_v2 import ANCHOR_WINDOW, SPEED
from .trajectory_route_appearance import _crops_at, _patch, project, valid
from .trajectory_reconstruction_review import _inverse


INFERRED = {"interpolated", "prior_only"}
MAX_BRACKET_MS = 2 * ANCHOR_WINDOW
MAX_SAMPLE_MS = 150
MAX_OCCLUDED_SWITCH_MS = 550


def candidates(routes, source):
    """Find inferred interiors between two named measurements in a live segment."""
    frames = routes["frames"]
    if not frames:
        return
    members = {p["player_uid"]: p for p in routes["roster"]}
    for slot, player in enumerate(frames[0]["players"]):
        member = members[player["player_uid"]]
        left = None
        for i, frame in enumerate(frames):
            p = frame["players"][slot]
            flags = frame.get("validity", {})
            if i and frame["round_uid"] != frames[i - 1]["round_uid"]:
                left = None
            if (nonlive_frame(frame) or flags.get("cut") or flags.get("broadcast_replay")
                    or p.get("verified_displacement") or p["life_state"] == "dead"
                    or p.get("identity_conflict")
                    or p.get("method") == "awaiting_visual_return"):
                left = None
                continue
            if not valid(frame):
                continue
            if p.get("position_source") in INFERRED or p["position"] is None:
                continue
            if (p.get("position_source") != "observed" or p["identity_status"] != "assigned"
                    or not p.get("observation_ids")):
                left = None
                continue
            if left is not None and i > left + 1:
                prior = frames[left:i]
                old = prior[0]["players"][slot]
                duration = frame["video_ms"] - frames[left]["video_ms"]
                if (0 < duration <= MAX_BRACKET_MS and math.dist(old["position"], p["position"]) >= 6
                        and all(f["players"][slot].get("life_segment_id") == p.get("life_segment_id")
                                for f in prior)
                        and any(f["players"][slot].get("position_source") in INFERRED for f in prior[1:])):
                    portal = bind_portal(source, old["position"], p["position"])
                    if portal or teleport_agent(member.get("agent")):
                        yield member, slot, left, i, portal
            left = i


def _uncontested(obs, uid, team, ends, state=None):
    votes = [d for d in obs.get("detections", [])
             if d.get("visual_identity_scores", {}).get(uid, 0) >= .45]
    if not votes:
        return state is None
    if team is None or any(
        d.get("shared_uids") or d.get("visual_team_uid") not in (None, team)
        or any(v >= .45 for other, v in d["visual_identity_scores"].items() if other != uid)
        for d in votes
    ):
        return False
    if state is not None:
        d = votes[0]
        return (len(votes) == 1 and d.get("visual_team_uid") == team
                and d["detection_id"] in state["observation_ids"]
                and d["visual_identity_scores"][uid] >= .9)
    centers = [d.get("center_plot") for d in votes]
    if len(votes) == 1 and centers[0] is None:
        return votes[0].get("visual_team_uid") == team
    # Adjacent detections around one endpoint can be duplicate proposals for
    # the same icon. Separate endpoints or a contested owner remain a veto.
    return (all(center is not None for center in centers)
            and any(all(math.dist(center, p["position"]) <= 3 for center in centers) for p in ends)
            and all(math.dist(a, b) <= 2 for a in centers for b in centers))


def _match(image, core):
    response = cv2.matchTemplate(image, core, cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(response)[1]


def _phases(pairs, radius, visible, right):
    """Require a native switch, independent of the shape of the interpolated track."""
    pad = max(2, radius // 2)
    templates = [pairs[0][0][pad:-pad, pad:-pad], pairs[right][1][pad:-pad, pad:-pad]]
    if min(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).std() for t in templates) < 8:
        return None
    if min(_match(pairs[0][0], templates[1]), _match(pairs[right][1], templates[0])) < .62:
        return None
    scores = [[_match(im, t) for im, t in zip(pair, templates)] for pair in pairs]
    phases = []
    for ok, (a, b) in zip(visible, scores):
        if not ok:
            phases.append(None)
        elif a >= .65 and b >= .65:
            return None
        elif max(a, b) >= .78 and abs(a - b) >= .3:
            phases.append(int(b > a))
        else:
            phases.append(None)
    if phases[0] != 0 or phases[right] != 1:
        return None
    arrival = phases.index(1)
    departure = max(i for i, phase in enumerate(phases) if phase == 0)
    if (departure >= arrival or phases[arrival:arrival + 2] != [1, 1]
            or not all(visible[departure:arrival + 1])):
        return None
    # A moving portrait can still time a sharp disappearance after it no longer
    # matches well enough to write a tracked position. The lower score is only
    # timing evidence when followed by a steep fall and sustained absence.
    for i in range(arrival - 1, departure, -1):
        a, b = scores[i]
        if (a >= .65 and a - b >= .3 and a - scores[i + 1][0] >= .2
                and all(old < .55 for old, _ in scores[i + 1:arrival + 1])):
            departure = i
            break
    return phases, departure, arrival


def _native_phases(source, window, ends, follow=None, observations=None, uid=None):
    native_window = window if follow is None else [*window, follow]
    times = [f["video_ms"] for f in native_window]
    reg = source["registration"]
    x, y, w, h = reg["rect"]
    inverse = _inverse(reg["homography"])
    points = [project(inverse, p["position"]) for p in ends]
    diameter = source["avatar_diameter_px"]
    if math.dist(*points) < 2 * diameter:
        return None
    radius = max(4, round(diameter * .55))
    centers = [(round(cx - x), round(cy - y)) for cx, cy in points]
    xs, ys = zip(*centers)
    pad = round(diameter * 1.5)
    x0, x1 = max(0, min(xs) - pad), min(w, max(xs) + pad + 1)
    y0, y1 = max(0, min(ys) - pad), min(h, max(ys) + pad + 1)
    images = {}
    for t, img in _crops_at(source["media_path"], reg["rect"], times):
        images[t] = img[y0:y1, x0:x1].copy()
    if len(images) != len(times):
        return None
    centers = [(cx - x0, cy - y0) for cx, cy in centers]
    pairs = [[_patch(images[t], cx, cy, radius) for cx, cy in centers] for t in times]
    if any(im is None for pair in pairs for im in pair):
        return None
    right = len(window) - 1
    match = _phases(pairs, radius, [valid(f) for f in native_window], right)
    if match is None:
        return None
    _, departure, arrival = match
    if arrival > departure + 1:
        pad = max(2, radius // 2)
        cores = [pairs[0][0][pad:-pad, pad:-pad], pairs[right][1][pad:-pad, pad:-pad]]
        # A same-agent portrait visible alongside the target at both direct
        # anchors cannot establish continuous movement of this target.
        radius = max(1, round(diameter * .15))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        persistent = (
            cv2.dilate(_portrait_matches(images[times[0]], cores), kernel)
            & cv2.dilate(_portrait_matches(images[times[right]], cores), kernel)
        )
        for i in range(departure + 1, arrival):
            other = []
            for t in times[i - 1:i + 2]:
                for d in (observations or {}).get(t, {}).get("detections", []):
                    scores = d.get("visual_identity_scores", {})
                    xy = d.get("center_plot")
                    if (xy is not None and scores.get(uid, 0) < .45 and not d.get("shared_uids")
                            and max(scores.values(), default=0) >= .9):
                        cx, cy = project(inverse, xy)
                        other.append((cx - x - x0, cy - y - y0))
            if _moving_portrait(images[times[i]], cores, centers, diameter, persistent, other):
                return None
    return match


def _portrait_matches(image, cores):
    a, b = [cv2.matchTemplate(image, core, cv2.TM_CCOEFF_NORMED) for core in cores]
    return ((np.maximum(a, b) >= .82) & (np.minimum(a, b) >= .55)).astype(np.uint8)


def _moving_portrait(image, cores, centers, diameter, persistent, other):
    """Veto a switch when the same portrait is still visible between the endpoints."""
    ys, xs = np.where(_portrait_matches(image, cores) & (persistent == 0))
    mid = cores[0].shape[0] // 2
    return any(
        all(math.dist((x + mid, y + mid), c) > .65 * diameter for c in centers)
        and all(math.dist((x + mid, y + mid), c) > .4 * diameter for c in other)
        for x, y in zip(xs, ys)
    )


def _anchor_tolerances(source, anchors):
    """Map the template search tolerance back to each registered anchor."""
    homography = source["registration"]["homography"]
    inverse = _inverse(homography)
    radius = max(4, round(source["avatar_diameter_px"] * .55))
    slack = max(2, radius // 2)
    tolerances = []
    for anchor in anchors:
        xy = anchor["position"]
        x, y = project(inverse, xy)
        tolerances.append(max(
            math.dist(xy, project(homography, (x + dx, y + dy)))
            for dx in (-slack, slack) for dy in (-slack, slack)
        ))
    return tolerances


def _repair(states, times, match, event, tolerances):
    phases, _, arrival = match
    for i, p in enumerate(states[1:-1], start=1):
        if p.get("position_source") not in INFERRED and i != arrival:
            continue
        for key in ("identity_support_ids", "uncertainty", "position_candidates", "conditional_alive"):
            p.pop(key, None)
        phase = phases[i]
        if phase is None:
            p.update(position=None, position_source=None, identity_status="unassigned",
                     observation_ids=[], support_ids=[], identity_candidates=[],
                     method="native_teleport_occluded")
            continue
        anchor = states[0 if phase == 0 else -1]
        p.update(position=list(anchor["position"]), position_source="tracked",
                 identity_status="assigned", observation_ids=[],
                 support_ids=anchor["observation_ids"], identity_candidates=[event["player_uid"]],
                 uncertainty={"radius_percent": tolerances[phase]},
                 method=event["source"])
        if p["life_state"] == "unknown":
            p["conditional_alive"] = True
    for i, (before, after) in enumerate(zip(states, states[1:]), start=1):
        a, b = before["position"], after["position"]
        if b is not None and (a is None or math.dist(a, b) > 2 + SPEED * (times[i] - times[i - 1])):
            after["break_before"] = True
    states[arrival]["break_before"] = True
    if event["verified"]:
        states[arrival]["verified_displacement"] = {
            k: event[k] for k in ("evidence_id", "kind", "portal") if k in event
        }
    else:
        states[arrival]["boundary_reason"] = "native_teleport_timing_unconfirmed"


def collect_teleport_gaps(routes, raw, source, *, portals_only=False):
    """Measure candidate switches before changing any route positions."""
    frames = routes["frames"]
    pending = []
    observations = {o["video_ms"]: o for o in raw.get("observations", [])}
    for member, slot, lo, hi, portal in candidates(routes, source):
        if portals_only and not portal:
            continue
        window = frames[lo:hi + 1]
        times = [f["video_ms"] for f in window]
        if any(not 0 < b - a <= MAX_SAMPLE_MS for a, b in zip(times, times[1:])):
            continue
        uid = member["player_uid"]
        if any(e["player_uid"] == uid and times[0] <= e["video_ms"] <= times[-1]
               for e in raw.get("visual_relocations", [])):
            continue
        states = [f["players"][slot] for f in window]
        ends = [states[0], states[-1]]
        team = member.get("team_uid")
        if not all(_uncontested(observations.get(t, {}), uid, team, ends, p)
                   for t, p in zip((times[0], times[-1]), ends)):
            continue
        if not all(_uncontested(observations.get(t, {}), uid, team, ends) for t in times[1:-1]):
            continue
        # One extra native frame can confirm a landing first seen at the right anchor.
        # Keep its evidence out of the range being repaired.
        follow = None
        if hi + 1 < len(frames):
            frame = frames[hi + 1]
            p = frame["players"][slot]
            if (frame["round_uid"] == window[-1]["round_uid"] and valid(frame)
                    and not frame.get("validity", {}).get("broadcast_replay")
                    and p.get("life_segment_id") == ends[-1].get("life_segment_id")
                    and p["life_state"] != "dead" and not p.get("verified_displacement")
                    and not p.get("identity_conflict")
                    and 0 < frame["video_ms"] - times[-1] <= MAX_SAMPLE_MS
                    and _uncontested(observations.get(frame["video_ms"], {}), uid, team, ends)):
                follow = frame
        match = _native_phases(source, window, ends, follow, observations, uid)
        if match is None:
            continue
        _, departure, arrival = match
        if arrival >= len(times):
            continue
        elapsed = times[arrival] - times[departure]
        agent = teleport_agent(member.get("agent"))
        # A covered transit can leave a longer interval of unknown position.
        # If continuous travel can explain it, leave it to the stronger readers.
        speed = continuous_speed_limit(SPEED, agent, portal)
        if not 0 < elapsed <= MAX_OCCLUDED_SWITCH_MS:
            continue
        if math.dist(ends[0]["position"], ends[1]["position"]) <= 2 + speed * elapsed:
            continue
        method = "native_omen_portrait_boundary" if agent == "omen" and not portal else "native_teleport_portrait_boundary"
        event = dict(kind="visual_relocation", source=method, verified=True,
                     evidence_id=f"native-teleport:{uid}:{times[arrival]:.6f}",
                     round_uid=window[0]["round_uid"], asset_id=raw["asset_id"],
                     player_uid=uid, video_ms=times[arrival], previous_video_ms=times[departure],
                     observation_ids=ends[0]["observation_ids"] + ends[1]["observation_ids"])
        if portal:
            event.update(kind="map_teleporter", portal=portal[0])
        if elapsed > MAX_SAMPLE_MS:
            event.update(kind="possible_visual_relocation", verified=False)
        pending.append((states, times, match, event))

    return pending


def existing_portal_evidence(routes, raw):
    frames = routes["frames"]
    existing = [
        e for e in raw.get("visual_relocations", []) if e.get("verified") and e.get("portal")
    ]
    for i, frame in enumerate(frames):
        for p in frame["players"]:
            move = p.get("verified_displacement") or {}
            if move.get("portal"):
                existing.append(
                    dict(portal=move["portal"], player_uid=p["player_uid"],
                         round_uid=frame["round_uid"], video_ms=frame["video_ms"],
                         previous_video_ms=frames[max(i - 1, 0)]["video_ms"])
                )
    return existing


def resolve_teleport_gaps(routes, raw, source, *, allowed_portal_ids=None):
    """Remove estimates through a verified two-endpoint native portrait switch."""
    pending = collect_teleport_gaps(routes, raw, source)
    if allowed_portal_ids is not None:
        pending = [
            plan for plan in pending
            if not plan[3].get("portal") or plan[3]["evidence_id"] in allowed_portal_ids
        ]
    if not pending:
        return []
    existing = existing_portal_evidence(routes, raw)
    frames = routes["frames"]
    conflicts = competing_portal_switches(
        [row[3] for row in pending], existing, [frame["video_ms"] for frame in frames]
    )
    found = []
    for states, times, match, event in pending:
        if event["evidence_id"] in conflicts:
            continue
        _repair(states, times, match, event, _anchor_tolerances(source, (states[0], states[-1])))
        found.append(event)
    return found


# Compatibility for callers of the original Omen-only repair.
resolve_omen_gaps = resolve_teleport_gaps
