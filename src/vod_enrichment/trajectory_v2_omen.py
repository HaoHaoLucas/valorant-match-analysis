"""Resolve short gaps between named Omen portraits from the native broadcast frames."""

import math

import cv2
import numpy as np

from .alignment import nonlive_frame
from .trajectory_v2 import SPEED
from .trajectory_route_appearance import _crops_at, _patch, project, valid
from .trajectory_reconstruction_review import _inverse


def candidates(routes):
    """Find inferred interiors between two direct named Omen measurements."""
    frames = routes["frames"]
    if not frames:
        return
    for member in routes["roster"]:
        if (member.get("agent") or "").casefold() != "omen":
            continue
        uid = member["player_uid"]
        slot = next(i for i, p in enumerate(frames[0]["players"]) if p["player_uid"] == uid)
        left = None
        for i, frame in enumerate(frames):
            p = frame["players"][slot]
            flags = frame.get("validity", {})
            if i and frame["round_uid"] != frames[i - 1]["round_uid"]:
                left = None
            if (nonlive_frame(frame) or flags.get("cut") or p.get("verified_displacement")
                    or p["life_state"] == "dead" or p.get("method") == "awaiting_visual_return"):
                left = None
                continue
            if not valid(frame):
                continue
            if p.get("method") in ("v2_last_or_next_location", "v2_bracket"):
                continue
            if (p.get("position_source") != "observed" or p["identity_status"] != "assigned"
                    or p["position"] is None):
                left = None
                continue
            if left is not None and i > left + 1:
                old = frames[left]["players"][slot]
                duration = frame["video_ms"] - frames[left]["video_ms"]
                if (duration <= 1000 and math.dist(old["position"], p["position"]) >= 6
                        and all(f["players"][slot].get("life_segment_id") == p.get("life_segment_id")
                                for f in frames[left:i + 1])):
                    yield member, slot, left, i
            left = i


def _uncontested(obs, uid, team, state=None):
    votes = [d for d in obs.get("detections", [])
             if d.get("visual_identity_scores", {}).get(uid, 0) >= .45]
    if state is None:
        return len(votes) <= 1
    if len(votes) != 1:
        return False
    d = votes[0]
    scores = d["visual_identity_scores"]
    return (d["detection_id"] in state["observation_ids"] and not d.get("shared_uids")
            and team is not None and d.get("visual_team_uid") == team and scores[uid] >= .9
            and all(v < .45 for other, v in scores.items() if other != uid))


def _match(image, core):
    response = cv2.matchTemplate(image, core, cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(response)[1]


def _phases(pairs, radius, visible):
    """Require a native switch, independent of the shape of the interpolated track."""
    pad = max(2, radius // 2)
    templates = [pairs[0][0][pad:-pad, pad:-pad], pairs[-1][1][pad:-pad, pad:-pad]]
    if min(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).std() for t in templates) < 8:
        return None
    if min(_match(pairs[0][0], templates[1]), _match(pairs[-1][1], templates[0])) < .65:
        return None
    phases = []
    for ok, pair in zip(visible, pairs):
        a, b = [_match(im, t) for im, t in zip(pair, templates)]
        if not ok:
            phases.append(None)
        elif a >= .65 and b >= .65:
            return None
        elif max(a, b) >= .78 and abs(a - b) >= .3:
            phases.append(int(b > a))
        else:
            phases.append(None)
    if phases[0] != 0 or phases[-1] != 1:
        return None
    arrival = phases.index(1)
    departure = max(i for i, phase in enumerate(phases) if phase == 0)
    if (departure >= arrival or phases[arrival:arrival + 2] != [1, 1]
            or not all(visible[departure:arrival + 1])):
        return None
    return phases, departure, arrival


def _native_phases(source, window, ends):
    times = [f["video_ms"] for f in window]
    reg = source["registration"]
    x, y, _, _ = reg["rect"]
    inverse = _inverse(reg["homography"])
    centers = [project(inverse, p["position"]) for p in ends]
    diameter = source["avatar_diameter_px"]
    if math.dist(*centers) < 2 * diameter:
        return None
    radius = max(4, round(diameter * .55))
    pairs = []
    for t, img in _crops_at(source["media_path"], reg["rect"], times):
        pairs.append([_patch(img, round(cx - x), round(cy - y), radius) for cx, cy in centers])
    if len(pairs) != len(times) or any(im is None for pair in pairs for im in pair):
        return None
    return _phases(pairs, radius, [valid(f) for f in window])


def resolve_omen_gaps(routes, raw, source):
    """Replace a held prior only once the broadcast shows the landing."""
    frames = routes["frames"]
    found = []
    observations = {o["video_ms"]: o for o in raw.get("observations", [])}
    for member, slot, lo, hi in candidates(routes):
        window = frames[lo:hi + 1]
        times = [f["video_ms"] for f in window]
        if any(not 0 < b - a <= 150 for a, b in zip(times, times[1:])):
            continue
        uid = member["player_uid"]
        if any(e["player_uid"] == uid and times[0] <= e["video_ms"] <= times[-1]
               for e in raw.get("visual_relocations", [])):
            continue
        states = [f["players"][slot] for f in window]
        ends = [states[0], states[-1]]
        if not any(p.get("position_source") == "prior_only" for p in states[1:-1]):
            continue
        if not all(_uncontested(observations.get(t, {}), uid, member["team_uid"], p)
                   for t, p in zip((times[0], times[-1]), ends)):
            continue
        if not all(_uncontested(observations.get(t, {}), uid, member["team_uid"]) for t in times[1:-1]):
            continue
        measured = _native_phases(source, window, ends)
        if measured is None:
            continue
        phases, departure, arrival = measured
        # Ordinary motion through an occlusion can also replace one endpoint
        # template with the other. Only a physically discontinuous switch is a TP.
        if math.dist(ends[0]["position"], ends[1]["position"]) <= 2 + SPEED * (times[arrival] - times[departure]):
            continue
        if states[arrival].get("position_source") != "prior_only":
            continue
        # Keep the original candidate intact if we cannot follow its landing
        # through the remaining held estimates. A partial repair can jump back.
        if any(phase != 1 and state.get("position_source") == "prior_only"
               for phase, state in zip(phases[arrival:-1], states[arrival:-1])):
            continue
        eid = f"omen-portrait-switch:{uid}:{times[arrival]:.6f}"
        for i in range(arrival, len(states)):
            p = states[i]
            if p.get("position_source") != "prior_only":
                continue
            for key in ("identity_support_ids", "uncertainty", "position_candidates", "conditional_alive"):
                p.pop(key, None)
            p.update(observation_ids=[], break_before=p.get("break_before", False) or i == arrival,
                     support_ids=ends[1]["observation_ids"],
                     identity_candidates=[uid],
                     identity_status="assigned",
                     position=list(ends[1]["position"]),
                     position_source="tracked",
                     method="native_omen_portrait_boundary")
            if p["life_state"] == "unknown":
                p["conditional_alive"] = True
        for i in range(arrival + 1, len(states)):
            before, after = states[i-1:i+1]
            if not any(s.get("method") == "native_omen_portrait_boundary" for s in (before, after)):
                continue
            a, b = before.get("position"), after.get("position")
            if a is None or b is None or math.dist(a, b) > 2 + SPEED * (times[i] - times[i - 1]):
                after["break_before"] = True
        states[arrival].update(break_before=True, verified_displacement={"evidence_id": eid})
        found.append(dict(kind="visual_relocation", source="native_omen_portrait_boundary", verified=True,
                          evidence_id=eid, round_uid=window[0]["round_uid"], asset_id=raw["asset_id"],
                          player_uid=uid, video_ms=times[arrival], previous_video_ms=times[departure],
                          observation_ids=ends[0]["observation_ids"] + ends[1]["observation_ids"]))
    return found
