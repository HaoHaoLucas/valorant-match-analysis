"""Resolve short gaps between named Omen portraits from the native broadcast frames."""

import math

import cv2
import numpy as np

from .alignment import nonlive_frame
from .trajectory_v2 import SPEED
from .trajectory_route_appearance import _crops_at, _patch, project, valid
from .trajectory_reconstruction_review import _inverse


def candidates(routes):
    """Only inferred interiors between two direct named measurements can change."""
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
        eid = f"omen-portrait-switch:{uid}:{times[arrival]:.6f}"
        for i in range(1, len(states) - 1):
            if not valid(window[i]):
                continue
            p, phase = states[i], phases[i]
            for key in ("identity_support_ids", "uncertainty", "position_candidates", "conditional_alive"):
                p.pop(key, None)
            p.update(observation_ids=[], break_before=phase is None or phases[i - 1] != phase,
                     support_ids=[] if phase is None else ends[phase]["observation_ids"],
                     identity_candidates=[] if phase is None else [uid],
                     identity_status="unassigned" if phase is None else "assigned",
                     position=None if phase is None else list(ends[phase]["position"]),
                     position_source=None if phase is None else "tracked",
                     method="native_omen_portrait_boundary")
            if phase is not None and p["life_state"] == "unknown":
                p["conditional_alive"] = True
        states[arrival].update(break_before=True, verified_displacement={"evidence_id": eid})
        found.append(dict(kind="visual_relocation", source="native_omen_portrait_boundary", verified=True,
                          evidence_id=eid, round_uid=window[0]["round_uid"], asset_id=raw["asset_id"],
                          player_uid=uid, video_ms=times[arrival], previous_video_ms=times[departure],
                          observation_ids=ends[0]["observation_ids"] + ends[1]["observation_ids"]))
    return found


def _single_face(observation, member):
    uid = member["player_uid"]
    detections = [d for d in observation["detections"] if d.get("visual_identity_scores", {}).get(uid, 0) >= .45]
    if len(detections) != 1:
        return None
    face = detections[0]
    if (face.get("detector_score", 0) < .8 or not observation.get("view_valid") or observation.get("cut")
            or not _uncontested(observation, uid, member["team_uid"], {"observation_ids": [face["detection_id"]]})
            or face["visual_identity_scores"][uid] < .95):
        return None
    return face


def early_jump_candidates(routes):
    """An ambiguous assignment switches away from a held location, before a named landing."""
    frames = routes["frames"]
    if not frames:
        return
    for member in routes["roster"]:
        if (member.get("agent") or "").casefold() != "omen":
            continue
        slot = next(i for i, p in enumerate(frames[0]["players"]) if p["player_uid"] == member["player_uid"])
        for i in range(2, len(frames) - 2):
            previous, jump, landing = (frames[k]["players"][slot] for k in (i - 1, i, i + 1))
            if (previous.get("method") == "v2_last_or_next_location" and previous["identity_status"] == "ambiguous"
                    and jump["identity_status"] == "ambiguous" and jump.get("position_source") == "tracked"
                    and landing.get("position_source") == "interpolated" and not jump.get("verified_displacement")
                    and previous["position"] and jump["position"] and landing["position"]
                    and math.dist(previous["position"], jump["position"]) >= 12
                    and math.dist(jump["position"], landing["position"]) <= 1.5):
                yield member, slot, i


def reconcile_early_omen_jumps(routes, raw, source):
    """Correct a one-frame premature jump only when the old face is still measured on that frame."""
    frames = routes["frames"]
    observations = {o["video_ms"]: o for o in raw.get("observations", [])}
    events = []
    for member, slot, i in early_jump_candidates(routes):
        uid = member["player_uid"]
        t = frames[i]["video_ms"]
        if t not in observations:
            continue
        lo = i - 1
        while lo >= 0 and frames[lo]["video_ms"] not in observations and t - frames[lo]["video_ms"] <= 150:
            lo -= 1
        after = []
        for j in range(i + 1, len(frames)):
            if frames[j]["video_ms"] - t > 300:
                break
            if frames[j]["video_ms"] in observations:
                after.append(j)
                if len(after) == 2:
                    break
        if lo < 0 or t - frames[lo]["video_ms"] > 150 or len(after) != 2:
            continue
        hi = after[-1]
        window = frames[lo:hi + 1]
        times = [f["video_ms"] for f in window]
        states = [f["players"][slot] for f in window]
        if (not all(valid(f) for f in window)
                or len({f["round_uid"] for f in window}) != 1
                or any(p["life_state"] == "dead" or p.get("verified_displacement") for p in states)
                or len({p.get("life_segment_id") for p in states}) != 1
                or any(not 0 < b - a <= 85 for a, b in zip(times, times[1:]))
                or any(e["player_uid"] == uid and times[0] <= e["video_ms"] <= times[-1]
                       for e in raw.get("visual_relocations", []))):
            continue
        indices = [lo, i, *after]
        faces = [_single_face(observations[frames[j]["video_ms"]], member) for j in indices]
        if not all(faces):
            continue
        old, new = faces[1], faces[2]
        left, right = (f["center_plot"] for f in (old, new))
        anchor = frames[after[0]]["players"][slot]
        if (anchor.get("position_source") != "observed" or anchor["identity_status"] != "assigned"
                or new["detection_id"] not in anchor["observation_ids"]
                or max(math.dist(faces[0]["center_plot"], left), math.dist(faces[3]["center_plot"], right),
                       math.dist(frames[i - 1]["players"][slot]["position"], left),
                       math.dist(frames[i]["players"][slot]["position"], right)) > 1.5):
            continue
        measured = _native_phases(source, window, [{"position": left}, {"position": right}])
        if measured is None:
            continue
        phases, departure, arrival = measured
        if (lo + departure != i or lo + arrival != i + 1 or phases != [0] * (departure + 1) + [1] * (hi - i)):
            continue
        eid = f"omen-portrait-edge:{uid}:{times[arrival]:.6f}"
        for j, face in ((i, old), (i + 1, new)):
            state = frames[j]["players"][slot]
            for key in ("uncertainty", "position_candidates", "identity_support_ids"):
                state.pop(key, None)
            state.update(position=list(face["center_plot"]), position_source="tracked", identity_status="assigned",
                         method="native_omen_portrait_edge", support_ids=[face["detection_id"]], observation_ids=[],
                         identity_candidates=[uid], break_before=j == i + 1)
            if state["life_state"] == "unknown":
                state["conditional_alive"] = True
        frames[i + 1]["players"][slot]["verified_displacement"] = {"evidence_id": eid}
        events.append(dict(kind="visual_relocation", source="native_omen_portrait_edge", verified=True,
                           evidence_id=eid, round_uid=window[0]["round_uid"], asset_id=raw["asset_id"],
                           player_uid=uid, video_ms=times[arrival], previous_video_ms=t,
                           observation_ids=[face["detection_id"] for face in faces]))
    return events
