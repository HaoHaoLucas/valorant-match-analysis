"""Split a long interpolation when a named Omen ultimate hides the portrait."""

from bisect import bisect_left
from itertools import pairwise
from math import dist

import cv2
import numpy as np

from .trajectory_covered_visual import registered_crops, registered_square
from .trajectory_slot_visual import _patch
from .trajectory_branch_paths import _estimate, _safe_edges, _safe_to_replace
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_route_displacements import _casts
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict


def _events(raw):
    """Keep only a four-sample name and ring change corroborated by the HUD portrait."""
    roster = [
        member
        for member in raw.get("roster", ())
        if member.get("agent") == "omen" and member.get("name")
    ]
    if not roster:
        return
    details = raw.get("route_hud") or []
    if not details or any("video_ms" not in f for f in details):
        return
    frames = {f["video_ms"]: f for f in details}
    if len(frames) != len(details):
        return
    for uid, stamps, slot, _ in _casts(details, roster):
        for t in stamps:
            frame = frames[t]
            matches = [
                p
                for p in frame["hud_life"]["slots"]
                if p.get("slot_index") == slot or p.get("player_uid") == uid
            ]
            if slot is None or len(matches) != 1:
                break
            agent = matches[0]["raw"].get("agent") or {}
            if agent.get("value") != "omen" or (agent.get("score") or 0) < 0.8:
                break
        else:
            yield uid, stamps, slot, [frames[t].get("round_uid") for t in stamps]


def _stable(s, uid, ticks, xy):
    for t in ticks:
        if not _root(s, t, uid):
            return False
        p = s.player(t, uid)
        d = s.dets[p["observation_ids"][0]][1]
        if (
            not _ordinary(d)
            or d.get("detector_score", 0) < 0.75
            or _score(d, uid) < 0.9
            or dist(p["position"], xy) > 1.5
        ):
            return False
    return True


def _cover(s, uid, surface, ticks, landing):
    """Require an isolated teammate and a new dark patch confined to the overlap."""
    if not registered_square(s.src["registration"]):
        return
    hidden = ticks[8:-4]
    peer_span = s.times[s.index[ticks[0]] : s.index[ticks[-1]] + 1]
    candidates = []
    for v in s.teams:
        if uid == v or s.teams[v] != s.teams[uid]:
            continue
        if not s.continuous(peer_span, v) or not s.native_span(v, peer_span):
            continue
        poses = [s.player(t, v).get("position") for t in ticks]
        if not all(poses):
            continue
        center = np.median(poses, axis=0).tolist()
        if (
            not 3 <= dist(center, landing) <= 8
            or surface.distance_at(center) > 1
            or max(dist(center, xy) for xy in poses) > 1.5
        ):
            continue
        evidence = [
            s.player(t, v)["observation_ids"][0]
            for t in hidden
            if _root(s, t, v) and _allowed(s, uid, s.player(t, v)["observation_ids"][0])
        ]
        if len(evidence) >= 0.8 * len(hidden):
            candidates.append((v, center, evidence))
    if len(candidates) != 1:
        return
    v, center, evidence = candidates[0]
    frames = registered_crops(s.src, s.src.get("media_path"), ticks, 1)
    if not frames:
        return
    side = 2 * round(0.7 * s.raw["avatar_diameter_px"]) + 1
    scale = s.src["registration"]["rect"][2] / 100
    # The underlying portrait is never claimed as an independent detection.
    # Check for a persistent change at the same pixels, not a single dark frame.
    masks = []
    for t in ticks:
        patch = _patch(frames[t][1], [a * scale for a in center], side)
        if patch is None:
            return
        masks.append(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) < 65)
    visible = np.mean(masks[:8] + masks[-4:], axis=0)
    covered = np.mean(masks[8:-4], axis=0)
    changed = (visible < 0.1) & (covered >= 0.75)
    if changed.mean() < 0.02 or any(
        np.mean(mask[changed]) < 0.6 for mask in (masks[8], masks[-5])
    ):
        return
    if any(np.mean(mask[changed]) > 0.25 for mask in (masks[7], masks[-4])):
        return
    return center, v, evidence


def _proposal(s, uid, stamps, slot, rounds, surface, left, right):
    a, b = s.ot[left], s.ot[right]
    if not 2500 <= b - a <= 4500 or left < 7 or right + 4 > len(s.ot):
        return
    before, after = s.ot[left - 7 : left + 1], s.ot[right : right + 4]
    ticks = s.ot[left - 7 : right + 4]
    if (
        before[-1] - before[0] < 400
        or after[-1] - after[0] < 150
        or any(y - x > 120 for x, y in pairwise(ticks))
    ):
        return
    start = min(s.index[before[0]], bisect_left(s.times, stamps[0]))
    end = s.index[after[-1]]
    span = s.times[start : end + 1]
    if (
        stamps[0] < s.times[0]
        or not s.continuous(span, uid)
        or not s.native_span(uid, span)
        or any(s.player(t, uid).get("boundary_reason") for t in span)
        or not rounds[0]
        or set(rounds) != {rounds[0]}
        or any(s.tm[t].get("round_uid") != rounds[0] for t in span)
    ):
        return
    origin, landing = (s.player(t, uid)["position"] for t in (a, b))
    if (
        dist(origin, landing) < max(30, 0.01 * (b - a))
        or any(surface.distance_at(xy) > 1 for xy in (origin, landing))
        or not _stable(s, uid, before, origin)
        or not _stable(s, uid, after, landing)
    ):
        return
    # A surviving portrait or a named view during the supposed disappearance
    # could indicate ordinary movement, an overlap, or a cancelled cast.
    if any(
        d.get("named_pov_evidence", {}).get("player_uid") == uid
        or _score(d, uid) >= 0.25
        for t in s.ot[left + 1 : right]
        for d in s.obs[t]["detections"]
    ):
        return
    anchors = [s.player(t, uid)["observation_ids"][0] for t in (a, b)]
    cut = s.ot[left + 1]
    separation = s.times[s.index[s.ot[right - 1]] + 1]
    if separation >= b:
        return
    cover = _cover(s, uid, surface, ticks, landing)
    if not cover:
        return
    center, peer, evidence = cover
    changes = {}
    for i in range(s.index[a] + 1, s.index[b]):
        t = s.times[i]
        old = s.player(t, uid)
        if (
            not _safe_to_replace(old)
            or old.get("method") != "v2_bracket"
            or old.get("position_source") != "interpolated"
            or old.get("identity_status") != "ambiguous"
            or old.get("observation_ids")
            or old.get("identity_support_ids")
            or old.get("support_ids") != anchors
        ):
            return
        # The first missing tick approximates the relocation. Never classify
        # the inferred destination as a measured position or a verified cast.
        xy = origin if t < cut else center if t < separation else landing
        overlap = cut <= t < separation
        p = _estimate(
            old,
            xy,
            anchors + evidence[::8] if overlap else anchors,
            "omen_ultimate_estimate",
            max(6, (old.get("uncertainty") or {}).get("radius_percent", 0)),
            hold=True,
            related=[peer] if overlap else (),
        )
        if t == cut:
            p.update(break_before=True, boundary_reason="omen_ultimate_relocation")
        if t == separation:
            p.update(break_before=True, boundary_reason="omen_portrait_separation")
        changes[i] = p
    if not _safe_edges(s, uid, changes) or carrier_conflict(
        s.raw,
        uid,
        [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
    ):
        return
    return changes, dict(
        uid=uid,
        start=s.times[min(changes)],
        end=s.times[max(changes)],
        reason="named_omen_ultimate",
        anchors=anchors,
        hud_times=stamps,
        hud_slot=slot,
        last_origin_ms=a,
        peer_uid=peer,
        overlap_ids=evidence,
        separation_ms=separation,
        pixel_pts=ticks,
        first_absence_ms=cut,
        first_return_ms=b,
    )


def repair(raw, routes, source, *, surface):
    """Require an unambiguous full-observer cast and a matching native gap."""
    empty = dict(windows=[], applied_cells=0)
    events = list(_events(raw))
    if not events:
        return empty
    s = registered_scene(raw, routes, source, surface=surface)
    if not s or routes.get("roster") != raw.get("roster"):
        return empty
    plans = []
    for uid, stamps, slot, rounds in events:
        if s.roster.get(uid, {}).get("agent") != "omen":
            continue
        spent = stamps[2]
        hits = [
            i
            for i, t in enumerate(s.ot)
            if spent <= t <= spent + 6500 and _root(s, t, uid)
        ]
        for left, right in pairwise(hits):
            if 600 <= s.ot[left] - spent <= 2000:
                plan = _proposal(s, uid, stamps, slot, rounds, surface, left, right)
                if plan:
                    plans.append(plan)
    if len(plans) != 1:
        return empty
    changes, window = plans[0]
    for i, p in changes.items():
        s.frames[i]["players"][s.slots[window["uid"]]] = p
    window.update(status="accepted", applied_cells=len(changes))
    return dict(windows=[window], applied_cells=len(changes))
