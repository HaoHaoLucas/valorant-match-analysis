"""Backtrack a confirmed return over a short off-map opening prior."""

from math import dist

from .trajectory_branch_paths import _estimate, _safe_edges, _safe_to_replace
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point


def _window(s, uid, surface):
    # Only the first live spell qualifies. Leave the entire conditional prefix
    # and the original observation that seeded its prior untouched.
    for start, t in enumerate(s.times):
        p = s.player(t, uid)
        if p.get("life_state") != "unknown":
            break
    else:
        return
    if not start or p.get("life_state") != "alive":
        return
    prior = s.player(s.times[start - 1], uid)
    site = prior.get("position")
    ids = prior.get("support_ids", ())
    if (
        not prior.get("conditional_alive")
        or prior.get("method") != "v2_last_or_next_location"
        or len(ids) != 1
        or not valid_point(site)
        or surface.distance_at(site) < 4
        or not _allowed(s, uid, ids[0])
        or s.owners[ids[0]] != [uid]
    ):
        return
    stamp, box = s.dets[ids[0]]
    if (
        not _ordinary(box)
        or not 0 < t - stamp <= 2000
        or dist(site, box["center_plot"]) > 0.1
        or s.player(stamp, uid).get("life_state") != "unknown"
    ):
        return
    for i in range(start, len(s.times)):
        a = s.times[i]
        state = s.player(a, uid)
        if a - t > 1600:
            return
        if state.get("break_before"):
            if (
                a - t >= 300
                and state.get("boundary_reason") == "unsupported_prior_reacquisition"
                and _root(s, a, uid)
            ):
                return start, i
            return
        if (
            state.get("method") != "v2_last_or_next_location"
            or state.get("position_source") != "prior_only"
            or state.get("identity_status") != "ambiguous"
            or state.get("position") != site
            or state.get("support_ids") != ids
            or state.get("observation_ids")
            or state.get("identity_support_ids")
            or state.get("boundary_reason")
            or not _safe_to_replace(state)
        ):
            return


def _proposal(s, uid, surface, start, stop):
    right = s.times[stop]
    xy = s.player(right, uid)["position"]
    if (
        surface.distance_at(xy) > 0.75
        or dist(xy, s.player(s.times[start], uid)["position"]) < 12
    ):
        return
    # Require three consecutive exclusive observations after the tracker reset.
    after = [t for t in s.ot if right <= t <= right + 300][:3]
    if len(after) != 3 or after[0] != right:
        return
    span = s.times[start : s.index[after[-1]] + 1]
    if not s.continuous(span, uid, allow_tracker_break=True) or not s.native_span(
        uid, span
    ):
        return
    anchors = []
    for t in after:
        if not _root(s, t, uid) or dist(s.player(t, uid)["position"], xy) > 2:
            return
        oid = s.player(t, uid)["observation_ids"][0]
        if not _ordinary(s.dets[oid][1]):
            return
        anchors.append(oid)

    # The team must occupy the return site throughout the hold. A named POV
    # or a reliable competing portrait vetoes extrapolation, even for one tick.
    hits = []
    last = span[0]
    for t in span:
        if t not in s.obs:
            continue
        occupied = False
        free = []
        for d in s.obs[t]["detections"]:
            if d.get("named_pov_evidence", {}).get("player_uid") == uid:
                return
            if not _ordinary(d) or d.get("detector_score", 0) < 0.6:
                continue
            delta = dist(d["center_plot"], xy)
            if d.get("visual_team_uid") not in (s.teams[uid], None):
                continue
            if delta > 4 and _score(d, uid) >= 0.75:
                return
            if d.get("visual_team_uid") != s.teams[uid]:
                continue
            occupied |= delta <= 4
            oid = d["detection_id"]
            if (
                t < right
                and delta <= 2
                and _score(d, uid) >= 0.9
                and _allowed(s, uid, oid)
                and s.replacement_center(uid, oid)
            ):
                free.append((_score(d, uid), oid))
        if not occupied or t - last > 150:
            return
        last = t
        if free:
            hits.append((t, max(free)[1]))
    if (
        len(hits) < 3
        or right - hits[-3][0] > 400
        or hits[-1][0] - hits[-3][0] < 100
        or right - hits[-1][0] > 150
    ):
        return
    witnesses = [oid for _, oid in hits[-3:]]
    changes = {}
    for i in range(start, stop):
        old = s.player(s.times[i], uid)
        changes[i] = _estimate(
            old,
            xy,
            anchors + witnesses,
            "reacquired_team_estimate",
            max(6, (old.get("uncertainty") or {}).get("radius_percent", 0)),
            hold=True,
        )
    # Never draw a line from the stale background location to the live estimate.
    changes[start].update(
        break_before=True, boundary_reason="unsupported_prior_reacquisition"
    )
    if not _safe_edges(s, uid, changes) or carrier_conflict(
        s.raw,
        uid,
        [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
    ):
        return
    return changes, dict(
        uid=uid,
        start=span[0],
        end=s.times[stop - 1],
        anchors=anchors,
        independent_ids=witnesses,
        reason="off_map_opening_prior",
    )


def repair(raw, routes, source, *, surface):
    """Commit only a unique short return supported on both sides of the reset."""
    empty = dict(windows=[], applied_cells=0)
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return empty
    plans = [
        plan
        for uid in s.teams
        if (window := _window(s, uid, surface))
        and (plan := _proposal(s, uid, surface, *window))
    ]
    if len(plans) != 1:
        return empty
    changes, window = plans[0]
    for i, p in changes.items():
        s.frames[i]["players"][s.slots[window["uid"]]] = p
    window.update(status="accepted", applied_cells=len(changes))
    return dict(windows=[window], applied_cells=len(changes))
