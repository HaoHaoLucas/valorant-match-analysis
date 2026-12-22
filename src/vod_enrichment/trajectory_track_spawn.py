"""Reject opening background detections beside a corroborated teammate overlap."""

from itertools import groupby, pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import valid_point


def _return(s, uid, end):
    """Use the subsequent live portrait only as a check, never fill the gap."""
    segment = s.player(end, uid).get("life_segment_id")
    hits = []
    for t in s.times[s.index[end] + 1 :]:
        p = s.player(t, uid)
        if (
            t - end > 3200
            or p.get("life_segment_id") != segment
            or not s.continuous([t], uid)
            or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
            or p.get("break_before")
            and p.get("method")
            not in (
                "unsupported_identity_prior",
                "overlapping_center_estimate",
                "hidden_teammate_estimate",
            )
            and p.get("boundary_reason") != "unsupported_prior_reacquisition"
        ):
            return
        if t in s.obs and _root(s, t, uid):
            hits.append(p["observation_ids"][0])
            if len(hits) == 3:
                span = s.times[s.index[end] : s.index[t] + 1]
                if (
                    t - s.dets[hits[0]][0] <= 400
                    and s.native_span(uid, span)
                    and all(b - a <= 120 for a, b in pairwise(span))
                ):
                    return hits
                return


def _track(s, surface, uid, peer, times, ticks, roots):
    """Follow a continuous teammate only with repeated independent overlap evidence."""
    if not s.continuous(times, peer, conditional=True) or not s.native_span(
        peer, times
    ):
        return
    if any(
        s.player(a, peer)["life_state"] == "alive"
        and s.player(b, peer)["life_state"] != "alive"
        for a, b in pairwise(times)
    ):
        return
    rows = {}
    witnesses = []
    for t in ticks:
        c = _center(s, surface, uid, t, peer, roots, True)
        if not c:
            continue
        rows[t] = t, c[0], [c[1]], 1
        for d in s.obs[t]["detections"]:
            oid = d["detection_id"]
            if (
                _ordinary(d)
                and d.get("visual_team_uid") == s.teams[uid]
                and d.get("detector_score", 0) >= 0.5
                and 0.7 <= dist(c[0], d["center_plot"]) <= 3
                and surface.distance_at(d["center_plot"]) <= 1
                and _allowed(s, uid, oid)
                and s.replacement_center(uid, oid)
            ):
                witnesses.append(oid)
                break
    if (
        len(rows) < 0.85 * len(ticks)
        or len(witnesses) < max(4, 0.25 * len(ticks))
        or sum(_root(s, t, peer, peer=True) for t in rows) < 0.6 * len(ticks)
    ):
        return
    points = []
    # Do not smooth through the transition from conditional to confirmed life.
    for _, group in groupby(times, lambda t: s.player(t, uid)["life_state"]):
        part = list(group)
        knots = _knots([rows[t] for t in part if t in rows])
        stamps = [r[0] for r in knots]
        if len(knots) < 3 or any(
            b - a > 300 for a, b in pairwise([part[0], *stamps, part[-1]])
        ):
            return
        for t in part:
            xy, ids = _sample(knots, stamps, max(stamps[0], min(t, stamps[-1])))
            points.append((t, xy, ids))
    return points, witnesses


def _proposal(s, surface, u):
    """Only the first compact, entirely off-map island may be retired."""
    first = next(
        (i for i, t in enumerate(s.times) if s.player(t, u).get("position")), None
    )
    if first is None or any(
        s.player(t, u).get("life_state") == "dead" for t in s.times[:first]
    ):
        return
    times = []
    roots = set()
    for t in s.times[first:]:
        p = s.player(t, u)
        if not p.get("position"):
            break
        if (
            t - s.times[first] > 4500
            or not valid_point(p["position"])
            or surface.distance_at(p["position"]) < 8
            or dist(p["position"], s.player(s.times[first], u)["position"]) > 3
            or p.get("boundary_reason")
            or p.get("method")
            not in ("v2_last_or_next_location", "v2_bracket", "v2_track_assignment")
        ):
            return
        for oid in p.get("observation_ids", ()):
            if not _allowed(s, u, oid):
                return
            stamp, d = s.dets[oid]
            if (
                stamp != t
                or not _ordinary(d)
                or s.owners[oid] != [u]
                or dist(p["position"], d["center_plot"]) > 0.5
                or _score(d, u) >= 0.9
            ):
                return
            roots.add(oid)
        times.append(t)
    if (
        not roots
        or not s.player(times[0], u).get("break_before")
        or not s.continuous(times, u, conditional=True)
        or not s.native_span(u, times)
        or s.player(times[-1], u)["life_state"] != "alive"
        or any(
            s.player(a, u)["life_state"] == "alive"
            and s.player(b, u)["life_state"] != "alive"
            for a, b in pairwise(times)
        )
        or any(set(s.player(t, u).get("support_ids", ())) - roots for t in times)
        or any(
            roots.intersection(s.player(t, u).get("identity_support_ids", ()))
            for t in s.times
            if t < times[0] or t > times[-1]
        )
    ):
        return
    ticks = [t for t in times if t in s.obs]
    if len(ticks) < 10:
        return
    hits = _return(s, u, times[-1])
    if not hits:
        return
    paths = [
        track
        for peer in s.teams
        if peer != u
        and s.teams[peer] == s.teams[u]
        and (track := _track(s, surface, u, peer, times, ticks, roots))
    ]
    if len(paths) != 1:
        return
    points, witnesses = paths[0]
    if any(dist(points[-1][1], s.dets[oid][1]["center_plot"]) > 5 for oid in hits):
        return
    for t, xy, _ in points:
        if t not in s.obs:
            continue
        for d in s.obs[t]["detections"]:
            if d.get("named_pov_evidence", {}).get("player_uid") == u or (
                d["detection_id"] not in roots
                and _ordinary(d)
                and _score(d, u) >= 0.7
                and d.get("detector_score", 0) >= 0.55
                and _allowed(s, u, d["detection_id"])
                and surface.distance_at(d["center_plot"]) <= 1.5
                and dist(xy, d["center_plot"]) > 5
            ):
                return
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="opening_background_overlap",
        start=times[0],
        end=times[-1],
        opening=True,
        points=points,
        anchors=[],
        calibration_ids=hits + witnesses,
        rejected_roots=sorted(roots),
        radius=7,
    )


def repair(raw, routes, source, *, surface):
    scene = registered_scene(raw, routes, source, surface=surface)
    if scene is None:
        return dict(windows=[], applied_cells=0)
    plans = [p for u in sorted(scene.teams) if (p := _proposal(scene, surface, u))]
    return _arbitrate(scene, plans, surface=surface)
