"""Rejoin a disputed detour between two independently observed portraits."""

from itertools import pairwise
from math import dist

from .trajectory_branch_paths import (
    _REFERENCES,
    _estimate,
    _retained_owners,
    _safe_edges,
    _safe_to_replace,
)
from .trajectory_disputed_chain import _connect
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_group import _anchor
from .trajectory_opening_paths import _sample
from .trajectory_opening_reconnect import _artifact, _confirmed_return
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_v2 import SPEED


def _windows(s, u):
    """A rapid bracket to a distant cluster followed by a tracker reset."""
    previous = None
    start = None
    for i, frame in enumerate(s.frames):
        p = frame["players"][s.slots[u]]
        if p.get("break_before"):
            if (
                start is not None
                and p.get("boundary_reason") == "unsupported_prior_reacquisition"
            ):
                if 4000 <= s.times[i] - s.times[start] <= 18000:
                    yield start, i
            start = previous = None
        if not p.get("observation_ids"):
            continue
        if previous is not None and previous + 1 < i:
            old = s.frames[previous]["players"][s.slots[u]]
            dt = s.times[i] - s.times[previous]
            if (
                valid_point(old.get("position"))
                and valid_point(p.get("position"))
                and dist(old["position"], p["position"]) >= max(10, 0.012 * dt)
                and all(
                    s.player(t, u).get("method") == "v2_bracket"
                    for t in s.times[previous + 1 : i]
                )
            ):
                start = previous
        previous = i


def _dispute(s, u, times, roots, site):
    """Either a recurring stationary symbol or one persistent other owner."""
    measured = [t for t in times if s.player(t, u).get("observation_ids")]
    if len(roots) < 12 or len(measured) != len(roots):
        return
    for t in measured:
        p = s.player(t, u)
        (oid,) = p["observation_ids"]
        if oid in s.dets:
            stamp, d = s.dets[oid]
            if (
                stamp != t
                or not _ordinary(d)
                or not _allowed(s, u, oid)
                or d.get("visual_team_uid") != s.teams[u]
                or dist(p["position"], d["center_plot"]) > 0.01
            ):
                return
    if sum(_root(s, t, u) for t in measured) > 0.1 * len(measured):
        return
    owners = {v for oid in roots for v in s.owners[oid] if v != u}
    if not owners:
        if (
            not any(
                s.player(t, u).get("method") == "occluded_peer_prediction"
                for t in times
            )
            or any(dist(site, s.player(t, u)["position"]) > 2.5 for t in measured)
            or sum(dist(site, s.player(t, u)["position"]) < 1 for t in measured)
            < 0.85 * len(measured)
            or not _artifact(s, u, site)
        ):
            return
        return None, set()

    if len(owners) != 1:
        return
    (other,) = owners
    if (
        s.teams[other] != s.teams[u]
        or not s.continuous(times, other)
        or not s.native_span(other, times)
        or sum(other in s.owners[o] for o in roots) < 0.8 * len(roots)
    ):
        return
    for t in measured:
        p = s.player(t, u)
        (oid,) = p["observation_ids"]
        q = s.player(t, other)
        if (
            not _allowed(s, other, oid)
            or not valid_point(q.get("position"))
            or dist(q["position"], s.dets[oid][1]["center_plot"]) > 1
            or (
                other in s.owners[oid]
                and (
                    q.get("observation_ids") != [oid]
                    or "group_shared"
                    not in (p["position_source"], q["position_source"])
                )
            )
        ):
            return
    # Some frames are interpolation-only for the other player. Its identity
    # votes still belong to it, even if the target was the sole direct owner.
    retained = set()
    for f in s.frames:
        for p in f["players"]:
            if p["player_uid"] == u:
                continue
            for field in _REFERENCES:
                ids = roots.intersection(p.get(field, ()))
                if ids:
                    if (
                        p["player_uid"] != other
                        or not times[0] <= f["video_ms"] <= times[-1]
                    ):
                        return
                    retained.update(ids)
    return other, retained


def _path(s, surface, u, peer, span, ticks, roots):
    """Prefer free detections within a moving group, connecting both endpoints."""

    def edge(t):
        p = s.player(t, u)
        return t, p["position"], p["observation_ids"], 0

    if not s.native_span(peer, span) or not s.continuous(span, peer):
        return
    hits = [(t, _center(s, surface, u, t, peer, roots, False)) for t in ticks]
    hits = [(t, hit) for t, hit in hits if hit]
    if (
        len(hits) < 12
        or len(hits) < 0.85 * len(ticks)
        or sum(_root(s, t, peer, peer=True) for t, _ in hits) < 0.75 * len(ticks)
    ):
        return
    left, right = edge(span[0]), edge(span[-1])
    diameter = s.raw["avatar_diameter_px"] * 100 / s.src["registration"]["rect"][2]
    if (
        dist(hits[0][1][0], left[1]) > diameter
        or dist(hits[-1][1][0], right[1]) > 2 * diameter
    ):
        return
    rows = [left]
    for t, (center, oid) in hits:
        rows.append((t, center, [oid], 0.7))
        for d in s.obs[t]["detections"]:
            candidate = d["detection_id"]
            if (
                _ordinary(d)
                and d.get("visual_team_uid") == s.teams[u]
                and d.get("detector_score", 0) >= 0.55
                and _allowed(s, u, candidate)
                and s.replacement_center(u, candidate)
                and dist(center, d["center_plot"]) <= 2 * diameter
                and surface.distance_at(d["center_plot"]) <= 1.5
            ):
                rows.append(
                    (
                        t,
                        d["center_plot"],
                        [candidate],
                        d["detector_score"] + _score(d, u) + 0.25,
                    )
                )
    chosen = _connect([*rows, right], ticks)
    if not chosen:
        return
    knots = _knots(chosen)
    if len(knots) < 0.7 * len(ticks):
        return
    path = (
        [left]
        + [
            r
            for r in knots
            if all(dist(r[1], e[1]) <= SPEED * abs(r[0] - e[0]) for e in (left, right))
        ]
        + [right]
    )
    if any(b[0] - a[0] > 700 for a, b in pairwise(path)):
        return
    return path


def _safe(p):
    if (
        p.get("break_before")
        or p.get("boundary_reason")
        or len(p.get("observation_ids", ())) > 1
    ):
        return False
    if p.get("method") == "occluded_peer_prediction":
        if (
            p.get("observation_ids")
            or p.get("position_source") != "interpolated"
            or p.get("identity_status") != "ambiguous"
            or p.get("offset_source") != "relative_motion"
            or p.get("occlusion_anchors") != "bracketed"
        ):
            return False
        # This pass accepts only an unmeasured occlusion bracket. Reuse the
        # normal interpolation checks without changing the global policy.
        return _safe_to_replace(dict(p, method="v2_bracket"))
    return _safe_to_replace(p, hole=True)


def _proposal(s, surface, u, start, stop):
    span = s.times[start : stop + 1]
    times = span[1:-1]
    if (
        not s.native_span(u, span)
        or not s.continuous(span, u, allow_tracker_break=True)
        or not all(_safe(s.player(t, u)) for t in times)
    ):
        return
    left = _anchor(s, u, start, -1)
    if not left:
        return
    predicted = {
        s.player(t, u).get("predicted_peer_uid")
        for t in times
        if s.player(t, u).get("method") == "occluded_peer_prediction"
    }
    for v in predicted:
        if (
            v == u
            or s.teams.get(v) != s.teams[u]
            or not s.continuous(times, v)
            or not s.native_span(v, times)
        ):
            return
    roots = {oid for t in times for oid in s.player(t, u).get("observation_ids", ())}
    site = next(
        s.player(t, u)["position"]
        for t in times
        if s.player(t, u).get("observation_ids")
    )
    right = _confirmed_return(s, u, stop, site)
    if (
        not right
        or not s.native_span(u, s.times[stop : right[0] + 1])
        or not s.continuous(s.times[stop : right[0] + 1], u)
    ):
        return
    dispute = _dispute(s, u, times, roots, site)
    if not dispute:
        return
    other, retained = dispute
    retired = roots - retained
    plan = dict(
        uid=u, kind="reacquired_team_estimate", points=[(t, None, None) for t in times]
    )
    if not _retained_owners(s, plan, retired):
        return
    ticks = [t for t in s.ot if times[0] <= t <= times[-1]]
    paths = [
        (v, path)
        for v in s.teams
        if v not in (u, other) and s.teams[v] == s.teams[u]
        if (path := _path(s, surface, u, v, span, ticks, roots))
    ]
    if len(paths) != 1:
        return
    peer, path = paths[0]
    stamps = [r[0] for r in path]
    changes = {}
    for i, t in enumerate(times, start + 1):
        xy, ids = _sample(path, stamps, t)
        if not valid_point(xy) or surface.distance_at(xy) > 1.5:
            return
        for d in s.obs.get(t, {}).get("detections", ()):
            oid = d["detection_id"]
            if d.get("named_pov_evidence", {}).get("player_uid") == u or (
                oid not in roots
                and d.get("visual_team_uid") == s.teams[u]
                and d.get("detector_score", 0) >= 0.6
                and _score(d, u) >= 0.7
                and dist(xy, d["center_plot"]) > 5
                and not (
                    other
                    and s.owners[oid] == [other]
                    and _ordinary(d)
                    and _allowed(s, other, oid)
                    and s.player(t, other).get("observation_ids") == [oid]
                    and valid_point(s.player(t, other).get("position"))
                    and dist(d["center_plot"], s.player(t, other)["position"]) < 0.01
                )
            ):
                return
        p = s.player(t, u)
        new = _estimate(
            p,
            xy,
            ids,
            "mixed_group_estimate",
            max(8, (p.get("uncertainty") or {}).get("radius_percent", 0)),
            related=[peer],
        )
        if retained.intersection(p.get("observation_ids", ())):
            new.pop("rejected_observation_ids")
        changes[i] = new

    # A tracklet may carry identity votes from the first false measurement
    # back into the preceding anchor. Remove only those votes, never positions.
    for i, t in enumerate(s.times):
        p = changes.get(i, s.player(t, u))
        if roots.intersection(p.get("identity_support_ids", ())):
            kept = [o for o in p["identity_support_ids"] if o not in roots]
            if (
                not kept
                or not _safe_to_replace(p)
                or i > start
                or s.times[start] - t > 2000
                or not s.native_span(u, s.times[i : start + 1])
                or not s.continuous(s.times[i : start + 1], u)
            ):
                return
            changes[i] = p = dict(p, identity_support_ids=kept)
        if any(roots.intersection(p.get(k, ())) for k in _REFERENCES):
            return
    if not _safe_edges(s, u, changes) or carrier_conflict(
        s.raw, u, [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()]
    ):
        return
    return changes, dict(
        uid=u,
        start=s.times[min(changes)],
        position_start=times[0],
        end=times[-1],
        foreground=peer,
        other_owner=other,
        attribution_only_ids=sorted(retained),
        rejected_roots=sorted(retired),
        anchors=sorted(set(left[2] + right[1])),
    )


def repair(raw, routes, source, *, surface):
    """Apply only a unique complete repair on the frozen observer grid."""
    empty = dict(windows=[], applied_cells=0)
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return empty
    proposals = [
        plan
        for u in s.teams
        for start, stop in _windows(s, u)
        if (plan := _proposal(s, surface, u, start, stop))
    ]
    if len(proposals) != 1:
        return empty
    changes, window = proposals[0]
    for i, p in changes.items():
        s.frames[i]["players"][s.slots[window["uid"]]] = p
    window.update(status="accepted", applied_cells=len(changes))
    return dict(windows=[window], applied_cells=len(changes))
