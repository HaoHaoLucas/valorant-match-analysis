"""Rejoin a recurring static false positive to a measured team path after a tracker reset."""

from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_disputed_chain import _best
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_reacquisition import _windows
from .trajectory_route_surface import load
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene


def _artifact(s, u, site):
    """The same center must persist while the player is visible elsewhere."""
    repeats = [
        t
        for t in s.ot
        if _root(s, t, u)
        and dist(s.player(t, u)["position"], site) > 10
        and any(
            _ordinary(d)
            and d.get("detector_score", 0) >= 0.2
            and dist(d["center_plot"], site) < 1
            for d in s.obs[t]["detections"]
        )
    ]
    return len(repeats) >= 8 and repeats[-1] - repeats[0] >= 500


def _confirmed_return(s, u, i, site):
    t0 = s.times[i]
    p = s.player(t0, u)
    if (
        not p.get("break_before")
        or p.get("boundary_reason") != "unsupported_prior_reacquisition"
        or not p.get("position")
        or dist(site, p["position"]) < 12
        or len(p.get("observation_ids", ())) != 1
    ):
        return
    oid = p["observation_ids"][0]
    if not _allowed(s, u, oid) or s.owners[oid] != [u]:
        return
    stamp, det = s.dets[oid]
    if (
        stamp != t0
        or not _ordinary(det)
        or det.get("visual_team_uid") != s.teams[u]
        or dist(det["center_plot"], p["position"]) > 0.1
    ):
        return
    hits = []
    for j in range(i, len(s.times)):
        t = s.times[j]
        if t - t0 > 4500:
            break
        if (
            t in s.obs
            and _root(s, t, u)
            and dist(s.player(t, u)["position"], p["position"]) <= 5
        ):
            hits = [h for h in hits if t - h <= 1000] + [t]
            if len(hits) >= 3:
                return j, [oid, *(s.player(h, u)["observation_ids"][0] for h in hits)]


def _prefix_scores(rows, choices):
    """Mirror _best from all usable starts, with the same speed and gap limits."""
    # Seed the opposite pass at every admissible beginning.
    start = set(choices)
    suffix = [float("-inf")] * len(rows)
    for n in range(len(rows) - 1, 0, -1):
        t, xy, _, score = rows[n]
        if n in start:
            suffix[n] = max(suffix[n], score)
        for m in range(n - 1, 0, -1):
            dt = rows[m][0] - t
            if dt > 1800:
                break
            distance = dist(xy, rows[m][1])
            if dt and distance <= 0.8 + 0.007 * dt:
                suffix[m] = max(suffix[m], suffix[n] + rows[m][3] - 0.24 * distance)
    return suffix


def _route(s, u, surface, times, ticks, site, roots, right, left):
    """Follow independent or overlapping centers backwards from the return."""
    rows = [(right[0], right[1], [], 0)]
    for t in reversed(ticks):
        for d in s.obs[t]["detections"]:
            if d.get("named_pov_evidence", {}).get("player_uid") == u:
                return
            oid = d["detection_id"]
            if (
                oid in roots
                or not _ordinary(d)
                or d.get("detector_score", 0) < 0.55
                or d.get("visual_team_uid") != s.teams[u]
                or not _allowed(s, u, oid)
                or dist(site, d["center_plot"]) < 8
                or surface.distance_at(d["center_plot"]) > 1.5
            ):
                continue
            free = s.replacement_center(u, oid)
            if not free:
                if not any(
                    v != u
                    and s.teams[v] == s.teams[u]
                    and _center(s, surface, u, t, v, roots, times[0] == s.times[0])
                    for v in s.owners.get(oid, ())
                ):
                    continue
            score = d["detector_score"] + 2 * _score(d, u) + (0.25 if free else 0)
            rows.append((t, d["center_plot"], [oid], score))
    scores, prev = _best(rows)
    choices = [
        i
        for i, row in enumerate(rows)
        if i and row[0] - times[0] <= 350 and (left is None or dist(left, row[1]) <= 8)
    ]
    if not choices:
        return
    i = max(choices, key=scores.__getitem__)
    if scores[i] <= 0:
        return
    # Check alternate routes from any near-optimal start. A fork of a
    # few plot units is normal when several teammates overlap.
    best = scores[i]
    suffix = _prefix_scores(rows, choices)
    path = []
    while i:
        path.append(rows[i])
        i = prev[i]
    if len(path) < 0.7 * len(ticks):
        return
    knots = _knots(path)
    stamps = [r[0] for r in knots]
    if (
        len(knots) < 10
        or max(y - x for x, y in pairwise([times[0], *stamps, times[-1]])) > 500
    ):
        return
    points = [
        (t, *_sample(knots, stamps, min(max(t, stamps[0]), stamps[-1]))) for t in times
    ]
    if any(
        scores[n] + suffix[n] - r[3] >= best - 2
        and dist(r[1], points[s.index[r[0]] - s.index[times[0]]][1]) > 5
        for n, r in enumerate(rows)
        if n
    ):
        return
    if dist(points[-1][1], right[1]) > 4:
        return
    if any(
        _ordinary(d)
        and d["detection_id"] not in roots
        and d.get("visual_team_uid") == s.teams[u]
        and d.get("detector_score", 0) >= 0.75
        and _score(d, u) >= 0.85
        and dist(d["center_plot"], xy) > 5
        for t, xy, _ in points
        for d in s.obs.get(t, {}).get("detections", ())
    ):
        return
    return points


def _prior(s, u, a, left, site):
    """A short preceding hold is usable only near three direct observations."""
    start = s.times[a]
    if not left or dist(left, site) < 12:
        return
    prior = [
        t
        for t in s.ot
        if 0 < start - t <= 3500
        and _root(s, t, u)
        and dist(s.player(t, u)["position"], left) < 5
    ][-3:]
    if len(prior) < 3 or prior[-1] - prior[0] > 1200:
        return
    span = s.times[s.index[prior[0]] : a + 1]
    if not s.native_span(u, span) or any(y - x > 120 for x, y in pairwise(span)):
        return
    for t in span[:-1]:
        p = s.player(t, u)
        if (
            not s.continuous([t], u)
            or p.get("life_segment_id") != s.player(start, u).get("life_segment_id")
            or not p.get("position")
            or dist(p["position"], left) > 5
            or p.get("boundary_reason")
            or (p.get("break_before") and p.get("method") != "v2_last_or_next_location")
        ):
            return
    return [s.player(t, u)["observation_ids"][0] for t in prior]


def _plans(s, surface):
    for u in s.teams:
        for a, b, roots, _, site, boxes in _windows(s, u):
            if (
                b + 1 >= len(s.times)
                or len(boxes) < 10
                or sum(_root(s, t, u) for t in s.times[a : b + 1]) > len(boxes) * 0.25
            ):
                continue
            result = _confirmed_return(s, u, b + 1, site)
            if not result or not _artifact(s, u, site):
                continue
            j, anchors = result
            if a and not s.player(s.times[a], u).get("break_before"):
                if not all(
                    s.player(t, u).get("conditional_alive")
                    and s.player(t, u).get("life_state") == "unknown"
                    and s.player(t, u).get("position")
                    and dist(s.player(t, u)["position"], site) < 1.8
                    for t in s.times[:a]
                ):
                    continue
                roots.update(
                    oid
                    for t in s.times[:a]
                    for oid in s.player(t, u).get("observation_ids", ())
                )
                a = 0
            if s.player(s.times[a], u).get("boundary_reason") not in (
                None,
                "unsupported_prior_reacquisition",
            ):
                continue
            span = s.times[a : j + 1]
            times = s.times[a : b + 1]
            if (
                not s.native_span(u, span)
                or not s.continuous(span, u, opening=a == 0, allow_tracker_break=True)
                or not s.continuous(times, u, opening=a == 0)
                or not s.continuous(s.times[b + 1 : j + 1], u)
            ):
                continue
            left = s.player(s.times[a - 1], u).get("position") if a else None
            if a:
                prior = _prior(s, u, a, left, site)
                if not prior:
                    continue
                anchors.extend(prior)
            right = s.times[b + 1], s.player(s.times[b + 1], u)["position"]
            ticks = [t for t in s.ot if times[0] <= t <= times[-1]]
            points = _route(s, u, surface, times, ticks, site, roots, right, left)
            if points:
                yield dict(
                    uid=u,
                    kind="reacquired_team_estimate",
                    start=times[0],
                    end=times[-1],
                    opening=a == 0,
                    anchors=anchors,
                    rejected_roots=sorted(roots),
                    radius=7,
                    reason="recurring_stationary_reacquisition",
                    points=points,
                )


def repair(raw, routes, source, *, surface):
    """Recheck all proposals as one transaction against the frozen observations."""
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_plans(s, surface)), surface=surface)


def apply_opening_reconnect(raw, d, src):
    """Replay with the same registered surface as the observer recovery pipeline."""
    if not src or not raw.get("observations") or not raw.get("frames"):
        return 0
    return repair(raw, d, src, surface=load(src, raw["frames"]))["applied_cells"]
