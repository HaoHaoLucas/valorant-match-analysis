"""Reacquire a weak stationary island using native centers on the original route."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist
from statistics import median

from .trajectory_branch_paths import _arbitrate
from .trajectory_candidate_paths import _follow
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _allowed, _score
from .trajectory_opening_paths import _sample
from .trajectory_reacquisition import _windows
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene


def _flanks(s, u, a, b, near, site):
    """The old tracker must leave a nearby pair of actual observations abruptly."""
    if len(near) != 2 or near[0] >= a or near[1] != b + 1:
        return
    times = s.times[near[0] : b + 2]
    if (
        s.times[a] - times[0] > 3000
        or not s.continuous(s.times[near[0] : a], u)
        or not s.continuous(s.times[a : b + 1], u)
        or not s.continuous([times[-1]], u)
        or len({s.player(t, u).get("life_segment_id") for t in times}) != 1
        or any(s.raw["frames"][s.index[t]].get("cut") for t in times)
        or any(y - x > 120 for x, y in pairwise(times))
    ):
        return
    # V2 can mark a tracker reset on each side of the island. A native
    # discontinuity, protected event or manually reviewed cell is different.
    if not s.native_span(u, times):
        return
    for i in (a, b + 1):
        p = s.player(s.times[i], u)
        if not p.get("break_before") or p.get("boundary_reason") not in (
            None,
            "unsupported_prior_reacquisition",
        ):
            return
    anchors = []
    for i in near:
        p = s.player(s.times[i], u)
        if len(p.get("observation_ids", ())) != 1:
            return
        oid = p["observation_ids"][0]
        if not _allowed(s, u, oid) or s.owners[oid] != [u]:
            return
        t, d = s.dets[oid]
        if (
            t != s.times[i]
            or not _ordinary(d)
            or d.get("visual_team_uid") != s.teams[u]
            or d.get("detector_score", 0) < 0.7
            or dist(d["center_plot"], p["position"]) > 0.1
            or dist(d["center_plot"], site) < 15
        ):
            return
        anchors.append(oid)
    if dist(*(s.dets[o][1]["center_plot"] for o in anchors)) <= 10:
        return anchors


def _prefix(s, surface, u, roots, times, ticks, left, tail):
    """Bridge an initial occlusion only through one measured separating teammate."""
    start = tail[0][0]
    if start - times[0] > 7000 or times[-1] - start < 1500:
        return
    offers = []
    for v in s.teams:
        if v == u or s.teams[v] != s.teams[u]:
            continue
        path = _coverage(s, surface, u, roots, times, ticks, v)
        if not path or dist(path[0][0], left) > 3.5:
            continue
        offsets = [
            dist(xy, path[s.index[t] - s.index[times[0]]][0]) for t, xy, _, _ in tail
        ]
        if max(offsets[:5]) > 2.5 or median(offsets[-5:]) < 3.0:
            continue
        prefix = [
            (t, *path[s.index[t] - s.index[times[0]]], 1)
            for t in ticks
            if t < start - 200
        ]
        offers.append((v, prefix))
    if len(offers) == 1:
        return offers[0]


def _path(s, surface, u, roots, times, ticks, site, anchors):
    rows = []
    for t in ticks:
        ds = s.obs[t]["detections"]
        if any(d.get("named_pov_evidence", {}).get("player_uid") == u for d in ds):
            return
        options = [
            d
            for d in ds
            if d.get("visual_team_uid") == s.teams[u]
            and _ordinary(d)
            and s.replacement_center(u, d["detection_id"])
            and _allowed(s, u, d["detection_id"])
            and d.get("detector_score", 0) >= 0.65
            and dist(d["center_plot"], site) > 8
            and surface.distance_at(d["center_plot"]) <= 1.5
        ]
        rows.append((t, options))
    left, right = [s.dets[o][1]["center_plot"] for o in anchors]
    reverse = _follow(rows, (s.dets[anchors[-1]][0], right), True)
    tail = []
    for hit in reverse.values():
        if tail and tail[-1][0] - hit[0] > 300:
            break
        tail.append(hit)
    tail.reverse()
    if (
        len(tail) < 15
        or times[-1] - tail[-1][0] > 200
        or median(r[3] for r in tail) < 0.83
        or sum(_score(s.dets[r[2][0]][1], u) >= 0.7 for r in tail) < 5
    ):
        return
    if tail[0][0] - times[0] <= 200:
        # The prior can be stale. Require a unique nearby start and agreement
        # between the two independently followed directions.
        first = [
            d for d in dict(rows)[tail[0][0]] if dist(d["center_plot"], left) <= 3.5
        ]
        if len(first) != 1 or first[0]["detection_id"] != tail[0][2][0]:
            return
        forward = _follow(
            [(t, ds) for t, ds in rows if t >= tail[0][0]], tail[0][:2], False
        )
        if len(tail) < 0.85 * len(ticks) or any(forward.get(r[0]) != r for r in tail):
            return
        path, reason, peers = tail, "static_independent_centers", []
    else:
        result = _prefix(s, surface, u, roots, times, ticks, left, tail)
        if not result:
            return
        v, prefix = result
        path, reason, peers = prefix + tail, "static_separating_centers", [v]
    knots = _knots(path)
    stamps = [r[0] for r in knots]
    if (
        len(knots) < 0.75 * len(ticks)
        or max(y - x for x, y in pairwise([times[0], *stamps, times[-1]])) > 450
    ):
        return
    points = [
        (t, *_sample(knots, stamps, min(max(t, stamps[0]), stamps[-1]))) for t in times
    ]
    # A confident alternative away from both the rejected site and the
    # proposed path leaves more than one live hypothesis.
    if any(
        d["detection_id"] not in roots
        and d.get("visual_team_uid") == s.teams[u]
        and d.get("detector_score", 0) >= 0.8
        and _score(d, u) >= 0.9
        and dist(d["center_plot"], xy) > 5
        for t, xy, _ in points
        for d in s.obs.get(t, {}).get("detections", ())
    ):
        return
    return dict(
        reason=reason,
        foreground=peers,
        native_pairs=len(tail),
        points=points,
    )


def _plans(s, surface):
    for u in s.teams:
        for a, b, roots, near, site, boxes in _windows(s, u):
            if (
                len(boxes) < 10
                or sum(d.get("visual_team_uid") == s.teams[u] for d in boxes)
                > 0.2 * len(boxes)
                or median(_score(d, u) for d in boxes) > 0.25
                or max(dist(site, d["center_plot"]) for d in boxes) > 1
            ):
                continue
            anchors = _flanks(s, u, a, b, near, site)
            if not anchors:
                continue
            times = s.times[a : b + 1]
            ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
            path = _path(s, surface, u, roots, times, ticks, site, anchors)
            if path:
                yield dict(
                    uid=u,
                    kind="reacquired_team_estimate",
                    start=times[0],
                    end=times[-1],
                    anchors=anchors,
                    rejected_roots=sorted(roots),
                    radius=7,
                    **path,
                )


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_plans(s, surface)), surface=surface)
