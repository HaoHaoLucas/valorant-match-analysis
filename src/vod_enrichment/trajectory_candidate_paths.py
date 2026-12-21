"""Replace isolated stationary assignments only with independently measured paths."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist
from statistics import median

from .trajectory_branch_paths import _arbitrate
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_reacquisition import _windows
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene


def _follow(rows, edge, reverse):
    """Track from a measured endpoint and stop at any fork."""
    last, xy = edge
    hits = {}
    for t, ds in reversed(rows) if reverse else rows:
        dt = abs(t - last)
        if dt > 800:
            break
        choices = [d for d in ds if dist(xy, d["center_plot"]) <= 0.65 + dt * 0.008]
        if len(choices) > 1:
            break
        if choices:
            d = choices[0]
            xy = d["center_plot"]
            hits[t] = (t, xy, [d["detection_id"]], d["detector_score"])
            last = t
    return hits


def _alternate(s, surface, u, a, b, roots, site, ds, ticks):
    """A second center chain connects both real endpoints around a static island."""
    if a == 0 or b + 1 >= len(s.times) or len(ds) < 3 or s.times[b] - s.times[a] < 4000:
        return
    ts = s.times[a - 1 : b + 2]
    if not s.continuous(ts, u) or any(
        s.raw["frames"][s.index[t]].get("cut") for t in (ts[0], ts[-1])
    ):
        return
    edges = []
    anchors = []
    for t in [ts[0], ts[-1]]:
        p = s.player(t, u)
        if len(p.get("observation_ids", ())) != 1:
            return
        oid = p["observation_ids"][0]
        if not _allowed(s, u, oid) or s.owners[oid] != [u] or not p.get("position"):
            return
        stamp, d = s.dets[oid]
        if (
            stamp != t
            or not _ordinary(d)
            or d.get("visual_team_uid") != s.teams[u]
            or d.get("detector_score", 0) < 0.75
            or dist(site, d["center_plot"]) < 10
            or dist(d["center_plot"], p["position"]) > 0.1
        ):
            return
        edges.append((t, p["position"]))
        anchors.append(oid)
    if dist(edges[0][1], edges[1][1]) < 8:
        return
    if (
        max(dist(d["center_plot"], site) for d in ds) > 1
        or median(d["detector_score"] for d in ds) > 0.8
    ):
        return
    rows = []
    for t in ticks:
        options = [
            d
            for d in s.obs[t]["detections"]
            if _ordinary(d)
            and d.get("visual_team_uid") == s.teams[u]
            and s.available_center(u, d["detection_id"])
            and _allowed(s, u, d["detection_id"])
            and d.get("detector_score", 0) >= 0.65
            and dist(site, d["center_plot"]) >= 7
            and surface.distance_at(d["center_plot"]) <= 1.5
        ]
        rows.append((t, options))
    forward = _follow(rows, edges[0], False)
    backward = _follow(rows, edges[1], True)
    hits = [r for t, r in forward.items() if backward.get(t) == r]
    if len(hits) < 0.8 * len(ticks) or not hits or median(r[3] for r in hits) < 0.83:
        return
    observed = {s.dets[o][0] for o in roots if o in s.dets}
    if sum(r[0] in observed for r in hits) < 0.65 * len(roots):
        return
    knots = _knots(hits)
    path = [(t, xy, [oid], 1) for (t, xy), oid in zip(edges, anchors, strict=True)]
    path[1:1] = [
        r
        for r in knots
        if all(dist(r[1], p) <= 0.017 * abs(r[0] - t) for t, p in edges)
    ]
    stamps = [row[0] for row in path]
    if len(path) < 0.75 * len(ticks) or max(t - r for r, t in pairwise(stamps)) > 1200:
        return
    return dict(
        reason="bidirectional_centers",
        anchors=anchors,
        native_pairs=len(hits),
        points=[(t, *_sample(path, stamps, t)) for t in ts[1:-1]],
    )


def _moving_pair(s, surface, u, a, b, roots, site, ticks):
    """A double center persists alongside one moving player before full overlap."""
    if len(roots) != 1 or not a:
        return
    ts = s.times[a : b + 1]
    if s.player(s.times[a - 1], u).get("method") != "expired_observer_prior":
        return
    left = bisect_left(s.times, ts[0] - 11000)
    prev = s.times[left:a]
    if any(
        not s.continuous([t], u)
        or s.raw["frames"][s.index[t]].get("cut")
        or s.player(t, u).get("life_segment_id")
        != s.player(ts[0], u).get("life_segment_id")
        for t in prev
    ):
        return
    offers = []
    for v in s.teams:
        if (
            v == u
            or s.teams[v] != s.teams[u]
            or not s.continuous(s.times[left : b + 1], v)
        ):
            continue
        path = _coverage(s, surface, u, roots, ts, ticks, v)
        if (
            not path
            or dist(path[0][0], path[-1][0]) < 6
            or min(dist(xy, site) for xy, _ in path) < 15
        ):
            continue
        shared = [
            o
            for t in prev
            for o in s.player(t, u).get("observation_ids", ())
            if o in s.dets and set(s.owners[o]) == {u, v} and _allowed(s, u, o)
        ]
        if not shared:
            continue
        start = s.dets[shared[-1]][0]
        pairs = []
        for t in s.ot[bisect_right(s.ot, start) : bisect_left(s.ot, ts[0])]:
            if not _root(s, t, v):
                continue
            xy = s.player(t, v)["position"]
            ds = [
                d
                for d in s.obs[t]["detections"]
                if s.available_center(u, d["detection_id"])
                and _ordinary(d)
                and _allowed(s, u, d["detection_id"])
                and d.get("visual_team_uid") == s.teams[u]
                and d.get("detector_score", 0) >= 0.55
                and 0.7 < dist(xy, d["center_plot"]) < 3
            ]
            if len(ds) == 1:
                pairs.append((t, ds[0]["detection_id"]))
        if (
            len(pairs) >= 12
            and pairs[-1][0] - pairs[0][0] >= 4000
            and ts[0] - pairs[-1][0] < 1500
            and max(y[0] - x[0] for x, y in pairwise(pairs)) < 3000
            and sum(_root(s, t, v) for t in ticks) >= 0.9 * len(ticks)
        ):
            offers.append((v, path, [shared[-1], *(o for _, o in pairs[::5])]))
    if len(offers) != 1:
        return
    v, path, support = offers[0]
    return dict(
        reason="moving_double_center",
        anchors=support,
        foreground=[v],
        points=[(t, xy, ids) for t, (xy, ids) in zip(ts, path, strict=True)],
    )


def _offsite(s, surface, u, a, b, roots, site, ds, ticks):
    if (
        min(surface.distance_at(d["center_plot"]) for d in ds) < 1.5
        or max(d["detector_score"] for d in ds) > 0.80
        or len(ticks) < 20
    ):
        return
    times = s.times[a : b + 1]
    if not s.player(times[0], u).get("break_before") or times[-1] - times[0] > 4500:
        return
    if b + 1 >= len(s.times):
        return
    after = s.player(s.times[b + 1], u)
    if after.get("position") and not after.get("break_before"):
        return
    # Compare the foreground candidates with independent evidence of the
    # target at separation. None of the existing estimates seed the path.
    anchors = []
    for t in s.ot[bisect_right(s.ot, times[-1]) : bisect_right(s.ot, times[-1] + 1100)]:
        if _root(s, t, u):
            anchors.append(s.player(t, u)["observation_ids"][0])
    if len(anchors) < 4:
        return _moving_pair(s, surface, u, a, b, roots, site, ticks)
    # A single empty frame can separate a newly measured portrait from
    # the suspect interval. It stays empty, and contributes no support.
    j = b + 1
    if not after.get("position"):
        t = s.times[j]
        if (
            t in s.obs
            or s.tm[t].get("cut")
            or s.raw["frames"][j].get("cut")
            or (u, t) in s.barriers
            or after.get("verified_displacement")
            or after.get("verified_life_return")
            or after.get("life_state") == "dead"
            or after.get("provenance", {}).get("human_confirmed")
        ):
            return
        j += 1
    end = s.index[s.dets[anchors[3]][0]]
    if (
        s.times[j] - times[-1] > 120
        or any(frame.get("cut") for frame in s.raw["frames"][j : end + 1])
        or not s.continuous(s.times[j : end + 1], u)
        or s.player(s.times[j], u).get("life_segment_id")
        != s.player(times[-1], u).get("life_segment_id")
    ):
        return
    target = s.dets[anchors[0]][1]["center_plot"]
    if dist(target, site) < 15:
        return
    offers = []
    for v in s.teams:
        if v == u or s.teams[v] != s.teams[u]:
            continue
        path = _coverage(s, surface, u, roots, times, ticks, v)
        if (
            not path
            or dist(path[-1][0], target) > 4
            or sum(_root(s, t, v) for t in ticks) < 0.8 * len(ticks)
        ):
            continue
        if min(dist(p, site) for p, _ in path) < 12:
            continue
        pairs = []
        for t in ticks:
            xy = path[s.index[t] - a][0]
            for d in s.obs[t]["detections"]:
                oid = d["detection_id"]
                if (
                    _ordinary(d)
                    and s.available_center(u, oid)
                    and _allowed(s, u, oid)
                    and d.get("visual_team_uid") == s.teams[u]
                    and d.get("detector_score", 0) >= 0.5
                    and dist(d["center_plot"], xy) < 3
                ):
                    pairs.append(oid)
                    break
        if len(pairs) >= 6 or (
            len(pairs) >= 1 and max(d["detector_score"] for d in ds) < 0.5
        ):
            offers.append((v, path, pairs))
    if len(offers) != 1:
        return
    v, path, pairs = offers[0]
    return dict(
        reason="separating_foreground",
        anchors=anchors[:4] + pairs,
        foreground=[v],
        points=[(t, xy, ids) for t, (xy, ids) in zip(times, path, strict=True)],
    )


def _proposals(s, surface):
    for u in s.teams:
        if str(s.roster[u].get("agent", "")).casefold() == "yoru":
            continue
        for a, b, roots, _, site, ds in _windows(s, u):
            times = s.times[a : b + 1]
            if (
                len(ds) != len(roots)
                or not 1500 <= times[-1] - times[0] <= 14000
                or not s.continuous(times, u)
            ):
                continue
            ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
            if any(s.raw["frames"][s.index[t]].get("cut") for t in times) or any(
                d.get("named_pov_evidence", {}).get("player_uid") == u
                for t in ticks
                for d in s.obs[t]["detections"]
            ):
                continue
            args = s, surface, u, a, b, roots, site, ds, ticks
            plan = _alternate(*args) or _offsite(*args)
            if plan:
                locations = {t: xy for t, xy, _ in plan["points"]}
                if any(
                    d["detection_id"] not in roots
                    and d.get("visual_team_uid") == s.teams[u]
                    and _score(d, u) > 0.8
                    and d.get("detector_score", 0) > 0.7
                    and dist(d["center_plot"], locations[t]) > 7
                    for t in ticks
                    for d in s.obs[t]["detections"]
                ):
                    continue
                yield dict(
                    uid=u,
                    kind="reacquired_team_estimate",
                    start=times[0],
                    end=times[-1],
                    rejected_roots=sorted(roots),
                    radius=7,
                    **plan,
                )


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_proposals(s, surface)), surface=surface)
