"""Recover a chain of disputed assignments between two measured returns."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene


def _anchor(s, u, start, step):
    """Require repeated direct identification next to the break on either side."""
    edge = s.times[start]
    pos = s.player(edge, u)["position"]
    hits = []
    for i in range(start, len(s.times) if step > 0 else -1, step):
        t = s.times[i]
        if abs(t - edge) > 2500:
            break
        state = s.player(t, u)
        if not state.get("position") or dist(pos, state["position"]) > 6:
            break
        if _root(s, t, u):
            hits.append(state["observation_ids"][0])
            if len(hits) == 2:
                return hits, i
        if i + step not in range(len(s.times)):
            break
        boundary = state if step < 0 else s.player(s.times[i + 1], u)
        if boundary.get("break_before") and (
            boundary.get("method") != "v2_last_or_next_location"
            or boundary.get("boundary_reason")
        ):
            break


def _best(rows):
    """Score connected paths, counting each detector timestamp at most once."""
    costs = []
    prev = []
    for i, (t, xy, _, score) in enumerate(rows):
        best, parent = (score, None) if not i else (float("-inf"), None)
        for j in range(i - 1, -1, -1):
            dt = abs(t - rows[j][0])
            if dt > 1800:
                break
            distance = dist(xy, rows[j][1])
            if dt and distance <= 0.8 + 0.007 * dt:
                value = costs[j] + score - 0.24 * distance
                if value > best:
                    best, parent = value, j
        costs.append(best)
        prev.append(parent)
    return costs, prev


def _connect(rows, ticks):
    """A distant fork must not explain the same evidence equally well."""
    forward, parent = _best(rows)
    if forward[-1] <= 0:
        return
    reverse, _ = _best(rows[::-1])
    path = []
    i = len(rows) - 1
    while i is not None:
        path.append(rows[i])
        i = parent[i]
    path.reverse()
    if len(path) - 2 < 0.55 * len(ticks):
        return
    times = [q[0] for q in path]
    for row, left, right in zip(rows, forward, reversed(reverse), strict=True):
        if left + right - row[3] >= forward[-1] - 2:
            xy, _ = _sample(path, times, row[0])
            if dist(row[1], xy) > 4:
                return
    return path[1:-1]


def _proposal(s, surface, u, a, b):
    times = s.times[a : b + 1]
    if not 3000 <= times[-1] - times[0] <= 26000 or not s.continuous(times, u):
        return
    prior, after = s.player(s.times[a - 1], u), s.player(s.times[b + 1], u)
    if any(
        p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
        for p in (s.player(times[0], u), after)
    ):
        return
    left, right = _anchor(s, u, a - 1, -1), _anchor(s, u, b + 1, 1)
    if not left or not right:
        return
    for start, end in ((left[1], a - 1), (b + 1, right[1])):
        if not all(s.continuous([s.times[i]], u) for i in range(start, end + 1)):
            return
    segment = prior.get("life_segment_id")
    span = s.times[left[1] : right[1] + 1]
    if (
        not s.native_span(u, span)
        or any(s.player(t, u).get("life_segment_id") != segment for t in span)
        or any(y - x > 120 for x, y in pairwise(span))
        or any(not s.player(t, u).get("position") for t in times)
    ):
        return
    roots = {oid for t in times for oid in s.player(t, u).get("observation_ids", ())}
    native = [s.dets[o][1] for o in sorted(roots) if o in s.dets]
    if (
        len(native) < 5
        or any(not _ordinary(d) for d in native)
        or any(_root(s, t, u) for t in times)
        or not any(dist(d["center_plot"], native[0]["center_plot"]) > 6 for d in native)
    ):
        return
    ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
    if len(ticks) < 20:
        return
    rows = [(s.times[a - 1], prior["position"], left[0], 0)]
    for t in ticks:
        for d in s.obs[t]["detections"]:
            oid = d["detection_id"]
            if d.get("named_pov_evidence", {}).get("player_uid") == u:
                return
            if (
                not _ordinary(d)
                or d.get("visual_team_uid") != s.teams[u]
                or d.get("detector_score", 0) < 0.55
                or not _allowed(s, u, oid)
                or not s.replacement_center(u, oid)
                or dist(d["center_plot"], s.player(t, u)["position"]) < 8
                or surface.distance_at(d["center_plot"]) > 1.5
            ):
                continue
            score = d["detector_score"] + _score(d, u)
            rows.append((t, d["center_plot"], [oid], score))
    rows.append((s.times[b + 1], after["position"], right[0], 0))
    chosen = _connect(rows, ticks)
    if not chosen:
        return
    path = _knots(chosen)
    contributing = {oid for _, _, ids, _ in path for oid in ids}
    witnesses = [
        t
        for t, _, ids, _ in chosen
        if ids[0] in contributing and _score(s.dets[ids[0]][1], u) >= 0.75
    ]
    if len(witnesses) < 4 or witnesses[-1] - witnesses[0] < 1000:
        return
    stamps = [p[0] for p in path]
    if (
        len(path) < 0.55 * len(ticks)
        or stamps[0] - times[0] > 800
        or times[-1] - stamps[-1] > 800
        or any(y - x > 1800 for x, y in pairwise(stamps))
    ):
        return
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="disputed_anchor_chain",
        start=times[0],
        end=times[-1],
        rejected_roots=sorted(roots),
        anchors=left[0] + right[0],
        radius=7,
        independent_centers=len(path),
        identity_witnesses=len(witnesses),
        points=[
            (t, *_sample(path, stamps, min(stamps[-1], max(t, stamps[0]))))
            for t in times
        ],
    )


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    plans = []
    for u in s.teams:
        if s.roster[u].get("agent") == "yoru":
            continue
        splits = [
            i for i, t in enumerate(s.times) if i and s.player(t, u).get("break_before")
        ]
        for a, end in pairwise(splits):
            if any(
                not p.get("position")
                or not q.get("position")
                or dist(p["position"], q["position"]) < 12
                for i in (a, end)
                for p, q in [(s.player(s.times[i - 1], u), s.player(s.times[i], u))]
            ):
                continue
            plan = _proposal(s, surface, u, a, end - 1)
            if plan:
                plans.append(plan)
    return _arbitrate(s, plans, surface=surface)
