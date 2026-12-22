"""Check early flat priors against later group membership or an abrupt relocation."""

from itertools import pairwise
from math import dist

from .trajectory_bracket_bends import _clean
from .trajectory_branch_paths import _estimate
from .trajectory_hole_paths import _center, _knots, _middle
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_portrait_return import _free, _inferred, _observed, _ticks
from .trajectory_surface_evidence import _ordinary
from .trajectory_teleport import bind_portal


def _flat(s, u, span, oid):
    site = s.dets[oid][1]["center_plot"]
    return _clean(s, u, span) and all(
        _inferred(s.player(t, u), {oid})
        and dist(s.player(t, u)["position"], site) <= 0.1
        for t in span
    )


def _path(s, u, span, rows, peers):
    stamps = [r[0] for r in rows]
    changes = {}
    for t in span:
        xy, ids = _sample(rows, stamps, min(stamps[-1], max(t, stamps[0])))
        changes[s.index[t]] = _estimate(
            s.player(t, u),
            xy,
            ids,
            "moving_group_estimate",
            8,
            related=peers,
            hold=not stamps[0] <= t <= stamps[-1],
        )
    return changes


def closing_pair(s, surface, u, a, b):
    """A later three-player group confirms the two visible tracks at a dropout."""
    span = s.times[a:b]
    right = s.times[b]
    group = s.player(right, u)
    ids = group.get("support_ids", ())
    peers = sorted(set(group.get("identity_candidates", ())) - {u})
    if (
        len(ids) != 1
        or ids[0] not in s.dets
        or not group.get("break_before")
        or group.get("boundary_reason")
        or len(peers) != 2
        or any(s.teams.get(v) != s.teams[u] for v in peers)
    ):
        return
    stamp, box = s.dets[ids[0]]
    if (
        stamp not in s.index
        or not 300 <= stamp - right <= 1000
        or _observed(s, u, stamp) is not box
        or box.get("visual_team_uid") != s.teams[u]
        or box.get("detector_score", 0) < 0.8
        or not _flat(s, u, span, ids[0])
    ):
        return
    entire = s.times[a : s.index[stamp] + 1]
    after = s.times[b : s.index[stamp] + 1]
    if (
        not _clean(s, u, after)
        or not s.native_span(u, entire)
        or any(not _clean(s, v, entire) for v in peers)
        or s.player(span[-1], u).get("life_segment_id") != group.get("life_segment_id")
        or s.player(span[-1], u)["life_state"] == "alive"
        and group.get("life_state") != "alive"
        or right - span[-1] > 120
    ):
        return
    votes = 0
    for t in after[:-1]:
        p = s.player(t, u)
        if p.get("method") != "v2_visible_team_group" or set(
            p.get("identity_candidates", ())
        ) != {u, *peers}:
            return
        if (
            t in s.obs
            and p.get("position_source") == "group_shared"
            and p.get("support_ids") == ids
            and all(
                _root(s, t, v, peer=True)
                and s.player(t, v)["observation_ids"][0] in p.get("observation_ids", ())
                for v in peers
            )
        ):
            votes += 1
    if votes < 5:
        return
    rows = []
    gaps = []
    for t in _ticks(s, span[0], span[-1]):
        pair = [
            c
            for v in peers
            if _root(s, t, v, peer=True)
            and (c := _center(s, surface, u, t, v, (), True))
        ]
        if len(pair) != 2 or any(dist(xy, box["center_plot"]) > 4 for xy, _ in pair):
            return
        gaps.append(dist(pair[0][0], pair[1][0]))
        rows.append((t, _middle([xy for xy, _ in pair]), [oid for _, oid in pair]))
    if (
        len(rows) >= 10
        and gaps[0] - gaps[-1] >= 1
        and gaps[-1] <= 3
        and max(gaps) <= 5
        and all(
            y - x <= 120 for x, y in pairwise([span[0], *[r[0] for r in rows], right])
        )
    ):
        return _path(s, u, span, rows, peers)


def origin_pair(s, surface, u, a, b):
    """Keep the last native origin marks separate from a confirmed new site."""
    right = s.times[b]
    span = s.times[a:b]
    edge = _observed(s, u, right)
    if (
        not edge
        or not _root(s, right, u)
        or not _flat(s, u, span, edge["detection_id"])
        or s.player(right, u).get("boundary_reason")
        or span[-1] in s.obs
    ):
        return
    landing = edge["center_plot"]
    future = _ticks(s, right, right + 500)
    if (
        len(future) < 6
        or not _clean(s, u, s.times[a : s.index[future[-1]] + 1])
        or not all(
            _root(s, t, u) and dist(landing, s.player(t, u)["position"]) < 1
            for t in future
        )
    ):
        return
    ticks = _ticks(s, span[0], span[-1])
    if (
        len(ticks) < 20
        or ticks[-1] != span[-2]
        or any(y - x > 120 for x, y in pairwise([span[0], *ticks, right]))
    ):
        return
    marks = []
    for t in ticks:
        if any(
            _ordinary(d)
            and d.get("detector_score", 0) >= 0.5
            and dist(d["center_plot"], landing) < 3
            for d in s.obs[t]["detections"]
        ):
            return
        hits = _free(s, u, t, 0.55, 0.7)
        if t not in ticks[-2:]:
            if hits:
                return
            continue
        if len(hits) != 1:
            return
        d = hits[0]
        marks.append((t, d["center_plot"], [d["detection_id"]]))
    origin = marks[-1][1]
    if (
        dist(origin, marks[0][1]) > 0.5
        or dist(origin, landing) < 7
        or bind_portal(s.src, origin, landing)
        or _score(s.dets[marks[-1][2][0]][1], u) < 0.75
    ):
        return
    near = [
        v
        for v, team in s.teams.items()
        if v != u
        and team == s.teams[u]
        and all(
            _root(s, t, v, peer=True) and dist(s.player(t, v)["position"], xy) < 2.5
            for t, xy, _ in marks
        )
    ]
    if len(near) != 1 or not _clean(s, near[0], span):
        return
    v = near[0]
    rows = [
        (t, c[0], [c[1]], 1)
        for t in ticks
        if _root(s, t, v, peer=True) and (c := _center(s, surface, u, t, v, (), True))
    ]
    if (
        len(rows) < 0.9 * len(ticks)
        or rows[0][0] != span[0]
        or any(y[0] - x[0] > 250 for x, y in pairwise(rows))
    ):
        return
    path = [r for r in _knots(rows) if r[0] < marks[0][0] - 200] + marks
    if len(path) < 10 or any(y[0] - x[0] > 500 for x, y in pairwise(path)):
        return
    changes = _path(s, u, span[:-1], path, near)
    # Keep the unobserved transition frame and all real observations in place.
    changes[b - 1] = dict(
        s.player(span[-1], u),
        break_before=True,
        boundary_reason="native_teleport_timing_unconfirmed",
    )
    return changes


def expired_overlap(s, u, a, b):
    """Reconnect an expired prior only at a uniquely witnessed split."""
    span = s.times[a : b + 1]
    end = span[-1]
    left = s.player(s.times[a - 1], u)
    edge = _observed(s, u, end)
    if (
        not edge
        or edge.get("visual_team_uid") not in (None, s.teams[u])
        or edge.get("detector_score", 0) < 0.8
        or _score(edge, u) < 0.25
        or any(
            v >= _score(edge, u) and w != u
            for w, v in edge.get("visual_identity_scores", {}).items()
        )
    ):
        return
    oid = edge["detection_id"]
    site = edge["center_plot"]
    if (
        left.get("method") != "expired_observer_prior"
        or left.get("rejected_prior_id") != oid
        or left.get("position") is not None
        or not s.player(span[0], u).get("break_before")
        or not _clean(s, u, span)
        or any(
            not _inferred(s.player(t, u), {oid})
            or dist(s.player(t, u)["position"], site) > 0.1
            for t in span[:-1]
        )
    ):
        return
    roots = [z for z in s.ot if end < z <= end + 800 and _root(s, z, u)]
    if (
        len(roots) < 4
        or not _clean(s, u, s.times[b : s.index[roots[3]] + 1])
        or any(dist(s.player(z, u)["position"], site) > 1.5 for z in roots[:4])
    ):
        return
    ticks = [t for t in span if t in s.obs]
    valid = []
    for v, team in s.teams.items():
        if team != s.teams[u] or v == u or not _clean(s, v, span):
            continue
        rows = [
            (z, d["center_plot"], [d["detection_id"]], 1)
            for z in ticks
            if (d := _observed(s, v, z))
            and d.get("detector_score", 0) >= 0.65
            and _allowed(s, u, d["detection_id"])
        ]
        if (
            len(rows) < 0.9 * len(ticks)
            or len(rows) < 30
            or rows[0][0] - span[0] > 120
            or rows[-1][0] != end
            or any(y[0] - x[0] > 250 for x, y in pairwise(rows))
            or sum(_root(s, z, v) for z in ticks) < 0.25 * len(ticks)
            or dist(rows[0][1], site) < 5
            or bind_portal(s.src, rows[0][1], site)
        ):
            continue
        # Separate peer track stays beside return and converges before the split.
        if (
            not 1 <= dist(rows[-1][1], site) <= 2.5
            or sum(
                end - 1000 < z < end - 400 and _root(s, z, v) and dist(xy, site) < 2.5
                for z, xy, *_ in rows
            )
            < 4
            or sum(
                end - 400 < z < end - 100 and dist(xy, site) <= 1.25
                for z, xy, *_ in rows
            )
            < 2
        ):
            continue
        valid.append((v, rows))
    if len(valid) != 1:
        return
    v, rows = valid[0]
    path = [r for r in _knots(rows) if r[0] < end - 600] + [
        (end, site, [oid, *[s.player(z, u)["observation_ids"][0] for z in roots[:4]]])
    ]
    stamps = [r[0] for r in path]
    if len(path) < 20 or any(y - x > 800 for x, y in pairwise(stamps)):
        return
    return _path(s, u, span[:-1], path, [v])
