"""Follow a visible teammate only where independent portraits bracket a hidden bend."""

from itertools import pairwise
from math import dist

from .trajectory_bracket_bends import _clean
from .trajectory_branch_paths import _estimate
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_portrait_return import _inferred, _observed, _ticks
from .trajectory_team_paths import valid_point
from .trajectory_teleport import bind_portal


def _witnesses(s, u, left, right):
    """Require three nearby independent measurements on each side."""
    result = []
    for start, end, edge in [
        (left - 800, left - 1, left),
        (right + 1, right + 800, right),
    ]:
        hits = [
            t
            for t in _ticks(s, start, end)
            if _root(s, t, u)
            and dist(s.player(t, u)["position"], s.player(edge, u)["position"]) <= 2.5
        ]
        if len(hits) < 3:
            return
        hits = hits[-3:] if edge == left else hits[:3]
        if not _clean(
            s, u, s.times[s.index[min(edge, *hits)] : s.index[max(edge, *hits)] + 1]
        ):
            return
        result.append([s.player(t, u)["observation_ids"][0] for t in hits])
    return result


def _return(s, u, a, b):
    left, right = s.times[a - 1], s.times[b]
    start = _observed(s, u, left)
    end = s.player(right, u)
    if (
        not start
        or start.get("visual_team_uid") != s.teams[u]
        or _score(start, u) < 0.5
        or not valid_point(end.get("position"))
    ):
        return
    first = start["detection_id"]
    ids = set(s.player(s.times[a], u).get("support_ids", ()))
    if len(ids) != 2 or first not in ids:
        return
    last = next(iter(ids - {first}))
    if last not in s.dets:
        return
    stamp = s.dets[last][0]
    if stamp not in s.index or not right <= stamp <= right + 1000:
        return
    box = _observed(s, u, stamp)
    if (
        not box
        or box["detection_id"] != last
        or box.get("visual_team_uid") != s.teams[u]
    ):
        return
    peer = None
    if end.get("method") == "occluded_peer_prediction":
        peer = end.get("predicted_peer_uid")
        if (
            not peer
            or peer == u
            or s.teams.get(peer) != s.teams[u]
            or not end.get("break_before")
            or end.get("boundary_reason")
            or end.get("occlusion_anchors") != "one_sided"
            or last not in end.get("support_ids", ())
            or stamp == right
            or dist(end["position"], box["center_plot"]) > 3
            or not _clean(s, u, s.times[b : s.index[stamp] + 1])
        ):
            return
        mark = _observed(s, peer, right)
        if (
            not mark
            or mark["detection_id"] not in end["support_ids"]
            or dist(mark["center_plot"], end["position"]) > 2
        ):
            return
    elif stamp != right or not _root(s, left, u) or end.get("break_before"):
        return
    span = s.times[a - 1 : b + 1]
    if (
        not _clean(s, u, span[:-1] if peer else span)
        or not s.native_span(u, span)
        or any(
            s.player(t, u)["life_state"] != "alive"
            or s.player(t, u).get("life_segment_id") != end.get("life_segment_id")
            for t in span
        )
        or not all(_inferred(s.player(t, u), ids) for t in span[1:-1])
        or bind_portal(s.src, start["center_plot"], box["center_plot"])
    ):
        return
    witnesses = _witnesses(s, u, left, stamp)
    if witnesses:
        return peer, [first, *witnesses[0]], [last, *witnesses[1]]


def _follow(s, surface, u, span, v):
    left, right = span[0], span[-1]
    if not _clean(s, v, span):
        return
    ticks = _ticks(s, left, right)
    rows = [
        (t, c[0], [c[1]], 1)
        for t in ticks
        if _root(s, t, v, peer=True) and (c := _center(s, surface, u, t, v, (), False))
    ]
    if (
        len(rows) < 25
        or len(rows) < 0.9 * len(ticks)
        or rows[0][0] != left
        or rows[-1][0] != right
        or any(y[0] - x[0] > 300 for x, y in pairwise(rows))
        or any(
            dist(s.player(t, u)["position"], s.player(t, v)["position"]) > 3.5
            for t in (left, right)
        )
    ):
        return
    return rows


def approach(s, surface, u, a, b):
    ends = _return(s, u, a, b)
    if not ends:
        return
    predicted, opening, closing = ends
    span = s.times[a - 1 : b + 1]
    candidates = [
        (v, rows)
        for v, team in s.teams.items()
        if team == s.teams[u] and v != u and (rows := _follow(s, surface, u, span, v))
    ]
    if len(candidates) != 1:
        return
    v, rows = candidates[0]
    if predicted and predicted != v:
        # A later tracker prediction is only supporting evidence when its
        # foreground and the measured path were seen together before overlap.
        if not _clean(s, predicted, span):
            return
        meetings = [
            t
            for t, xy, *_ in rows
            if _root(s, t, predicted, peer=True)
            and dist(s.player(t, predicted)["position"], xy) <= 3
        ]
        if len(meetings) < 5 or meetings[-1] - meetings[0] < 300:
            return
    left, right = span[0], span[-1]
    path = [
        (left, s.player(left, u)["position"], opening),
        *[r for r in _knots(rows) if left + 600 < r[0] < right - 600],
        (right, s.player(right, u)["position"], closing),
    ]
    stamps = [r[0] for r in path]
    if len(path) < 8 or any(y - x > 900 for x, y in pairwise(stamps)):
        return
    changes = {}
    for t in span[1:-1]:
        xy, ids = _sample(path, stamps, t)
        changes[s.index[t]] = _estimate(
            s.player(t, u), xy, ids, "moving_group_estimate", 8, related=[v]
        )
    if (
        max(
            dist(q["position"], s.player(s.times[i], u)["position"])
            for i, q in changes.items()
        )
        >= 3
    ):
        return changes
