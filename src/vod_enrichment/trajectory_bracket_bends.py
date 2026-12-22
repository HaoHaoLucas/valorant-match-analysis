"""Reconstruct a bend only when measured portraits constrain both halves."""

from collections import defaultdict
from itertools import groupby, pairwise
from math import dist

from .trajectory_branch_paths import (
    _arbitrate,
    _estimate,
    _safe_edges,
    _safe_to_replace,
)
from .trajectory_hidden_teammate import _conflict
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_group import _anchor
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_teleport import bind_portal, teleport_agent


def _clean(s, u, span):
    return (
        s.continuous(span, u, conditional=True)
        and s.native_span(u, span)
        and not any(
            s.player(a, u)["life_state"] == "alive"
            and s.player(b, u)["life_state"] != "alive"
            for a, b in pairwise(span)
        )
    )


def _edges(s, u, a, b):
    """A brief shared contact may reference a slightly later independent anchor."""
    ta, tb = s.times[a], s.times[b]
    left, right = s.player(ta, u), s.player(tb, u)
    if not valid_point(left.get("position")) or not valid_point(right.get("position")):
        return
    if bind_portal(s.src, left["position"], right["position"]):
        return
    first = _anchor(s, u, a, -1)
    if not first:
        # Before HUD life confirmation, require an exclusive box and repeated
        # independent observations at the same site on the approach.
        ids = left.get("observation_ids", ())
        if (
            left.get("life_state") != "unknown"
            or len(ids) != 1
            or not _allowed(s, u, ids[0])
            or s.owners[ids[0]] != [u]
            or left.get("method") != "v2_track_assignment"
        ):
            return
        stamp, box = s.dets[ids[0]]
        if (
            stamp != ta
            or not _ordinary(box)
            or box.get("visual_team_uid") is not None
            or box.get("detector_score", 0) < 0.8
            or dist(box["center_plot"], left["position"]) > 0.5
        ):
            return
        hits = [
            t
            for t in s.ot
            if 0 < ta - t <= 1000
            and _root(s, t, u)
            and dist(s.player(t, u)["position"], left["position"]) < 1.5
        ]
        if len(hits) < 3 or not _clean(s, u, s.times[s.index[hits[0]] : a + 1]):
            return
        first = (
            ta,
            left["position"],
            [ids[0], *[s.player(t, u)["observation_ids"][0] for t in hits]],
        )
    last = _anchor(s, u, b, 1)
    shared = right.get("position_source") == "group_shared"
    if not last and shared and right.get("method") == "v2_visible_team_group":
        ids = right.get("support_ids", ())
        if len(ids) != 1 or ids[0] not in s.dets or right.get("boundary_reason"):
            return
        stamp = s.dets[ids[0]][0]
        if stamp not in s.index or not 0 < stamp - tb <= 800:
            return
        bridge = s.times[b : s.index[stamp] + 1]
        last = _anchor(s, u, s.index[stamp], 1)
        if (
            not last
            or last[2][0] != ids[0]
            or dist(last[1], right["position"]) > 3
            or not _clean(s, u, bridge)
        ):
            return
        last = tb, right["position"], last[2]
    if not last:
        return
    span = s.times[a : b + 1]
    if (
        not _clean(s, u, span[:-1] if shared else span)
        or not s.native_span(u, span)
        or (
            shared
            and (
                tb - span[-2] > 120
                or (
                    s.player(span[-2], u)["life_state"] == "alive"
                    and right.get("life_state") != "alive"
                )
                or right.get("life_segment_id") != left.get("life_segment_id")
            )
        )
    ):
        return
    return first, last


def _half(s, surface, u, peers, edge, ticks):
    candidates = []
    for v in peers:
        xy = s.player(edge[0], v).get("position")
        if not valid_point(xy) or dist(xy, edge[1]) > 3.5:
            continue
        clean = second = 0
        votes = set()
        for t in ticks:
            c = _center(s, surface, u, t, v, (), True)
            if not c:
                continue
            clean += _root(s, t, v, peer=True)
            supporting = {
                d["detection_id"]
                for d in _nearby(s, u, t, c[0])
                if dist(c[0], d["center_plot"]) >= 0.7
            }
            second += bool(supporting)
            votes.update(supporting)
        if clean >= 0.8 * len(ticks) and second >= 0.2 * len(ticks):
            candidates.append((v, votes))
    if len(candidates) == 1:
        return candidates[0]


def _nearby(s, u, t, xy):
    for box in s.obs[t]["detections"]:
        oid = box["detection_id"]
        if (
            _ordinary(box)
            and box.get("visual_team_uid") == s.teams[u]
            and box.get("detector_score", 0) >= 0.5
            and _allowed(s, u, oid)
            and s.replacement_center(u, oid)
            and dist(xy, box["center_plot"]) <= 3.5
        ):
            yield box


def _trace(s, surface, u, peers, span, edges, ticks):
    """Either recover the hidden player's own marks or observe both peers meeting."""
    left, right = edges
    ta, tb = span[0], span[-1]
    mid = len(ticks) // 2
    first = _half(s, surface, u, peers, left, ticks[:mid])
    last = _half(s, surface, u, peers, right, ticks[mid:])
    if not first or not last:
        return
    v, opening_votes = first
    w, closing_votes = last
    votes = opening_votes | closing_votes
    split = ta
    if v != w:
        if s.player(ta, u)["life_state"] != "alive":
            return
        meetings = [
            t
            for t in ticks
            if 0.4 <= (t - ta) / (tb - ta) <= 0.6
            and _root(s, t, v, peer=True)
            and _root(s, t, w, peer=True)
            and dist(s.player(t, v)["position"], s.player(t, w)["position"]) <= 3
        ]
        if len(meetings) < 3:
            return
        split = min(meetings, key=lambda t: abs(t - (ta + tb) / 2))
        # Include all votes and meeting evidence, even on the unused side of the switch.
        end = s.index[max(ticks[mid - 1], meetings[-1])] - s.index[ta]
        start = s.index[min(ticks[mid], meetings[0])] - s.index[ta]
        if not _clean(s, v, span[: end + 1]) or not _clean(s, w, span[start:]):
            return
    elif not _clean(s, v, span):
        return
    rows = []
    own = 0
    for t in ticks:
        c = _center(s, surface, u, t, v if t < split else w, (), True)
        if not c:
            continue
        xy, oid = c
        if v == w:
            matches = [d for d in _nearby(s, u, t, xy) if _score(d, u) > 0.3]
            if len(matches) == 1:
                xy, oid = matches[0]["center_plot"], matches[0]["detection_id"]
                votes.add(oid)
                own += 1
        rows.append((t, xy, [oid], 1))
    if len(rows) < 0.85 * len(ticks) or (v == w and own < 3):
        return
    return rows, list(dict.fromkeys((v, w))), votes


def _points(s, surface, u, span, edges, rows, *, excluded=(), trim=(750, 750)):
    a, b = span[0], span[-1]
    path = [
        edges[0],
        *[r for r in _knots(rows) if a + trim[0] < r[0] < b - trim[1]],
        edges[1],
    ]
    stamps = [r[0] for r in path]
    if len(path) < 6 or any(y - x > 1100 for x, y in pairwise(stamps)):
        return
    pts = []
    for t in span[1:-1]:
        xy, ids = _sample(path, stamps, t)
        if (
            not valid_point(xy)
            or surface.distance_at(xy) > 1.5
            or _conflict(s, u, t, xy, excluded)
        ):
            return
        pts.append((t, xy, ids))
    return pts


def _bend(s, surface, u, peers, span):
    a, b = s.index[span[0]], s.index[span[-1]]
    edges = _edges(s, u, a, b)
    if not edges:
        return
    roots = {edge[2][0] for edge in edges}
    for t in span[1:-1]:
        state = s.player(t, u)
        if (
            not _safe_to_replace(state, opening=True)
            or state.get("identity_status") != "ambiguous"
            or state.get("position_source") != "interpolated"
            or state.get("observation_ids")
            or state.get("boundary_reason")
            or state.get("break_before")
            or set(state.get("support_ids", ())) != roots
        ):
            return
    ticks = [t for t in span[1:-1] if t in s.obs]
    if len(ticks) < 40:
        return
    path = _trace(s, surface, u, peers, span, edges, ticks)
    if not path:
        return
    rows, related, votes = path
    points = _points(s, surface, u, span, edges, rows)
    if (
        not points
        or max(dist(xy, s.player(t, u)["position"]) for t, xy, _ in points) < 3
    ):
        return
    changes = {
        s.index[t]: _estimate(
            s.player(t, u), xy, ids, "moving_group_estimate", 8, related=related
        )
        for t, xy, ids in points
    }
    if _safe_edges(s, u, changes) and not carrier_conflict(
        s.raw, u, [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()]
    ):
        return changes, votes


def _weak(s, surface, u, peers, span, weak):
    """Only retire a single uncoloured box that also seeded the following prediction."""
    ta, tb = span[0], span[-1]
    if not (
        2000 <= tb - weak
        and 2500 <= tb - ta <= 5000
        and 400 <= weak - ta <= 1500
        and _clean(s, u, span)
    ):
        return
    ids = s.player(weak, u).get("observation_ids", ())
    if len(ids) != 1 or not _allowed(s, u, ids[0]) or s.owners[ids[0]] != [u]:
        return
    oid = ids[0]
    stamp, box = s.dets[oid]
    center = s.player(weak, u).get("position")
    if (
        stamp != weak
        or not _ordinary(box)
        or not valid_point(center)
        or dist(center, box["center_plot"]) > 0.5
        or box.get("detector_score", 1) > 0.4
        or box.get("visual_team_uid") is not None
        or box.get("named_pov_evidence")
    ):
        return
    left = _anchor(s, u, s.index[ta], -1)
    right = _anchor(s, u, s.index[tb], 1)
    if not left or not right or bind_portal(s.src, left[1], right[1]):
        return
    other = s.player(span[-2], u).get("predicted_peer_uid")
    if other not in peers or not _clean(
        s, other, span[: s.index[weak] - s.index[ta] + 1]
    ):
        return
    origin = s.player(ta, other).get("position")
    site = s.player(weak, other).get("position")
    if (
        not valid_point(origin)
        or dist(origin, left[1]) < 8
        or not valid_point(site)
        or dist(site, box["center_plot"]) > 3
    ):
        return
    for t in span[1:-1]:
        p = s.player(t, u)
        if p.get("boundary_reason") or p.get("break_before"):
            return
        if t != weak and (
            p.get("identity_status") != "ambiguous"
            or p.get("position_source") != "interpolated"
            or p.get("observation_ids")
        ):
            return
        if t < weak:
            if p.get("method") != "v2_bracket" or set(p.get("support_ids", ())) != {
                oid,
                left[2][0],
            }:
                return
        if t > weak and (
            p.get("method") != "occluded_peer_prediction"
            or p.get("occlusion_anchors") != "bracketed"
            or p.get("predicted_peer_uid") != other
            or not {oid, right[2][0]}.issubset(p.get("support_ids", ()))
        ):
            return
    ticks = [t for t in span[1:-1] if t in s.obs]
    if len(ticks) < 25:
        return
    candidates = []
    for v in peers:
        if v == other or not _clean(s, v, span):
            continue
        if any(
            not valid_point(xy := s.player(t, v).get("position"))
            or dist(xy, pt) > limit
            for t, pt, limit in [(ta, left[1], 2.5), (tb, right[1], 4.5)]
        ):
            continue
        rows = [
            (t, c[0], [c[1]], 1)
            for t in ticks
            if (c := _center(s, surface, u, t, v, {oid}, False))
        ]
        if (
            len(rows) >= 0.85 * len(ticks)
            and sum(_root(s, t, v, peer=True) for t, *_ in rows) >= 0.8 * len(ticks)
            and all(y - x <= 450 for x, y in pairwise([ta, *[z[0] for z in rows], tb]))
        ):
            candidates.append(rows)
    if len(candidates) != 1:
        return
    points = _points(
        s,
        surface,
        u,
        span,
        (left, right),
        candidates[0],
        excluded={oid},
        trim=(600, 900),
    )
    if points:
        return dict(
            uid=u,
            kind="reacquired_team_estimate",
            reason="weak_prediction_anchor",
            start=span[1],
            end=span[-2],
            anchors=[left[2][0], right[2][0]],
            points=points,
            rejected_roots=[oid],
            radius=7,
        )


def _windows(s):
    for u in s.teams:
        if teleport_agent(s.roster[u].get("agent")):
            continue
        peers = [v for v in s.teams if s.teams[v] == s.teams[u] and v != u]
        groups = [
            (method, list(ts))
            for method, ts in groupby(s.times, lambda t: s.player(t, u).get("method"))
        ]
        for i, (method, ts) in enumerate(groups):
            if method != "v2_bracket" or not i or i + 1 == len(groups):
                continue
            a = groups[i - 1][1][-1]
            b = groups[i + 1][1][0]
            if 3000 <= b - a <= 12000:
                yield u, peers, [a, *ts, b], None
            if (
                i + 3 < len(groups)
                and groups[i + 1] == ("v2_track_assignment", [b])
                and groups[i + 2][0] == "occluded_peer_prediction"
            ):
                yield u, peers, [a, *ts, b, *groups[i + 2][1], groups[i + 3][1][0]], b


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    plans = [
        plan
        for u, peers, span, weak in _windows(s)
        if weak is not None and (plan := _weak(s, surface, u, peers, span, weak))
    ]
    result = _arbitrate(s, plans, surface=surface)
    if result["applied_cells"]:
        s = registered_scene(raw, routes, source, surface=surface)
    pending = []
    claims = defaultdict(set)
    for u, peers, span, weak in _windows(s):
        if weak is None and (plan := _bend(s, surface, u, peers, span)):
            changes, votes = plan
            for oid in votes:
                claims[oid].add(u)
            pending.append((u, changes, votes))
    # Peer tracks are visible to everyone. A spare portrait can corroborate
    # only one missing player, even when smoothing discards that sample.
    for u, changes, votes in pending:
        if any(len(claims[oid]) > 1 for oid in votes):
            result["windows"].append(
                dict(
                    uid=u,
                    status="conflicting_evidence",
                    reason="measured_bend",
                    start=s.times[min(changes)],
                    end=s.times[max(changes)],
                    applied_cells=0,
                )
            )
            continue
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[u]] = p
        result["windows"].append(
            dict(
                uid=u,
                status="accepted",
                reason="measured_bend",
                start=s.times[min(changes)],
                end=s.times[max(changes)],
                applied_cells=len(changes),
            )
        )
        result["applied_cells"] += len(changes)
    return result
