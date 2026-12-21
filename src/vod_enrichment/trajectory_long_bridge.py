"""Reconstruct long observer brackets from unclaimed, moving teammate contacts."""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist

from .trajectory_branch_paths import _estimate, _safe_edges, _safe_to_replace
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene
from .trajectory_team_paths import carrier_conflict
from .trajectory_v2 import SPEED


def _brackets(s, u):
    def support(t):
        p = s.player(t, u)
        if p.get("method") == "v2_bracket":
            return tuple(p.get("support_ids", ()))
        return ()

    for ids, times in groupby(s.times, support):
        if len(ids) != 2 or any(oid not in s.dets for oid in ids):
            continue
        start, stop = (s.dets[oid][0] for oid in ids)
        if not 8000 <= stop - start <= 20000:
            continue
        span = list(times)
        if 0 < span[0] - start <= 120 and 0 < stop - span[-1] <= 120:
            yield ids, span


def _confirmed(s, u, edge, direction):
    """One end must continue into directly identified native portraits."""
    hits = 0
    j = s.index[edge]
    for i in range(j, len(s.times) if direction > 0 else -1, direction):
        t = s.times[i]
        if abs(t - edge) > 1500:
            break
        if t in s.obs and _root(s, t, u):
            hits += 1
            if hits >= 3:
                a, b = sorted((i, j))
                return s.continuous(s.times[a : b + 1], u) and not any(
                    f.get("cut") for f in s.raw["frames"][a : b + 1]
                )
    return False


def _residual(s, surface, u, peers, t):
    """Every other living teammate must have a separate measured portrait."""
    alive = [v for v in peers if s.player(t, v).get("life_state") != "dead"]
    if not alive or not all(_root(s, t, v) and s.continuous([t], v) for v in alive):
        return
    choices = []
    for d in s.obs[t]["detections"]:
        oid = d["detection_id"]
        if (
            not s.replacement_center(u, oid)
            or not _allowed(s, u, oid)
            or not _ordinary(d)
            or d.get("visual_team_uid") != s.teams[u]
            or d.get("detector_score", 0) < 0.65
            or any(_score(d, v) >= 0.8 for v in peers)
            or surface.distance_at(d["center_plot"]) > 1.5
        ):
            continue
        xy = d["center_plot"]
        gap, v = min((dist(xy, s.player(t, v)["position"]), v) for v in alive)
        if 0.8 <= gap <= 4.5:
            choices.append((t, xy, [oid, *s.player(t, v)["observation_ids"]], v))
    if len(choices) == 1:
        return choices[0]


def _plan(s, surface, u, ids, times):
    edges = [s.dets[oid] for oid in ids]
    start, stop = [t for t, _ in edges]
    if any(
        not _ordinary(d)
        or not _allowed(s, u, oid)
        or s.owners.get(oid) != [u]
        or d.get("visual_team_uid") != s.teams[u]
        or d.get("detector_score", 0) < 0.7
        or s.player(t, u).get("observation_ids") != [oid]
        or not s.player(t, u).get("position")
        or dist(d["center_plot"], s.player(t, u)["position"]) > 0.1
        for (t, d), oid in zip(edges, ids, strict=True)
    ):
        return
    if max(_score(d, u) for _, d in edges) < 0.5 or not (
        _confirmed(s, u, start, -1) or _confirmed(s, u, stop, 1)
    ):
        return
    # The tracker may already have split at the first bracket frame. Keep
    # that split and never cross a raw boundary or an internal tracker break.
    span = s.times[s.index[start] : s.index[stop] + 1]
    # A few group observations can separate the start anchor from the
    # first interpolated frame. Leave them intact and check both sides.
    split = s.index[times[0]] - s.index[start]
    if (
        not s.continuous(span[:split], u)
        or not s.continuous(span[split:], u)
        or s.player(start, u).get("life_segment_id")
        != s.player(stop, u).get("life_segment_id")
    ):
        return
    if not s.native_span(u, span):
        return
    if any(
        not _safe_to_replace(p)
        or p.get("identity_status") != "ambiguous"
        or p.get("observation_ids")
        or p.get("boundary_reason")
        for p in (s.player(t, u) for t in times)
    ):
        return
    peers = [v for v in s.teams if v != u and s.teams[v] == s.teams[u]]
    ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
    hits = [h for t in ticks if (h := _residual(s, surface, u, peers, t))]
    # A single unclaimed marker between clusters is not a new waypoint.
    hits = [
        row
        for row in hits
        if any(
            0 < abs(row[0] - other[0]) <= 400 and dist(row[1], other[1]) < 2
            for other in hits
        )
    ]
    knots = [
        row
        for row in _knots(hits)
        if all(
            dist(row[1], d["center_plot"]) <= abs(row[0] - t) * SPEED for t, d in edges
        )
    ]
    if len(knots) < max(20, len(ticks) / 4):
        return
    far = [t for t, xy, _, _ in knots if dist(xy, s.player(t, u)["position"]) >= 7]
    if len(far) < 10 or far[-1] - far[0] < 1000:
        return
    path = [(t, d["center_plot"], [d["detection_id"]], None) for t, d in edges]
    path[1:1] = knots
    stamps = [r[0] for r in path]
    # Across a longer absence only follow a measured teammate independently
    # confirmed at both contacts. Taper into the observed path at each end.
    guides = {}
    for (a, _, _, v), (b, _, _, w) in pairwise(path):
        if b - a <= 1500:
            continue
        if v is None or v != w or b - a > 5000:
            return
        interval = s.times[s.index[a] : s.index[b] + 1]
        observations = s.ot[bisect_left(s.ot, a) : bisect_right(s.ot, b)]
        guide = _coverage(s, surface, u, (), interval, observations, v)
        if not guide:
            return
        for t, (center, witnesses) in zip(interval, guide, strict=True):
            guides[t] = center, witnesses, min(1, (t - a) / 750, (b - t) / 750)
    related = sorted({v for _, _, _, v in knots})
    changes = {}
    for t in times:
        xy, support = _sample(path, stamps, t)
        if t in guides:
            center, witnesses, weight = guides[t]
            xy = [
                (1 - weight) * x + weight * y for x, y in zip(xy, center, strict=True)
            ]
            support.extend(witnesses)
        p = s.player(t, u)
        if (
            p.get("rejected_prior_id") in support
            or surface.distance_at(xy) > 1.5
            or any(
                d.get("named_pov_evidence", {}).get("player_uid") == u
                or d.get("visual_team_uid") == s.teams[u]
                and _score(d, u) >= 0.7
                and d.get("detector_score", 0) >= 0.6
                and dist(d["center_plot"], xy) > 5
                for d in s.obs.get(t, {}).get("detections", ())
            )
        ):
            return
        changes[s.index[t]] = _estimate(
            p,
            xy,
            [*ids, *support],
            "long_bridge_estimate",
            7,
            related=related,
            hold=True,
        )
    if not _safe_edges(s, u, changes) or carrier_conflict(
        s.raw, u, [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()]
    ):
        return
    return dict(
        uid=u,
        kind="long_bridge_estimate",
        reason="residual_centers",
        start=times[0],
        end=times[-1],
        anchors=list(ids),
        foreground=related,
        native_pairs=len(knots),
        status="accepted",
        applied_cells=len(changes),
    ), changes


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    result = dict(windows=[], applied_cells=0)
    if not s:
        return result
    for u in s.teams:
        if s.roster[u].get("agent") == "yoru":
            continue
        for ids, times in _brackets(s, u):
            plan = _plan(s, surface, u, ids, times)
            if plan:
                report, changes = plan
                for i, p in changes.items():
                    s.frames[i]["players"][s.slots[u]] = p
                    for oid in p["support_ids"]:
                        if not s.owners.get(oid):
                            s.secondary_users[oid].add(u)
                result["windows"].append(report)
                result["applied_cells"] += len(changes)
    return result
