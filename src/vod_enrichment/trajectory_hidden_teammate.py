"""Recover short hidden intervals from measured overlap and separation evidence."""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate, _estimate, _safe_edges
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _score, _root
from .trajectory_opening_paths import _sample
from .trajectory_pair_identity import DISTANT_PRIOR, distant_prior
from .trajectory_overlap_chain import _candidate, _reachable
from .trajectory_overlap_recovery import _missing
from .trajectory_reacquisition import _windows, _reject
from .trajectory_sustained import registered_scene, _coverage
from .trajectory_team_paths import carrier_conflict


def _edges(s, surface, u, others, i):
    if not 0 <= i < len(s.times):
        return
    t = s.times[i]
    p = s.player(t, u)
    if not p.get("position") or not s.continuous([t], u):
        return
    if p.get("method") in ("overlap_chain_estimate", "overlapping_center_estimate"):
        if t not in s.obs:
            return
        hit = _candidate(s, surface, u, others, t)
        if (
            hit
            and set(hit[2]) <= set(p.get("support_ids", ()))
            and dist(hit[1], p["position"]) <= 2
        ):
            return (t, hit[1], hit[2], hit[3])
    if (
        p.get("method") == "v2_visible_team_group"
        and len(p.get("observation_ids", ())) == 1
    ):
        oid = p["observation_ids"][0]
        owners = [v for v in s.owners[oid] if v != u]
        if (
            len(owners) == 1
            and owners[0] in others
            and _root(s, t, owners[0], peer=True)
        ):
            c = _center(s, surface, u, t, owners[0], (), False)
            if c and c[1] == oid:
                return (t, c[0], [oid], owners[0])


def _conflict(s, u, t, xy, roots=()):
    return any(
        d.get("named_pov_evidence", {}).get("player_uid") == u
        or (
            d["detection_id"] not in roots
            and d.get("visual_team_uid") == s.teams[u]
            and _score(d, u) >= 0.70
            and d.get("detector_score", 0) >= 0.6
            and dist(xy, d["center_plot"]) > 5
        )
        for d in s.obs.get(t, {}).get("detections", ())
    )


def _follow(s, surface, u, others, a, b, left, right):
    times = s.times[a : b + 1]
    edges = [x for x in (left, right) if x]
    v = edges[0][3]
    if any(x[3] != v for x in edges):
        return
    span = ([left[0]] if left else []) + times + ([right[0]] if right else [])
    if (
        not s.continuous(span, v)
        or len({s.player(t, u).get("life_segment_id") for t in span}) != 1
    ):
        return
    ticks = s.ot[bisect_left(s.ot, span[0]) : bisect_right(s.ot, span[-1])]
    rows = []
    for t in ticks:
        if any(
            s.player(t, w).get("life_state") != "dead"
            and not s.player(t, w).get("position")
            for w in others
        ):
            return
        c = _center(s, surface, u, t, v, (), False)
        if c:
            rows.append((t, c[0], [c[1]], 1))
    if len(rows) < max(6, 0.65 * len(ticks)) or sum(
        _root(s, t, v, peer=True) for t, *_ in rows
    ) < 0.35 * len(ticks):
        return
    path = _knots(rows)
    stamps = [r[0] for r in path]
    if len(edges) == 1 and dist(path[0][1], path[-1][1]) > 9:
        return
    if (
        len(path) < 3
        or max(q - p for p, q in pairwise([span[0], *stamps, span[-1]])) > 450
    ):
        return
    shifts = []
    for t, xy, ids, _ in edges:
        base = s.player(t, v)["position"]
        if not base or dist(base, xy) > 4:
            return
        shifts.append([x - y for x, y in zip(xy, base)])
    changes = {}
    for i, t in enumerate(times, a):
        p = s.player(t, u)
        if not _missing(s, t, u):
            return
        xy, support = _sample(path, stamps, min(stamps[-1], max(stamps[0], t)))
        for (edge, _, ids, _), offset in zip(edges, shifts, strict=True):
            weight = (
                (1 - abs(t - edge) / (span[-1] - span[0]))
                if len(edges) == 2
                else max(0, 1 - abs(t - edge) / 1200)
            )
            xy = [x + weight * d for x, d in zip(xy, offset)]
            support.extend(ids)
        if (
            p.get("rejected_prior_id") in support
            or surface.distance_at(xy) > 1.5
            or _conflict(s, u, t, xy)
        ):
            return
        changes[i] = _estimate(
            p, xy, support, "hidden_teammate_estimate", 7, related=[v], hold=True
        )
    # With only one contact and a distant withdrawn location, the peer
    # cannot support the full blind extension beyond the measured edge.
    if (
        len(edges) == 1
        and _score(s.dets[edges[0][2][0]][1], u) < 0.05
        and all(
            distant_prior(s, u, s.times[i], p["position"], DISTANT_PRIOR)
            for i, p in changes.items()
        )
    ):
        changes = {
            i: p for i, p in changes.items() if abs(s.times[i] - edges[0][0]) <= 500
        }
        if not changes:
            return
        a, b = min(changes), max(changes)
        times = s.times[a : b + 1]
    if not _reachable(s, u, a, changes[a]["position"], -1) or not _reachable(
        s, u, b, changes[b]["position"], 1
    ):
        return
    if not _safe_edges(s, u, changes) or carrier_conflict(
        s.raw, u, [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()]
    ):
        return
    return dict(
        uid=u,
        kind="hidden_teammate_estimate",
        reason="bracket" if left and right else "departure" if right else "entry",
        start=times[0],
        end=times[-1],
        foreground=v,
        native_ticks=len(rows),
    ), changes


def _gaps(s, surface, u, others):
    missing = [
        i
        for i, t in enumerate(s.times)
        if not s.player(t, u).get("position") and _missing(s, t, u)
    ]
    for _, group in groupby(enumerate(missing), key=lambda pair: pair[1] - pair[0]):
        indices = [i for _, i in group]
        a, b = indices[0], indices[-1]
        left = _edges(s, surface, u, others, a - 1)
        right = _edges(s, surface, u, others, b + 1)
        if not left and not right:
            continue
        if left and right and right[0] - left[0] <= 6000:
            yield _follow(s, surface, u, others, a, b, left, right)
            continue
        if left:
            end = min(b, bisect_right(s.times, left[0] + 2200) - 1)
            if end >= a:
                yield _follow(s, surface, u, others, a, end, left, None)
        if right:
            start = max(a, bisect_left(s.times, right[0] - 2200))
            if start <= b:
                yield _follow(s, surface, u, others, start, b, None, right)


def _flank(s, surface, u, others, edge, step):
    start = s.times[edge]
    for i in range(edge + step, len(s.times) if step == 1 else -1, step):
        t = s.times[i]
        if abs(t - start) > 11000:
            break
        p = s.player(t, u)
        if not s.continuous([t], u) or p.get("life_segment_id") != s.player(
            start, u
        ).get("life_segment_id"):
            break
        if not p.get("position"):
            if not _missing(s, t, u):
                break
            continue
        anchor = _edges(s, surface, u, others, i)
        if anchor:
            return anchor
        if (
            p.get("position_source") == "prior_only"
            and p.get("method") == "v2_last_or_next_location"
        ):
            continue
        if t not in s.obs:
            break
        z = _center(s, surface, u, t, u, (), False)
        if z and dist(z[0], p["position"]) < 0.1:
            return t, z[0], [z[1]], None
        break


def _corrections(s, surface):
    for u in s.teams:
        others = [v for v in s.teams if v != u and s.teams[v] == s.teams[u]]
        for a, b, roots, _, pos, ds in _windows(s, u):
            times = s.times[a : b + 1]
            if (
                surface.distance_at(pos) < 1
                or times[-1] - times[0] > 9500
                or not s.continuous(times, u)
            ):
                continue
            if _reject(s, u, roots, pos, ds, surface):
                continue
            left = _flank(s, surface, u, others, a, -1)
            right = _flank(s, surface, u, others, b, 1)
            sides = [edge for edge in (left, right) if edge]
            if not sides:
                continue
            if len(sides) == 1:
                # One flank must be a measured double center, reinforced by
                # an independently identified teammate across the entire gap.
                if (
                    not sides[0][3]
                    or len(sides[0][2]) != 2
                    or times[-1] - times[0] > 5000
                    or surface.distance_at(pos) < 1.5
                ):
                    continue
            if min(dist(side[1], pos) for side in sides) < 10:
                continue
            lo = s.index[left[0]] if left else a
            hi = s.index[right[0]] if right else b
            span = s.times[lo : hi + 1]
            if span[-1] - span[0] > 18000:
                continue
            ticks = s.ot[bisect_left(s.ot, span[0]) : bisect_right(s.ot, span[-1])]
            # The endpoint portrait itself may already have separated from
            # the foreground. Only independent competing detections veto it.
            anchors = [oid for side in sides for oid in side[2]]
            explained = roots.union(anchors)
            paths = []
            for v in others:
                if any(side[3] and side[3] != v for side in sides):
                    continue
                track = _coverage(s, surface, u, roots, span, ticks, v)
                if not track:
                    continue
                costs = []
                for side in sides:
                    stamp, point, _, _ = side
                    separation = dist(point, track[s.index[stamp] - lo][0])
                    edge = a if stamp < times[0] else b
                    # A player can have separated by the time both portraits
                    # become visible. Require contact at the hidden edge.
                    if (
                        5 < separation <= 7.5
                        and abs(stamp - s.times[edge]) <= 1500
                        and dist(point, track[edge - lo][0]) <= 4
                    ):
                        separation = 5
                    costs.append(separation)
                cost = max(costs)
                if cost > 5 or min(costs) > 3.5:
                    continue
                if len(sides) == 1 and (
                    max(dist(sides[0][1], pt) for pt, ids in track) > 7
                    or sum(_root(s, t, v, peer=True) for t in ticks) < 0.75 * len(ticks)
                ):
                    continue
                if any(
                    _conflict(s, u, t, xy, explained)
                    for t, (xy, ids) in zip(span, track, strict=True)
                ):
                    continue
                paths.append((cost, v, track[a - lo : b - lo + 1]))
            paths.sort()
            if not paths or len(paths) > 1 and paths[1][0] - paths[0][0] < 1:
                continue
            cost, v, path = paths[0]
            if any(
                _conflict(s, u, t, xy, roots) or dist(pos, xy) < 8
                for t, (xy, ids) in zip(times, path, strict=True)
            ):
                continue
            yield dict(
                uid=u,
                kind="reacquired_team_estimate",
                reason="reunion" if len(sides) == 2 else "paired_flank",
                points=[(t, xy, ids) for t, (xy, ids) in zip(times, path, strict=True)],
                start=times[0],
                end=times[-1],
                anchors=anchors,
                foreground=[v],
                rejected_roots=sorted(roots),
                radius=9,
            )


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return dict(windows=[], applied_cells=0)
    receipt = _arbitrate(s, list(_corrections(s, surface)), surface=surface)
    staged = []
    for u in s.teams:
        others = [v for v in s.teams if v != u and s.teams[v] == s.teams[u]]
        pending = [p for p in _gaps(s, surface, u, others) if p]
        if pending and _safe_edges(
            s, u, {i: p for _, changes in pending for i, p in changes.items()}
        ):
            staged.extend(pending)
    for report, changes in staged:
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[report["uid"]]] = p
        receipt["windows"].append(
            dict(report, status="accepted", applied_cells=len(changes))
        )
        receipt["applied_cells"] += len(changes)
    return receipt
