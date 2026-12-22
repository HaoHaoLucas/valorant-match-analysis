"""Disambiguate isolated, far-away anchors beside a same-agent opponent."""

from bisect import bisect_left
from itertools import pairwise
from math import dist

from .trajectory_anchor_recovery import _join
from .trajectory_branch_paths import _arbitrate
from .trajectory_hole_paths import _center
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene


def _clear(s, u, times):
    return s.continuous(times, u) and s.native_span(u, times)


def _endpoint(s, u, t):
    """A nearby witness may corroborate, but never replace, the measured endpoint."""
    p = s.player(t, u)
    ids = p.get("observation_ids", ())
    if (
        len(ids) != 1
        or not _allowed(s, u, ids[0])
        or p.get("method") != "v2_track_assignment"
        or p.get("position_source") not in ("tracked", "observed")
        or not p.get("position")
        or any(s.teams[v] != s.teams[u] for v in s.owners[ids[0]])
    ):
        return False
    stamp, d = s.dets[ids[0]]
    return (
        stamp == t
        and _ordinary(d)
        and d.get("visual_team_uid") == s.teams[u]
        and dist(p["position"], d["center_plot"]) < 0.5
    )


def _witness(s, u, t, side, xy):
    """Find a measured portrait on the same uninterrupted side of the gap."""
    i = bisect_left(s.ot, t)
    if side < 0 and (i == len(s.ot) or s.ot[i] != t):
        i -= 1
    while 0 <= i < len(s.ot):
        stamp = s.ot[i]
        if abs(stamp - t) > 600:
            break
        if (
            _root(s, stamp, u, peer=True)
            and dist(s.player(stamp, u)["position"], xy) < 3
        ):
            a, b = sorted((s.index[stamp], s.index[t]))
            if _clear(s, u, s.times[a : b + 1]):
                return s.player(stamp, u)["observation_ids"][0]
        i += side


def _bracket(s, surface, u, peers, times, ticks, oid, left, right):
    """Support a short chord only where the visible team stays over it."""
    a, b = s.index[times[0]] - 1, s.index[times[-1]] + 1
    ta, tb = s.times[a], s.times[b]

    def chord(t):
        f = (t - ta) / (tb - ta)
        return [x + (y - x) * f for x, y in zip(left, right)]

    nearby = []
    for t in ticks:
        candidates = []
        xy = chord(t)
        for w in peers:
            c = _center(s, surface, u, t, w, {oid}, False)
            if c and dist(c[0], xy) <= 4:
                candidates.append((dist(c[0], xy), c[1]))
        if candidates:
            nearby.append((t, min(candidates)[1]))
    if len(nearby) < len(ticks) * 0.85 or any(
        y - x > 350 for x, y in pairwise([ta, *(t for t, _ in nearby), tb])
    ):
        return
    stamps = [t for t, _ in nearby]
    points = []
    for t in times:
        j = bisect_left(stamps, t)
        points.append((t, chord(t), [o for _, o in nearby[max(0, j - 1) : j + 1]]))
    return points


def _tail(s, surface, u, peers, times, ticks, oid, left):
    """Before a cut follow only a unique teammate starting at the occlusion."""
    # Stop at the last measured tick. A short hold terminates at the cut.
    span = times[: s.index[ticks[-1]] - s.index[times[0]] + 1]
    if times[-1] - span[-1] > 150:
        return
    paths = []
    for w in peers:
        path = _coverage(s, surface, u, {oid}, span, ticks, w)
        if path and dist(path[0][0], left) < 2.5:
            paths.append(path)
    if len(paths) != 1 or any(dist(p, left) > 7 for p, _ in paths[0]):
        return
    points = [(t, p, ids) for t, (p, ids) in zip(span, paths[0], strict=True)]
    xy, ids = paths[0][-1]
    points.extend((t, list(xy), list(ids)) for t in times[len(span) :])
    if _join(s, u, points):
        return points


def _proposal(s, surface, u, v, i, oid, site):
    t = s.times[i]
    other = s.player(t, v)
    shared = v in s.owners[oid]
    if (
        not other.get("position")
        or dist(site, other["position"]) > 2
        or not (shared or _root(s, t, v))
        or not _ordinary(s.dets[oid][1])
        or dist(site, s.dets[oid][1]["center_plot"]) > 0.5
    ):
        return
    k = bisect_left(s.ot, t)
    if not k or k + 1 >= len(s.ot):
        return
    opponent = [_witness(s, v, s.ot[k + side], side, site) for side in (-1, 1)]
    if not all(opponent) or not _clear(
        s,
        v,
        s.times[s.index[s.dets[opponent[0]][0]] : s.index[s.dets[opponent[1]][0]] + 1],
    ):
        return
    a = b = i
    while a and oid in s.player(s.times[a - 1], u).get("support_ids", ()):
        a -= 1
    while b + 1 < len(s.times) and oid in s.player(s.times[b + 1], u).get(
        "support_ids", ()
    ):
        b += 1
    times = s.times[a : b + 1]
    if not a or b + 1 == len(s.times) or not 1200 <= times[-1] - times[0] <= 9000:
        return
    # Do not let arbitration prune identity references outside this window.
    if any(
        oid in s.player(stamp, u).get("identity_support_ids", ())
        for stamp in s.times
        if stamp < times[0] or stamp > times[-1]
    ):
        return
    before, after = s.times[a - 1], s.times[b + 1]
    left, right = s.player(before, u), s.player(after, u)
    if not _endpoint(s, u, before):
        return
    start = left["position"]
    anchors = [_witness(s, u, before, -1, start)]
    cut = not right.get("position") and s.tm[after].get("validity", {}).get("cut")
    if cut:
        if not shared or times[-1] - before > 4500 or not _root(s, before, u):
            return
    else:
        if not _endpoint(s, u, after) or dist(start, right["position"]) > 3:
            return
        anchors.append(_witness(s, u, after, 1, right["position"]))
    if not all(anchors) or not _clear(s, u, s.times[a - 1 : b + (1 if cut else 2)]):
        return
    ticks = [t for t in times if t in s.obs]
    peer_times = times[: s.index[ticks[-1]] - a + 1] if cut else times
    peers = [
        w
        for w in s.teams
        if w != u and s.teams[w] == s.teams[u] and _clear(s, w, peer_times)
    ]
    if any(
        d.get("named_pov_evidence", {}).get("player_uid") == u
        or (
            d["detection_id"] != oid
            and _ordinary(d)
            and d.get("visual_team_uid") == s.teams[u]
            and _score(d, u) >= 0.85
            and d.get("detector_score", 0) >= 0.75
            and dist(start, d["center_plot"]) > 6
        )
        for t in ticks
        for d in s.obs[t]["detections"]
    ):
        return
    if cut:
        points = _tail(s, surface, u, peers, times, ticks, oid, start)
    else:
        points = _bracket(
            s, surface, u, peers, times, ticks, oid, start, right["position"]
        )
    if points:
        # Endpoints supply the geometry. The separate portrait witnesses
        # corroborate identity without moving or acquiring their observations.
        return dict(
            uid=u,
            kind="reacquired_team_estimate",
            reason="isolated_mirror_anchor",
            start=times[0],
            end=times[-1],
            anchors=left["observation_ids"] + ([] if cut else right["observation_ids"]),
            points=points,
            other_owner=v,
            attribution_only_ids=[oid] if shared else [],
            calibration_ids=[*opponent, *anchors],
            rejected_roots=[oid],
            radius=7,
        )


def _plans(s, surface):
    for u in sorted(s.teams):
        agent = s.roster[u].get("agent")
        rivals = [
            v
            for v in s.teams
            if s.teams[v] != s.teams[u] and s.roster[v].get("agent") == agent
        ]
        if not agent or len(rivals) != 1:
            continue
        previous = None
        for t in s.ot:
            p = s.player(t, u)
            ids = p.get("observation_ids", ())
            if not ids:
                continue
            origin, previous = previous, p.get("position")
            if (
                not origin
                or not previous
                or dist(origin, previous) < 12
                or len(ids) != 1
                or ids[0] not in s.dets
                or s.dets[ids[0]][0] != t
                or p.get("method") != "v2_track_assignment"
            ):
                continue
            plan = _proposal(s, surface, u, rivals[0], s.index[t], ids[0], previous)
            if plan:
                yield plan


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_plans(s, surface)), surface=surface)
