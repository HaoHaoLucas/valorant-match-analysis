"""Recover a covered identity when an opponent briefly captures its assignment."""

from bisect import bisect_left, bisect_right
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_reacquisition import _flanks, _windows
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene


def _contact(s, t, owner, site):
    """Only the original, unshared position of the adjacent portrait counts."""
    p = s.player(t, owner)
    ids = p.get("observation_ids", ())
    if len(ids) != 1 or not _allowed(s, owner, ids[0]):
        return False
    stamp, box = s.dets[ids[0]]
    return (
        stamp == t
        and s.owners[ids[0]] == [owner]
        and _ordinary(box)
        and box.get("detector_score", 0) >= 0.5
        and p.get("position")
        and dist(p["position"], box["center_plot"]) < 0.01
        and dist(site, p["position"]) <= 1.5
    )


def _opponent(s, uid, roots, site):
    """Require the same opponent on the disputed center before and after the switch."""
    stamps = sorted(s.dets[oid][0] for oid in roots)
    if stamps[-1] - stamps[0] > 800:
        return
    left, right = bisect_left(s.ot, stamps[0]), bisect_right(s.ot, stamps[-1])
    if not left or right == len(s.ot):
        return
    adjacent = (s.ot[left - 1], s.ot[right])
    if max(stamps[0] - adjacent[0], adjacent[1] - stamps[-1]) > 150:
        return
    for v in s.teams:
        if s.teams[v] == s.teams[uid]:
            continue
        # The adjacent assignments can be ambiguous during overlap. Require
        # independently recognizable portraits on both sides as well.
        if not all(_contact(s, t, v, site) for t in adjacent):
            continue
        anchors = []
        for window in (
            reversed(s.ot[bisect_left(s.ot, stamps[0] - 2000) : left]),
            s.ot[right : bisect_right(s.ot, stamps[-1] + 2000)],
        ):
            side = []
            for t in window:
                if _root(s, t, v) and dist(s.player(t, v)["position"], site) <= 1.5:
                    side.append(t)
                    if len(side) == 3:
                        anchors.extend(side)
                        break
        if len(anchors) != 6:
            continue
        span = s.times[s.index[min(anchors)] : s.index[max(anchors)] + 1]
        if s.continuous(span, v) and not any(
            s.raw["frames"][s.index[t]].get("cut") for t in span
        ):
            witnesses = sorted(set(anchors).union(adjacent))
            return v, [s.player(t, v)["observation_ids"][0] for t in witnesses]


def _proposals(s, surface):
    for uid in s.teams:
        for a, b, roots, near, site, ds in _windows(s, uid):
            if (
                near != [a - 1, b + 1]
                or not 2500 <= s.times[b] - s.times[a] <= 15000
                or len(ds) != len(roots)
                or len(ds) < 2
                or max(dist(d["center_plot"], site) for d in ds) > 1.5
            ):
                continue
            span = s.times[a - 1 : b + 2]
            if not s.continuous(span, uid) or not s.native_span(uid, span):
                continue
            match = _opponent(s, uid, roots, site)
            if not match:
                continue
            opponent, witnesses = match
            flanks = list(_flanks(s, uid, a, b, near))
            if len(flanks) != 2:
                continue
            ticks = s.ot[bisect_left(s.ot, span[0]) : bisect_right(s.ot, span[-1])]
            matches = []
            for peer in s.teams:
                if peer == uid or s.teams[peer] != s.teams[uid]:
                    continue
                if not all(
                    _root(s, s.times[i], peer)
                    and dist(pos, s.player(s.times[i], peer)["position"]) <= 3
                    for i, pos, _ in flanks
                ):
                    continue
                path = _coverage(s, surface, uid, roots, span, ticks, peer)
                if path and min(dist(xy, site) for xy, _ in path) >= 8:
                    matches.append((peer, path))
            if len(matches) != 1:
                continue
            peer, path = matches[0]
            points = []
            for t, (xy, ids) in zip(span[1:-1], path[1:-1], strict=True):
                # Ease the offset to the target's own measured edge on each side.
                i, pos, _ = min(flanks, key=lambda f: abs(t - s.times[f[0]]))
                weight = max(0, 1 - abs(t - s.times[i]) / 700)
                xy = [v + weight * (edge - v) for v, edge in zip(xy, pos, strict=True)]
                points.append((t, xy, ids))
            if any(
                d.get("named_pov_evidence", {}).get("player_uid") == uid
                or (
                    _score(d, uid) >= 0.8
                    and d.get("detector_score", 0) >= 0.7
                    and d["detection_id"] not in roots
                    and not (
                        s.owners.get(d["detection_id"]) == [opponent]
                        and dist(d["center_plot"], site) <= 3
                    )
                    and dist(d["center_plot"], xy) > 5
                )
                for t, xy, _ in points
                if t in s.obs
                for d in s.obs[t]["detections"]
            ):
                continue
            yield dict(
                uid=uid,
                kind="reacquired_team_estimate",
                reason="opponent_crossing",
                start=span[1],
                end=span[-2],
                radius=7,
                rejected_roots=sorted(roots),
                anchors=[oid for _, _, ids in flanks for oid in ids],
                foreground=[peer],
                opponent=opponent,
                calibration_ids=witnesses,
                points=points,
            )


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_proposals(s, surface)), surface=surface)
