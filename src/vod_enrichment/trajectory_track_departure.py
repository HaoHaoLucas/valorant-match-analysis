"""Reject an opposing stationary mark before a measured team departure."""

from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_candidate_paths import _follow
from .trajectory_hidden_teammate import _conflict
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_opening_reconnect import _artifact
from .trajectory_teleport import teleport_agent
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene
from .trajectory_v2 import SPEED


def _prefix(s, uid):
    """Require one compact group of assignments followed by a long fast join."""
    first = s.player(s.times[0], uid)
    if first.get("method") not in (
        "v2_last_or_next_location",
        "native_portrait_evidence",
    ):
        return
    site = first.get("position")
    if not site:
        return
    roots = []
    for i, t in enumerate(s.times):
        if t - s.times[0] > 10000:
            return
        state = s.player(t, uid)
        ids = state.get("observation_ids", ())
        if not ids:
            if state.get("position_source") not in ("interpolated", "prior_only"):
                return
            continue
        if len(ids) != 1 or not state.get("position"):
            return
        oid = ids[0]
        if not _allowed(s, uid, oid) or s.owners[oid] != [uid] or s.dets[oid][0] != t:
            return
        box = s.dets[oid][1]
        if not _ordinary(box) or dist(box["center_plot"], state["position"]) > 0.1:
            return
        delta = dist(site, box["center_plot"])
        if delta <= 2:
            roots.append(oid)
            continue
        if (
            len(roots) < 6
            or delta < 8
            or box.get("visual_team_uid") != s.teams[uid]
            or box.get("detector_score", 0) < 0.5
            or t - s.times[0] < 1500
            or delta < 0.006 * (t - s.dets[roots[-1]][0])
        ):
            return
        boxes = [s.dets[o][1] for o in roots]
        opposite = [
            b
            for b in boxes
            if b.get("visual_team_uid") not in (None, s.teams[uid])
            and _score(b, uid) < 0.1
        ]
        if (
            not opposite
            or (len(opposite) < 5 and boxes[0] not in opposite)
            or sum(_root(s, s.dets[o][0], uid) for o in roots) > len(roots) * 0.25
        ):
            return
        return i, roots, oid


def _return(s, uid, i, oid):
    """Keep the first return and require repeated independent confirmations."""
    right = s.times[i]
    xy = s.player(right, uid)["position"]
    hits = []
    for j in range(i, len(s.times)):
        t = s.times[j]
        if t - right > 2000:
            break
        if (
            t in s.obs
            and _root(s, t, uid)
            and dist(s.player(t, uid)["position"], xy) <= 6
        ):
            hits = [v for v in hits if t - v <= 800] + [t]
            if len(hits) == 3:
                span = s.times[: j + 1]
                if s.native_span(uid, span) and s.continuous(span, uid, opening=True):
                    return [
                        oid,
                        *(
                            s.player(v, uid)["observation_ids"][0]
                            for v in hits
                            if v != right
                        ),
                    ]


def _fading_mark(s, uid, roots, ticks, right, xy):
    """Identify unclaimed repeats only if the disputed mark fades in place.

    The unclaimed icon must remain after the last assignment. Its identity
    confidence must collapse before a physically unreachable measured return.
    Never discard a separate portrait, another owner's center or a POV.
    """
    stamp, last = s.dets[roots[-1]]
    site = last["center_plot"]
    tail = []
    for t in ticks:
        if t <= stamp:
            continue
        ds = [
            d
            for d in s.obs[t]["detections"]
            if _ordinary(d)
            and d.get("visual_team_uid") == s.teams[uid]
            and d.get("detector_score", 0) >= 0.55
            and dist(d["center_plot"], site) < 0.6
        ]
        if len(ds) != 1 or t - (tail[-1][0] if tail else stamp) > 150:
            break
        d = ds[0]
        if not s.replacement_center(uid, d["detection_id"]) or not _allowed(
            s, uid, d["detection_id"]
        ):
            break
        tail.append((t, d))
    if (
        len(tail) >= 8
        and sum(_score(d, uid) > 0.8 for _, d in tail[:5]) >= 3
        and all(_score(d, uid) < 0.1 for _, d in tail[-5:])
        and dist(tail[-1][1]["center_plot"], xy) > SPEED * (right - tail[-1][0]) + 1
    ):
        return [d["detection_id"] for _, d in tail]
    return []


def _path(s, uid, i, roots, anchors, surface):
    times = s.times[:i]
    right = s.times[i]
    xy = s.player(right, uid)["position"]
    ticks = [t for t in s.ot if t < right]
    if len(ticks) < 20:
        return
    diameter = s.raw["avatar_diameter_px"] * 100 / s.src["registration"]["rect"][2]
    offers = []
    for v in s.teams:
        if v == uid or s.teams[v] != s.teams[uid] or not s.native_span(v, times):
            continue
        path = _coverage(s, surface, uid, roots, times, ticks, v, opening=True)
        if path and dist(path[-1][0], xy) <= 1.3 * diameter:
            offers.append((v, path))
    if len(offers) != 1:
        return
    peer, path = offers[0]
    if dist(path[0][0], xy) < diameter:
        return
    # Independent centers are usable only along the corroborated team path.
    rows = [
        (
            t,
            [
                d
                for d in s.obs[t]["detections"]
                if d.get("visual_team_uid") == s.teams[uid]
                and _ordinary(d)
                and d.get("detector_score", 0) >= 0.55
                and s.replacement_center(uid, d["detection_id"])
                and _allowed(s, uid, d["detection_id"])
            ],
        )
        for t in ticks
    ]
    hits = list(reversed(list(_follow(rows, (right, xy), True).values())))
    if hits and any(
        dist(pos, path[s.index[t]][0]) > 1.5 * diameter for t, pos, _, _ in hits
    ):
        return
    # End of the overlap must be witnessed either by another portrait or
    # by a close, unambiguous launch from the moving teammate.
    faded = _fading_mark(s, uid, roots, ticks, right, xy)
    if teleport_agent(s.roster[uid].get("agent")) and not (
        faded or _artifact(s, uid, s.dets[roots[0]][1]["center_plot"])
    ):
        return
    if len(hits) >= 6 and right - hits[-1][0] <= 300:
        knots = _knots(hits)
        if len(knots) < 5:
            return
    elif (
        faded
        and dist(path[-1][0], xy) <= 0.6 * diameter
        and dist(path[0][0], xy) >= 2 * diameter
    ):
        knots = []
    else:
        return
    used = len(knots)
    knots.append((right, xy, anchors, 1))
    cutoff = knots[0][0] - 500
    knots = [(t, *path[s.index[t]], 1) for t in ticks if t <= cutoff] + knots
    stamps = [row[0] for row in knots]
    if (
        len(stamps) < 5
        or stamps[0] - times[0] > 400
        or max(b - a for a, b in pairwise(stamps)) > 800
    ):
        return
    points = [(t, *_sample(knots, stamps, max(t, stamps[0]))) for t in times]
    blocked = set(roots + faded)
    if any(_conflict(s, uid, t, pos, blocked) for t, pos, _ in points):
        return
    return dict(
        points=points, foreground=[peer], independent_centers=used, faded_ids=faded
    )


def _plans(s, surface):
    for uid in s.teams:
        prefix = _prefix(s, uid)
        if not prefix:
            continue
        i, roots, oid = prefix
        anchors = _return(s, uid, i, oid)
        if not anchors:
            continue
        path = _path(s, uid, i, roots, anchors, surface)
        if path:
            yield dict(
                uid=uid,
                kind="reacquired_team_estimate",
                reason="opposing_opening_mark",
                start=s.times[0],
                end=s.times[i - 1],
                opening=True,
                anchors=anchors,
                rejected_roots=roots,
                radius=8,
                **path,
            )


def repair(raw, routes, source, *, surface):
    """Apply only independently supported departures on full observer captures."""
    if routes.get("frames") and any(
        p.get("method") in ("v2_last_or_next_location", "native_portrait_evidence")
        for p in routes["frames"][0]["players"]
    ):
        s = registered_scene(raw, routes, source, surface=surface)
        if s is not None:
            return _arbitrate(s, list(_plans(s, surface)), surface=surface)
    return dict(windows=[], applied_cells=0)
