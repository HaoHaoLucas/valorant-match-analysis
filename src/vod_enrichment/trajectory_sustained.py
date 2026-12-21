"""Retrospective estimates for stationary weak detections far from the live track."""

from itertools import pairwise
from math import dist, isfinite
from statistics import median

from .trajectory_observer_index import ObserverIndex, _root, _score, _allowed
from .trajectory_surface_evidence import _ordinary, _protected
from .trajectory_hole_paths import _center, _knots
from .trajectory_opening_paths import _sample
from .trajectory_branch_paths import _arbitrate


def _islands(scene, uid):
    """Group adjacent measured positions, then include all their dependent estimates."""
    states = [f["players"][scene.slots[uid]] for f in scene.frames]
    groups = []
    for i, p in enumerate(states):
        if not p.get("observation_ids") or not p.get("position"):
            continue
        if not groups or dist(states[groups[-1][-1]]["position"], p["position"]) > 5:
            groups.append([])
        groups[-1].append(i)
    for n, group in enumerate(groups):
        a, b = group[0], group[-1]
        xy = states[a]["position"]
        times = scene.times
        if times[b] - times[a] > 8000 or any(
            dist(xy, states[i]["position"]) > 1.5 for i in group
        ):
            continue
        near = []
        if n:
            near.append(groups[n - 1][-1])
        if n + 1 < len(groups):
            near.append(groups[n + 1][0])
        if not near or min(dist(xy, states[i]["position"]) for i in near) < 12:
            continue
        roots = {oid for i in group for oid in states[i]["observation_ids"]}
        if any(
            len(states[i]["observation_ids"]) != 1
            or states[i].get("method") != "v2_track_assignment"
            or states[i]["observation_ids"][0] not in scene.dets
            or scene.dets[states[i]["observation_ids"][0]][0] != times[i]
            for i in group
        ):
            continue
        if any(
            not _allowed(scene, uid, oid) or scene.owners[oid] != [uid] for oid in roots
        ):
            continue
        ds = [scene.dets[oid][1] for oid in roots]
        if any(
            not _ordinary(d)
            or dist(d["center_plot"], xy) > 1.5
            or not 0 < d.get("detector_score", 0) <= 1
            for d in ds
        ):
            continue
        if median(d["detector_score"] for d in ds) > 0.75 or any(
            d["detector_score"] >= 0.8 and _score(d, uid) >= 0.8 for d in ds
        ):
            continue
        while a and roots.intersection(states[a - 1].get("support_ids", ())):
            a -= 1
        while b + 1 < len(states) and roots.intersection(
            states[b + 1].get("support_ids", ())
        ):
            b += 1
        if 1500 <= times[b] - times[a] <= 12000:
            yield a, b, roots, near


def _anchors(scene, uid, a, b, near):
    """Require repeated, unshared portraits on the adjacent live stretch."""
    for i in near:
        edge = a if i < a else b
        if abs(i - edge) != 1:
            continue
        xy = scene.player(scene.times[i], uid)["position"]
        votes = []
        step = -1 if i < a else 1
        for j in range(i, -1 if step < 0 else len(scene.times), step):
            t = scene.times[j]
            if abs(t - scene.times[i]) > 1500:
                break
            p = scene.player(t, uid)
            if (
                _protected(p)
                or (uid, t) in scene.barriers
                or not scene.tm[t]["view_valid"]
            ):
                break
            if t in scene.obs and _root(scene, t, uid) and dist(p["position"], xy) < 6:
                votes.append(p["observation_ids"][0])
            if len(votes) == 3:
                span = scene.times[min(j, edge) : max(j, edge) + 1]
                if scene.continuous(span, uid, allow_tracker_break=True):
                    yield edge, xy, votes
                break


def _coverage(scene, surface, uid, roots, times, ticks, peer, *, opening=False):
    if not scene.continuous(times, peer, opening=opening):
        return []
    rows = []
    for t in ticks:
        c = _center(scene, surface, uid, t, peer, roots, opening)
        if c:
            rows.append((t, c[0], [c[1]], 1))
    if len(rows) < 0.8 * len(ticks) or sum(
        _root(scene, t, peer, peer=True) for t, *_ in rows
    ) < 0.35 * len(ticks):
        return []
    path = _knots(rows)
    pts = [row[0] for row in path]
    if (
        len(path) < 10
        or max(y - x for x, y in pairwise([times[0], *pts, times[-1]])) > 400
    ):
        return []
    return [_sample(path, pts, min(max(pts[0], t), pts[-1])) for t in times]


def _proposal(scene, surface, uid, a, b, roots, near):
    times = scene.times[a : b + 1]
    if not scene.continuous(times, uid):
        return
    anchors = list(_anchors(scene, uid, a, b, near))
    if not anchors:
        return
    ticks = [t for t in scene.ot if times[0] <= t <= times[-1]]
    if len(ticks) < 15:
        return
    diameter = (
        scene.raw["avatar_diameter_px"] * 100 / scene.src["registration"]["rect"][2]
    )
    tracks = {}
    for peer in scene.teams:
        if peer == uid or scene.teams[peer] != scene.teams[uid]:
            continue
        path = _coverage(scene, surface, uid, roots, times, ticks, peer)
        if path and min(dist(path[i - a][0], xy) for i, xy, _ in anchors) <= diameter:
            tracks[peer] = path
    if not tracks:
        return
    # A player can emerge between two overlapping teammates. Do not average
    # spatially distinct routes when the evidence supports both.
    positions = []
    for j, t in enumerate(times):
        rows = [track[j] for track in tracks.values()]
        if any(dist(row[0], other[0]) > 7 for row in rows for other in rows):
            return
        xy = [sum(row[0][axis] for row in rows) / len(rows) for axis in (0, 1)]
        ids = [oid for row in rows for oid in row[1]]
        positions.append((t, xy, ids))
    # Blend the measured endpoint over the final approach, never transfer
    # a teammate's identity. Keep pre-existing breaks even when paths meet.
    for index, step in ((a - 1, 1), (b + 1, -1)):
        if not 0 <= index < len(scene.times):
            continue
        edge = scene.player(scene.times[index], uid)
        if not edge.get("position") or scene.player(
            scene.times[max(index, index + step)], uid
        ).get("break_before"):
            continue
        if index not in near or not any(i == index + step for i, _, _ in anchors):
            return
        if dist(edge["position"], positions[0 if step == 1 else -1][1]) > 6:
            return
        for t, xy, _ in positions:
            alpha = max(0, 1 - abs(t - scene.times[index]) / 700)
            for axis in range(2):
                xy[axis] += alpha * (edge["position"][axis] - xy[axis])
    for t, xy, _ in positions:
        if t not in scene.obs:
            continue
        for d in scene.obs[t]["detections"]:
            if d.get("named_pov_evidence", {}).get("player_uid") == uid:
                return
            if (
                d["detection_id"] not in roots
                and _score(d, uid) >= 0.7
                and d.get("detector_score", 0) >= 0.6
                and dist(xy, d["center_plot"]) > 7
            ):
                return
    return dict(
        uid=uid,
        kind="detached_team_estimate",
        points=positions,
        start=times[0],
        end=times[-1],
        opening=False,
        anchors=[oid for _, _, ids in anchors for oid in ids],
        foreground=sorted(tracks),
        rejected_roots=sorted(roots),
        radius=10,
    )


def _repair(scene, surface):
    plans = []
    for uid in scene.teams:
        for window in _islands(scene, uid):
            plan = _proposal(scene, surface, uid, *window)
            if plan:
                plans.append(plan)
    return _arbitrate(scene, plans, surface=surface)


def registered_scene(raw, routes, source, *, surface):
    """Index only a full observer route with matched registered native evidence."""
    if (
        not source
        or surface is None
        or not raw.get("observations")
        or not (source.get("registration") or {}).get("rect")
        or any(
            item.get("minimap_team_uid") is not None for item in (raw, routes, source)
        )
        or not raw.get("provenance", {}).get("media_sha256")
        or source.get("media_sha256") != raw["provenance"]["media_sha256"]
        or source.get("roster") != raw.get("roster")
        or source.get("map_id") != raw.get("map_uid")
        or source.get("avatar_diameter_px") != raw.get("avatar_diameter_px")
        or not isinstance(raw.get("avatar_diameter_px"), (float, int))
        or not 12 <= raw["avatar_diameter_px"] <= 40
    ):
        return None
    rect = source["registration"]["rect"]
    if (
        len(rect) != 4
        or not all(isfinite(v) for v in rect)
        or rect[2] != rect[3]
        or rect[2] <= 0
    ):
        return None
    return ObserverIndex(raw, routes, source)


def repair(raw, routes, source, *, surface):
    scene = registered_scene(raw, routes, source, surface=surface)
    if scene is None:
        return dict(windows=[], applied_cells=0)
    return _repair(scene, surface)
