"""Independent hypotheses for persistent false locations in complete observer rounds."""

from itertools import combinations, pairwise
from math import dist
from statistics import median

from .trajectory_branch_paths import _arbitrate
from .alignment import valid_minimap_frame
from .trajectory_hole_paths import _center, _knots
from .trajectory_opening_paths import _sample
from .trajectory_observer_index import _root, _allowed, _score
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene
from .trajectory_surviving_portrait import proposals as competing_portraits


def _windows(scene, uid):
    """Find stationary clusters, then split their dependent estimates at view and life boundaries."""
    states = [f["players"][scene.slots[uid]] for f in scene.frames]
    groups = []
    for i, p in enumerate(states):
        if p.get("position") and p.get("observation_ids"):
            if (
                not groups
                or dist(states[groups[-1][-1]]["position"], p["position"]) > 5
            ):
                groups.append([])
            groups[-1].append(i)
    for n, group in enumerate(groups):
        pos = states[group[0]]["position"]
        if any(dist(states[i]["position"], pos) > 1.8 for i in group):
            continue
        near = ([groups[n - 1][-1]] if n else []) + (
            [groups[n + 1][0]] if n + 1 < len(groups) else []
        )
        if not near or min(dist(pos, states[i]["position"]) for i in near) < 8:
            continue
        a, b = group[0], group[-1]
        roots = {oid for i in group for oid in states[i]["observation_ids"]}
        while a and roots.intersection(states[a - 1].get("support_ids", ())):
            a -= 1
        while b + 1 < len(states) and roots.intersection(
            states[b + 1].get("support_ids", ())
        ):
            b += 1
        if not 800 <= scene.times[b] - scene.times[a] <= 26000:
            continue
        if any(
            len(states[i]["observation_ids"]) != 1
            or states[i].get("method")
            not in (
                "v2_track_assignment",
                "native_portrait_evidence",
                "v2_visible_team_group",
            )
            for i in group
        ):
            continue
        if any(
            scene.dets[oid][0] != scene.times[i]
            for i in group
            for oid in states[i]["observation_ids"]
            if oid in scene.dets
        ):
            continue
        native = roots.intersection(scene.dets)
        if not native or any(
            scene.owners[oid] != [uid] or not _allowed(scene, uid, oid)
            for oid in native
        ):
            continue
        ds = [scene.dets[oid][1] for oid in native]
        if any(
            not _ordinary(d)
            or dist(d["center_plot"], pos) > 2
            or not 0 < d.get("detector_score", 0) <= 1
            for d in ds
        ):
            continue
        # Split first, then retain only the evidence of each live segment.
        start = None
        for i in range(a, b + 2):
            valid = (
                i <= b
                and states[i].get("life_state") == "alive"
                and states[i].get("position")
                and valid_minimap_frame(scene.frames[i])
                and valid_minimap_frame(scene.raw["frames"][i])
            )
            if start is not None and (not valid or states[i].get("break_before")):
                retired = {
                    oid
                    for j in range(start, i)
                    for oid in states[j].get("observation_ids", ())
                }
                boxes = [
                    scene.dets[oid][1]
                    for j in range(start, i)
                    for oid in states[j].get("observation_ids", ())
                    if oid in native
                ]
                if boxes and scene.times[i - 1] - scene.times[start] >= 800:
                    yield start, i - 1, retired, near, boxes[0]["center_plot"], boxes
                start = None
            if start is None and valid:
                start = i


def _flanks(s, u, a, b, near):
    """Check the player independently on each available flank."""
    for j in near:
        edge = a if j < a else b
        if abs(j - edge) != 1:
            # A missing interval may separate the suspect window from the
            # next portrait. Leave the missing cells untouched.
            if abs(s.times[j] - s.times[edge]) > 2500 or any(
                s.player(s.times[i], u).get("position")
                for i in range(min(j, edge) + 1, max(j, edge))
            ):
                continue
        side = -1 if j < a else 1
        xy = s.player(s.times[j], u)["position"]
        ids = []
        for i in range(j, -1 if side < 0 else len(s.times), side):
            t = s.times[i]
            if abs(t - s.times[j]) > 2400:
                break
            if (
                t in s.obs
                and _root(s, t, u)
                and dist(s.player(t, u)["position"], xy) < 6
            ):
                ids.append(s.player(t, u)["observation_ids"][0])
            if len(ids) >= 3:
                if s.continuous(
                    s.times[min(i, edge) : max(i, edge) + 1],
                    u,
                    allow_tracker_break=True,
                ):
                    yield j, xy, ids
                break


def _reject(s, u, roots, pos, ds, surface):
    """Demand both a geometric contradiction and weak independent support."""
    strong = [
        d
        for d in ds
        if d["detector_score"] >= 0.72
        and _score(d, u) >= 0.75
        and d.get("visual_team_uid") == s.teams[u]
    ]
    if strong:
        return True
    if median(d["detector_score"] for d in ds) < 0.5:
        return False
    if max(_score(d, u) for d in ds) < 0.2 and len(ds) >= 8:
        return False
    if surface.distance_at(pos) >= 1 or all(
        d.get("visual_team_uid") != s.teams[u] for d in ds
    ):
        return False
    # Require recurring false hits while a distant, unshared portrait is visible.
    away = [
        t
        for t in s.ot
        if _root(s, t, u)
        and dist(s.player(t, u)["position"], pos) > 10
        and any(
            d["detection_id"] not in roots
            and _ordinary(d)
            and dist(d["center_plot"], pos) < 0.85
            for d in s.obs[t]["detections"]
        )
    ]
    return not (len(away) >= 4 and away[-1] - away[0] >= 400)


def _group(paths):
    pairs = []
    for x, y in combinations(paths, 2):
        distances = [dist(p[0], q[0]) for p, q in zip(paths[x], paths[y], strict=True)]
        if (
            max(distances) < 6
            and median(distances) < 4
            and min(dist(paths[v][0][0], paths[v][-1][0]) for v in (x, y)) > 5
        ):
            pairs.append((x, y))
    return list(pairs[0]) if len(pairs) == 1 else []


def _converging(s, surface, u, times, ticks, roots, paths):
    """Two measured paths close on a third, partially occluded teammate."""
    pairs = []
    for x, y in combinations(paths, 2):
        distances = [dist(p[0], q[0]) for p, q in zip(paths[x], paths[y], strict=True)]
        if not (
            max(distances) < 20
            and distances[0] > 10
            and median(distances) < 6
            and distances[-1] < 7
        ):
            continue
        if min(dist(paths[v][0][0], paths[v][-1][0]) for v in (x, y)) < 5:
            continue
        pairs.append((x, y))
    if len(pairs) != 1:
        return
    x, y = pairs[0]
    middle = [
        ([0.5 * (a + b) for a, b in zip(p[0], q[0])], p[1] + q[1])
        for p, q in zip(paths[x], paths[y], strict=True)
    ]
    for peer in s.teams:
        if peer in (u, x, y) or s.teams[peer] != s.teams[u]:
            continue
        hits = []
        for t in ticks:
            c = _center(s, surface, u, t, peer, roots, False)
            i = s.index[t] - s.index[times[0]]
            if (
                c
                and s.continuous([t], peer)
                and dist(c[0], middle[i][0]) < 4
                and c[1] not in middle[i][1]
            ):
                hits.append(c[1])
        if len(hits) >= 0.4 * len(ticks):
            return middle, [x, y, peer], hits


def _crowd(s, surface, u, times, ticks, roots):
    """A compact moving group may remain visible as individual detections merge."""
    peers = [v for v in s.teams if v != u and s.teams[v] == s.teams[u]]
    rows = []
    for t in ticks:
        ds = {
            c[1]: c[0]
            for v in peers
            if s.continuous([t], v)
            and (c := _center(s, surface, u, t, v, roots, False))
        }
        if len(ds) < 2:
            continue
        clusters = {
            frozenset(oid for oid, xy in ds.items() if dist(xy, x) <= 8)
            for x in ds.values()
        }
        best = max(map(len, clusters))
        tied = [group for group in clusters if len(group) == best]
        if len(tied) != 1:
            continue
        cluster = sorted(tied[0])
        if len(cluster) < 2 or len(cluster) < 0.66 * len(ds):
            continue
        point = [median(ds[o][i] for o in cluster) for i in (0, 1)]
        rows.append((t, point, cluster, len(cluster)))
    if len(rows) < 0.8 * len(ticks) or sum(r[3] >= 3 for r in rows) < 0.3 * len(ticks):
        return
    path = _knots(rows)
    pts = [r[0] for r in path]
    if len(pts) < 10 or pts[0] - times[0] > 450 or times[-1] - pts[-1] > 450:
        return
    for left, right in pairwise(path):
        gap = right[0] - left[0]
        if (
            gap > 1000
            or gap > 450
            and (len(rows) < 0.9 * len(ticks) or dist(left[1], right[1]) > 5)
        ):
            return
    return [_sample(path, pts, min(max(pts[0], t), pts[-1])) for t in times]


def plan_group(s, surface, u, a, b, roots, near, pos, ds):
    """Select one supported path and stage the complete live interval."""
    times = s.times[a : b + 1]
    if not s.continuous(times, u) or _reject(s, u, roots, pos, ds, surface):
        return
    anchors = list(_flanks(s, u, a, b, near))
    span = times[-1] - times[0]
    if not anchors and span > 11000:
        return
    if (
        not anchors
        and median(d["detector_score"] for d in ds) > 0.55
        and surface.distance_at(pos) < 1
    ):
        # Two measured, spatially compatible edges can corroborate a peer
        # even if the obscured player's own portrait votes are intermittent.
        if near != [a - 1, b + 1] or span > 7000:
            return
        for edge in near:
            t = s.times[edge]
            p = s.player(t, u)
            oid = p["observation_ids"][0]
            if (
                not _allowed(s, u, oid)
                or s.dets[oid][0] != t
                or not s.continuous(s.times[a - 1 : b + 2], u, allow_tracker_break=True)
            ):
                return
            d = s.dets[oid][1]
            if (
                not _ordinary(d)
                or d.get("visual_team_uid") != s.teams[u]
                or d.get("detector_score", 0) < 0.55
            ):
                return
            anchors.append((edge, p["position"], [oid]))
    ticks = [t for t in s.ot if times[0] <= t <= times[-1]]
    if len(ticks) < 10:
        return
    paths = {}
    for v in s.teams:
        if v == u or s.teams[v] != s.teams[u]:
            continue
        path = _coverage(s, surface, u, roots, times, ticks, v)
        if path:
            paths[v] = path
    ends = [(0 if i < a else -1, xy) for i, xy, ids in anchors]
    if ends:
        costs = sorted(
            (max(dist(path[e][0], xy) for e, xy in ends), v)
            for v, path in paths.items()
        )
        peers = [v for cost, v in costs if cost <= 6 and cost <= costs[0][0] + 1.5]
    else:
        peers = _group(paths)
    participants = []
    witnesses = []
    delayed = any(abs(j - (a if j < a else b)) != 1 for j, _, _ in anchors)
    if delayed:
        if len(peers) != 1:
            return
        peer = peers[0]
        for j, xy, _ in anchors:
            edge = a if j < a else b
            if abs(j - edge) == 1:
                continue
            span_times = s.times[min(j, edge) : max(j, edge) + 1]
            if not s.continuous(span_times, peer):
                return
            c = _center(s, surface, u, s.times[j], peer, roots, False)
            if (
                not c
                or dist(c[0], xy) > 4
                or dist(paths[peer][0 if j < a else -1][0], xy) > 4
            ):
                return
            witnesses.append(c[1])
    if not peers and not ends and surface.distance_at(pos) >= 1:
        converging = _converging(s, surface, u, times, ticks, roots, paths)
        if converging:
            paths["converging"], participants, witnesses = converging
            peers = ["converging"]
    if not peers:
        crowd = _crowd(s, surface, u, times, ticks, roots)
        if crowd and all(dist(crowd[e][0], xy) < 6 for e, xy in ends):
            paths["crowd"] = crowd
            peers = ["crowd"]
    bracket = False
    if not peers:
        if len(ends) != 2 or dist(ends[0][1], ends[1][1]) > 6 or span > 9000:
            return
        if any(len(ids) < 3 for _, _, ids in anchors):
            return
        bracket = True
    points = []
    for i, t in enumerate(times):
        if bracket:
            f = (t - times[0]) / span
            xy = [x + f * (y - x) for x, y in zip(ends[0][1], ends[1][1])]
            ids = [anchors[0][2][0], anchors[1][2][0]]
        else:
            rows = [paths[v][i] for v in peers]
            if any(dist(p[0], q[0]) > 7 for p, q in combinations(rows, 2)):
                return
            xy = [sum(r[0][axis] for r in rows) / len(rows) for axis in (0, 1)]
            ids = [oid for r in rows for oid in r[1]]
        points.append((t, xy, ids))
    if min(dist(pos, pt) for t, pt, ids in points) < 6:
        return
    for index, side in ((a - 1, 0), (b + 1, -1)):
        if not 0 <= index < len(s.times):
            continue
        edge = s.player(s.times[index], u)
        if not edge.get("position") or s.player(s.times[max(index, a)], u).get(
            "break_before"
        ):
            continue
        if (
            not edge.get("observation_ids")
            or dist(edge["position"], points[side][1]) > 10
        ):
            return
        for t, xy, ids in points:
            w = max(0, 1 - abs(t - s.times[index]) / 1400)
            if w:
                ids.extend(edge["observation_ids"])
                for axis in range(2):
                    xy[axis] += w * (edge["position"][axis] - xy[axis])
    for t, xy, ids in points:
        for d in s.obs.get(t, {}).get("detections", ()):
            if d.get("named_pov_evidence", {}).get("player_uid") == u:
                return
            if (
                d["detection_id"] not in roots
                and _score(d, u) >= 0.7
                and d.get("detector_score", 0) >= 0.6
                and d.get("visual_team_uid") == s.teams[u]
                and surface.distance_at(d["center_plot"]) <= 0.75
                and dist(xy, d["center_plot"]) > 7
            ):
                return
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        points=points,
        start=times[0],
        end=times[-1],
        anchors=[oid for _, _, ids in anchors for oid in ids] + witnesses[::10],
        foreground=participants if peers == ["converging"] else peers,
        bracket=bracket,
        delayed=delayed,
        rejected_roots=sorted(roots),
        radius=10,
    )


def plans(s, surface):
    yield from competing_portraits(s)
    for u in s.teams:
        for window in _windows(s, u):
            plan = plan_group(s, surface, u, *window)
            if plan:
                yield plan


def repair(raw, routes, source, *, surface):
    """Refine a frozen observer route, preserving the original life timeline."""
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(plans(s, surface)), surface=surface)
