"""Check short, isolated identities before they support long interpolations."""

from bisect import bisect_left, bisect_right
from collections import Counter
from math import dist

from .trajectory_team_paths import (
    nodes,
    solve,
    path_is_unique,
    valid_point,
    carrier_conflict,
)
from .trajectory_portrait_marks import plan_marks, assess_marks, read_mark_crops
from .media_digest import media_sha256


def _measured(scene, uid):
    for t in scene.ot:
        p = scene.player(t, uid)
        ids = p.get("observation_ids", ())
        if (
            len(ids) == 1
            and ids[0] in scene.dets
            and scene.dets[ids[0]][0] == t
            and valid_point(p.get("position"))
            and p.get("position_source") in ("observed", "tracked", "group_shared")
        ):
            yield t, p["position"], ids[0]


def isolated_tracks(scene, diameter):
    """Select a whole island of observations, never a hand-picked bad frame."""
    for uid in scene.slots:
        measured = list(_measured(scene, uid))
        start = 0
        for i, (t, xy, _) in enumerate(measured):
            if i + 1 < len(measured):
                nt, pt, _ = measured[i + 1]
                if nt - t <= 220 and dist(xy, pt) <= 0.75 * diameter:
                    continue
            first = start
            start = i + 1
            if i - first < 2 or not 120 <= t - measured[first][0] <= 2400:
                continue
            before = measured[first - 1] if first else None
            after = measured[i + 1] if i + 1 < len(measured) else None
            if not after:
                continue
            span = after[0] - (before[0] if before else scene.times[0])
            if not 1800 <= span <= 20000:
                continue
            # An ordinary short identity track, surrounded by plausible
            # measurements, does not justify going back to the video.
            if dist(xy, after[1]) < 2.5 * diameter and (
                not before or dist(measured[first][1], before[1]) < 2.5 * diameter
            ):
                continue
            run = measured[first : i + 1]
            if not before and (first or run[0][0] != scene.times[0] or span > 5000):
                continue
            if any(
                scene.player(s, uid).get("position_source") == "group_shared"
                or scene.owners[oid] != [uid]
                for s, _, oid in run
            ):
                continue
            yield uid, before, run, after


def _anchor(point):
    t, xy, oid = point
    return t, [(xy, oid, None, False)]


def _tick_range(scene, left, right):
    return scene.ot[bisect_left(scene.ot, left) : bisect_right(scene.ot, right)]


def _search(scene, uid, before, after, removed, diameter, surface, rec):
    start = before[0] if before else scene.times[0]
    end = after[0]
    times = scene.times[scene.index[start] : scene.index[end] + 1]
    ticks = _tick_range(scene, start, end)
    if (
        not ticks
        or ticks[0] != start
        or ticks[-1] != end
        or len({scene.obs[t].get("segment_id") for t in ticks}) != 1
        or any(
            not scene.obs[t].get("view_valid") or scene.obs[t].get("cut") for t in ticks
        )
        or not scene.continuous(
            times, uid, allow_tracker_break=True, opening=before is None
        )
    ):
        rec["status"] = "boundary"
        return []
    team = scene.teams[uid]

    def available(t):
        return [
            v
            for v in nodes(scene.obs[t], scene.tm[t], team, scene.teams, uid)
            if v[1] not in removed and surface.distance_at(v[0]) <= 1.5
        ]

    layers = [(t, available(t)) for t in ticks[1:-1]]
    if before:
        layers = [_anchor(before), *layers, _anchor(after)]
    else:
        starts = [
            v
            for v in available(start)
            if not v[2]
            and all(
                scene.player(start, other).get("position_source") == "group_shared"
                and scene.teams[other] == team
                for other in scene.owners[v[1]]
            )
        ]
        if not starts or any(
            dist(a[0], b[0]) > diameter for a in starts for b in starts
        ):
            rec["status"] = "ambiguous_opening"
            return []
        layers = [(start, starts), *layers, _anchor(after)]
    path = solve(layers)
    if (
        not path
        or len(path) < 0.88 * len(layers)
        or not path_is_unique(
            layers, path, diameter, uid, scene.obs, scene.teams, ticks, rec
        )
    ):
        rec.setdefault("status", "no_supported_path")
        return []
    # Teammates are spatial context only. Low-quality spare boxes do not
    # count as independent support, even if they form a smooth path.
    free = [
        scene.dets[oid][1]
        for _, _, oid, _, _ in path
        if not scene.owners[oid] and scene.dets[oid][1].get("detector_score", 0) >= 0.55
    ]
    clustered = sum(close for _, _, _, _, close in path)
    rec.update(measurements=len(path), unclaimed=len(free), clustered=clustered)
    if (
        len(free) < 0.20 * len(path)
        or clustered < 0.60 * len(path)
        or rec.get("rival_cost_margin") is not None
        and rec["rival_cost_margin"] < 1
    ):
        rec["status"] = "weak_team_path"
        return []
    return path


def _sample(path, times, t):
    """Use actual supporting IDs, including when the detector skipped a tick."""
    i = bisect_left(times, t)
    if times[i] == t:
        return path[i][1], [path[i][2]]
    a, x, aid = path[i - 1][:3]
    b, y, bid = path[i][:3]
    return [v + (w - v) * (t - a) / (b - a) for v, w in zip(x, y)], [aid, bid]


def _points(scene, uid, path, removed, diameter, surface, rec):
    ticks = [row[0] for row in path]
    points = []
    outside = []
    for t in scene.times[scene.index[ticks[0]] : scene.index[ticks[-1]] + 1]:
        p = scene.player(t, uid)
        xy, support = _sample(path, ticks, t)
        if surface.distance_at(xy) > 1.5:
            rec["status"] = "outside_surface"
            return []
        if t in scene.obs and any(
            d["detection_id"] not in removed
            and d.get("visual_team_uid") == scene.teams[uid]
            and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.8
            and d.get("detector_score", 0) >= 0.55
            and valid_point(d.get("center_plot"))
            and dist(d["center_plot"], xy) > diameter
            for d in scene.obs[t]["detections"]
        ):
            outside.append(t)
        if any(
            removed.intersection(p.get(name, ()))
            for name in ("observation_ids", "support_ids")
        ):
            points.append([t, xy, support])
    if len(outside) >= 3 and outside[-1] - outside[0] >= 120:
        rec["status"] = "other_portrait"
        return []
    if not points or scene.index[points[-1][0]] - scene.index[points[0][0]] + 1 != len(
        points
    ):
        rec["status"] = "fragmented_dependencies"
        return []
    if carrier_conflict(
        scene.raw,
        uid,
        [dict(video_ms=t, replacement=dict(position=xy)) for t, xy, _ in points],
    ):
        rec["status"] = "carrier_conflict"
        return []
    return points


def mark_repairs(scene, routes, surface):
    """Require repeated visual counterevidence and a unique supported alternative."""
    if surface is None:
        return [], {"no_surface": 1}
    diameter = (
        scene.raw["avatar_diameter_px"] * 100 / scene.src["registration"]["rect"][2]
    )
    options = list(isolated_tracks(scene, diameter))
    stats = Counter(candidate_islands=len(options))
    requested = {item[2] for _, _, run, _ in options for item in run}
    media = scene.src.get("media_path")
    if not requested or not media:
        return [], dict(stats)
    plan = plan_marks(scene.raw, routes, source=scene.src, wanted=requested)
    if not plan["requests"]:
        return [], dict(stats)
    crops = read_mark_crops(
        media,
        plan,
        verified_media_sha256=media_sha256(media),
        native_size=scene.src.get("native_size"),
    )
    visual = assess_marks(plan, crops)
    matches = {
        (g["player_uid"], frozenset(g["detection_ids"])): g for g in visual["groups"]
    }
    stats.update(requested=len(plan["queries"]), groups=len(matches))
    plans = []
    for uid, before, run, after in options:
        removed = frozenset(item[2] for item in run)
        group = matches.get((uid, removed))
        if not group:
            continue
        rec = {}
        path = _search(scene, uid, before, after, removed, diameter, surface, rec)
        points = path and _points(scene, uid, path, removed, diameter, surface, rec)
        if not points:
            stats[rec["status"]] += 1
            continue
        stats["supported"] += 1
        plans.append(
            dict(
                uid=uid,
                kind=group["kind"],
                visual_mark=True,
                opening=not before,
                start=points[0][0],
                end=points[-1][0],
                radius=diameter,
                rejected_roots=sorted(removed),
                reference_ids=group["reference_ids"],
                anchors=[p[2] for p in (before, after) if p],
                points=points,
                **rec,
            )
        )
    return plans, dict(stats)
