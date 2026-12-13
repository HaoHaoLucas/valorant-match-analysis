"""One-sided observer estimates when a false anchor outlives the last fix."""

from itertools import pairwise
from math import dist
from .trajectory_edge_sites import reaches_surface
from .trajectory_observer_index import _allowed
from .trajectory_opening_paths import _corroborated, _sample, _trace
from .trajectory_team_paths import valid_point
from .trajectory_v2 import SPEED


def unsupported_island(scene, island, diameter, surface):
    """Require a short burst of weak, uncoloured hits well outside the map."""
    if island.after is None or not 2 <= len(island.roots) <= 4:
        return False
    first = scene.dets[island.roots[0]][0]
    last = scene.dets[island.roots[-1]][0]
    if last - first > 250 or island.after - last > 5000:
        return False
    for oid in island.roots:
        _, d = scene.dets[oid]
        if (
            d.get("visual_team_uid") is not None
            or not 0 < d.get("detector_score", 1) < 0.50
            or d.get("visual_identity_scores", {}).get(island.uid, 1) >= 0.70
            or surface.distance_at(d["center_plot"]) < 2 * diameter
        ):
            return False
    return True


def _local_badges(scene, uid, times, surface, diameter, rec):
    """Retain the HUD identity. An impossible, detached marker run cannot locate it.

    A single outlier, disputed owner, reachable run, or nearby measured player
    makes the entire hypothesis inconclusive. Never rewrite the raw observations.
    """
    badges = {}
    outside = []
    owners = set()
    seen = set()
    for t, d in sorted(scene.spk.items()):
        if not times[0] <= t < times[-1]:
            continue
        who = d.get("player_uid")
        ids = d.get("evidence_ids")
        pos = d.get("center")
        if (
            who == uid
            or scene.teams.get(who) != scene.teams[uid]
            or d.get("method") != "named_hud_and_minimap_spike"
            or t != d.get("video_ms")
            or t not in scene.index
            or not valid_point(pos)
            or d.get("hud_badge_score", 0) < 0.63
            or not ids
            or seen.intersection(ids)
            or not 0 < d.get("radius_percent", 0) <= 8
        ):
            return None
        owners.add(who)
        seen.update(ids)
        if surface.distance_at(pos) <= 1.5:
            badges[t] = d
            continue
        carrier = scene.player(t, who)
        if (
            carrier.get("life_state") != "alive"
            or not valid_point(carrier.get("position"))
            or dist(carrier["position"], pos) <= 2 * diameter
            or any(
                p.get("observation_ids")
                and valid_point(p.get("position"))
                and dist(p["position"], pos) <= diameter * 1.5
                for p in scene.tm[scene.nearby(t)]["players"]
            )
        ):
            return None
        outside.append((t, pos))
    if len(owners) != 1 or len(badges) < 8:
        return None
    if outside:
        a, x = outside[0]
        b, y = outside[-1]
        if (
            len(outside) < 3
            or b - a < 250
            or any(a < t < b for t in badges)
            or max(t - s for (s, _), (t, _) in pairwise(outside)) > 500
            or dist(x, y) <= SPEED * (b - a) + 2 * diameter
        ):
            return None
    rec.update(carrier_uid=next(iter(owners)), detached_badges=[t for t, _ in outside])
    return dict(spike_carrier_samples=badges)


def cohort_path(scene, uid, a, b, surface, diameter, rec):
    """Trace back a compact, continuously visible group from a reacquired teammate."""
    start, stop = scene.times[a], scene.times[b + 1]
    ts = [t for t in scene.ot if start <= t < stop]
    anchor = scene.player(stop, uid)
    path = _trace(
        [scene.obs[t] for t in ts],
        stop,
        anchor,
        scene.teams,
        uid,
        surface,
        scene.frames,
        scene.index,
    )
    pts = [row[0] for row in path]
    n = len(path) - 1
    if (
        n < 10
        or n < 0.9 * len(ts)
        or pts[0] != start
        or any(t - s > 200 for s, t in pairwise(pts))
        or sum(row[-1] >= 2 for row in path[:-1]) < 0.85 * n
        or any(
            not _allowed(scene, uid, oid)
            or any(scene.teams[v] != scene.teams[uid] for v in scene.owners[oid])
            for _, _, ids, _ in path
            for oid in ids
        )
    ):
        return []
    raw = _local_badges(scene, uid, pts, surface, diameter, rec)
    if not raw or not _corroborated(
        raw, scene.frames, scene.index, path, pts, scene.teams, uid, False, rec
    ):
        return []
    carrier = rec["carrier_uid"]
    if rec["direct"].get(carrier, 0) < 0.15 * n or not any(
        v != carrier and count >= 0.90 * n for v, count in rec["direct"].items()
    ):
        return []
    points = []
    for t in scene.times[a : b + 1]:
        xy, ids = _sample(path, pts, t)
        if not reaches_surface(xy, surface):
            return []
        if t in scene.obs and any(
            valid_point(d.get("center_plot"))
            and d.get("visual_team_uid") == scene.teams[uid]
            and d.get("detector_score", 0) >= 0.60
            and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.7
            and dist(xy, d["center_plot"]) > diameter
            for d in scene.obs[t]["detections"]
        ):
            return []
        points.append((t, xy, ids))
    rec.update(hits=n, ticks=len(ts))
    return points
