"""Review-only, bounded corrections on registered two-dimensional map artwork."""

from itertools import pairwise
from math import dist, floor, ceil
import numpy as np
from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent
from .mirrored_brackets import _continuous, _observed

_SPEED = 0.008


def _clear(surface, a, b):
    """Visit each cell crossed, including short clips and diagonal corner cuts."""
    times = {0.0, 1.0}
    for u, v in zip(a, b):
        x, y = u * surface.scale, v * surface.scale
        lo, hi = sorted((x, y))
        for i in range(floor(lo + 0.5), ceil(hi - 0.5)):
            times.add((i + 0.5 - x) / (y - x))
    times = sorted(times)
    samples = [0.0, *((x + y) / 2 for x, y in pairwise(times)), 1.0]
    prev = None
    for t in samples:
        x, y = surface.cell([u + t * (v - u) for u, v in zip(a, b)])
        if not surface.walk[y, x]:
            return False
        if prev and x != prev[0] and y != prev[1]:
            if not (surface.walk[y, prev[0]] and surface.walk[prev[1], x]):
                return False
        prev = (x, y)
    return True


def _bad(surface, times, xy):
    return [
        i
        for i, (a, b) in enumerate(pairwise(xy))
        if dist(a, b) > _SPEED * (times[i + 1] - times[i]) + 1e-8
        or not _clear(surface, a, b)
    ]


def _repair(surface, times, xy):
    blocked = _bad(surface, times, xy)
    if not blocked:
        return xy, 0
    # Repair disconnected conflicts independently to preserve safe interior spans.
    trial = xy
    groups = [[blocked[0]]]
    for index in blocked[1:]:
        if index > groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(index)
    for group in groups:
        trial = _local(surface, times, trial, group)
        if not trial:
            return
    if not _bad(surface, times, trial) and all(
        dist(a, b) <= 2 for a, b in zip(xy, trial)
    ):
        return trial, len(blocked)


def _local(surface, times, xy, blocked):
    # Hold both observed anchors fixed and expand only around the violation.
    first, last = blocked[0], blocked[-1] + 1
    if times[last] - times[first] > 2500:
        return
    for pad in range(0, 2001, 125):
        lo = max(0, int(np.searchsorted(times, times[first] - pad, "right")) - 1)
        hi = min(len(times) - 1, int(np.searchsorted(times, times[last] + pad)))
        a, b = xy[lo], xy[hi]
        duration = times[hi] - times[lo]
        if dist(a, b) > _SPEED * duration + 1e-8:
            continue
        if _clear(surface, a, b):
            path, arc = np.asarray([a, b]), np.array([0.0, 1.0])
        else:
            bridge = surface.bridge(a, b, duration, _SPEED)
            if bridge is None:
                continue
            path, arc = bridge
        fraction = (np.asarray(times[lo + 1 : hi]) - times[lo]) / duration
        replacement = np.column_stack(
            [np.interp(fraction * arc[-1], arc, z) for z in path.T]
        ).tolist()
        if any(dist(old, new) > 2 for old, new in zip(xy[lo + 1 : hi], replacement)):
            continue
        trial = xy[: lo + 1] + replacement + xy[hi:]
        if not _bad(surface, times[lo : hi + 1], trial[lo : hi + 1]):
            return trial


def physical_proposals(route, source, proposals):
    """Accept dense native-time proposals, or abstain on unverified geometry."""
    if not proposals:
        return []
    if source["map_id"] != route["map_uid"]:
        raise ValueError("Mismatched map")
    media = route.get("provenance", {}).get("upstream", {}).get("media_sha256")
    if media and source.get("media_sha256") != media:
        raise ValueError("Mismatched video")
    if not source.get("map_name") or source["map_name"].casefold() == "bind":
        return []
    frames = route["frames"]
    agents = {p["player_uid"]: p.get("agent") for p in route["roster"]}
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    indices = {f["video_ms"]: i for i, f in enumerate(frames)}
    if (
        len(indices) != len(frames)
        or any(a >= b for a, b in pairwise(indices))
        or any(f["round_uid"] != frames[0]["round_uid"] for f in frames)
        or any(
            r.keys() != agents.keys() or len(r) != len(f["players"])
            for r, f in zip(rows, frames)
        )
    ):
        raise ValueError("Inconsistent route grid")
    surface = load(source, frames)
    if surface is None:
        return []
    output = []
    for plan in proposals:
        uid = plan["player_uid"]
        a, c = indices.get(plan["start_ms"]), indices.get(plan["end_ms"])
        if (
            not agents.get(uid)
            or teleport_agent(agents[uid])
            or a is None
            or c is None
            or c <= a + 1
            or any(rows[i][uid].get("verified_displacement") for i in range(a, c + 1))
            or not _continuous(frames, rows, [uid], a, c)
            or not all(_observed(rows[i][uid]) for i in (a, c))
        ):
            continue
        points = plan["points"]
        times = [f["video_ms"] for f in frames[a : c + 1] if valid_minimap_frame(f)]
        if not points or [p["video_ms"] for p in points] != times[1:-1]:
            continue
        xy = [
            rows[a][uid]["position"],
            *[p["position"] for p in points],
            rows[c][uid]["position"],
        ]
        if not all(map(valid_point, xy)):
            continue
        result = _repair(surface, times, xy)
        if not result:
            continue
        path, bad = result
        shifts = [dist(old, new) for old, new in zip(xy, path)]
        evidence = dict(
            changed_points=sum(s > 1e-8 for s in shifts),
            max_shift=max(shifts),
            invalid_edges_before=bad,
            invalid_edges_after=0,
        )
        output.append(
            dict(
                plan,
                points=[dict(p, position=q) for p, q in zip(points, path[1:-1])],
                physical_evidence=evidence,
            )
        )
    return output
