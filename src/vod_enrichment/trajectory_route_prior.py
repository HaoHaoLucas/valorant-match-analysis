"""Condition a long video gap on aggregate movement shapes from disjoint series."""

from __future__ import annotations

import json
import math
import re

import numpy as np

from src.team_analysis.minimap import broadcast_projection_version
from . import trajectory_route_motion_curve as motion
from .trajectory_reconstruction import sha


DURATIONS = range(4, 11)
FRACTIONS = np.linspace(0.0, 1.0, 9)
_MAP_ID = re.compile(r"[1-9][0-9]*-m[1-9][0-9]*")


class RoutePrior:
    def __init__(self, path, map_name, target_map_id):
        if not _MAP_ID.fullmatch(target_map_id):
            raise ValueError(
                "The target replay series must be known to exclude training overlap"
            )
        with np.load(path, allow_pickle=False) as model:
            meta = json.loads(str(model["metadata"]))
            sources = meta["sources"]
            series = {s["series_id"] for s in sources}
            if (
                meta["version"] != 1
                or meta["map_name"] != map_name
                or len(series) != len(sources)
                or len(series) < 3
                or any(
                    not _MAP_ID.fullmatch(s["map_id"])
                    or s["map_id"].split("-m")[0] != s["series_id"]
                    for s in sources
                )
                or target_map_id.split("-m")[0] in series
            ):
                raise ValueError(
                    "Route prior must use the registered map and disjoint training series"
                )
            if map_name in ("bind", "summit") and meta.get("projection") != broadcast_projection_version(map_name):
                raise ValueError(f"Rebuild the {map_name.title()} route prior in broadcast artwork coordinates")
            self.bins = {}
            for sec in DURATIONS:
                v = model[f"seconds_{sec}"]
                if (
                    v.ndim != 2
                    or v.shape[1] != 20
                    or not np.isfinite(v).all()
                    or np.any((v[:, :4] < 0) | (v[:, :4] > 100))
                    or np.any(v[:, 18] < 0)
                    or np.any(v[:, 19] != np.floor(v[:, 19]))
                    or np.any((v[:, 19] < 3) | (v[:, 19] > len(series)))
                ):
                    raise ValueError("Invalid aggregate route statistics")
                self.bins[sec] = v
        self.provenance = dict(
            sha256=sha(path),
            map_name=map_name,
            training_maps=[s["map_id"] for s in sources],
        )

    def shape(self, base, phase, duration, surface=None):
        if not 4000 <= duration <= 10500:
            return None
        v = self.bins[round(duration / 1000)]
        if not len(v):
            return None
        base = np.asarray(base, dtype=float)
        phase = np.asarray(phase, dtype=float)
        start, end = base[0], base[-1]
        distance2 = np.sum((v[:, :4] - np.r_[start, end]) ** 2, axis=1)
        ix = np.argsort(distance2)[:12]
        ix = ix[distance2[ix] <= 64]
        if not len(ix):
            return None
        # Weight nearby origin/destination pairs. Variance includes different
        # routes within each training series as well as variation across series.
        w = np.exp(-distance2[ix] / 12.5)
        w /= w.sum()
        delta = np.average(v[ix, 4:18], axis=0, weights=w).reshape(7, 2)
        signal = float(np.mean(delta**2))
        second = float(np.average(v[ix, 18], weights=w))
        confidence = float(
            np.exp(-distance2[ix[0]] / 32) * signal / max(second + 0.02, signal + 0.02)
        )
        u = np.unique(np.r_[phase, FRACTIONS])
        old = np.column_stack([np.interp(u, phase, base[:, k]) for k in (0, 1)])
        target = start + (end - start) * FRACTIONS[:, None]
        target[1:-1] += delta
        predicted = np.column_stack(
            [np.interp(u, FRACTIONS, target[:, k]) for k in (0, 1)]
        )
        candidate = old + confidence * (predicted - old)
        candidate[0], candidate[-1] = start, end
        if np.linalg.norm(candidate - old, axis=1).max() < 0.10 or not _feasible(
            candidate, old, u, duration, surface
        ):
            return None
        return (
            candidate,
            u,
            dict(
                weight=confidence,
                nearest_bin_distance=math.sqrt(distance2[ix[0]]),
                bins=len(ix),
                minimum_series=int(v[ix, 19].min()),
            ),
        )


def _feasible(points, baseline, phase, duration, surface):
    if np.any((points < 0) | (points > 100)):
        return False
    delta = np.diff(points, axis=0)
    if np.any(
        np.linalg.norm(delta, axis=1) > motion.SPEED * duration * np.diff(phase) + 1e-7
    ):
        return False
    if surface is not None:
        for i, dxy in enumerate(delta):
            count = max(1, math.ceil(np.linalg.norm(dxy) * 2))
            for u in np.linspace(0.0, 1.0, count + 1):
                xy = points[i] + u * dxy
                prior = baseline[i] + u * (baseline[i + 1] - baseline[i])
                if surface.distance_at(xy) > max(0.75, surface.distance_at(prior)):
                    return False
    return True


def apply(routes, prior, surface):
    records = []
    frames = routes["frames"]
    times = np.array([f["video_ms"] for f in frames], dtype=float)
    columns = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for state in f["players"]:
            columns[state["player_uid"]].append(state)
    for uid, states in columns.items():
        for start, stop in motion._segments(frames, states):
            anchors = [i for i in range(start, stop) if motion._measured(states[i])]
            for a, b in zip(anchors, anchors[1:]):
                duration = times[b] - times[a]
                if not 4000 <= duration <= 10500 or b <= a + 1:
                    continue
                interior = states[a + 1 : b]
                if any(
                    s.get("method")
                    not in ("long_gap_visual_prior", "nearby_teammate_motion_prior")
                    or s["position_source"] not in ("prior_only", "extrapolated")
                    for s in interior
                ):
                    continue
                positions = np.array([p["position"] for p in states[a : b + 1]])
                phase = (times[a : b + 1] - times[a]) / duration
                shape = prior.shape(positions, phase, duration, surface)
                if shape is None:
                    continue
                points, u, info = shape
                pts = np.column_stack(
                    [np.interp(phase[1:-1], u, points[:, k]) for k in (0, 1)]
                )
                index = len(records)
                records.append(
                    dict(player_uid=uid, start_ms=times[a], end_ms=times[b], **info)
                )
                for p, xy in zip(interior, pts):
                    shift = math.dist(xy, p["position"])
                    p.update(
                        position=xy.tolist(),
                        base_method=p["method"],
                        method="historical_route_prior",
                        route_prior_index=index,
                    )
                    uncertainty = p.get("uncertainty")
                    if uncertainty is not None:
                        radius = min(100.0, uncertainty["radius_percent"] + shift)
                        p["uncertainty"] = dict(
                            uncertainty,
                            radius_percent=radius,
                            full_map=radius == 100.0,
                            basis="historical_route_prior",
                        )
    return records
