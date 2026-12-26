"""Fit an offline, series-separated calibration profile from paired observations."""

from collections import Counter, defaultdict

import numpy as np

from src.team_analysis.minimap import broadcast_projection_version
from src.vod_enrichment.trajectory_clock import _finite

from .spatial_calibration import SCHEMA, _anchors, _compatible, _layout, _fixed, _xy


def training_pairs(raw, route, source, snapshots, *, previous=None):
    """Pair isolated visual detections only with explicit native PTS matches.

    snapshots contains (player_uid, video_ms, rib_ms, reference_xy) tuples.
    Supply actual times and original RIB snapshot positions in broadcast
    coordinates using the independently established clock.
    """
    layout = _layout(raw, route, source)
    if not layout:
        return []
    anchors = _anchors(raw, route, layout, _fixed(raw, route, previous))
    frames = route["frames"]
    times = {f["video_ms"] for f in frames}
    ids = {p["player_uid"] for p in route["roster"]}
    isolated = {
        (a.uid, frames[a.index]["video_ms"]): a.index
        for a in anchors.values()
        if a.clearance >= 1.5
    }
    series, sep, number = source["map_id"].rpartition("-m")
    if not sep or not series or not number.isdigit():
        raise ValueError("Expected a series-qualified map ID")
    rows = []
    seen = set()
    for uid, pts, rib_ms, xy in snapshots:
        if uid not in ids or _finite(pts) not in times or not _xy(xy):
            raise ValueError("Unmatched or invalid training pair")
        key = uid, _finite(rib_ms)
        if key in seen:
            raise ValueError("Repeated snapshot")
        seen.add(key)
        if (uid, pts) not in isolated:
            continue
        f = frames[isolated[uid, pts]]
        p = next(p for p in f["players"] if p["player_uid"] == uid)
        rows.append(
            dict(
                series=series,
                map_name=source["map_name"],
                center_sha256=raw["provenance"]["center_sha256"],
                overview_sha256=source["registration"]["overview_sha256"],
                geometry=layout.geometry(),
                native=layout.native(p["position"]),
                target=xy,
            )
        )
    return rows


def _fit(rows):
    """Robustly regress each axis on native frame units, balancing series."""
    counts = Counter(row["series"] for row in rows)
    base = np.array([1 / counts[row["series"]] for row in rows])
    x = np.array([row["native"] for row in rows])
    y = np.array([row["target"] for row in rows])
    weight = base
    for _ in range(8):
        mean_x = np.average(x, axis=0, weights=weight)
        mean_y = np.average(y, axis=0, weights=weight)
        dx = x - mean_x
        variance = np.average(dx * dx, axis=0, weights=weight)
        if not np.isfinite(variance).all() or np.min(variance) < 0.02**2:
            raise ValueError("Insufficient spatial coverage")
        slope = np.average(dx * (y - mean_y), axis=0, weights=weight) / variance
        residual = np.linalg.norm(mean_y + dx * slope - y, axis=1)
        weight = base / np.maximum(1, residual / 0.25)
    if not np.isfinite(slope).all() or np.min(slope) <= 0:
        raise ValueError("Invalid calibration orientation")
    return (mean_x + (50 - mean_y) / slope).tolist(), (100 / slope).tolist()


def _shared(rows, key):
    values = {r[key] for r in rows}
    if len(values) != 1:
        raise ValueError(f"Expected one {key} per calibration group")
    return values.pop()


def fit_profile(pairs, *, exclude_series=()):
    """Fit only training series. All encodes and rounds of an excluded series stay out."""
    if isinstance(exclude_series, (int, str)):
        exclude_series = (exclude_series,)
    excluded = set(map(str, exclude_series))
    groups = defaultdict(list)
    train = [p for p in pairs if str(p["series"]) not in excluded]
    for row in train:
        groups[row["map_name"]].append(row)
    profile = dict(
        schema=SCHEMA, center_sha256=_shared(train, "center_sha256"), maps={}
    )
    for name, rows in sorted(groups.items()):
        if len(rows) < 100:
            continue
        center, span = _fit(rows)
        if not all(_compatible(center, span, r["geometry"]) for r in rows):
            raise ValueError("Fit separate profiles for incompatible minimap layouts")
        profile["maps"][name] = dict(
            overview_sha256=_shared(rows, "overview_sha256"),
            projection=broadcast_projection_version(name),
            center=center,
            span=span,
            samples=len(rows),
            series=len({r["series"] for r in rows}),
        )
    return profile
