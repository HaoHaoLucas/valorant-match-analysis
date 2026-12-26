"""Train optional visual residuals on the same isolated native pairs as geometry."""

from collections import Counter, defaultdict

import numpy as np

from . import spatial_calibration as spatial
from . import spatial_calibration_fit as geometry
from . import visual_calibration_model as visual


def training_pairs(raw, route, source, snapshots, *, previous=None):
    """Attach the roster agent and detector score to each isolated training pair."""
    snapshots = list(snapshots)
    pairs = geometry.training_pairs(raw, route, source, snapshots, previous=previous)
    if not pairs:
        return []
    layout = spatial._layout(raw, route, source)
    anchors = spatial._anchors(raw, route, layout, spatial._fixed(raw, route, previous))
    scores = {
        (a.uid, tick["video_ms"]): d["detector_score"]
        for tick in raw["observations"]
        for d in tick["detections"]
        if (a := anchors.get(d["detection_id"])) and a.clearance >= 1.5
    }
    agents = {p["player_uid"]: p["agent"] for p in route["roster"]}
    selected = ((u, t) for u, t, _, _ in snapshots if (u, t) in scores)
    for row, key in zip(pairs, selected, strict=True):
        row.update(agent=agents[key[0]], detector_score=scores[key])
    return pairs


def _classes(rows):
    groups = defaultdict(list)
    for row in rows:
        name = row["agent"]
        score = row["detector_score"]
        if (
            not isinstance(name, str)
            or not name
            or not spatial._number(score)
            or not 0.5 <= score <= 1
        ):
            raise ValueError("Invalid visual observation")
        groups[name].append(row)
    names = sorted(
        name
        for name, group in groups.items()
        if len(group) >= 100
        and len({r["series"] for r in group}) >= 3
        and len({r["map_name"] for r in group}) >= 2
    )
    if not names:
        raise ValueError("Insufficient cross-series visual support")
    return names


def _fit(rows, maps, names):
    native = np.array([r["native"] for r in rows])
    centers = np.array([maps[r["map_name"]]["center"] for r in rows])
    spans = np.array([maps[r["map_name"]]["span"] for r in rows])
    target = np.array([r["target"] for r in rows]) - (
        50 + 100 * (native - centers) / spans
    )
    origin = np.array([r["geometry"][0] for r in rows])
    width = np.array([r["geometry"][1] for r in rows])
    crop = (native - origin) / width[:, None] + 0.5
    design = visual.features(
        names, [r["agent"] for r in rows], crop, [r["detector_score"] for r in rows]
    )
    counts = Counter(r["series"] for r in rows)
    base = np.array([1 / counts[r["series"]] for r in rows])
    base /= base.mean()
    weights = base
    ridge = 100 * np.eye(design.shape[1])
    for _ in range(5):
        left = design.T * weights
        coef = np.linalg.solve(ridge + left @ design, left @ target)
        residual = np.linalg.norm(design @ coef - target, axis=1)
        weights = base / np.maximum(1, residual / 0.25)
    return coef.tolist()


def fit_profile(pairs, *, exclude_series=()):
    """Exclude entire series before selecting classes or fitting either model."""
    if isinstance(exclude_series, (int, str)):
        exclude_series = (exclude_series,)
    excluded = set(map(str, exclude_series))
    train = [r for r in pairs if str(r["series"]) not in excluded]
    profile = geometry.fit_profile(train)
    rows = [r for r in train if r["map_name"] in profile["maps"]]
    names = _classes(rows)
    profile["visual"] = dict(
        schema=visual.SCHEMA,
        spatial_digest=visual.spatial_digest(profile),
        image_size=visual.detector_options()["imgsz"],
        agents=names,
        weights=_fit(rows, profile["maps"], names),
        samples=len(rows),
        series=len({r["series"] for r in rows}),
    )
    visual.parameters(profile)
    return profile
