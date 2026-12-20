"""Causal, within-side permutation invariant summaries of RIB positions."""

from __future__ import annotations

import numpy as np

from src.lightgbm.map_geometry import geometry_for
from src.team_analysis.event_regions import definitions
from src.team_analysis.minimap import rib_to_plot

UNIT = {"min": {"x": 0.0, "y": 0.0}, "max": {"x": 1.0, "y": 1.0}}
SIDES = ("atk", "def")
ZONES = ("a", "b", "c", "mid")
SUPPORT_RADIUS = 0.12  # normalized AABB units, not a line-of-sight assertion


def contained(x, y, polygon):
    """Vectorized team_analysis.event_regions.contains, including shared edges."""
    x0, y0 = np.min(polygon, axis=0) - 1e-7
    x1, y1 = np.max(polygon, axis=0) + 1e-7
    keep = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    if not len(keep):
        return keep
    x, y = x[keep], y[keep]
    inside = np.zeros(len(keep), bool)
    edge = np.zeros(len(keep), bool)
    for j, (ax, ay) in enumerate(polygon):
        bx, by = polygon[j - 1]
        cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
        edge |= (
            (abs(cross) < 1e-7)
            & (x >= min(ax, bx) - 1e-7)
            & (x <= max(ax, bx) + 1e-7)
            & (y >= min(ay, by) - 1e-7)
            & (y <= max(ay, by) + 1e-7)
        )
        if by != ay:
            inside ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return keep[inside | edge]


def callouts(name, xy):
    """IDs are local to a map. -1 means unknown and never counts as shared control."""
    points = np.asarray(xy, float).reshape(-1, 2)
    region = np.full(len(points), -1, np.int16)
    zone = np.full(len(points), -1, np.int16)
    config = definitions()["maps"].get(name)
    if config:
        valid = np.flatnonzero(((points >= 0) & (points <= 1)).all(axis=1))
        x, y = rib_to_plot(*points[valid].T, UNIT, name)
        hits = np.zeros(len(valid), np.int16)
        for polygon in config["ambiguous"]:
            hits[contained(x, y, polygon)] += 2
        for i, row in enumerate(config["regions"]):
            indices = contained(x, y, row["polygon"])
            hits[indices] += 1
            region[valid[indices]] = i
            group = row["id"].split("-")[0]
            zone[valid[indices]] = ZONES.index(group) if group in ZONES else len(ZONES)
        unknown = valid[hits != 1]
        region[unknown] = zone[unknown] = -1
    return region.reshape(xy.shape[:-1]), zone.reshape(xy.shape[:-1])


def average(values, axis=-1):
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    return np.divide(
        np.where(valid, values, 0.0).sum(axis=axis), count, out=np.full(count.shape, np.nan), where=count > 0
    )


def formation(xy, hp, loadout, plant):
    """Local mass and nearest support are 2D proxies. Walls and height are unknown."""
    result = {}
    for s, label in enumerate(SIDES):
        own = xy[:, s]
        enemy = xy[:, 1 - s]
        ally_dist = np.linalg.norm(own[:, :, None] - own[:, None], axis=-1)
        enemy_dist = np.linalg.norm(own[:, :, None] - enemy[:, None], axis=-1)
        ii = np.arange(own.shape[1])
        ally_dist[:, ii, ii] = np.nan
        support = (ally_dist <= SUPPORT_RADIUS).sum(axis=-1)
        contacts = (enemy_dist <= SUPPORT_RADIUS).sum(axis=-1)
        valid = np.isfinite(own).all(axis=-1)
        isolated = valid & (support == 0)
        outnumbered = valid & (contacts > support + 1)
        nearest = np.min(np.where(np.isfinite(ally_dist), ally_dist, np.inf), axis=-1)
        result[f"{label}_mean_support_distance"] = average(nearest)
        result[f"{label}_pair_spread"] = average(ally_dist, axis=(1, 2))
        result[f"{label}_isolated"] = isolated.sum(axis=-1)
        result[f"{label}_outnumbered"] = outnumbered.sum(axis=-1)
        result[f"{label}_nearby_enemies"] = (contacts > 0).sum(axis=-1)
        result[f"{label}_exposed_loadout"] = (loadout[:, s] * outnumbered).sum(axis=-1)
        near = np.linalg.norm(own - plant[:, None], axis=-1) <= SUPPORT_RADIUS
        has_plant = np.isfinite(plant).all(axis=-1)
        result[f"{label}_near_plant"] = np.where(has_plant, near.sum(axis=-1), np.nan)
        result[f"{label}_plant_hp"] = np.where(has_plant, (hp[:, s] * near).sum(axis=-1), np.nan)
    return result


def region_features(name, xy, loadout):
    ids, zone = callouts(name, xy)
    result = {}
    for s, label in enumerate(SIDES):
        own, enemy = ids[:, s], ids[:, 1 - s]
        known = own >= 0
        ally_count = (own[:, :, None] == own[:, None]).sum(axis=-1)
        rival_count = (own[:, :, None] == enemy[:, None]).sum(axis=-1)
        # Count each occupied callout once, regardless of slot ordering.
        mass = np.where(known, 1.0 / ally_count, 0.0)
        result[f"{label}_occupied_regions"] = np.rint(mass.sum(axis=-1))
        result[f"{label}_region_unknown"] = (np.isfinite(xy[:, s, :, 0]) & ~known).sum(axis=-1)
        result[f"{label}_largest_group"] = np.where(known, ally_count, 0).max(axis=-1)
        result[f"{label}_region_advantage"] = np.rint(
            (mass * (ally_count > rival_count) * (rival_count > 0)).sum(axis=-1)
        )
        result[f"{label}_contested_loadout"] = (loadout[:, s] * known * (rival_count > 0)).sum(axis=-1)
        for j, group in enumerate(ZONES):
            here = zone[:, s] == j
            result[f"{label}_{group}_players"] = here.sum(axis=-1)
            result[f"{label}_{group}_loadout"] = (loadout[:, s] * here).sum(axis=-1)
    return result


def approach(name, xy, round_num, times):
    """Move towards the same plant site over five seconds. Ignore gaps and round boundaries."""
    geom = geometry_for(name, spatial_v5=True)
    sites = np.asarray([geom.norm_pair(p) for p in geom.sites], float)
    result = {}
    for s, label in enumerate(SIDES):
        shape = xy[:, s].shape[:-1]
        movement = np.full(shape, np.nan)
        pressure = np.full(len(xy), np.nan)
        if sites.size:
            dist = np.linalg.norm(xy[:, s, :, None, :] - sites, axis=-1)
            nearest = np.argmin(dist, axis=2)
            pressure = (np.min(dist, axis=2) <= SUPPORT_RADIUS).sum(axis=-1)
            if len(xy) > 5:
                compatible = (round_num[5:] == round_num[:-5]) & np.isclose(
                    times[5:] - times[:-5], 5000, rtol=0, atol=1e-5
                )
                valid = np.isfinite(dist[..., 0])
                continuous = np.logical_and.reduce([valid[k : len(xy) - 5 + k] for k in range(6)])
                delta = np.take_along_axis(dist[:-5] - dist[5:], nearest[5:, :, None], axis=2)[..., 0]
                movement[5:] = np.where(compatible[:, None] & continuous, delta, np.nan)
        result[f"{label}_site_approach"] = average(movement)
        result[f"{label}_advancing"] = (movement > 0.03).sum(axis=1)
        result[f"{label}_near_site"] = pressure
    return result
