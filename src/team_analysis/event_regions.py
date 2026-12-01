"""Versioned 2D callout polygons in the rib.gg minimap overview frame.

Each map partitions playable rooms, lanes, sites, and spawns into pairwise
disjoint official/community callout polygons. Out-of-bounds, uncovered,
overlapping, or height-ambiguous coordinates remain unknown.
"""
from functools import lru_cache
from pathlib import Path
import json
import math
from .minimap import rib_to_plot

UNKNOWN = "unknown"

@lru_cache(maxsize=1)
def definitions():
    return json.loads((Path(__file__).parent / "regions" / "polygons.json").read_text(encoding="utf-8"))

def region_map(name):
    data = definitions()
    return {"version": data["version"], **data["maps"][name]}

def contains(point, polygon):
    x, y = point
    inside = False
    for i, (ax, ay) in enumerate(polygon):
        bx, by = polygon[i - 1]
        cross = (x-ax)*(by-ay) - (y-ay)*(bx-ax)
        if abs(cross) < 1e-7 and min(ax,bx)-1e-7 <= x <= max(ax,bx)+1e-7 and min(ay,by)-1e-7 <= y <= max(ay,by)+1e-7:
            return True
        if (ay > y) != (by > y) and x < (bx-ax)*(y-ay)/(by-ay)+ax:
            inside = not inside
    return inside

def assign_xy(xy, geometry, *, sites=False):
    if xy is None or not all(math.isfinite(v) for v in xy):
        return UNKNOWN
    bounds = geometry["bounds"]
    if not (bounds["min"]["x"] <= xy[0] <= bounds["max"]["x"] and bounds["min"]["y"] <= xy[1] <= bounds["max"]["y"]):
        return UNKNOWN
    point = rib_to_plot(*xy, bounds, geometry["map_name"])
    definition = region_map(geometry["map_name"])
    # Height-ambiguous footprints are excluded even if another polygon covers them.
    if not sites and any(contains(point, p) for p in definition["ambiguous"]):
        return UNKNOWN
    matches = [r["id"] for r in definition["sites" if sites else "regions"] if contains(point, r["polygon"])]
    return matches[0] if len(matches) == 1 else UNKNOWN
