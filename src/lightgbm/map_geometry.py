"""Frozen rib.gg minimap geometry. Not estimated from the current match.

Site centers are k-means over historical plants (VCT+VCL 2026 dump).
Spawns are mean living-side centroids at action start. Bounds match replay AABB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GEOMETRY_VERSION = "vct2026-minimap-1"

# Known bomb-site counts in this pool.
SITE_COUNT = {
    "ascent": 2,
    "bind": 2,
    "breeze": 2,
    "fracture": 2,
    "haven": 3,
    "lotus": 3,
    "pearl": 2,
    "split": 2,
    "summit": 2,
    "sunset": 2,
}

# Site tuples are (x, y, official letter) on the rib.gg overview (attacker spawn at the bottom).
MAPS: dict[str, dict[str, Any]] = {
    "ascent": {
        "bounds": {"min": {"x": -4850.0, "y": -11100.0}, "max": {"x": 7550.0, "y": 2200.0}},
        "sites": ((5642.0, -7080.0, "A"), (-3523.0, -7341.0, "B")),
        "atk_spawn": (1023.0, -3180.0),
        "def_spawn": (2009.0, -6907.0),
    },
    "bind": {
        "bounds": {"min": {"x": 100.0, "y": -7300.0}, "max": {"x": 16100.0, "y": 6050.0}},
        "sites": ((10464.0, 2040.0, "B"), (11264.0, -5044.0, "A")),
        "atk_spawn": (5902.0, -1097.0),
        "def_spawn": (10403.0, -1591.0),
    },
    "breeze": {
        "bounds": {"min": {"x": -1650.0, "y": -6200.0}, "max": {"x": 11450.0, "y": 7200.0}},
        "sites": ((5053.0, 6537.0, "B"), (7477.0, -4745.0, "A")),
        "atk_spawn": (2408.0, 233.0),
        "def_spawn": (6805.0, 524.0),
    },
    "fracture": {
        "bounds": {"min": {"x": 3000.0, "y": -6850.0}, "max": {"x": 13900.0, "y": 4700.0}},
        "sites": ((7991.0, -5713.0, "A"), (8322.0, 3808.0, "B")),
        "atk_spawn": (7536.0, -1118.0),
        "def_spawn": (7994.0, -1145.0),
    },
    "haven": {
        "bounds": {"min": {"x": -3700.0, "y": -14100.0}, "max": {"x": 7450.0, "y": -1800.0}},
        "sites": ((6426.0, -9306.0, "A"), (1760.0, -9062.0, "B"), (-2438.0, -9189.0, "C")),
        "atk_spawn": (1677.0, -4832.0),
        "def_spawn": (2507.0, -8731.0),
    },
    "lotus": {
        "bounds": {"min": {"x": 300.0, "y": -5500.0}, "max": {"x": 11000.0, "y": 6550.0}},
        "sites": ((7717.0, 6130.0, "A"), (6154.0, -4903.0, "B"), (6648.0, 249.0, "C")),
        "atk_spawn": (2500.0, 1177.0),
        "def_spawn": (6474.0, 824.0),
    },
    "pearl": {
        "bounds": {"min": {"x": -500.0, "y": -6100.0}, "max": {"x": 11250.0, "y": 6550.0}},
        "sites": ((7452.0, 4535.0, "A"), (6590.0, -4112.0, "B")),
        "atk_spawn": (2287.0, 719.0),
        "def_spawn": (6575.0, 666.0),
    },
    "split": {
        "bounds": {"min": {"x": -3450.0, "y": -10050.0}, "max": {"x": 8300.0, "y": 950.0}},
        "sites": ((7556.0, -7123.0, "A"), (-2190.0, -6627.0, "B")),
        "atk_spawn": (2777.0, -2583.0),
        "def_spawn": (1995.0, -5919.0),
    },
    "summit": {
        "bounds": {"min": {"x": -300.0, "y": -800.0}, "max": {"x": 13450.0, "y": 13250.0}},
        "sites": ((8556.0, 958.0, "A"), (7219.0, 11122.0, "B")),
        "atk_spawn": (3924.0, 5999.0),
        "def_spawn": (7983.0, 5838.0),
    },
    "sunset": {
        "bounds": {"min": {"x": -6000.0, "y": -5800.0}, "max": {"x": 6450.0, "y": 6000.0}},
        "sites": ((866.0, -4657.0, "B"), (1974.0, 3881.0, "A")),
        "atk_spawn": (-1971.0, 520.0),
        "def_spawn": (1465.0, 268.0),
    },
}


def _parse_sites(raw: Any) -> tuple[tuple[tuple[float, float], ...], tuple[str, ...]]:
    xy: list[tuple[float, float]] = []
    labels: list[str] = []
    fallback = ("A", "B", "C")
    for item in raw or ():
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            continue
        xy.append((float(item[0]), float(item[1])))
        if len(item) >= 3 and str(item[2]):
            labels.append(str(item[2]))
        else:
            labels.append(fallback[len(labels)] if len(labels) < len(fallback) else "?")
    return tuple(xy), tuple(labels)


@dataclass(frozen=True)
class MapGeometry:
    name: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    sites: tuple[tuple[float, float], ...]
    atk_spawn: tuple[float, float] | None
    def_spawn: tuple[float, float] | None
    site_labels: tuple[str, ...] = ()

    def norm(self, x: float, y: float) -> tuple[float, float]:
        dx = self.max_x - self.min_x or 1.0
        dy = self.max_y - self.min_y or 1.0
        return (x - self.min_x) / dx, (y - self.min_y) / dy

    def norm_pair(self, xy: tuple[float, float] | None) -> tuple[float, float] | None:
        if xy is None:
            return None
        return self.norm(xy[0], xy[1])


def _bounds_from_replay(bounds: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bounds, dict):
        return None
    mn = bounds.get("min") or {}
    mx = bounds.get("max") or {}
    try:
        return float(mn["x"]), float(mn["y"]), float(mx["x"]), float(mx["y"])
    except (KeyError, TypeError, ValueError):
        return None


# Experimental only. Coordinates from https://valorant-api.com/v1/maps (Abyss
# Site and Spawn callouts in world XY). No plants or results from locked games.
ABYSS = {
    "bounds": {"min": {"x": -6000., "y": -6800.}, "max": {"x": 6000., "y": 5800.}},
    "sites": ((4300., -200., "A"), (-4425., -1175., "B")),
    "atk_spawn": (950., 4950.),
    "def_spawn": (950., -5275.),
}


def geometry_for(map_name: Any, bounds: Any = None, *, spatial_v5=False) -> MapGeometry:
    name = str(map_name or "").strip().lower()
    frozen = ABYSS if spatial_v5 and name == "abyss" else MAPS.get(name)
    rb = _bounds_from_replay(bounds)
    if frozen is None:
        min_x, min_y, max_x, max_y = rb if rb else (-1.0, -1.0, 1.0, 1.0)
        return MapGeometry(name, min_x, min_y, max_x, max_y, (), None, None)
    b = frozen["bounds"]
    min_x, min_y = float(b["min"]["x"]), float(b["min"]["y"])
    max_x, max_y = float(b["max"]["x"]), float(b["max"]["y"])
    if rb is not None:
        min_x, min_y, max_x, max_y = rb
    sites, labels = _parse_sites(frozen["sites"])
    return MapGeometry(
        name=name,
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
        sites=sites,
        atk_spawn=tuple(frozen["atk_spawn"]),
        def_spawn=tuple(frozen["def_spawn"]),
        site_labels=labels,
    )
