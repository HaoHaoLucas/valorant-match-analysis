"""Map-specific directional position labels, not bomb-site occupancy.

Site centers come from historical plants. Projecting them onto the minimap's
horizontal axis gives a reproducible, approximate description of a formation.
It cannot establish that players have entered or control a bomb site.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from lightgbm.map_geometry import SITE_COUNT, geometry_for

from .minimap import rib_to_plot

SITE_LETTERS = ("A", "B", "C")
MID = "中区"
SPAWN = "匪家"
UNKNOWN = "未分区"
CLUSTER_FRAC = 0.12
MAX_CLUSTERS = 4
OCCUPANCY_METHOD = "site-projection-v1"
OCCUPANCY_NOTE = (
    "区域按各图包点中心在小地图上的横向投影划分；两点图中间 20% 标为中区，"
    "三点图按相邻包点中线划分。A侧/B侧/C侧为位置方向的规则推断，"
    "不代表已进入包点、控制区域或真实路线；中区不等于中路。"
)
AREA_ORDER = ("A侧", "B侧", "C侧", MID, UNKNOWN)

# Correct the historical plant-cluster letters for the current rib overview.
# These frozen site letters do not match their projected map locations. Keep
# model geometry untouched; coach-facing site names must match the map image.
# Explicit per-map orders also avoid applying a global left-B/right-A rule:
# Fracture and Summit, for example, have A on the left in this overview.
SITE_ORDER_CORRECTIONS = {
    "bind": ("B", "A"),
    "breeze": ("B", "A"),
    "lotus": ("C", "B", "A"),
}


def _bounds_dict(geom: Any) -> dict[str, dict[str, float]]:
    return {
        "min": {"x": float(geom.min_x), "y": float(geom.min_y)},
        "max": {"x": float(geom.max_x), "y": float(geom.max_y)},
    }


def map_diagonal(min_x: float, min_y: float, max_x: float, max_y: float) -> float:
    return math.hypot(max_x - min_x, max_y - min_y)


def labeled_sites(geom: Any) -> tuple[tuple[str, tuple[float, float]], ...]:
    labels = list(getattr(geom, "site_labels", ()) or ())
    out: list[tuple[str, tuple[float, float]]] = []
    for i, xy in enumerate(geom.sites):
        letter = labels[i] if i < len(labels) else SITE_LETTERS[i] if i < len(SITE_LETTERS) else "?"
        out.append((letter, (float(xy[0]), float(xy[1]))))
    corrected_order = SITE_ORDER_CORRECTIONS.get(geom.name)
    if corrected_order and len(corrected_order) == len(out):
        bounds = _bounds_dict(geom)
        indices = sorted(
            range(len(out)),
            key=lambda i: rib_to_plot(*out[i][1], bounds, geom.name)[0],
        )
        for idx, letter in zip(indices, corrected_order):
            out[idx] = (letter, out[idx][1])
    return tuple(out)


def is_three_site(map_name: str, n_sites: int = 0) -> bool:
    known = SITE_COUNT.get(map_name)
    if known is not None:
        return known >= 3
    return n_sites >= 3


@dataclass(frozen=True)
class DirectionRegion:
    label: str
    min_x: float
    max_x: float


def direction_regions(
    sites: Sequence[tuple[str, tuple[float, float]]],
    bounds: dict[str, dict[str, float]],
    map_name: str,
) -> tuple[DirectionRegion, ...]:
    ordered = sorted(
        (rib_to_plot(*xy, bounds, map_name)[0], letter) for letter, xy in sites
    )
    if len(ordered) < 2 or ordered[-1][0] - ordered[0][0] < 1.0:
        return (DirectionRegion(UNKNOWN, 0.0, 100.0),)
    if len(ordered) == 2:
        left, right = ordered
        span = right[0] - left[0]
        # Reserve the central fifth as a neutral geometric region. Calling it
        # "mid lane" would invent a route on maps such as Bind.
        mid_min = left[0] + 0.4 * span
        mid_max = left[0] + 0.6 * span
        return (
            DirectionRegion(f"{left[1]}侧", 0.0, mid_min),
            DirectionRegion(MID, mid_min, mid_max),
            DirectionRegion(f"{right[1]}侧", mid_max, 100.0),
        )
    edges = [0.0, *[(a[0] + b[0]) / 2.0 for a, b in zip(ordered, ordered[1:])], 100.0]
    return tuple(
        DirectionRegion(f"{letter}侧", edges[i], edges[i + 1])
        for i, (_, letter) in enumerate(ordered)
    )


def _area_sort_key(name: str) -> tuple[int, str]:
    try:
        return (AREA_ORDER.index(name), name)
    except ValueError:
        return (len(AREA_ORDER), name)


@dataclass(frozen=True)
class OccupancyMap:
    map_name: str
    bounds: dict[str, dict[str, float]]
    sites: tuple[tuple[str, tuple[float, float]], ...]
    spawn: tuple[float, float] | None
    three_site: bool
    cluster_threshold: float
    regions: tuple[DirectionRegion, ...]

    def assign_plot(self, plot_x: float, plot_y: float) -> str:
        if not math.isfinite(plot_x) or not math.isfinite(plot_y):
            return UNKNOWN
        for region in self.regions:
            if plot_x < region.max_x:
                return region.label
        return self.regions[-1].label

    def assign(self, x: float, y: float) -> str:
        if not math.isfinite(x) or not math.isfinite(y):
            return UNKNOWN
        px, py = rib_to_plot(x, y, self.bounds, self.map_name)
        return self.assign_plot(px, py)

    def zone_index(self, x: float, y: float) -> int:
        label = self.assign(x, y)
        return next((i for i, region in enumerate(self.regions) if region.label == label), -1)


def occupancy_for(map_name: str) -> OccupancyMap:
    geom = geometry_for(map_name)
    bounds = _bounds_dict(geom)
    sites = labeled_sites(geom)
    spawn = tuple(geom.atk_spawn) if geom.atk_spawn else None
    diag = map_diagonal(geom.min_x, geom.min_y, geom.max_x, geom.max_y)
    return OccupancyMap(
        map_name=geom.name,
        bounds=bounds,
        sites=sites,
        spawn=spawn,
        three_site=is_three_site(geom.name, len(sites)),
        cluster_threshold=CLUSTER_FRAC * diag if diag else 1.0,
        regions=direction_regions(sites, bounds, geom.name),
    )


def occupancy_signature(zones: Iterable[str]) -> str:
    counts = Counter(zone for zone in zones if zone)
    return " ".join(f"{counts[z]}{z}" for z in sorted(counts, key=_area_sort_key) if counts.get(z))


def bias_label(zones: Sequence[str]) -> str:
    return occupancy_signature(zones) or MID


def rank_signatures(round_zones: Sequence[Sequence[str]], *, top: int = 4) -> list[dict[str, Any]]:
    d = len(round_zones)
    tallies = Counter(occupancy_signature(zones) for zones in round_zones)
    ranked = sorted(tallies.items(), key=lambda item: (-item[1], item[0]))[:top]
    return [
        {"id": sig, "label": sig, "n": n, "d": d, "pct": (n / d) if d else None}
        for sig, n in ranked
        if sig
    ]


def round_distance(
    a: Sequence[tuple[float, float]],
    b: Sequence[tuple[float, float]],
) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return math.inf
    return sum(math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]) for i in range(n)) / n


def _mean_setup(members: Sequence[Sequence[tuple[float, float]]]) -> list[tuple[float, float]]:
    n_slots = min(len(row) for row in members)
    out: list[tuple[float, float]] = []
    n = len(members)
    for i in range(n_slots):
        out.append(
            (
                sum(row[i][0] for row in members) / n,
                sum(row[i][1] for row in members) / n,
            )
        )
    return out


def greedy_cluster(
    setups: Sequence[Sequence[tuple[float, float]]],
    threshold: float,
    *,
    top: int = MAX_CLUSTERS,
) -> list[dict[str, Any]]:
    """Greedy nearest-centroid clusters. Each setup is player slots in a fixed order."""
    centroids: list[list[tuple[float, float]]] = []
    members: list[list[int]] = []
    groups: list[list[Sequence[tuple[float, float]]]] = []
    for i, pts in enumerate(setups):
        ordered = list(pts)
        best_i: int | None = None
        best_d = math.inf
        for c, center in enumerate(centroids):
            d = round_distance(ordered, center)
            if d < best_d:
                best_d = d
                best_i = c
        if best_i is not None and best_d <= threshold:
            members[best_i].append(i)
            groups[best_i].append(ordered)
            centroids[best_i] = _mean_setup(groups[best_i])
        else:
            centroids.append(ordered)
            members.append([i])
            groups.append([ordered])
    ranked = sorted(range(len(members)), key=lambda c: (-len(members[c]), c))[:top]
    clusters: list[dict[str, Any]] = []
    for c in ranked:
        idxs = members[c]
        center = centroids[c]
        medoid = min(idxs, key=lambda j: round_distance(list(setups[j]), center))
        clusters.append({"indices": idxs, "medoid": medoid, "n": len(idxs)})
    return clusters


def geometry_payload(map_name: str) -> dict[str, Any]:
    geom = geometry_for(map_name)
    occ = occupancy_for(map_name)
    return {
        "map_name": geom.name,
        "bounds": occ.bounds,
        "sites": [[x, y] for x, y in geom.sites],
        "atk_spawn": list(geom.atk_spawn) if geom.atk_spawn else None,
        "def_spawn": list(geom.def_spawn) if geom.def_spawn else None,
        "site_letters": [{"letter": letter, "x": xy[0], "y": xy[1]} for letter, xy in occ.sites],
        "three_site": occ.three_site,
        "occupancy_method": OCCUPANCY_METHOD,
        "occupancy_regions": [
            {"label": region.label, "min_x": region.min_x, "max_x": region.max_x}
            for region in occ.regions
        ],
        "cluster_threshold": occ.cluster_threshold,
        "occupancy_note": OCCUPANCY_NOTE,
    }
