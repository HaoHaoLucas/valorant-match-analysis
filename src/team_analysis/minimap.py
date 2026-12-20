"""rib.gg 2D replay S8(pos, bounds, map) — keep in sync with web ribToPlot."""

from __future__ import annotations

from typing import Callable

_Axis = Callable[[float, float], tuple[float, float]]


def _clamp01(x: float) -> float:
    # NumPy arrays use the same remap as a single browser point.
    if hasattr(x, 'clip'):
        return x.clip(0., 1.)
    return min(1.0, max(0.0, x))


RIB_AXIS: dict[str, _Axis] = {
    "split": lambda u, v: (u, v),
    "ascent": lambda u, v: (u, v),
    "bind": lambda u, v: (_clamp01(0.9019 * v + 0.0664), 1 - u),
    "pearl": lambda u, v: (v, 1 - u),
    "breeze": lambda u, v: (v, 1 - u),
    "lotus": lambda u, v: (v, 1 - u),
    "fracture": lambda u, v: (v, 1 - u),
    "sunset": lambda u, v: (v, 1 - u),
    "summit": lambda u, v: (_clamp01(1.1463 * v - 0.0443), _clamp01(1.3178 * (1 - u) - 0.1551)),
}

RIB_INSET: dict[str, dict[str, float]] = {
    "ascent": {"left": 0.085, "right": 0.0459, "top": 0.04, "bottom": 0.0322},
    "bind": {"left": 0.0889, "right": 0.0137, "top": 0.0122, "bottom": 0.042},
    "breeze": {"left": 0.0313, "right": 0.0313, "top": 0.0313, "bottom": 0.0488},
    "fracture": {"left": 0.0215, "right": 0.0752, "top": 0.0674, "bottom": 0.0723},
    "haven": {"left": 0.0781, "right": 0.0835, "top": 0.0342, "bottom": 0.0317},
    "lotus": {"left": 0.0547, "right": 0.0684, "top": 0.1182, "bottom": 0.1025},
    "pearl": {"left": 0.0029, "right": 0.0049, "top": 0.0352, "bottom": 0.0371},
    "split": {"left": 0.0269, "right": 0.0449, "top": 0.0518, "bottom": 0.0752},
    "sunset": {"left": 0.0449, "right": 0.0288, "top": 0.0088, "bottom": 0.0117},
    "summit": {"left": 0.0381, "right": 0.0039, "top": 0.0166, "bottom": 0.0186},
}


def rib_to_plot(
    x: float,
    y: float,
    bounds: dict,
    map_name: str,
) -> tuple[float, float]:
    """Return SVG percent coords in rib.gg's 0–100 map-overview space."""
    mn = bounds["min"]
    mx = bounds["max"]
    u = _clamp01((x - mn["x"]) / (mx["x"] - mn["x"]))
    v = _clamp01((y - mn["y"]) / (mx["y"] - mn["y"]))
    remap = RIB_AXIS.get(map_name, lambda a, b: (a, b))
    o, c = remap(u, v)
    d = RIB_INSET.get(map_name)
    if not d:
        return 100.0 * o, 100.0 * c
    return (
        100.0 * d["left"] + o * (100.0 - (d["left"] + d["right"]) * 100.0),
        100.0 * d["top"] + c * (100.0 - (d["top"] + d["bottom"]) * 100.0),
    )


def broadcast_projection_version(map_name: str) -> str:
    return "broadcast-artwork-v3" if map_name == "bind" else "broadcast-artwork-v2"


def rib_to_broadcast_plot(x: float, y: float, bounds: dict, map_name: str) -> tuple[float, float]:
    """Project onto the registered broadcast artwork, in percent of its full image."""
    if map_name == "bind":
        return 100 * (0.000059 * y + 0.576941), 100 * (-0.000059 * x + 0.967566)
    if map_name == "summit":
        # Summit displayIcon world-to-texture metadata. The RIB web viewer has
        # its own axis remap and inset; neither applies to this broadcast image.
        return 100 * (0.000075 * y + 0.047401), 100 * (-0.000075 * x + 0.978891)
    return rib_to_plot(x, y, bounds, map_name)
