/** Shared rib.gg 2D minimap projection — keep in sync with src/team_analysis/minimap.py. */

export type RibBounds = {
  min: { x: number; y: number };
  max: { x: number; y: number };
};

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x));
}

const RIB_AXIS: Record<string, (u: number, v: number) => [number, number]> = {
  split: (u, v) => [u, v],
  ascent: (u, v) => [u, v],
  bind: (u, v) => [clamp01(0.9019 * v + 0.0664), 1 - u],
  pearl: (u, v) => [v, 1 - u],
  breeze: (u, v) => [v, 1 - u],
  lotus: (u, v) => [v, 1 - u],
  fracture: (u, v) => [v, 1 - u],
  sunset: (u, v) => [v, 1 - u],
  summit: (u, v) => [clamp01(1.1463 * v - 0.0443), clamp01(1.3178 * (1 - u) - 0.1551)],
};

const RIB_AXIS_UNCLAMPED: Record<string, (u: number, v: number) => [number, number]> = {
  split: (u, v) => [u, v],
  ascent: (u, v) => [u, v],
  bind: (u, v) => [0.9019 * v + 0.0664, 1 - u],
  pearl: (u, v) => [v, 1 - u],
  breeze: (u, v) => [v, 1 - u],
  lotus: (u, v) => [v, 1 - u],
  fracture: (u, v) => [v, 1 - u],
  sunset: (u, v) => [v, 1 - u],
  summit: (u, v) => [1.1463 * v - 0.0443, 1.3178 * (1 - u) - 0.1551],
};

const RIB_INSET: Record<string, { left: number; right: number; top: number; bottom: number }> = {
  ascent: { left: 0.085, right: 0.0459, top: 0.04, bottom: 0.0322 },
  bind: { left: 0.0889, right: 0.0137, top: 0.0122, bottom: 0.042 },
  breeze: { left: 0.0313, right: 0.0313, top: 0.0313, bottom: 0.0488 },
  fracture: { left: 0.0215, right: 0.0752, top: 0.0674, bottom: 0.0723 },
  haven: { left: 0.0781, right: 0.0835, top: 0.0342, bottom: 0.0317 },
  lotus: { left: 0.0547, right: 0.0684, top: 0.1182, bottom: 0.1025 },
  pearl: { left: 0.0029, right: 0.0049, top: 0.0352, bottom: 0.0371 },
  split: { left: 0.0269, right: 0.0449, top: 0.0518, bottom: 0.0752 },
  sunset: { left: 0.0449, right: 0.0288, top: 0.0088, bottom: 0.0117 },
  summit: { left: 0.0381, right: 0.0039, top: 0.0166, bottom: 0.0186 },
};

/** Return 0–100 percent coordinates in rib.gg's map-overview space. */
export function ribToPlot(
  x: number,
  y: number,
  min: { x: number; y: number },
  max: { x: number; y: number },
  mapName: string,
): [number, number] {
  const key = (mapName || "").toLowerCase();
  const u = clamp01((x - min.x) / (max.x - min.x || 1));
  const v = clamp01((y - min.y) / (max.y - min.y || 1));
  const remap = RIB_AXIS[key] ?? ((a: number, b: number): [number, number] => [a, b]);
  const [o, c] = remap(u, v);
  const d = RIB_INSET[key] || { left: 0, right: 0, top: 0, bottom: 0 };
  return [
    100 * d.left + o * (100 - (d.left + d.right) * 100),
    100 * d.top + c * (100 - (d.top + d.bottom) * 100),
  ];
}

/** Return normalized 0–1 coordinates in map-overview space. */
export function ribToUnit(x: number, y: number, bounds: RibBounds, mapName: string): [number, number] {
  const [px, py] = ribToPlot(x, y, bounds.min, bounds.max, mapName);
  return [px / 100, py / 100];
}

/** Transform a RIB planar viewVector (vx, vy) into radians in Canvas plot space. */
export function ribHeadingToPlotAngle(
  vx: number | null | undefined,
  vy: number | null | undefined,
  bounds: RibBounds,
  mapName: string,
): number | null {
  if (vx == null || vy == null || !Number.isFinite(vx) || !Number.isFinite(vy) || (vx === 0 && vy === 0)) {
    return null;
  }
  const key = (mapName || "").toLowerCase();
  const spanX = bounds.max.x - bounds.min.x || 1;
  const spanY = bounds.max.y - bounds.min.y || 1;
  const remap = RIB_AXIS_UNCLAMPED[key] ?? ((a: number, b: number): [number, number] => [a, b]);
  const [o0, c0] = remap(0, 0);
  const [o1, c1] = remap(vx / spanX, vy / spanY);
  const d = RIB_INSET[key] || { left: 0, right: 0, top: 0, bottom: 0 };
  const scaleX = 1 - (d.left + d.right);
  const scaleY = 1 - (d.top + d.bottom);
  const dx = (o1 - o0) * scaleX;
  const dy = (c1 - c0) * scaleY;
  if (!dx && !dy) return null;
  return Math.atan2(dy, dx);
}
