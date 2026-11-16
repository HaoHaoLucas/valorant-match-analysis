import { memo, useEffect, useMemo, useRef, useState } from "react";
import { useMapPalette } from "../lib/theme";
import type { MapGeometry } from "../api";
import "./TacticalMap.css";

export type TacticalDot = {
  x: number;
  y: number;
  fill?: string;
  r?: number;
  opacity?: number;
  name?: string;
};

type TacticalMapProps = {
  geometry: MapGeometry;
  points: TacticalDot[];
  mode?: "heat" | "dots";
  title?: string;
  compact?: boolean;
  /** Smoothing radius in percent of minimap width. */
  radius?: number;
  showSites?: boolean;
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

/** rib.gg replay transform. Keep in sync with team_analysis.minimap. */
export function ribToPlot(
  x: number,
  y: number,
  min: { x: number; y: number },
  max: { x: number; y: number },
  mapName: string,
): [number, number] {
  const u = clamp01((x - min.x) / (max.x - min.x || 1));
  const v = clamp01((y - min.y) / (max.y - min.y || 1));
  const remap = RIB_AXIS[mapName] ?? ((a: number, b: number): [number, number] => [a, b]);
  const [o, c] = remap(u, v);
  const d = RIB_INSET[mapName] || { left: 0, right: 0, top: 0, bottom: 0 };
  return [
    100 * d.left + o * (100 - (d.left + d.right) * 100),
    100 * d.top + c * (100 - (d.top + d.bottom) * 100),
  ];
}

type PlotDot = TacticalDot & { px: number; py: number };
const DENSITY_SIZE = 256;
/** Rasterize once per dataset; resizes only rescale this image. */
function densityRaster(points: PlotDot[], radius: number, HEAT_STOPS: number[][]): HTMLCanvasElement | null {
  if (!points.length) return null;
  const size = DENSITY_SIZE;
  const field = new Float32Array(size * size);
  for (const { px, py } of points) {
    const x = clamp01(px / 100) * (size - 1);
    const y = clamp01(py / 100) * (size - 1);
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    // Bilinear deposition avoids snapping when a timeline moves by one sample.
    field[iy * size + ix] += (1 - fx) * (1 - fy);
    if (ix + 1 < size) field[iy * size + ix + 1] += fx * (1 - fy);
    if (iy + 1 < size) field[(iy + 1) * size + ix] += (1 - fx) * fy;
    if (ix + 1 < size && iy + 1 < size) field[(iy + 1) * size + ix + 1] += fx * fy;
  }

  const sigma = Math.max(0.8, Math.min(10, radius)) * size / 200;
  const reach = Math.ceil(sigma * 3);
  const kernel = Array.from({ length: reach * 2 + 1 }, (_, i) =>
    Math.exp(-((i - reach) ** 2) / (2 * sigma * sigma)),
  );
  const horizontal = new Float32Array(field.length);
  const blurred = new Float32Array(field.length);
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      let value = 0;
      for (let k = Math.max(-reach, -x); k <= Math.min(reach, size - x - 1); k++) {
        value += field[row + x + k] * kernel[k + reach];
      }
      horizontal[row + x] = value;
    }
  }
  let peak = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let value = 0;
      for (let k = Math.max(-reach, -y); k <= Math.min(reach, size - y - 1); k++) {
        value += horizontal[(y + k) * size + x] * kernel[k + reach];
      }
      blurred[y * size + x] = value;
      peak = Math.max(peak, value);
    }
  }
  if (!peak) return null;

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d");
  if (!context) return null;
  const pixels = context.createImageData(size, size);
  for (let i = 0; i < blurred.length; i++) {
    const density = blurred[i] / peak;
    if (density < 0.008) continue;
    const level = Math.pow(density, 0.65);
    const ramp = level * (HEAT_STOPS.length - 1);
    const stop = Math.min(HEAT_STOPS.length - 2, Math.floor(ramp));
    const mix = ramp - stop;
    for (let c = 0; c < 3; c++) {
      pixels.data[i * 4 + c] = Math.round(
        HEAT_STOPS[stop][c] * (1 - mix) + HEAT_STOPS[stop + 1][c] * mix,
      );
    }
    pixels.data[i * 4 + 3] = Math.round(Math.min(0.86, level * 2.3) * 255);
  }
  context.putImageData(pixels, 0, 0);
  return canvas;
}

export const TacticalMap = memo(function TacticalMap({
  geometry,
  points,
  mode = "dots",
  title,
  compact = false,
  radius = 3.2,
  showSites = true,
}: TacticalMapProps) {
  const palette = useMapPalette();
  const surfaceRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState(0);
  const [failedMap, setFailedMap] = useState("");
  const plotted = useMemo(() => {
    const { min, max } = geometry.bounds;
    return points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y)).map((p) => {
      const [px, py] = ribToPlot(p.x, p.y, min, max, geometry.map_name);
      return { ...p, px, py };
    });
  }, [points, geometry.bounds, geometry.map_name]);
  const labels = useMemo(() => {
    if (mode !== "dots") return [];
    const named = plotted.filter((point) => point.name);
    return named.length <= 24 ? named : [];
  }, [plotted, mode]);
  const sites = useMemo(() => {
    if (!showSites) return [];
    const { min, max } = geometry.bounds;
    // Only use explicit labels: array order does not establish site identity.
    return (geometry.site_letters || [])
      .filter((site) => Number.isFinite(site.x) && Number.isFinite(site.y))
      .map((site) => {
        const [px, py] = ribToPlot(site.x, site.y, min, max, geometry.map_name);
        return { ...site, px, py };
      });
  }, [geometry.bounds, geometry.map_name, geometry.site_letters, showSites]);
  const densityRef = useRef<{ points: PlotDot[]; radius: number; palette: string; canvas: HTMLCanvasElement | null } | null>(null);

  useEffect(() => {
    const surface = surfaceRef.current;
    if (!surface) return;
    let frame = 0;
    const measure = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => setSize(Math.round(surface.getBoundingClientRect().width)));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(surface);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !size) return;
    const frame = requestAnimationFrame(() => {
      const context = canvas.getContext("2d");
      if (!context) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(size * dpr);
      canvas.height = Math.round(size * dpr);
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.clearRect(0, 0, size, size);
      if (mode === "heat") {
        if (densityRef.current?.points !== plotted || densityRef.current.radius !== radius || densityRef.current.palette !== palette.id) {
          densityRef.current = { points: plotted, radius, palette: palette.id, canvas: densityRaster(plotted, radius, palette.stops) };
        }
        const density = densityRef.current.canvas;
        if (density) {
          context.imageSmoothingEnabled = true;
          context.imageSmoothingQuality = "high";
          context.drawImage(density, 0, 0, size, size);
        }
      } else {
        const scale = size / 100;
        for (const point of plotted) {
          context.beginPath();
          context.arc(point.px * scale, point.py * scale, Math.max(1.4, (point.r ?? 0.85) * scale), 0, Math.PI * 2);
          context.fillStyle = point.fill || palette.dot;
          context.globalAlpha = point.opacity ?? 0.82;
          context.fill();
          context.strokeStyle = palette.stroke;
          context.lineWidth = Math.max(0.8, scale * 0.2);
          context.stroke();
        }
        context.globalAlpha = 1;
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [plotted, radius, mode, size, palette]);

  return (
    <div className={`tactical-map tactical-map--${mode}${compact ? " tactical-map--compact" : ""}`}>
      {title ? <h3 className="tactical-map__title">{title}</h3> : null}
      <div
        className="tactical-map__surface"
        ref={surfaceRef}
        role="img"
        aria-label={`${title || geometry.map_name}，${mode === "heat" ? "位置密度热力图" : "站位图"}，${plotted.length} 个位置样本`}
      >
        {failedMap !== geometry.map_name ? (
          <img
            key={geometry.map_name}
            className="tactical-map__image"
            src={`/minimaps/${geometry.map_name}.png`}
            alt=""
            draggable={false}
            onError={() => setFailedMap(geometry.map_name)}
          />
        ) : <span className="tactical-map__missing">小地图暂不可用</span>}
        <canvas className="tactical-map__canvas" ref={canvasRef} aria-hidden="true" />
        <svg className="tactical-map__annotations" viewBox="0 0 100 100" aria-hidden="true">
          {sites.map((site) => (
            <g key={site.letter} className="tactical-map__site" transform={`translate(${site.px} ${site.py})`}>
              <circle r={compact ? 2.7 : 2.3} />
              <text textAnchor="middle" dominantBaseline="central">{site.letter}</text>
            </g>
          ))}
          {labels.map((point, i) => (
            <text
              key={`${point.name}-${i}`}
              className="tactical-map__player-label"
              x={Math.min(98, Math.max(2, point.px + (point.px > 76 ? -1.8 : 1.8)))}
              y={Math.max(3, point.py - 1.4)}
              textAnchor={point.px > 76 ? "end" : "start"}
            >{point.name}</text>
          ))}
        </svg>
        {!plotted.length && !compact ? <div className="tactical-map__empty">当前筛选暂无位置样本</div> : null}
      </div>
    </div>
  );
});
