/**
 * Obsidian Cartography 2D Tactical Canvas Renderer.
 * Reuses the project's /minimaps/<map>.png assets with a cached on-the-fly dark cartographic tint,
 * caches the static basemap layer per canvas for 60fps playback, and supports zoom/pan,
 * colorblind-safe team shapes with agent emblems, fading trails, and radial label spreading.
 */

import { agentInitials, agentKey, agentPortraitUrl, agentTint } from "./display";
import { computeMapLayout, drawTelestratorLayer, type TelestratorStroke } from "./telestrator";

export type { TelestratorStroke };

export type StoryboardTrack = {
  id: string;
  team: string;
  points: [number, number, number][]; // [ux, uy, tNorm 0..1]
  segments?: [number, number, number][][];
};

export type StudioMapSite = {
  label: string;
  x: number; // unit [0, 1]
  y: number; // unit [0, 1]
};

export type StudioMapPlayer = {
  id: string;
  name: string;
  team: string;
  agent?: string;
  x: number; // unit [0, 1]
  y: number; // unit [0, 1]
  alive: boolean;
  hasSpike?: boolean;
  heading?: number | null; // radians in canvas space
  trail?: [number, number][]; // unit [0, 1] points
};

export type StudioMapMark = {
  x: number; // unit [0, 1]
  y: number; // unit [0, 1]
  kind: "kill" | "plant" | "defuse" | "explode" | "ability";
  fromX?: number; // optional origin unit [0, 1] (e.g. killer position)
  fromY?: number;
  age?: number; // normalized [0, 1] freshness for fading micro-feedback
  progress?: number; // normalized [0, 1] ballistic tracer flight progress
  elapsedMs?: number; // elapsed ms since objective trigger (e.g. spike plant)
  abilityName?: string;
  actorName?: string;
  targetName?: string;
};

export type StudioMapHit = {
  id: string;
  x: number;
  y: number;
  r: number;
};

export type StudioMapViewport = {
  zoom: number;
  panX: number;
  panY: number;
};

export type StudioMapOptions = {
  variant?: "replay" | "cover" | "spatial";
  image?: HTMLCanvasElement | HTMLImageElement | null;
  sites?: StudioMapSite[];
  players?: StudioMapPlayer[];
  atk?: string;
  selected?: string | null;
  hovered?: string | null;
  labels?: "all" | "selected" | "none";
  trails?: boolean;
  facing?: boolean;
  density?: [number, number][];
  marks?: StudioMapMark[];
  storyboard?: StoryboardTrack[];
  telestrator?: { strokes: TelestratorStroke[]; draft?: TelestratorStroke | null };
  spotlightDim?: boolean;
  viewport?: StudioMapViewport;
  onAssetReady?: () => void;
};

const COLORS = {
  bg: "#121519",
  frame: "#161a20",
  grid: "rgba(255, 255, 255, 0.04)",
  border: "rgba(255, 255, 255, 0.1)",
  corner: "rgba(241, 243, 245, 0.24)",
  atk: "#E05A52",
  def: "#34B3A0",
  selected: "#F1F3F5",
  hover: "rgba(241, 243, 245, 0.65)",
  amber: "#F1F3F5",
  kill: "#E05A52",
  ability: "#A78BFA",
  spike: "#E5B45B",
  defuse: "#34B3A0",
  text: "#F1F3F5",
  textMuted: "#9CA3AF",
  halo: "#121519",
  pillBg: "rgba(14, 17, 22, 0.84)",
  pillBorder: "rgba(255, 255, 255, 0.14)",
};

const HEAT_STOPS: [number, number, number, number, number][] = [
  [0.0, 20, 38, 46, 0],
  [0.25, 34, 82, 92, 105],
  [0.55, 79, 170, 165, 155],
  [0.8, 229, 164, 91, 195],
  [1.0, 245, 232, 198, 225],
];

let heatBuf: { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D; size: number } | null = null;

function ensureHeatBuffer(size: number) {
  if (!heatBuf) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");
    if (!ctx) return null;
    heatBuf = { canvas: c, ctx, size };
  }
  return heatBuf;
}

function sampleRamp(t: number): [number, number, number, number] {
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    const a = HEAT_STOPS[i - 1];
    const b = HEAT_STOPS[i];
    if (t <= b[0]) {
      const f = (t - a[0]) / (b[0] - a[0] || 1);
      return [
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        a[3] + (b[3] - a[3]) * f,
        a[4] + (b[4] - a[4]) * f,
      ];
    }
  }
  const last = HEAT_STOPS[HEAT_STOPS.length - 1];
  return [last[1], last[2], last[3], last[4]];
}

type BasemapEntry = {
  tinted: HTMLCanvasElement | null;
  failed: boolean;
  listeners: Set<() => void>;
};

const basemapCache = new Map<string, BasemapEntry>();

function tintBasemapImage(img: HTMLImageElement): HTMLCanvasElement {
  const maxDim = 1024;
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
  const w = Math.max(1, Math.round(img.naturalWidth * scale));
  const h = Math.max(1, Math.round(img.naturalHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  ctx.drawImage(img, 0, 0, w, h);
  try {
    const imageData = ctx.getImageData(0, 0, w, h);
    const data = imageData.data;
    for (let i = 0; i < data.length; i += 4) {
      const a = data[i + 3];
      if (a === 0) continue;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      // Preserve site markings in warm bronze; tint architecture to deep obsidian slate.
      if (r - b > 20 && g - b > 15) {
        data[i] = 87;
        data[i + 1] = 78;
        data[i + 2] = 62;
      } else {
        const level = Math.max(0, Math.min(1, (r - 95) / 160));
        data[i] = Math.round(41 + level * 96);
        data[i + 1] = Math.round(56 + level * 94);
        data[i + 2] = Math.round(74 + level * 95);
      }
    }
    ctx.putImageData(imageData, 0, 0);
  } catch {
    /* Fallback to untinted image if canvas read is restricted */
  }
  return canvas;
}

/** Load and cache a dark-tinted basemap canvas for any map name in /minimaps/<map>.png. */
export function getStudioBasemap(mapName: string, onReady?: () => void): HTMLCanvasElement | null {
  const key = (mapName || "").trim().toLowerCase();
  if (!key) return null;
  let entry = basemapCache.get(key);
  if (entry) {
    if (entry.tinted) return entry.tinted;
    if (!entry.failed && onReady) entry.listeners.add(onReady);
    return null;
  }
  entry = { tinted: null, failed: false, listeners: new Set(onReady ? [onReady] : []) };
  basemapCache.set(key, entry);
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    entry!.tinted = tintBasemapImage(img);
    for (const cb of entry!.listeners) cb();
    entry!.listeners.clear();
  };
  img.onerror = () => {
    entry!.failed = true;
    entry!.listeners.clear();
  };
  img.src = `/minimaps/${key}.png`;
  return null;
}

type PortraitEntry = {
  img: HTMLImageElement;
  loaded: boolean;
  failed: boolean;
  listeners: Set<() => void>;
};

const portraitCache = new Map<string, PortraitEntry>();

/** Load and cache a 96x96 agent portrait from /agents/<agent>.png. */
export function getAgentPortrait(
  agent: string | null | undefined,
  onReady?: () => void,
): HTMLImageElement | null {
  const key = agentKey(agent);
  const url = agentPortraitUrl(agent);
  if (!key || !url) return null;
  let entry = portraitCache.get(key);
  if (entry) {
    if (entry.loaded) return entry.img;
    if (!entry.failed && onReady) entry.listeners.add(onReady);
    return null;
  }
  const img = new Image();
  entry = { img, loaded: false, failed: false, listeners: new Set(onReady ? [onReady] : []) };
  portraitCache.set(key, entry);
  img.onload = () => {
    entry!.loaded = true;
    for (const cb of entry!.listeners) cb();
    entry!.listeners.clear();
  };
  img.onerror = () => {
    entry!.failed = true;
    entry!.listeners.clear();
  };
  img.src = url;
  return null;
}

type CachedStaticLayer = {
  canvas: HTMLCanvasElement;
  pixelSide: number;
  logicalSide: number;
  image: HTMLCanvasElement | HTMLImageElement | null;
  imageReady: boolean;
  density: [number, number][] | undefined;
  sitesKey: string;
  showCorners: boolean;
};

const staticLayerCache = new WeakMap<HTMLCanvasElement, CachedStaticLayer>();

function sitesSignature(sites: StudioMapSite[] | undefined): string {
  if (!sites || !sites.length) return "";
  let key = "";
  for (let i = 0; i < sites.length; i++) {
    const s = sites[i];
    key += `${s.label}:${s.x.toFixed(3)},${s.y.toFixed(3)};`;
  }
  return key;
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
) {
  const r = Math.min(radius, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawDensity(
  ctx: CanvasRenderingContext2D,
  points: [number, number][] | undefined,
  ox: number,
  oy: number,
  side: number,
) {
  if (!points || !points.length) return;
  const n = 64;
  const buf = ensureHeatBuffer(n);
  if (!buf) return;
  const grid = new Float32Array(n * n);
  const radius = 4.2;
  const rCeil = Math.ceil(radius);
  const twoSigmaSq = 2 * 1.85 * 1.85;
  let maxVal = 0;

  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
    const gx = pt[0] * (n - 1);
    const gy = pt[1] * (n - 1);
    const x0 = Math.max(0, Math.floor(gx - rCeil));
    const x1 = Math.min(n - 1, Math.ceil(gx + rCeil));
    const y0 = Math.max(0, Math.floor(gy - rCeil));
    const y1 = Math.min(n - 1, Math.ceil(gy + rCeil));
    for (let y = y0; y <= y1; y++) {
      const dy = y - gy;
      for (let x = x0; x <= x1; x++) {
        const dx = x - gx;
        const d2 = dx * dx + dy * dy;
        if (d2 <= radius * radius) {
          const idx = y * n + x;
          const val = grid[idx] + Math.exp(-d2 / twoSigmaSq);
          grid[idx] = val;
          if (val > maxVal) maxVal = val;
        }
      }
    }
  }
  if (maxVal <= 0) return;

  const denom = Math.max(maxVal, 2.2);
  const imgData = buf.ctx.createImageData(n, n);
  const data = imgData.data;
  for (let k = 0; k < grid.length; k++) {
    const norm = Math.min(1, grid[k] / denom);
    if (norm < 0.04) continue;
    const rgba = sampleRamp(norm);
    const p = k * 4;
    data[p] = rgba[0];
    data[p + 1] = rgba[1];
    data[p + 2] = rgba[2];
    data[p + 3] = rgba[3];
  }
  buf.ctx.putImageData(imgData, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(buf.canvas, ox, oy, side, side);
  ctx.restore();
}

function drawFrame(
  ctx: CanvasRenderingContext2D,
  ox: number,
  oy: number,
  side: number,
  showCorners: boolean,
) {
  ctx.fillStyle = COLORS.frame;
  ctx.fillRect(ox, oy, side, side);

  const steps = side < 240 ? 5 : 10;
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < steps; i++) {
    const pos = Math.round((side * i) / steps) + 0.5;
    ctx.moveTo(ox + pos, oy);
    ctx.lineTo(ox + pos, oy + side);
    ctx.moveTo(ox, oy + pos);
    ctx.lineTo(ox + side, oy + pos);
  }
  ctx.stroke();

  ctx.strokeStyle = COLORS.border;
  ctx.strokeRect(ox + 0.5, oy + 0.5, side - 1, side - 1);

  if (!showCorners) return;
  const c = Math.max(7, Math.min(11, Math.round(side * 0.022)));
  const inset = 5.5;
  ctx.strokeStyle = COLORS.corner;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(ox + inset, oy + inset + c);
  ctx.lineTo(ox + inset, oy + inset);
  ctx.lineTo(ox + inset + c, oy + inset);
  ctx.moveTo(ox + side - inset - c, oy + inset);
  ctx.lineTo(ox + side - inset, oy + inset);
  ctx.lineTo(ox + side - inset, oy + inset + c);
  ctx.moveTo(ox + inset, oy + side - inset - c);
  ctx.lineTo(ox + inset, oy + side - inset);
  ctx.lineTo(ox + inset + c, oy + side - inset);
  ctx.moveTo(ox + side - inset - c, oy + side - inset);
  ctx.lineTo(ox + side - inset, oy + side - inset);
  ctx.lineTo(ox + side - inset, oy + side - inset - c);
  ctx.stroke();
}

function getOrBuildStaticLayer(
  targetCanvas: HTMLCanvasElement,
  logicalSide: number,
  dpr: number,
  image: HTMLCanvasElement | HTMLImageElement | null,
  sites: StudioMapSite[] | undefined,
  density: [number, number][] | undefined,
  showCorners: boolean,
): HTMLCanvasElement | null {
  const pixelSide = Math.max(64, Math.min(1600, Math.round(logicalSide * dpr)));
  const imageReady = Boolean(
    image &&
      (image instanceof HTMLCanvasElement
        ? image.width > 0
        : image.complete && image.naturalWidth > 0),
  );
  const sKey = sitesSignature(sites);
  const existing = staticLayerCache.get(targetCanvas);
  if (
    existing &&
    existing.pixelSide === pixelSide &&
    existing.logicalSide === logicalSide &&
    existing.image === image &&
    existing.imageReady === imageReady &&
    existing.density === density &&
    existing.sitesKey === sKey &&
    existing.showCorners === showCorners
  ) {
    return existing.canvas;
  }

  const offscreen = existing?.canvas || document.createElement("canvas");
  if (offscreen.width !== pixelSide || offscreen.height !== pixelSide) {
    offscreen.width = pixelSide;
    offscreen.height = pixelSide;
  }
  const octx = offscreen.getContext("2d");
  if (!octx) return null;

  const scaleFactor = pixelSide / logicalSide;
  octx.setTransform(scaleFactor, 0, 0, scaleFactor, 0, 0);
  octx.clearRect(0, 0, logicalSide, logicalSide);

  drawFrame(octx, 0, 0, logicalSide, showCorners);

  if (image && imageReady) {
    octx.drawImage(image, 0, 0, logicalSide, logicalSide);
  }

  drawDensity(octx, density, 0, 0, logicalSide);

  if (sites && sites.length) {
    octx.save();
    const badgeR = logicalSide < 220 ? 9 : 11.5;
    octx.font = `700 ${logicalSide < 220 ? 10.5 : 12.5}px "Inter Variable", Inter, sans-serif`;
    octx.textAlign = "center";
    octx.textBaseline = "middle";
    for (const site of sites) {
      const sx = site.x * logicalSide;
      const sy = site.y * logicalSide;
      octx.beginPath();
      octx.arc(sx, sy, badgeR, 0, Math.PI * 2);
      octx.fillStyle = "rgba(16, 18, 21, 0.84)";
      octx.fill();
      octx.lineWidth = 1;
      octx.strokeStyle = "rgba(229, 180, 91, 0.44)";
      octx.stroke();
      octx.fillStyle = "rgba(229, 180, 91, 0.96)";
      octx.fillText(site.label, sx, sy + 0.5);
    }
    octx.restore();
  }

  staticLayerCache.set(targetCanvas, {
    canvas: offscreen,
    pixelSide,
    logicalSide,
    image,
    imageReady,
    density,
    sitesKey: sKey,
    showCorners,
  });
  return offscreen;
}

function drawMarks(
  ctx: CanvasRenderingContext2D,
  marks: StudioMapMark[] | undefined,
  ox: number,
  oy: number,
  side: number,
  scale: number,
) {
  if (!marks || !marks.length) return;
  for (const m of marks) {
    if (!Number.isFinite(m.x) || !Number.isFinite(m.y)) continue;
    const x = ox + m.x * side;
    const y = oy + m.y * side;
    const r = 5.5 * scale;
    ctx.save();
    if (m.kind === "kill") {
      const age = m.age ?? 0.35;
      const fade = Math.max(0, 1 - age);
      const flight = Math.max(0, Math.min(1, m.progress ?? 1));
      if (
        fade > 0.1 &&
        typeof m.fromX === "number" &&
        typeof m.fromY === "number" &&
        Number.isFinite(m.fromX) &&
        Number.isFinite(m.fromY)
      ) {
        const fx = ox + m.fromX * side;
        const fy = oy + m.fromY * side;
        if (Math.hypot(x - fx, y - fy) > 8) {
          const tx = fx + (x - fx) * flight;
          const ty = fy + (y - fy) * flight;
          const lineGrad = ctx.createLinearGradient(fx, fy, tx, ty);
          lineGrad.addColorStop(0, `rgba(224, 90, 82, ${(0.08 * fade).toFixed(3)})`);
          lineGrad.addColorStop(1, `rgba(245, 232, 198, ${(0.82 * fade).toFixed(3)})`);
          ctx.strokeStyle = lineGrad;
          ctx.lineWidth = (flight < 1 ? 1.9 : 1.45) * scale;
          ctx.setLineDash(flight < 1 ? [] : [4, 3]);
          ctx.beginPath();
          ctx.moveTo(fx, fy);
          ctx.lineTo(tx, ty);
          ctx.stroke();
          ctx.setLineDash([]);
          if (flight < 1) {
            ctx.fillStyle = "#f5e8c6";
            ctx.beginPath();
            ctx.arc(tx, ty, 2.4 * scale, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      if (fade > 0.14 && flight >= 0.85) {
        const pulseR = r * (1.15 + age * 2.35);
        ctx.strokeStyle = `rgba(224, 90, 82, ${(0.58 * fade).toFixed(3)})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(x, y, pulseR, 0, Math.PI * 2);
        ctx.stroke();
        if (age < 0.72) {
          const innerR = r * (0.9 + age * 1.45);
          ctx.strokeStyle = `rgba(245, 232, 198, ${(0.34 * (1 - age / 0.72)).toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(x, y, innerR, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.lineCap = "round";
      ctx.strokeStyle = COLORS.halo;
      ctx.lineWidth = 3.6;
      ctx.beginPath();
      ctx.moveTo(x - r, y - r);
      ctx.lineTo(x + r, y + r);
      ctx.moveTo(x + r, y - r);
      ctx.lineTo(x - r, y + r);
      ctx.stroke();

      ctx.strokeStyle = COLORS.kill;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(x - r, y - r);
      ctx.lineTo(x + r, y + r);
      ctx.moveTo(x + r, y - r);
      ctx.lineTo(x - r, y + r);
      ctx.stroke();
    } else if (m.kind === "ability") {
      const age = m.age ?? 0.25;
      const fade = Math.max(0.18, 1 - age * 0.82);
      const abR = r * (1.1 + age * 1.55);
      ctx.strokeStyle = COLORS.ability;
      ctx.globalAlpha = fade;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, abR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = fade * 0.16;
      ctx.fillStyle = COLORS.ability;
      ctx.fill();
      if (m.abilityName && age < 0.65) {
        ctx.globalAlpha = Math.max(0, 1 - age / 0.65);
        ctx.font = '600 9.5px "Inter Variable", Inter, "PingFang SC", sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = COLORS.halo;
        ctx.strokeText(m.abilityName, x, y - abR - 2);
        ctx.fillStyle = "#d8c8fc";
        ctx.fillText(m.abilityName, x, y - abR - 2);
      }
    } else if (m.kind === "plant" || m.kind === "explode") {
      if (m.kind === "plant" && typeof m.elapsedMs === "number" && m.elapsedMs >= 0 && m.elapsedMs <= 46000) {
        const progress = Math.min(1, m.elapsedMs / 45000);
        const arcR = r * 2.1;
        ctx.strokeStyle = "rgba(229, 180, 91, 0.22)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(x, y, arcR, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeStyle = progress > 0.84 ? COLORS.atk : COLORS.spike;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(x, y, arcR, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * (1 - progress));
        ctx.stroke();
      }
      if (m.kind === "explode") {
        ctx.strokeStyle = COLORS.atk;
        ctx.lineWidth = 1.35;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(x, y, r * 2.2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = COLORS.spike;
      ctx.strokeStyle = COLORS.halo;
      ctx.lineWidth = 1.3;
      ctx.fillRect(-r, -r, r * 2, r * 2);
      ctx.strokeRect(-r, -r, r * 2, r * 2);
    } else if (m.kind === "defuse") {
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = COLORS.frame;
      ctx.strokeStyle = COLORS.defuse;
      ctx.lineWidth = 1.8;
      ctx.fillRect(-r, -r, r * 2, r * 2);
      ctx.strokeRect(-r, -r, r * 2, r * 2);
    }
    ctx.restore();
  }
}

type LabelItem = {
  text: string;
  x: number;
  y: number;
  selected: boolean;
  hovered: boolean;
  color: string;
  accent: string;
  pri: number;
};

type Rect = { x: number; y: number; w: number; h: number };

function overlapArea(a: Rect, b: Rect): number {
  const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  if (ox <= 0) return 0;
  const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (oy <= 0) return 0;
  return ox * oy;
}

function totalOverlap(box: Rect, occupied: Rect[]): number {
  let sum = 0;
  for (let i = 0; i < occupied.length; i++) {
    sum += overlapArea(box, occupied[i]);
  }
  return sum;
}

function drawLabels(
  ctx: CanvasRenderingContext2D,
  labels: LabelItem[],
  occupied: Rect[],
  bounds: Rect,
  markerRadius: number,
  isCompact: boolean,
) {
  if (!labels.length) return;
  labels.sort((a, b) => b.pri - a.pri || a.y - b.y);

  // Expanding radial candidate directions (ring 1 -> ring 2 -> ring 3) so clustered players fan out cleanly.
  const angles = [
    0,
    Math.PI,
    -Math.PI / 2,
    Math.PI / 2,
    -Math.PI / 4,
    (-3 * Math.PI) / 4,
    Math.PI / 4,
    (3 * Math.PI) / 4,
    -Math.PI / 8,
    (-7 * Math.PI) / 8,
    Math.PI / 8,
    (7 * Math.PI) / 8,
  ];
  const rings = [1, 1.85, 2.75, 3.65];

  for (const item of labels) {
    const emphasize = item.selected || item.hovered;
    const fontSize = isCompact ? 10.5 : emphasize ? 12 : 11;
    ctx.font = `${emphasize ? "600" : "500"} ${fontSize}px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif`;
    const tw = ctx.measureText(item.text).width;
    const padX = isCompact ? 4 : 6;
    const bw = Math.ceil(tw + padX * 2);
    const bh = Math.ceil(fontSize + (isCompact ? 4 : 6));
    const baseDist = markerRadius + 6;

    let best: Rect | null = null;
    let bestScore = Infinity;

    for (let rIdx = 0; rIdx < rings.length; rIdx++) {
      const dist = baseDist * rings[rIdx];
      let foundZero = false;
      for (let aIdx = 0; aIdx < angles.length; aIdx++) {
        const ang = angles[aIdx];
        const ux = Math.cos(ang);
        const uy = Math.sin(ang);
        // Position box edge away from marker along ray (ux, uy)
        const cx = item.x + ux * (dist + bw * 0.42);
        const cy = item.y + uy * (dist + bh * 0.55);
        const lx = Math.max(bounds.x, Math.min(bounds.x + bounds.w - bw, cx - bw / 2));
        const ly = Math.max(bounds.y, Math.min(bounds.y + bounds.h - bh, cy - bh / 2));
        const cand: Rect = { x: lx, y: ly, w: bw, h: bh };
        const ov = totalOverlap(cand, occupied);
        const distCost = Math.hypot(lx + bw / 2 - item.x, ly + bh / 2 - item.y);
        const score = ov * 100 + distCost;
        if (score < bestScore) {
          bestScore = score;
          best = cand;
        }
        if (ov === 0) {
          foundZero = true;
          break;
        }
      }
      if (foundZero) break;
    }

    const chosen = best || {
      x: Math.max(bounds.x, Math.min(bounds.x + bounds.w - bw, item.x + baseDist)),
      y: Math.max(bounds.y, Math.min(bounds.y + bounds.h - bh, item.y - bh / 2)),
      w: bw,
      h: bh,
    };
    occupied.push(chosen);

    const anchorX =
      chosen.x + chosen.w < item.x
        ? chosen.x + chosen.w
        : chosen.x > item.x
          ? chosen.x
          : chosen.x + chosen.w / 2;
    const anchorY =
      chosen.y + chosen.h < item.y
        ? chosen.y + chosen.h
        : chosen.y > item.y
          ? chosen.y
          : chosen.y + chosen.h / 2;
    const leaderLen = Math.hypot(anchorX - item.x, anchorY - item.y);

    if (leaderLen > markerRadius + 4) {
      const startOffset = markerRadius + 2;
      const sx = item.x + ((anchorX - item.x) / leaderLen) * startOffset;
      const sy = item.y + ((anchorY - item.y) / leaderLen) * startOffset;
      ctx.save();
      ctx.strokeStyle = emphasize ? COLORS.selected : item.accent;
      ctx.globalAlpha = emphasize ? 0.72 : 0.48;
      ctx.lineWidth = emphasize ? 1.25 : 1;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(anchorX, anchorY);
      ctx.stroke();
      ctx.restore();
    }

    if (!isCompact) {
      ctx.save();
      drawRoundedRectPath(ctx, chosen.x, chosen.y, chosen.w, chosen.h, 3);
      ctx.fillStyle = COLORS.pillBg;
      ctx.fill();
      ctx.strokeStyle = emphasize ? COLORS.selected : COLORS.pillBorder;
      ctx.lineWidth = emphasize ? 1.15 : 0.85;
      ctx.stroke();
      ctx.restore();
    }

    const tx = chosen.x + padX;
    const ty = chosen.y + (chosen.h + fontSize * 0.72) / 2;
    if (isCompact) {
      ctx.lineWidth = 3;
      ctx.lineJoin = "round";
      ctx.strokeStyle = COLORS.halo;
      ctx.strokeText(item.text, tx, ty);
    }
    ctx.fillStyle = item.color;
    ctx.fillText(item.text, tx, ty);
  }
}

type ResolvedMarker = {
  p: StudioMapPlayer;
  trueX: number;
  trueY: number;
  cx: number;
  cy: number;
};

function hashAngle(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 360) * (Math.PI / 180);
}

/**
 * Deterministic screen-space declustering so stacked living agent portraits fan out
 * cleanly with subtle ground-truth anchor tethers rather than obscuring one another.
 */
function resolveMarkerPositions(
  players: StudioMapPlayer[],
  ox: number,
  oy: number,
  side: number,
  cssW: number,
  cssH: number,
  rBase: number,
  useRichBadge: boolean,
): ResolvedMarker[] {
  const resolved: ResolvedMarker[] = [];
  for (const p of players) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    const trueX = ox + p.x * side;
    const trueY = oy + p.y * side;
    if (trueX < -32 || trueX > cssW + 32 || trueY < -32 || trueY > cssH + 32) continue;
    resolved.push({ p, trueX, trueY, cx: trueX, cy: trueY });
  }

  if (!useRichBadge) return resolved;

  const living = resolved.filter(m => m.p.alive);
  if (living.length < 2) return resolved;

  const minDist = rBase * 2.02;
  const maxDrift = rBase * 2.35;
  const minX = ox + rBase + 2;
  const maxX = ox + side - rBase - 2;
  const minY = oy + rBase + 2;
  const maxY = oy + side - rBase - 2;

  for (let iter = 0; iter < 10; iter++) {
    let moved = false;
    for (let i = 0; i < living.length; i++) {
      for (let j = i + 1; j < living.length; j++) {
        const a = living[i];
        const b = living[j];
        let dx = b.cx - a.cx;
        let dy = b.cy - a.cy;
        let dist = Math.hypot(dx, dy);
        if (dist >= minDist) continue;
        moved = true;
        if (dist < 0.01) {
          const ang = hashAngle(`${a.p.id}:${b.p.id}`);
          dx = Math.cos(ang);
          dy = Math.sin(ang);
          dist = 1;
        } else {
          dx /= dist;
          dy /= dist;
        }
        const push = (minDist - dist) * 0.52;
        a.cx -= dx * push;
        a.cy -= dy * push;
        b.cx += dx * push;
        b.cy += dy * push;
      }
    }
    for (const m of living) {
      const driftX = m.cx - m.trueX;
      const driftY = m.cy - m.trueY;
      const drift = Math.hypot(driftX, driftY);
      if (drift > maxDrift) {
        m.cx = m.trueX + (driftX / drift) * maxDrift;
        m.cy = m.trueY + (driftY / drift) * maxDrift;
      }
      if (maxX > minX) m.cx = Math.max(minX, Math.min(maxX, m.cx));
      if (maxY > minY) m.cy = Math.max(minY, Math.min(maxY, m.cy));
    }
    if (!moved) break;
  }

  return resolved;
}

function drawStoryboardTracks(
  ctx: CanvasRenderingContext2D,
  tracks: StoryboardTrack[] | undefined,
  atk: string,
  ox: number,
  oy: number,
  side: number,
  scale: number,
  focusId: string | null,
) {
  if (!tracks || !tracks.length) return;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const tr of tracks) {
    const segs = tr.segments && tr.segments.length ? tr.segments : tr.points.length >= 2 ? [tr.points] : [];
    if (!segs.length) continue;
    const isAtk = tr.team === atk;
    const isFocus = focusId != null && tr.id === focusId;
    const dimmed = focusId != null && !isFocus;
    const baseColor = isAtk ? [224, 90, 82] : [52, 179, 160];
    for (const seg of segs) {
      if (seg.length < 2) continue;
      for (let i = 1; i < seg.length; i++) {
        const a = seg[i - 1];
        const b = seg[i];
        const tNorm = b[2];
        const alpha = dimmed
          ? 0.08 + tNorm * 0.14
          : isFocus
            ? 0.34 + tNorm * 0.6
            : 0.16 + tNorm * 0.48;
        ctx.strokeStyle = `rgba(${baseColor[0]}, ${baseColor[1]}, ${baseColor[2]}, ${alpha.toFixed(3)})`;
        ctx.lineWidth = (isFocus ? 2.4 : 1.55) * scale;
        ctx.beginPath();
        ctx.moveTo(ox + a[0] * side, oy + a[1] * side);
        ctx.lineTo(ox + b[0] * side, oy + b[1] * side);
        ctx.stroke();
      }
      const start = seg[0];
      ctx.fillStyle = `rgba(${baseColor[0]}, ${baseColor[1]}, ${baseColor[2]}, ${dimmed ? 0.25 : 0.72})`;
      ctx.beginPath();
      ctx.arc(ox + start[0] * side, oy + start[1] * side, 2.2 * scale, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

export function drawStudioMap(canvas: HTMLCanvasElement | null, options: StudioMapOptions): StudioMapHit[] {
  if (!canvas) return [];
  const cssW = canvas.clientWidth || Math.round(canvas.getBoundingClientRect().width);
  const cssH = canvas.clientHeight || Math.round(canvas.getBoundingClientRect().height);
  if (cssW <= 0 || cssH <= 0) return [];

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return [];
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = COLORS.bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const variant = options.variant || "replay";
  const isCover = variant === "cover";
  const zoom = Math.max(1, Math.min(3.5, options.viewport?.zoom ?? 1));
  const { ox, oy, side, baseSide, scale } = computeMapLayout(cssW, cssH, variant, options.viewport);
  const zoomMarkerBoost = Math.pow(zoom, 0.22);

  // Blit cached static basemap layer (frame + grid + tinted map + density + sites)
  const staticRenderSide = zoom > 1.35 ? Math.min(1024, Math.round(baseSide * 1.6)) : baseSide;
  const staticCanvas = getOrBuildStaticLayer(
    canvas,
    staticRenderSide,
    dpr,
    options.image ?? null,
    options.sites,
    options.density,
    !isCover || baseSide >= 240,
  );
  if (staticCanvas) {
    ctx.drawImage(staticCanvas, ox, oy, side, side);
  }

  const atk = options.atk || "A";
  const selected = options.selected ?? null;
  const hovered = options.hovered ?? null;
  const focusId = hovered ?? selected;

  if (options.storyboard && options.storyboard.length) {
    drawStoryboardTracks(ctx, options.storyboard, atk, ox, oy, side, scale, focusId);
  }

  drawMarks(ctx, options.marks, ox, oy, side, scale);

  const players = options.players || [];
  const shouldDim = Boolean(options.spotlightDim && focusId);

  if (options.trails) {
    for (const tp of players) {
      if (!tp.trail || tp.trail.length < 2) continue;
      const isSelT = tp.id === selected || tp.id === hovered;
      const tColor = tp.team === atk ? COLORS.atk : COLORS.def;
      ctx.strokeStyle = isSelT ? COLORS.amber : tColor;
      ctx.lineCap = "round";
      const maxWidth = (isSelT ? 2.8 : 2.0) * scale;
      for (let s = 1; s < tp.trail.length; s++) {
        const p0 = tp.trail[s - 1];
        const p1 = tp.trail[s];
        const frac = s / (tp.trail.length - 1);
        ctx.lineWidth = Math.max(0.8, maxWidth * (0.35 + 0.65 * frac));
        ctx.globalAlpha = isSelT ? 0.16 + 0.76 * frac * frac : 0.06 + 0.52 * frac * frac;
        ctx.beginPath();
        ctx.moveTo(ox + p0[0] * side, oy + p0[1] * side);
        ctx.lineTo(ox + p1[0] * side, oy + p1[1] * side);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
  }

  const hits: StudioMapHit[] = [];
  const occupied: Rect[] = [];
  const labels: LabelItem[] = [];
  const useRichBadge = baseSide >= 210;
  const rBase = useRichBadge
    ? (isCover ? 9.8 : 11.2) * scale * zoomMarkerBoost
    : (isCover && baseSide < 210 ? 4.6 : 6.0) * scale;

  const markers = resolveMarkerPositions(players, ox, oy, side, cssW, cssH, rBase, useRichBadge);
  markers.sort((a, b) => {
    const pa = (a.p.id === hovered ? 4 : a.p.id === selected ? 3 : a.p.alive ? 1 : 0);
    const pb = (b.p.id === hovered ? 4 : b.p.id === selected ? 3 : b.p.alive ? 1 : 0);
    return pa - pb;
  });

  // Draw subtle ground-truth anchor tethers beneath declustered portraits
  for (const m of markers) {
    if (!m.p.alive) continue;
    const offsetDist = Math.hypot(m.cx - m.trueX, m.cy - m.trueY);
    if (offsetDist <= 4) continue;
    const color = m.p.team === atk ? COLORS.atk : COLORS.def;
    ctx.save();
    ctx.strokeStyle = "rgba(241, 243, 245, 0.34)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(m.trueX, m.trueY);
    ctx.lineTo(m.cx, m.cy);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.strokeStyle = COLORS.halo;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(m.trueX, m.trueY, 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  for (const m of markers) {
    const p = m.p;
    const cx = m.cx;
    const cy = m.cy;

    const isAtk = p.team === atk;
    const isSel = p.id === selected;
    const isHov = p.id === hovered;
    const isDimmed = shouldDim && !isSel && !isHov && p.alive;
    const color = isAtk ? COLORS.atk : COLORS.def;
    ctx.save();
    if (isDimmed) ctx.globalAlpha = 0.44;

    hits.push({ id: p.id, x: cx, y: cy, r: Math.max(13, Math.round(rBase * 1.55)) });
    occupied.push({
      x: cx - rBase - 3,
      y: cy - rBase - 3,
      w: (rBase + 3) * 2,
      h: (rBase + 3) * 2,
    });

    if (!p.alive) {
      ctx.save();
      const xr = Math.max(5, rBase * 0.72);
      ctx.lineCap = "round";
      ctx.globalAlpha = isSel || isHov ? 0.96 : 0.72;

      // Dark halo for contrast on bright minimap features
      ctx.strokeStyle = COLORS.halo;
      ctx.lineWidth = (useRichBadge ? 4.4 : 3.4) * scale;
      ctx.beginPath();
      ctx.moveTo(cx - xr, cy - xr);
      ctx.lineTo(cx + xr, cy + xr);
      ctx.moveTo(cx + xr, cy - xr);
      ctx.lineTo(cx - xr, cy + xr);
      ctx.stroke();

      ctx.strokeStyle = color;
      ctx.lineWidth = (useRichBadge ? 2.2 : 1.9) * scale;
      ctx.beginPath();
      ctx.moveTo(cx - xr, cy - xr);
      ctx.lineTo(cx + xr, cy + xr);
      ctx.moveTo(cx + xr, cy - xr);
      ctx.lineTo(cx - xr, cy + xr);
      ctx.stroke();

      if (isSel || isHov) {
        ctx.strokeStyle = isSel ? COLORS.selected : COLORS.hover;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(cx, cy, xr + 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    } else {
      if (options.facing && typeof p.heading === "number" && Number.isFinite(p.heading)) {
        const coneR = (isSel || isHov ? 38 : 28) * scale * zoomMarkerBoost;
        const spread = 0.42;
        const grad = ctx.createRadialGradient(cx, cy, rBase * 0.6, cx, cy, coneR);
        grad.addColorStop(
          0,
          isSel || isHov
            ? "rgba(241, 243, 245, 0.42)"
            : isAtk
              ? "rgba(224, 90, 82, 0.34)"
              : "rgba(52, 179, 160, 0.34)",
        );
        grad.addColorStop(1, "rgba(0, 0, 0, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, coneR, p.heading - spread, p.heading + spread);
        ctx.closePath();
        ctx.fill();
      }

      if (isSel || isHov) {
        ctx.save();
        ctx.strokeStyle = isSel ? COLORS.selected : COLORS.hover;
        ctx.lineWidth = isSel ? 2 : 1.4;
        if (isAtk) {
          const ring = rBase + 3.6;
          drawRoundedRectPath(ctx, cx - ring, cy - ring, ring * 2, ring * 2, 4.5);
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rBase + 3.6, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Colorblind-safe team shape: Attacker = rounded square, Defender = circle
      if (useRichBadge && p.agent) {
        const portrait = getAgentPortrait(p.agent, options.onAssetReady);
        const hasPortrait = Boolean(portrait && portrait.complete && portrait.naturalWidth > 0);
        const sq = rBase * 0.96;
        ctx.save();
        if (isAtk) {
          drawRoundedRectPath(ctx, cx - sq, cy - sq, sq * 2, sq * 2, 4);
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rBase, 0, Math.PI * 2);
        }
        ctx.fillStyle = hasPortrait ? "#181c24" : agentTint(p.agent);
        ctx.fill();

        if (hasPortrait && portrait) {
          ctx.save();
          if (isAtk) {
            drawRoundedRectPath(ctx, cx - sq, cy - sq, sq * 2, sq * 2, 4);
          } else {
            ctx.beginPath();
            ctx.arc(cx, cy, rBase, 0, Math.PI * 2);
          }
          ctx.clip();
          const drawR = isAtk ? sq : rBase;
          ctx.drawImage(portrait, cx - drawR, cy - drawR, drawR * 2, drawR * 2);
          ctx.restore();
        } else {
          const badgeText = agentInitials(p.agent);
          ctx.font = `700 ${Math.round(rBase * 0.95)}px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#ffffff";
          ctx.fillText(badgeText, cx, cy + 0.5);
        }

        // Crisp team border + subtle dark outer halo for separation in crowded stacks
        if (isAtk) {
          drawRoundedRectPath(ctx, cx - sq, cy - sq, sq * 2, sq * 2, 4);
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rBase, 0, Math.PI * 2);
        }
        ctx.lineWidth = 2.4;
        ctx.strokeStyle = color;
        ctx.stroke();

        ctx.lineWidth = 1.1;
        ctx.strokeStyle = "rgba(10, 12, 16, 0.78)";
        if (isAtk) {
          const outer = sq + 1.5;
          drawRoundedRectPath(ctx, cx - outer, cy - outer, outer * 2, outer * 2, 4.5);
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rBase + 1.5, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      } else {
        ctx.fillStyle = color;
        ctx.strokeStyle = COLORS.halo;
        ctx.lineWidth = 1.6;
        if (isAtk) {
          const sq = rBase * 0.95;
          drawRoundedRectPath(ctx, cx - sq, cy - sq, sq * 2, sq * 2, 2.5);
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rBase, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      if (options.facing && typeof p.heading === "number" && Number.isFinite(p.heading)) {
        const nx = cx + Math.cos(p.heading) * (rBase + 3.4 * scale);
        const ny = cy + Math.sin(p.heading) * (rBase + 3.4 * scale);
        ctx.fillStyle = isSel || isHov ? COLORS.selected : COLORS.text;
        ctx.beginPath();
        ctx.arc(nx, ny, 2.0 * scale, 0, Math.PI * 2);
        ctx.fill();
      }

      if (p.hasSpike && useRichBadge) {
        const sx = cx + rBase * 0.78;
        const sy = cy - rBase * 0.78;
        const sr = Math.max(3.6, 4.2 * scale);
        ctx.save();
        ctx.translate(sx, sy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = COLORS.spike;
        ctx.strokeStyle = COLORS.halo;
        ctx.lineWidth = 1.4;
        ctx.fillRect(-sr * 0.72, -sr * 0.72, sr * 1.44, sr * 1.44);
        ctx.strokeRect(-sr * 0.72, -sr * 0.72, sr * 1.44, sr * 1.44);
        ctx.restore();
      }
    }
    ctx.restore();

    const showThisLabel =
      p.name &&
      (options.labels === "all" ||
        (options.labels === "selected" && (isSel || isHov)));
    if (showThisLabel) {
      labels.push({
        text: p.name,
        x: cx,
        y: cy,
        selected: isSel,
        hovered: isHov,
        color: isSel || isHov ? COLORS.selected : p.alive ? COLORS.text : COLORS.textMuted,
        accent: color,
        pri: isHov ? 3 : isSel ? 2 : p.alive ? 1 : 0,
      });
    }
  }

  drawLabels(
    ctx,
    labels,
    occupied,
    { x: 6, y: 6, w: cssW - 12, h: cssH - 12 },
    rBase,
    isCover,
  );
  if (options.telestrator && (options.telestrator.strokes.length > 0 || options.telestrator.draft)) {
    drawTelestratorLayer(
      ctx,
      options.telestrator.strokes,
      options.telestrator.draft,
      ox,
      oy,
      side,
      scale,
    );
  }
  return hits;
}
