/**
 * Obsidian Cartography 2D Tactical Canvas Renderer.
 * Reuses the project's /minimaps/<map>.png assets with a cached on-the-fly dark cartographic tint
 * matching Tactical Studio's constant-dark map stage across all 10 maps.
 */

export type StudioMapSite = {
  label: string;
  x: number; // unit [0, 1]
  y: number; // unit [0, 1]
};

export type StudioMapPlayer = {
  id: string;
  name: string;
  team: string;
  x: number; // unit [0, 1]
  y: number; // unit [0, 1]
  alive: boolean;
  heading?: number | null; // radians in canvas space
  trail?: [number, number][]; // unit [0, 1] points
};

export type StudioMapMark = {
  x: number; // unit [0, 1]
  y: number; // unit [0, 1]
  kind: "kill" | "plant" | "defuse" | "explode" | "ability";
};

export type StudioMapHit = {
  id: string;
  x: number;
  y: number;
  r: number;
};

export type StudioMapOptions = {
  variant?: "replay" | "cover" | "spatial";
  image?: HTMLCanvasElement | HTMLImageElement | null;
  sites?: StudioMapSite[];
  players?: StudioMapPlayer[];
  atk?: string;
  selected?: string | null;
  labels?: "all" | "selected" | "none";
  trails?: boolean;
  facing?: boolean;
  density?: [number, number][];
  marks?: StudioMapMark[];
};

const COLORS = {
  bg: "#08090B",
  frame: "#0C0E12",
  grid: "rgba(255, 255, 255, 0.04)",
  border: "rgba(255, 255, 255, 0.09)",
  corner: "rgba(242, 239, 233, 0.28)",
  atk: "#E88264",
  def: "#4FC4B6",
  selected: "#F2EFE9",
  amber: "#E5B45B",
  kill: "#F0786C",
  ability: "#B696F2",
  spike: "#E5B45B",
  defuse: "#4FC4B6",
  text: "#F2EFE9",
  textMuted: "#89909B",
  halo: "#08090B",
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

function drawDensity(ctx: CanvasRenderingContext2D, points: [number, number][] | undefined, ox: number, oy: number, side: number) {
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

function drawFrame(ctx: CanvasRenderingContext2D, ox: number, oy: number, side: number, showCorners: boolean) {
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
    const r = 5 * scale;
    ctx.save();
    if (m.kind === "kill") {
      ctx.strokeStyle = COLORS.kill;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      ctx.moveTo(x - r, y - r);
      ctx.lineTo(x + r, y + r);
      ctx.moveTo(x + r, y - r);
      ctx.lineTo(x - r, y + r);
      ctx.stroke();
    } else if (m.kind === "ability") {
      ctx.strokeStyle = COLORS.ability;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, r + 1.2, 0, Math.PI * 2);
      ctx.stroke();
    } else if (m.kind === "plant" || m.kind === "explode") {
      if (m.kind === "explode") {
        ctx.strokeStyle = COLORS.atk;
        ctx.lineWidth = 1.25;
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
      ctx.lineWidth = 1.2;
      ctx.fillRect(-r, -r, r * 2, r * 2);
      ctx.strokeRect(-r, -r, r * 2, r * 2);
    } else if (m.kind === "defuse") {
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = COLORS.frame;
      ctx.strokeStyle = COLORS.defuse;
      ctx.lineWidth = 1.7;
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
  color: string;
  pri: number;
};

type Rect = { x: number; y: number; w: number; h: number };

function drawLabels(
  ctx: CanvasRenderingContext2D,
  labels: LabelItem[],
  occupied: Rect[],
  bounds: Rect,
  scale: number,
) {
  if (!labels.length) return;
  labels.sort((a, b) => b.pri - a.pri);
  const offsets: [number, number][] = [
    [1, 0],
    [-1, 0],
    [0, -1],
    [0, 1],
    [1, -1],
    [-1, -1],
    [1, 1],
    [-1, 1],
    [1, -2],
    [-1, -2],
    [1, 2],
    [-1, 2],
  ];

  const overlaps = (box: Rect) =>
    occupied.some(
      o => box.x < o.x + o.w && box.x + box.w > o.x && box.y < o.y + o.h && box.y + box.h > o.y,
    );

  for (const item of labels) {
    const fontSize = item.selected ? 11.5 : 10.5;
    ctx.font = `${item.selected ? "600" : "500"} ${fontSize}px "Inter Variable", Inter, "Microsoft YaHei", sans-serif`;
    const tw = ctx.measureText(item.text).width;
    const bw = tw + 6;
    const bh = fontSize + 4;
    const gap = 9 * scale;
    let chosen: Rect | null = null;

    for (const [dx, dy] of offsets) {
      const lx = dx > 0 ? item.x + gap : dx < 0 ? item.x - gap - bw : item.x - bw / 2;
      const ly = item.y + dy * (bh + 2) - bh / 2;
      const cand: Rect = { x: lx, y: ly, w: bw, h: bh };
      if (
        cand.x >= bounds.x &&
        cand.x + cand.w <= bounds.x + bounds.w &&
        cand.y >= bounds.y &&
        cand.y + cand.h <= bounds.y + bounds.h &&
        !overlaps(cand)
      ) {
        chosen = cand;
        break;
      }
    }

    if (!chosen) {
      const cx = Math.max(bounds.x, Math.min(bounds.x + bounds.w - bw, item.x + gap));
      const cy = Math.max(bounds.y, Math.min(bounds.y + bounds.h - bh, item.y - bh / 2));
      chosen = { x: cx, y: cy, w: bw, h: bh };
    }
    occupied.push(chosen);

    const anchorX =
      chosen.x + chosen.w < item.x
        ? chosen.x + chosen.w
        : chosen.x > item.x
          ? chosen.x
          : chosen.x + chosen.w / 2;
    const anchorY = chosen.y + chosen.h / 2;
    if (Math.hypot(anchorX - item.x, anchorY - item.y) > gap + 6) {
      ctx.strokeStyle = item.color;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(item.x, item.y);
      ctx.lineTo(anchorX, anchorY);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    const tx = chosen.x + 3;
    const ty = chosen.y + fontSize + 1;
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.strokeStyle = COLORS.halo;
    ctx.strokeText(item.text, tx, ty);
    ctx.fillStyle = item.color;
    ctx.fillText(item.text, tx, ty);
  }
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
  const pad = isCover ? 6 : 4;
  const side = Math.max(40, Math.floor(Math.min(cssW - pad * 2, cssH - pad * 2)));
  const ox = Math.floor((cssW - side) / 2);
  const oy = Math.floor((cssH - side) / 2);
  const scale = Math.max(0.75, Math.min(1.25, side / 480));

  drawFrame(ctx, ox, oy, side, !isCover || side >= 240);

  if (options.image) {
    const ready =
      options.image instanceof HTMLCanvasElement
        ? options.image.width > 0
        : options.image.complete && options.image.naturalWidth > 0;
    if (ready) ctx.drawImage(options.image, ox, oy, side, side);
  }

  drawDensity(ctx, options.density, ox, oy, side);

  if (options.sites && options.sites.length) {
    ctx.save();
    ctx.font = `700 ${side < 220 ? 11 : 15}px Rajdhani, "Inter Variable", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(229, 180, 91, 0.88)";
    ctx.strokeStyle = COLORS.halo;
    ctx.lineWidth = 3;
    for (const site of options.sites) {
      const sx = ox + site.x * side;
      const sy = oy + site.y * side;
      ctx.strokeText(site.label, sx, sy);
      ctx.fillText(site.label, sx, sy);
    }
    ctx.restore();
  }

  drawMarks(ctx, options.marks, ox, oy, side, scale);

  const players = options.players || [];
  const atk = options.atk || "A";
  const selected = options.selected ?? null;

  if (options.trails) {
    for (const tp of players) {
      if (!tp.trail || tp.trail.length < 2) continue;
      const isSelT = tp.id === selected;
      const tColor = tp.team === atk ? COLORS.atk : COLORS.def;
      ctx.strokeStyle = isSelT ? COLORS.amber : tColor;
      ctx.lineCap = "round";
      ctx.lineWidth = (isSelT ? 2.4 : 1.7) * scale;
      for (let s = 1; s < tp.trail.length; s++) {
        const p0 = tp.trail[s - 1];
        const p1 = tp.trail[s];
        const frac = s / (tp.trail.length - 1);
        ctx.globalAlpha = isSelT ? 0.28 + 0.65 * frac : 0.1 + 0.45 * frac;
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
  const rBase = (isCover && side < 240 ? 4.4 : 5.6) * scale;

  for (const p of players) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    const cx = ox + p.x * side;
    const cy = oy + p.y * side;
    const isAtk = p.team === atk;
    const isSel = p.id === selected;
    const color = isAtk ? COLORS.atk : COLORS.def;

    hits.push({ id: p.id, x: cx, y: cy, r: Math.max(11, Math.round(rBase * 2)) });
    occupied.push({ x: cx - rBase - 3, y: cy - rBase - 3, w: (rBase + 3) * 2, h: (rBase + 3) * 2 });

    if (!p.alive) {
      ctx.save();
      ctx.globalAlpha = isSel ? 0.95 : 0.6;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.9 * scale;
      const xr = rBase * 0.85;
      ctx.beginPath();
      ctx.moveTo(cx - xr, cy - xr);
      ctx.lineTo(cx + xr, cy + xr);
      ctx.moveTo(cx + xr, cy - xr);
      ctx.lineTo(cx - xr, cy + xr);
      ctx.stroke();
      if (isSel) {
        ctx.strokeStyle = COLORS.amber;
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(cx, cy, rBase + 4, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    } else {
      if (options.facing && typeof p.heading === "number" && Number.isFinite(p.heading)) {
        const coneR = (isSel ? 34 : 24) * scale;
        const spread = 0.42;
        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, coneR);
        grad.addColorStop(
          0,
          isSel
            ? "rgba(229, 180, 91, 0.46)"
            : isAtk
              ? "rgba(232, 130, 100, 0.34)"
              : "rgba(79, 196, 182, 0.34)",
        );
        grad.addColorStop(1, "rgba(0, 0, 0, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, coneR, p.heading - spread, p.heading + spread);
        ctx.closePath();
        ctx.fill();
      }

      if (isSel) {
        ctx.strokeStyle = COLORS.selected;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, rBase + 4.2, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = color;
      ctx.strokeStyle = COLORS.halo;
      ctx.lineWidth = 1.6;
      if (isAtk) {
        const sq = rBase * 0.95;
        ctx.fillRect(cx - sq, cy - sq, sq * 2, sq * 2);
        ctx.strokeRect(cx - sq, cy - sq, sq * 2, sq * 2);
      } else {
        ctx.beginPath();
        ctx.arc(cx, cy, rBase, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      if (options.facing && typeof p.heading === "number" && Number.isFinite(p.heading)) {
        const nx = cx + Math.cos(p.heading) * (rBase + 3.2 * scale);
        const ny = cy + Math.sin(p.heading) * (rBase + 3.2 * scale);
        ctx.fillStyle = isSel ? COLORS.amber : COLORS.text;
        ctx.beginPath();
        ctx.arc(nx, ny, 1.8 * scale, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (p.name && (options.labels === "all" || (options.labels === "selected" && isSel))) {
      labels.push({
        text: p.name,
        x: cx,
        y: cy,
        selected: isSel,
        color: isSel ? COLORS.amber : p.alive ? COLORS.text : COLORS.textMuted,
        pri: isSel ? 2 : p.alive ? 1 : 0,
      });
    }
  }

  drawLabels(ctx, labels, occupied, { x: 4, y: 4, w: cssW - 8, h: cssH - 8 }, scale);
  return hits;
}
