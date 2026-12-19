/**
 * Tactical Telestrator drawing primitives & composite PNG frame exporter.
 * All stroke coordinates are normalized to map unit space [0, 1] so drawings
 * scale and pan cleanly alongside the 2D tactical map viewport.
 */

import type { StudioMapViewport } from "./studioMap";

export type TelestratorTool = "arrow" | "freehand" | "zone" | "pin";
export type TelestratorColor = "atk" | "def" | "obj" | "neutral";

export type TelestratorStroke =
  | {
      id: string;
      kind: "arrow";
      color: TelestratorColor;
      from: [number, number];
      to: [number, number];
    }
  | {
      id: string;
      kind: "freehand";
      color: TelestratorColor;
      points: [number, number][];
    }
  | {
      id: string;
      kind: "zone";
      color: TelestratorColor;
      center: [number, number];
      radius: number;
    }
  | {
      id: string;
      kind: "pin";
      color: TelestratorColor;
      pos: [number, number];
      index: number;
    };

export const TELESTRATOR_COLORS: Record<TelestratorColor, { stroke: string; fill: string; label: string }> = {
  atk: { stroke: "#E05A52", fill: "rgba(224, 90, 82, 0.16)", label: "进攻红" },
  def: { stroke: "#34B3A0", fill: "rgba(52, 179, 160, 0.16)", label: "防守青" },
  obj: { stroke: "#E5B45B", fill: "rgba(229, 180, 91, 0.18)", label: "目标金" },
  neutral: { stroke: "#F1F3F5", fill: "rgba(241, 243, 245, 0.14)", label: "白线" },
};

export function computeMapLayout(
  cssW: number,
  cssH: number,
  variant: "replay" | "cover" | "spatial" = "replay",
  viewport?: StudioMapViewport,
): { ox: number; oy: number; side: number; baseSide: number; scale: number } {
  const isCover = variant === "cover";
  const pad = isCover ? 6 : 4;
  const baseSide = Math.max(40, Math.floor(Math.min(cssW - pad * 2, cssH - pad * 2)));
  const zoom = Math.max(1, Math.min(3.5, viewport?.zoom ?? 1));
  const panX = zoom > 1.001 ? viewport?.panX ?? 0 : 0;
  const panY = zoom > 1.001 ? viewport?.panY ?? 0 : 0;
  const side = baseSide * zoom;
  const ox = Math.floor((cssW - side) / 2 + panX);
  const oy = Math.floor((cssH - side) / 2 + panY);
  const scale = Math.max(0.78, Math.min(1.25, baseSide / 500));
  return { ox, oy, side, baseSide, scale };
}

export function canvasPointToUnit(
  px: number,
  py: number,
  cssW: number,
  cssH: number,
  viewport?: StudioMapViewport,
  variant: "replay" | "cover" | "spatial" = "replay",
): [number, number] {
  const { ox, oy, side } = computeMapLayout(cssW, cssH, variant, viewport);
  const ux = Math.max(0, Math.min(1, (px - ox) / Math.max(1, side)));
  const uy = Math.max(0, Math.min(1, (py - oy) / Math.max(1, side)));
  return [Number(ux.toFixed(4)), Number(uy.toFixed(4))];
}

function drawOneStroke(
  ctx: CanvasRenderingContext2D,
  s: TelestratorStroke,
  ox: number,
  oy: number,
  side: number,
  scale: number,
  isDraft: boolean,
) {
  const palette = TELESTRATOR_COLORS[s.color] || TELESTRATOR_COLORS.obj;
  ctx.save();
  ctx.globalAlpha = isDraft ? 0.85 : 0.96;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (s.kind === "arrow") {
    const x1 = ox + s.from[0] * side;
    const y1 = oy + s.from[1] * side;
    const x2 = ox + s.to[0] * side;
    const y2 = oy + s.to[1] * side;
    const dist = Math.hypot(x2 - x1, y2 - y1);
    if (dist < 4) {
      ctx.restore();
      return;
    }
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const headLen = Math.max(9, 12 * scale);

    // Subtle dark backing halo for crisp readability over bright walls
    ctx.strokeStyle = "rgba(10, 12, 16, 0.72)";
    ctx.lineWidth = 4.6 * scale;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.strokeStyle = palette.stroke;
    ctx.lineWidth = 2.4 * scale;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2 - Math.cos(ang) * headLen * 0.45, y2 - Math.sin(ang) * headLen * 0.45);
    ctx.stroke();

    ctx.fillStyle = palette.stroke;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - Math.cos(ang - 0.44) * headLen, y2 - Math.sin(ang - 0.44) * headLen);
    ctx.lineTo(x2 - Math.cos(ang + 0.44) * headLen, y2 - Math.sin(ang + 0.44) * headLen);
    ctx.closePath();
    ctx.fill();
  } else if (s.kind === "freehand") {
    if (s.points.length < 2) {
      ctx.restore();
      return;
    }
    ctx.beginPath();
    ctx.moveTo(ox + s.points[0][0] * side, oy + s.points[0][1] * side);
    for (let i = 1; i < s.points.length; i++) {
      ctx.lineTo(ox + s.points[i][0] * side, oy + s.points[i][1] * side);
    }
    ctx.strokeStyle = "rgba(10, 12, 16, 0.68)";
    ctx.lineWidth = 4.4 * scale;
    ctx.stroke();

    ctx.strokeStyle = palette.stroke;
    ctx.lineWidth = 2.2 * scale;
    ctx.stroke();
  } else if (s.kind === "zone") {
    const cx = ox + s.center[0] * side;
    const cy = oy + s.center[1] * side;
    const r = Math.max(8, s.radius * side);
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = palette.fill;
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = palette.stroke;
    ctx.lineWidth = 1.6 * scale;
    ctx.stroke();
    ctx.setLineDash([]);
  } else if (s.kind === "pin") {
    const px = ox + s.pos[0] * side;
    const py = oy + s.pos[1] * side;
    const r = Math.max(9.5, 11 * scale);
    ctx.fillStyle = "#101318";
    ctx.strokeStyle = palette.stroke;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = palette.stroke;
    ctx.font = `700 ${Math.round(r * 1.05)}px "Inter Variable", Inter, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(s.index), px, py + 0.5);
  }
  ctx.restore();
}

export function drawTelestratorLayer(
  ctx: CanvasRenderingContext2D,
  strokes: TelestratorStroke[] | undefined,
  draft: TelestratorStroke | null | undefined,
  ox: number,
  oy: number,
  side: number,
  scale: number,
): void {
  if (strokes && strokes.length) {
    for (let i = 0; i < strokes.length; i++) {
      drawOneStroke(ctx, strokes[i], ox, oy, side, scale, false);
    }
  }
  if (draft) {
    drawOneStroke(ctx, draft, ox, oy, side, scale, true);
  }
}

export type CompositeFrameMeta = {
  matchLabel: string;
  mapLabel: string;
  roundLabel: string;
  scoreLabel: string;
  clockLabel: string;
  wpLabel?: string;
};

/**
 * Render a broadcast-ready PNG frame combining the live tactical map canvas
 * with a crisp top/bottom telemetry bar. Returns a dataURL or triggers download.
 */
export function buildCompositeFrameDataUrl(
  mapCanvas: HTMLCanvasElement,
  meta: CompositeFrameMeta,
  targetMaxWidth = 960,
): string | null {
  if (!mapCanvas.width || !mapCanvas.height) return null;
  const headerH = 44;
  const footerH = 30;
  const aspect = mapCanvas.height / mapCanvas.width;
  const outW = Math.min(targetMaxWidth, Math.max(640, mapCanvas.width));
  const mapH = Math.round(outW * aspect);
  const outH = headerH + mapH + footerH;

  const off = document.createElement("canvas");
  off.width = outW;
  off.height = outH;
  const ctx = off.getContext("2d");
  if (!ctx) return null;

  ctx.fillStyle = "#0e1116";
  ctx.fillRect(0, 0, outW, outH);

  // Header bar
  ctx.fillStyle = "#15181c";
  ctx.fillRect(0, 0, outW, headerH);
  ctx.fillStyle = "#e5484d";
  ctx.fillRect(0, headerH - 2, outW, 2);

  ctx.fillStyle = "#f1f3f5";
  ctx.font = '700 15px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif';
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(`${meta.roundLabel} · ${meta.mapLabel} · ${meta.matchLabel}`, 16, headerH / 2);

  ctx.font = '600 13px "Cascadia Mono", Consolas, monospace';
  ctx.textAlign = "right";
  ctx.fillStyle = "#e5b45b";
  ctx.fillText(
    `${meta.scoreLabel}  ·  T+${meta.clockLabel}${meta.wpLabel ? `  ·  ${meta.wpLabel}` : ""}`,
    outW - 16,
    headerH / 2,
  );

  // Tactical map image
  ctx.drawImage(mapCanvas, 0, headerH, outW, mapH);

  // Footer attribution
  ctx.fillStyle = "#121519";
  ctx.fillRect(0, headerH + mapH, outW, footerH);
  ctx.fillStyle = "#868f9c";
  ctx.font = '500 11px "Cascadia Mono", Consolas, monospace';
  ctx.textAlign = "left";
  ctx.fillText("TACTICAL STUDIO · 2D REPLAY FRAME (rib.gg ~1 Hz)", 16, headerH + mapH + footerH / 2);
  ctx.textAlign = "right";
  ctx.fillText("VALORANT MATCH ANALYSIS", outW - 16, headerH + mapH + footerH / 2);

  try {
    return off.toDataURL("image/png", 0.92);
  } catch {
    return null;
  }
}

export function downloadDataUrl(dataUrl: string, filename: string): void {
  const link = document.createElement("a");
  link.href = dataUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
