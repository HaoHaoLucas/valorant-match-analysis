import type {
  ReplayAbilitySnapshot,
  ReplayEvent,
  ReplayStateTuple,
  RoundReplayPayload,
} from "../api";
import { ribHeadingToPlotAngle, ribToUnit } from "./projection";
import type { StudioMapHit, StudioMapMark, StudioMapPlayer, StudioMapViewport } from "./studioMap";

export const DEFAULT_VIEWPORT: StudioMapViewport = { zoom: 1, panX: 0, panY: 0 };
export const MIN_ZOOM = 1;
export const MAX_ZOOM = 3.5;

export function posAt(
  pts: [number, number, number, number | null, number | null][],
  ms: number,
): { x: number; y: number; vx: number | null; vy: number | null } | null {
  if (!pts.length) return null;
  if (ms <= pts[0][0]) return { x: pts[0][1], y: pts[0][2], vx: pts[0][3], vy: pts[0][4] };
  const last = pts[pts.length - 1];
  if (ms >= last[0]) return { x: last[1], y: last[2], vx: last[3], vy: last[4] };
  let lo = 0;
  let hi = pts.length - 1;
  while (lo < hi - 1) {
    const mid = (lo + hi) >> 1;
    if (pts[mid][0] <= ms) lo = mid;
    else hi = mid;
  }
  const a = pts[lo];
  const b = pts[hi];
  const gap = b[0] - a[0];
  if (gap <= 0 || gap > 2600) return { x: a[1], y: a[2], vx: a[3], vy: a[4] };
  const f = (ms - a[0]) / gap;
  return {
    x: a[1] + (b[1] - a[1]) * f,
    y: a[2] + (b[2] - a[2]) * f,
    vx: a[3] != null && b[3] != null ? a[3] + (b[3] - a[3]) * f : (a[3] ?? b[3]),
    vy: a[4] != null && b[4] != null ? a[4] + (b[4] - a[4]) * f : (a[4] ?? b[4]),
  };
}

export function stateAt(
  rows: ReplayStateTuple[],
  ms: number,
): {
  alive: boolean;
  hp: number | null;
  armor: number | null;
  weapon: string | null;
  money: number | null;
  loadout: number | null;
} {
  if (!rows.length) {
    return { alive: true, hp: 100, armor: null, weapon: null, money: null, loadout: null };
  }
  let lo = 0;
  let hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid][0] <= ms) lo = mid + 1;
    else hi = mid;
  }
  const r = rows[Math.max(0, lo - 1)];
  const alive = r[1] === 1;
  const rawHp = r[2];
  const hp = rawHp == null ? null : alive ? Math.max(0, rawHp) : 0;
  return {
    alive,
    hp,
    armor: r[3] ?? null,
    weapon: r[4] ?? null,
    money: r[5] ?? null,
    loadout: r[6] ?? null,
  };
}

export function abilitiesAt(rows: ReplayAbilitySnapshot[] | undefined, ms: number): [string, number][] {
  if (!rows || !rows.length || ms < rows[0][0]) return [];
  let lo = 0;
  let hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid][0] <= ms) lo = mid + 1;
    else hi = mid;
  }
  return rows[Math.max(0, lo - 1)][1] || [];
}

/**
 * Compute dynamic map players and active event marks directly for any timestamp `ms`.
 * Used inside the rAF loop so canvas frames render at 60fps without React re-renders.
 */
export function computeMapFrame(
  replay: RoundReplayPayload | null,
  ms: number,
  options: { showTrails: boolean; showCasts: boolean },
): { players: StudioMapPlayer[]; marks: StudioMapMark[] } {
  if (!replay) return { players: [], marks: [] };
  const bounds = replay.geometry.bounds;
  const players: StudioMapPlayer[] = [];

  for (const p of Object.values(replay.players)) {
    const track = replay.tracks[p.id];
    const st = stateAt(track?.s || [], ms);
    const pos = posAt(track?.p || [], ms);
    if (!pos) continue;
    const [ux, uy] = ribToUnit(pos.x, pos.y, bounds, replay.map_name);
    const heading =
      pos.vx != null && pos.vy != null
        ? ribHeadingToPlotAngle(pos.vx, pos.vy, bounds, replay.map_name)
        : null;
    let trail: [number, number][] | undefined;
    if (options.showTrails && track?.p.length) {
      const fromMs = ms - 5000;
      trail = [];
      for (let i = 0; i < track.p.length; i++) {
        const sample = track.p[i];
        if (sample[0] > ms) break;
        if (sample[0] >= fromMs) {
          trail.push(ribToUnit(sample[1], sample[2], bounds, replay.map_name));
        }
      }
      trail.push([ux, uy]);
    }
    players.push({
      id: p.id,
      name: p.name,
      team: p.team,
      agent: p.agent,
      x: ux,
      y: uy,
      alive: st.alive,
      hasSpike: st.alive && st.weapon === "spike",
      heading,
      trail,
    });
  }

  const marks: StudioMapMark[] = [];
  for (let i = 0; i < replay.events.length; i++) {
    const ev = replay.events[i];
    if (ev.type === "ability" && !options.showCasts) continue;
    const dt = ms - ev.action_ms;
    const isObjective = ev.type === "plant" || ev.type === "defuse" || ev.type === "explode";
    const resolvedAfterPlant =
      ev.type === "plant" &&
      replay.events.some(
        other =>
          (other.type === "defuse" || other.type === "explode") &&
          other.action_ms >= ev.action_ms &&
          ms >= other.action_ms,
      );
    const show =
      ev.type === "plant"
        ? dt >= 0 && dt <= 60000 && !resolvedAfterPlant
        : isObjective
          ? dt >= 0 && dt <= 60000
          : dt >= -250 && dt <= 2200;
    if (!show) continue;
    const raw = ev.target_pos || ev.pos;
    if (!raw) continue;
    const [ux, uy] = ribToUnit(raw[0], raw[1], bounds, replay.map_name);
    const mark: StudioMapMark = { x: ux, y: uy, kind: ev.type };
    if (ev.type === "kill") {
      mark.age = Math.max(0, Math.min(1, dt / 2200));
      if (ev.pos && ev.target_pos) {
        const [fx, fy] = ribToUnit(ev.pos[0], ev.pos[1], bounds, replay.map_name);
        mark.fromX = fx;
        mark.fromY = fy;
      }
    } else if (ev.type === "ability") {
      mark.age = Math.max(0, Math.min(1, dt / 2200));
    } else if (ev.type === "plant") {
      mark.elapsedMs = Math.max(0, dt);
    }
    marks.push(mark);
  }

  return { players, marks };
}

/** True when any discrete state-changing event falls in `(fromMs, toMs]`. */
export function hasDiscreteEventBetween(events: ReplayEvent[], fromMs: number, toMs: number): boolean {
  if (toMs <= fromMs || !events.length) return false;
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    if (ev.type === "ability") continue;
    if (ev.action_ms > fromMs && ev.action_ms <= toMs) return true;
  }
  return false;
}

export function clampViewport(
  viewport: StudioMapViewport,
  cssW: number,
  cssH: number,
): StudioMapViewport {
  const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number.isFinite(viewport.zoom) ? viewport.zoom : 1));
  if (zoom <= 1.001) return { zoom: 1, panX: 0, panY: 0 };
  const baseSide = Math.max(40, Math.floor(Math.min(cssW - 8, cssH - 8)));
  const scaledSide = baseSide * zoom;
  const maxPanX = Math.max(0, (scaledSide - Math.min(cssW, baseSide)) / 2 + 24);
  const maxPanY = Math.max(0, (scaledSide - Math.min(cssH, baseSide)) / 2 + 24);
  const panX = Math.max(-maxPanX, Math.min(maxPanX, viewport.panX));
  const panY = Math.max(-maxPanY, Math.min(maxPanY, viewport.panY));
  return { zoom, panX, panY };
}

/** Zoom smoothly while keeping the map point under `(cursorX, cursorY)` anchored. */
export function zoomViewportAt(
  viewport: StudioMapViewport,
  nextZoomRaw: number,
  cursorX: number,
  cursorY: number,
  cssW: number,
  cssH: number,
): StudioMapViewport {
  const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, nextZoomRaw));
  if (nextZoom <= 1.001) return { zoom: 1, panX: 0, panY: 0 };
  const curZoom = Math.max(MIN_ZOOM, viewport.zoom);
  const ratio = nextZoom / curZoom;
  const cx = cssW / 2;
  const cy = cssH / 2;
  const dx = cursorX - cx;
  const dy = cursorY - cy;
  const panX = dx - (dx - viewport.panX) * ratio;
  const panY = dy - (dy - viewport.panY) * ratio;
  return clampViewport({ zoom: nextZoom, panX, panY }, cssW, cssH);
}

export function findHitPlayer(hits: StudioMapHit[], x: number, y: number): StudioMapHit | null {
  let best: StudioMapHit | null = null;
  let bestDist = Infinity;
  for (let i = 0; i < hits.length; i++) {
    const hit = hits[i];
    const d = Math.hypot(x - hit.x, y - hit.y);
    if (d <= hit.r && d < bestDist) {
      best = hit;
      bestDist = d;
    }
  }
  return best;
}
