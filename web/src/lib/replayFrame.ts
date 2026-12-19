import type {
  CurvePoint,
  ReplayAbilitySnapshot,
  ReplayEvent,
  ReplayStateTuple,
  RoundReplayPayload,
} from "../api";
import { abilityName } from "./display";
import { ribHeadingToPlotAngle, ribToUnit } from "./projection";
import type {
  StoryboardTrack,
  StudioMapHit,
  StudioMapMark,
  StudioMapPlayer,
  StudioMapViewport,
} from "./studioMap";

export const DEFAULT_VIEWPORT: StudioMapViewport = { zoom: 1, panX: 0, panY: 0 };
export const MIN_ZOOM = 1;
export const MAX_ZOOM = 3.5;

/**
 * Shortest-arc angular interpolation (Slerp) for 2D facing vectors.
 * Prevents view cones from collapsing through zero during 180-degree snap turns.
 */
export function interpolateHeading(
  vxA: number | null,
  vyA: number | null,
  vxB: number | null,
  vyB: number | null,
  f: number,
): [number | null, number | null] {
  if (vxA == null || vyA == null) return [vxB, vyB];
  if (vxB == null || vyB == null) return [vxA, vyA];
  const lenA = Math.hypot(vxA, vyA);
  const lenB = Math.hypot(vxB, vyB);
  if (lenA < 1e-6) return [vxB, vyB];
  if (lenB < 1e-6) return [vxA, vyA];
  const a0 = Math.atan2(vyA, vxA);
  const a1 = Math.atan2(vyB, vxB);
  let delta = a1 - a0;
  while (delta > Math.PI) delta -= Math.PI * 2;
  while (delta < -Math.PI) delta += Math.PI * 2;
  const angle = a0 + delta * f;
  return [Math.cos(angle), Math.sin(angle)];
}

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
  const [vx, vy] = interpolateHeading(a[3], a[4], b[3], b[4], f);
  return {
    x: a[1] + (b[1] - a[1]) * f,
    y: a[2] + (b[2] - a[2]) * f,
    vx,
    vy,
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
    const mark: StudioMapMark = {
      x: ux,
      y: uy,
      kind: ev.type,
      actorName: replay.players[ev.actor_id]?.name,
      targetName: replay.players[ev.target_id]?.name,
    };
    if (ev.type === "kill") {
      mark.age = Math.max(0, Math.min(1, dt / 2200));
      mark.progress = Math.max(0, Math.min(1, dt / 220));
      if (ev.pos && ev.target_pos) {
        const [fx, fy] = ribToUnit(ev.pos[0], ev.pos[1], bounds, replay.map_name);
        mark.fromX = fx;
        mark.fromY = fy;
      }
    } else if (ev.type === "ability") {
      mark.age = Math.max(0, Math.min(1, dt / 2200));
      if (ev.ability) mark.abilityName = abilityName(ev.ability);
    } else if (ev.type === "plant") {
      mark.elapsedMs = Math.max(0, dt);
    }
    marks.push(mark);
  }

  return { players, marks };
}

export const MAX_TRACK_GAP_MS = 2600;
export const MAX_CURVE_GAP_MS = 1500;

/**
 * Compute full-round movement storyboard polylines with normalized time `[0,1]`,
 * splitting segments on gaps > MAX_TRACK_GAP_MS or dead/revive transitions so
 * nonexistent teleports are never drawn.
 */
export function computeStoryboardFrame(
  replay: RoundReplayPayload | null,
): { tracks: StoryboardTrack[]; marks: StudioMapMark[] } {
  if (!replay) return { tracks: [], marks: [] };
  const bounds = replay.geometry.bounds;
  const maxT = Math.max(1000, replay.terminal_action_ms ?? replay.duration_ms ?? 1000);
  const tracks: StoryboardTrack[] = [];

  for (const p of Object.values(replay.players)) {
    const tr = replay.tracks[p.id];
    const pts = tr?.p || [];
    const states = tr?.s || [];
    if (pts.length < 2) continue;
    const segments: [number, number, number][][] = [];
    let current: [number, number, number][] = [];
    let prevT: number | null = null;
    for (let i = 0; i < pts.length; i++) {
      const sample = pts[i];
      const tMs = sample[0];
      if (tMs < 0 || tMs > maxT + 1500) continue;
      const alive = states.length ? stateAt(states, tMs).alive : true;
      if (!alive) {
        if (current.length >= 2) segments.push(current);
        current = [];
        prevT = null;
        continue;
      }
      if (prevT != null && tMs - prevT > MAX_TRACK_GAP_MS) {
        if (current.length >= 2) segments.push(current);
        current = [];
      }
      const [ux, uy] = ribToUnit(sample[1], sample[2], bounds, replay.map_name);
      const tNorm = Math.max(0, Math.min(1, tMs / maxT));
      current.push([ux, uy, tNorm]);
      prevT = tMs;
    }
    if (current.length >= 2) segments.push(current);
    if (segments.length > 0) {
      tracks.push({
        id: p.id,
        team: p.team,
        points: segments.flat(),
        segments,
      });
    }
  }

  const marks: StudioMapMark[] = [];
  for (const ev of replay.events) {
    if (ev.type === "ability") continue;
    const raw = ev.target_pos || ev.pos;
    if (!raw) continue;
    const [ux, uy] = ribToUnit(raw[0], raw[1], bounds, replay.map_name);
    const mark: StudioMapMark = { x: ux, y: uy, kind: ev.type, age: 0.55, progress: 1 };
    if (ev.type === "kill" && ev.pos && ev.target_pos) {
      const [fx, fy] = ribToUnit(ev.pos[0], ev.pos[1], bounds, replay.map_name);
      mark.fromX = fx;
      mark.fromY = fy;
    }
    marks.push(mark);
  }
  return { tracks, marks };
}

export type TurningPoint = {
  event: ReplayEvent;
  deltaView: number;
  actionMs: number;
  pAfter: number;
  sharedCount?: number;
};

/**
 * Identify top-N largest absolute win-probability swing events in the round
 * for smart curve callouts and one-click pre-roll jumping. Rejects pairs
 * spanning gaps > MAX_CURVE_GAP_MS to avoid false cross-gap attribution.
 */
export type EventWpAttribution = {
  deltaAtk: number;
  deltaView: number;
  pAfterView: number;
  sharedCount: number;
  windowKey: string;
};

/**
 * Shared snapshot-window ΔWP attribution used by turning points, Kill-Feed, and key-event modal.
 * Rejects intervals wider than MAX_CURVE_GAP_MS so missing snapshots cannot be falsely attributed,
 * and annotates `sharedCount` when multiple discrete events fall inside the same snapshot window.
 */
export function resolveEventWpAttribution(
  points: CurvePoint[],
  events: ReplayEvent[],
  perspective: "atk" | "def",
): Map<ReplayEvent, EventWpAttribution> {
  const result = new Map<ReplayEvent, EventWpAttribution>();
  if (!points.length || !events.length) return result;
  const sortedPts = [...points].sort((a, b) => a.action_s - b.action_s);
  const windowCounts = new Map<string, number>();
  const matched: {
    ev: ReplayEvent;
    dAtk: number;
    dView: number;
    pAfterView: number;
    windowKey: string;
  }[] = [];

  for (const ev of events) {
    if (!["kill", "plant", "defuse", "explode"].includes(ev.type)) continue;
    let before: CurvePoint | undefined;
    let after: CurvePoint | undefined;
    for (const pt of sortedPts) {
      const ptMs = Math.round(pt.action_s * 1000);
      if (ptMs < ev.action_ms) before = pt;
      else {
        after = pt;
        break;
      }
    }
    if (!before || !after) continue;
    const gapMs = Math.round((after.action_s - before.action_s) * 1000);
    if (gapMs > MAX_CURVE_GAP_MS) continue;
    const dAtk = after.p_atk - before.p_atk;
    const dView = perspective === "atk" ? dAtk : -dAtk;
    const windowKey = `${Math.round(before.action_s * 1000)}:${Math.round(after.action_s * 1000)}`;
    windowCounts.set(windowKey, (windowCounts.get(windowKey) || 0) + 1);
    matched.push({
      ev,
      dAtk,
      dView,
      pAfterView: perspective === "atk" ? after.p_atk : 1 - after.p_atk,
      windowKey,
    });
  }

  for (const m of matched) {
    result.set(m.ev, {
      deltaAtk: m.dAtk,
      deltaView: m.dView,
      pAfterView: m.pAfterView,
      sharedCount: windowCounts.get(m.windowKey) || 1,
      windowKey: m.windowKey,
    });
  }
  return result;
}

export function findTurningPoints(
  points: CurvePoint[],
  events: ReplayEvent[],
  perspective: "atk" | "def",
  limit = 2,
): TurningPoint[] {
  if (!points.length || !events.length || limit <= 0) return [];
  const attrs = resolveEventWpAttribution(points, events, perspective);
  const candidates: TurningPoint[] = [];
  for (const [ev, attr] of attrs.entries()) {
    if (Math.abs(attr.deltaView) < 0.05) continue;
    candidates.push({
      event: ev,
      deltaView: attr.deltaView,
      actionMs: ev.action_ms,
      pAfter: attr.pAfterView,
      ...(attr.sharedCount > 1 ? { sharedCount: attr.sharedCount } : {}),
    });
  }

  candidates.sort((a, b) => Math.abs(b.deltaView) - Math.abs(a.deltaView));
  const picked: TurningPoint[] = [];
  for (const c of candidates) {
    // Keep turning points temporally separated so badges do not stack on top of each other.
    if (picked.some(p => Math.abs(p.actionMs - c.actionMs) < 3500)) continue;
    picked.push(c);
    if (picked.length >= limit) break;
  }
  return picked.sort((a, b) => a.actionMs - b.actionMs);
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
