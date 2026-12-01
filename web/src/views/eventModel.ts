import type { AnalysisEvent, EventsPayload } from '../api';
export type EventPosition = 'actor' | 'target';
export const eventXY = (e: AnalysisEvent, position: EventPosition) => position === 'actor' ? e.actor_xy : e.target_xy;
export const eventRegion = (e: AnalysisEvent, position: EventPosition) => (position === 'actor' ? e.actor_region : e.target_region) || 'unknown';
export function filterCombat(events: AnalysisEvent[], players: string[], lineup: string, from = 0, to = Infinity) {
  return events.filter(e => e.kind === 'kill' && (!lineup || e.lineup_id === lineup) && players.includes(e.actor_id) && e.t >= from && e.t <= to);
}
export function timeBins(events: AnalysisEvent[]) {
  // Preserve actual 10-second boundaries, including sparse long-round tails.
  const occupied = new Set(events.map(e => Math.floor(e.t / 10) * 10));
  const normalEnd = Math.min(180, Math.max(10, ...occupied));
  for (let t = 0; t <= normalEnd; t += 10) occupied.add(t);
  return [...occupied].sort((a,b) => a-b);
}
export const inBin = (e: AnalysisEvent, start: number) => e.t >= start && e.t < start + 10;
export function sourceRounds(payload: EventsPayload, events: AnalysisEvent[]) {
  const keys = new Set(events.map(e => e.round_key));
  return payload.rounds.filter(r => keys.has(r.key));
}
export function medianTime(events: AnalysisEvent[]) {
  if (!events.length) return null;
  const ts = events.map(e=>e.t).sort((a,b)=>a-b), i = Math.floor(ts.length/2);
  return ts.length % 2 ? ts[i] : (ts[i-1] + ts[i])/2;
}
function pointInPolygon(px: number, py: number, polygon: [number, number][]) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [ax, ay] = polygon[j], [bx, by] = polygon[i];
    if ((ay > py) !== (by > py) && px < ((bx - ax) * (py - ay)) / (by - ay) + ax) inside = !inside;
  }
  return inside;
}
export function regionLabelAnchor(polygon: [number, number][]): [number, number] {
  if (!polygon.length) return [50, 50];
  let sx = 0, sy = 0, minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of polygon) {
    sx += x; sy += y;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const cx = sx / polygon.length, cy = sy / polygon.length;
  if (pointInPolygon(cx, cy, polygon)) return [cx, cy];
  let best: [number, number] = [cx, cy], bestScore = -1;
  for (let ix = 1; ix < 10; ix++) {
    for (let iy = 1; iy < 10; iy++) {
      const px = minX + ((maxX - minX) * ix) / 10;
      const py = minY + ((maxY - minY) * iy) / 10;
      if (!pointInPolygon(px, py, polygon)) continue;
      let d = Infinity;
      for (const [vx, vy] of polygon) d = Math.min(d, Math.hypot(px - vx, py - vy));
      if (d > bestScore) { bestScore = d; best = [px, py]; }
    }
  }
  return best;
}
