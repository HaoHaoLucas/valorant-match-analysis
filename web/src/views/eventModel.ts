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
