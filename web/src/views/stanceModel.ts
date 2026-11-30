import type { AnalysisRound, StanceLineup, StanceRound, StanceRow, StancesPayload } from "../api";

// Distinct categorical palette that avoids colliding with ATK (#E05A52) and DEF (#34B3A0)
export const PLAYER_COLORS = ["#5b8ff9", "#e5b45b", "#a78bfa", "#38bdf8", "#ec7ea7"];
export const playerColor = (slot: number) => PLAYER_COLORS[Math.max(0, slot) % PLAYER_COLORS.length];

export function stanceToAnalysis(rec: StanceRound, mapName: string): AnalysisRound {
  return {
    map_id: rec.map_id, round_num: rec.round_num, map_name: rec.map_name || mapName,
    start_date: rec.start_date ?? null, match_name: rec.match_name || "",
    event_name: rec.event_name || "", opponent: rec.opponent || "", score: rec.score || "",
    side: rec.side || "atk", first_kill_s: rec.first_kill_s ?? null,
    plant_s: rec.plant_s ?? null, won: Boolean(rec.won), result: rec.result || "",
  };
}

export function areaSignature(areas: string[]): string {
  const counts = new Map<string, number>();
  for (const area of areas) counts.set(area || "位置未知", (counts.get(area || "位置未知") || 0) + 1);
  const order = ["A侧", "B侧", "C侧", "中区", "进攻侧", "防守侧"];
  const rank = (area: string) => order.includes(area) ? order.indexOf(area) : order.length;
  return [...counts].sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b))
    .map(([area, count]) => `${area} ${count}`).join(" · ");
}

/** Build once per response, never scan the full replay on a slider change. */
export function indexStances(payload: StancesPayload) {
  const positions = new Map<number, Map<number, Map<number, StanceRow>>>();
  for (const row of payload.rows) {
    if (!Number.isFinite(row.x) || !Number.isFinite(row.y)) continue;
    if (!positions.has(row.t)) positions.set(row.t, new Map());
    const second = positions.get(row.t)!;
    if (!second.has(row.round_idx)) second.set(row.round_idx, new Map());
    second.get(row.round_idx)!.set(row.player_idx, row);
  }
  const lives = new Map<number, Map<number, { t: number; alive: boolean }[]>>();
  for (const state of payload.life_states || []) {
    if (!lives.has(state.round_idx)) lives.set(state.round_idx, new Map());
    const round = lives.get(state.round_idx)!;
    if (!round.has(state.player_idx)) round.set(state.player_idx, []);
    round.get(state.player_idx)!.push(state);
  }
  for (const round of lives.values()) for (const timeline of round.values()) timeline.sort((a, b) => a.t - b.t);
  return { positions, lives };
}

function aliveAt(timeline: { t: number; alive: boolean }[] | undefined, t: number): boolean | undefined {
  if (!timeline?.length || timeline[0].t > t) return undefined;
  let lo = 0, hi = timeline.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (timeline[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  return timeline[lo - 1].alive;
}

export type SliceSample = { roundIdx: number; slots: StanceRow[]; dead: number; alive: number };
export type Formation = { id: string; label: string; dead: number; samples: SliceSample[]; representative: SliceSample };

export function sliceStances(payload: StancesPayload, index: ReturnType<typeof indexStances>, lineup: StanceLineup,
  selected: number[], t: number, aliveCount: number | null, requireSelectedAlive: boolean) {
  const samples: SliceSample[] = [];
  const groups = new Map<string, SliceSample[]>();
  const aliveCounts = Array.from({ length: lineup.player_ids.length + 1 }, () => 0);
  const playerSurvival = new Map<number, number>();
  let ongoing = 0, ended = 0, unknown = 0, missing = 0;
  const second = index.positions.get(t);
  payload.rounds.forEach((round, roundIdx) => {
    if (round.lineup_id !== lineup.id) return;
    if (round.end_s < t) { ended++; return; }
    ongoing++;
    const states = index.lives.get(roundIdx);
    const alivePlayers = lineup.player_ids.filter(pid => aliveAt(states?.get(pid), t) === true);
    if (lineup.player_ids.some(pid => aliveAt(states?.get(pid), t) === undefined)) { unknown++; return; }
    aliveCounts[alivePlayers.length]++;
    for (const pid of alivePlayers) playerSurvival.set(pid, (playerSurvival.get(pid) || 0) + 1);
    if (aliveCount !== null && alivePlayers.length !== aliveCount) return;
    if (!selected.length) return;
    const selectedAlive = selected.filter(pid => alivePlayers.includes(pid));
    const dead = selected.length - selectedAlive.length;
    if (requireSelectedAlive && dead > 0) return;
    const positions = second?.get(roundIdx);
    const slots = selectedAlive.map(pid => positions?.get(pid)).filter((p): p is StanceRow => Boolean(p));
    // Unknown coordinates are never counted as a death or assigned to a region.
    if (slots.length !== selectedAlive.length) { missing++; return; }
    const sample = { roundIdx, slots, dead, alive: alivePlayers.length };
    samples.push(sample);
    const label = areaSignature(slots.map(p => p.area || "位置未知"));
    const key = `${label}|${dead}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(sample);
  });
  const formations: Formation[] = [...groups.entries()].map(([id, members]) => {
    // Use an actual round nearest the per-player mean, never an invented mean position.
    const centers = new Map<number, { x: number; y: number; n: number }>();
    for (const member of members) for (const p of member.slots) {
      const center = centers.get(p.player_idx) || { x: 0, y: 0, n: 0 };
      center.x += p.x; center.y += p.y; center.n++;
      centers.set(p.player_idx, center);
    }
    const distance = (member: SliceSample) => member.slots.reduce((sum, p) => {
      const c = centers.get(p.player_idx)!;
      return sum + Math.hypot(p.x - c.x / c.n, p.y - c.y / c.n);
    }, 0) / Math.max(1, member.slots.length);
    const representative = members.reduce((best, member) => distance(member) < distance(best) ? member : best);
    return { id, label: areaSignature(representative.slots.map(p => p.area || "位置未知")) || "所选选手均已阵亡",
      dead: representative.dead, samples: members, representative };
  }).sort((a, b) => b.samples.length - a.samples.length || a.id.localeCompare(b.id));
  return { samples, formations, ongoing, ended, unknown, missing, aliveCounts, playerSurvival };
}
