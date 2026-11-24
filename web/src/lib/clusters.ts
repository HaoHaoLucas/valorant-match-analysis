/**
 * Deterministic k-medoids formation clustering over production StancesPayload.
 *
 * Matches Tactical Studio Demo methodology:
 * - Grouped strictly by comparable 5-player lineup and side (ATK / DEF separated).
 * - Requires all 5 players alive at `seconds` with fresh positions (<= 2000 ms in current life,
 *   enforced by backend stances sampling + verified here).
 * - Identity-aligned mean 2D Euclidean distance over unit [0, 1] projected map coordinates.
 * - Deterministic greedy initialization + PAM 1-medoid swap; representatives are actual rounds.
 */

import type { StanceLineup, StancePlayer, StanceRound, StancesPayload } from "../api";
import { ribToUnit } from "./projection";
import { indexStances } from "../views/stanceModel";

const EPSILON = 1e-12;

export type ClusterPoint = {
  playerId: string;
  playerIdx: number;
  name: string;
  agent: string;
  /** Projected unit [0, 1] coordinates */
  x: number;
  y: number;
  /** Raw RIB coordinates */
  rawX: number;
  rawY: number;
};

export type ClusterGroup = {
  key: string;
  side: "atk" | "def";
  rank: number;
  representative: StanceRound;
  representativeIdx: number;
  points: ClusterPoint[];
  members: StanceRound[];
  memberIndices: number[];
  wins: number;
  losses: number;
  dispersion: number;
};

export type FormationClusterResult = {
  lineup: StanceLineup | null;
  seconds: number;
  k: number;
  total: number;
  eligible: number;
  excluded: number;
  items: ClusterGroup[];
  bySide: { def: ClusterGroup[]; atk: ClusterGroup[] };
  /** All eligible player points per roundIdx for member density haze rendering */
  roundPoints: Map<number, ClusterPoint[]>;
};

function aliveAt(timeline: { t: number; alive: boolean }[] | undefined, t: number): boolean | undefined {
  if (!timeline?.length || timeline[0].t > t) return undefined;
  let lo = 0;
  let hi = timeline.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (timeline[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  return timeline[lo - 1].alive;
}

function setupDistance(a: ClusterPoint[], b: ClusterPoint[]): number {
  if (!a.length || a.length !== b.length) return Number.POSITIVE_INFINITY;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
  }
  return sum / a.length;
}

type CandidateRow = {
  roundIdx: number;
  round: StanceRound;
  points: ClusterPoint[];
};

function groupSide(rows: CandidateRow[], side: "atk" | "def", k: number): ClusterGroup[] {
  if (!rows.length) return [];
  const n = rows.length;
  const distances: number[][] = rows.map(a => rows.map(b => setupDistance(a.points, b.points)));
  const indices = rows.map((_, i) => i);
  const cost = (centers: number[]) =>
    distances.reduce((sum, row) => {
      let best = Number.POSITIVE_INFINITY;
      for (const c of centers) {
        if (row[c] < best) best = row[c];
      }
      return sum + best;
    }, 0);

  // Greedy initialization: equal costs keep the earlier round; identical setups need 1 medoid.
  let medoids: number[] = [];
  let best = Number.POSITIVE_INFINITY;
  while (medoids.length < k) {
    let choice: number | null = null;
    let score = best;
    for (const i of indices) {
      if (medoids.includes(i)) continue;
      const candidate = cost([...medoids, i]);
      if (candidate < score - EPSILON) {
        choice = i;
        score = candidate;
      }
    }
    if (choice === null) break;
    medoids.push(choice);
    best = score;
  }

  // PAM improving 1-medoid swaps.
  for (;;) {
    let replacement: number[] | null = null;
    let score = best;
    for (let slot = 0; slot < medoids.length; slot++) {
      for (const i of indices) {
        if (medoids.includes(i)) continue;
        const next = medoids.slice();
        next[slot] = i;
        const candidate = cost(next);
        if (candidate < score - EPSILON) {
          replacement = next;
          score = candidate;
        }
      }
    }
    if (!replacement) break;
    medoids = replacement;
    best = score;
  }

  medoids.sort((a, b) => a - b);
  const byCenter = new Map<number, number[]>(medoids.map(c => [c, []]));
  for (let i = 0; i < n; i++) {
    const nearest = medoids.reduce((a, b) => (distances[i][b] < distances[i][a] - EPSILON ? b : a));
    byCenter.get(nearest)!.push(i);
  }

  const sorted = medoids
    .map(c => {
      const members = byCenter.get(c)!;
      const wins = members.filter(i => Boolean(rows[i].round.won)).length;
      const dispersion = members.reduce((sum, i) => sum + distances[i][c], 0) / Math.max(1, members.length);
      return {
        side,
        representative: rows[c].round,
        representativeIdx: rows[c].roundIdx,
        points: rows[c].points,
        members: members.map(i => rows[i].round),
        memberIndices: members.map(i => rows[i].roundIdx),
        wins,
        losses: members.length - wins,
        dispersion,
      };
    })
    .sort(
      (a, b) =>
        b.members.length - a.members.length ||
        a.representative.map_id.localeCompare(b.representative.map_id) ||
        a.representative.round_num - b.representative.round_num,
    );

  return sorted.map((g, idx) => ({
    ...g,
    key: `${side}:${idx}`,
    rank: idx + 1,
  }));
}

export function computeFormationClusters(
  payload: StancesPayload,
  options: {
    lineupId?: string | null;
    seconds: number;
    k: number;
    sideOrder?: ("def" | "atk")[];
    index?: ReturnType<typeof indexStances>;
  },
): FormationClusterResult {
  const seconds = Math.max(0, Math.round(Number.isFinite(options.seconds) ? options.seconds : 15));
  const k = Math.max(1, Math.min(4, Math.trunc(Number(options.k)) || 3));
  const lineup =
    payload.lineups.find(l => l.id === options.lineupId) ||
    payload.lineups.find(l => l.id === payload.default_lineup_id) ||
    payload.lineups[0] ||
    null;

  const roundPoints = new Map<number, ClusterPoint[]>();
  if (!lineup || lineup.player_ids.length !== 5) {
    return {
      lineup,
      seconds,
      k,
      total: 0,
      eligible: 0,
      excluded: 0,
      items: [],
      bySide: { def: [], atk: [] },
      roundPoints,
    };
  }

  // Canonical player identity order: sort by stable RIB player_id string.
  const orderedIds = [...lineup.player_ids].sort((a, b) => {
    const pa = payload.players[a]?.player_id || String(a);
    const pb = payload.players[b]?.player_id || String(b);
    return pa.localeCompare(pb);
  });

  const idx = options.index || indexStances(payload);
  const secondPositions = idx.positions.get(seconds);
  const sides: Record<"atk" | "def", CandidateRow[]> = { atk: [], def: [] };
  let total = 0;

  payload.rounds.forEach((round, roundIdx) => {
    if (round.lineup_id !== lineup.id) return;
    total++;
    if (round.end_s < seconds) return;

    const states = idx.lives.get(roundIdx);
    const allAlive = orderedIds.every(pid => aliveAt(states?.get(pid), seconds) === true);
    if (!allAlive) return;

    const posMap = secondPositions?.get(roundIdx);
    if (!posMap) return;

    const points: ClusterPoint[] = [];
    for (const pidx of orderedIds) {
      const row = posMap.get(pidx);
      if (!row || !Number.isFinite(row.x) || !Number.isFinite(row.y)) return;
      const [ux, uy] = ribToUnit(row.x, row.y, payload.geometry.bounds, payload.geometry.map_name);
      const info: StancePlayer | undefined = payload.players[pidx];
      points.push({
        playerId: info?.player_id || String(pidx),
        playerIdx: pidx,
        name: info?.name || String(pidx),
        agent: info?.agent || "",
        x: ux,
        y: uy,
        rawX: row.x,
        rawY: row.y,
      });
    }
    if (points.length !== 5) return;

    roundPoints.set(roundIdx, points);
    const side: "atk" | "def" = round.side === "atk" ? "atk" : "def";
    sides[side].push({ roundIdx, round, points });
  });

  const bySide = {
    def: groupSide(sides.def, "def", k),
    atk: groupSide(sides.atk, "atk", k),
  };
  const order = options.sideOrder || ["def", "atk"];
  const items = order.flatMap(side => bySide[side]);
  const eligible = sides.atk.length + sides.def.length;
  return {
    lineup,
    seconds,
    k,
    total,
    eligible,
    excluded: Math.max(0, total - eligible),
    items,
    bySide,
    roundPoints,
  };
}
