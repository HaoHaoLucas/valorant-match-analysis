/** VLR.gg VCT 2026 stats API types and helpers. */

export type VlrEventRow = {
  event_id: number;
  name: string;
  dates: string | null;
  source_url: string;
  series_count: number;
};

export type VlrSeriesRow = {
  vlr_match_id: number;
  event_id: number;
  stage: string | null;
  team_a: string;
  team_b: string;
  score_a: number | null;
  score_b: number | null;
  played_at: string | null;
  patch: string | null;
  veto: string | null;
  source_url: string;
};

export type VlrMapRow = {
  game_id: number;
  series_id: number;
  map_number: number;
  map_name: string | null;
  score_a: number | null;
  score_b: number | null;
  stats_available: number;
};

export type VlrSeriesDetail = VlrSeriesRow & {
  event_name: string;
  maps: VlrMapRow[];
};

export type VlrPlayerMapStats = {
  game_id: number;
  player_id: number;
  player_name: string;
  team: string;
  agent: string | null;
  kills_both: number | null;
  kills_atk: number | null;
  kills_def: number | null;
  deaths_both: number | null;
  deaths_atk: number | null;
  deaths_def: number | null;
  assists_both: number | null;
  assists_atk: number | null;
  assists_def: number | null;
  kd_diff_both: number | null;
  kd_diff_atk: number | null;
  kd_diff_def: number | null;
  acs_both: number | null;
  acs_atk: number | null;
  acs_def: number | null;
  kast_both: number | null;
  kast_atk: number | null;
  kast_def: number | null;
  adr_both: number | null;
  adr_atk: number | null;
  adr_def: number | null;
  hs_both: number | null;
  hs_atk: number | null;
  hs_def: number | null;
  fk_both: number | null;
  fk_atk: number | null;
  fk_def: number | null;
  fd_both: number | null;
  fd_atk: number | null;
  fd_def: number | null;
  stat_2k: number | null;
  stat_3k: number | null;
  stat_4k: number | null;
  stat_5k: number | null;
  clutch_1v1: number | null;
  clutch_1v2: number | null;
  clutch_1v3: number | null;
  clutch_1v4: number | null;
  clutch_1v5: number | null;
  econ: number | null;
  plants: number | null;
  defuses: number | null;
};

export type VlrKillMatrixCell = {
  game_id: number;
  kind: "all" | "first" | "op" | string;
  killer_id: number;
  victim_id: number;
  kills: number;
};

export type VlrEconomyTeam = {
  game_id: number;
  team: string;
  pistol_won: number | null;
  eco_played: number | null;
  eco_won: number | null;
  semi_eco_played: number | null;
  semi_eco_won: number | null;
  semi_buy_played: number | null;
  semi_buy_won: number | null;
  full_buy_played: number | null;
  full_buy_won: number | null;
};

export type VlrEconomyRound = {
  game_id: number;
  round_num: number;
  team: string;
  side: "atk" | "def" | null;
  won: number;
  buy_type: string | null;
  loadout_value: number | null;
  bank: number | null;
};

export type VlrMapDetail = VlrMapRow & {
  team_a: string;
  team_b: string;
  vlr_match_id: number;
  event_id: number;
  played_at: string | null;
  event_name: string;
  players: VlrPlayerMapStats[];
  kill_matrix: VlrKillMatrixCell[];
  economy_team: VlrEconomyTeam[];
  economy_rounds: VlrEconomyRound[];
};

export type VlrPlayerListRow = {
  player_id: number;
  player_name: string;
  maps: number;
  teams: string | null;
};

export type VlrPlayerDetail = {
  player_id: number;
  player_name: string;
  maps: (VlrPlayerMapStats & {
    map_name: string | null;
    map_number: number;
    series_id: number;
    team_a: string;
    team_b: string;
    played_at: string | null;
    event_id: number;
    event_name: string;
  })[];
};

async function getJson<T>(path: string, timeoutMs = 45_000, signal?: AbortSignal): Promise<T> {
  const ctrl = new AbortController();
  const abort = () => ctrl.abort(signal?.reason);
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) abort();
  const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(path, { signal: ctrl.signal });
    if (!res.ok) {
      const text = await res.text();
      let message = text || res.statusText;
      try {
        const parsed = JSON.parse(text) as { detail?: unknown };
        if (typeof parsed?.detail === "string") message = parsed.detail;
      } catch {
        /* keep raw body */
      }
      throw new Error(message);
    }
    return res.json() as Promise<T>;
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

export const vlrApi = {
  events: (signal?: AbortSignal) => getJson<VlrEventRow[]>("/api/vlr/events", 45_000, signal),
  eventSeries: (eventId: number, signal?: AbortSignal) =>
    getJson<VlrSeriesRow[]>(`/api/vlr/events/${eventId}/series`, 45_000, signal),
  series: (matchId: number, signal?: AbortSignal) =>
    getJson<VlrSeriesDetail>(`/api/vlr/series/${matchId}`, 45_000, signal),
  map: (gameId: number, signal?: AbortSignal) =>
    getJson<VlrMapDetail>(`/api/vlr/maps/${gameId}`, 45_000, signal),
  players: (q?: { q?: string; team?: string; event_id?: number }, signal?: AbortSignal) => {
    const p = new URLSearchParams();
    if (q?.q) p.set("q", q.q);
    if (q?.team) p.set("team", q.team);
    if (q?.event_id != null) p.set("event_id", String(q.event_id));
    const qs = p.toString();
    return getJson<VlrPlayerListRow[]>(`/api/vlr/players${qs ? `?${qs}` : ""}`, 45_000, signal);
  },
  player: (playerId: number, eventId?: number, signal?: AbortSignal) => {
    const qs = eventId != null ? `?event_id=${eventId}` : "";
    return getJson<VlrPlayerDetail>(`/api/vlr/players/${playerId}${qs}`, 45_000, signal);
  },
};
