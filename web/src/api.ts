export type ModelInfo = { id: string; name: string };

export type EventRow = {
  event_id: number;
  event_name: string;
  circuit?: string;
  tier?: string;
  tier_label?: string;
  vlr_url?: string | null;
  stages: string[];
  series_count: number;
};

export type SeriesRow = {
  series_id: number | string;
  event_id: number;
  match_name: string;
  teams: string[];
  stage: string | null;
  start_date: string | null;
  map_count: number;
};

export type MapRow = {
  map_id: string;
  map_name: string;
  map_number: number | null;
  rounds: number;
};

export type SeriesDetail = SeriesRow & {
  event_name: string;
  source_url?: string;
  maps: MapRow[];
};

export type RoundSummary = {
  round_num: number;
  attacker: string;
  attacker_name: string;
  defender_name: string;
  winner: string;
  winner_name: string;
  win_type: string;
  y: number;
};

export type MapDetail = {
  map_id: string;
  map_name: string;
  map_number: number | null;
  series_id: number | string;
  event_id?: number | null;
  event_name: string;
  match_name: string;
  teams: string[];
  stage: string | null;
  rounds: RoundSummary[];
};

export type RateStat = {
  id: string;
  label: string;
  n: number;
  d: number;
  pct: number | null;
  bench_n?: number;
  bench_d?: number;
  bench_pct?: number | null;
};

export type TeamRow = {
  name: string;
  maps: number;
  map_counts: Record<string, number>;
  last_date: string | null;
};

export type TeamMapRow = {
  map_name: string;
  maps: number;
  rounds: number;
  last_date: string | null;
};

export type AnalysisSample = {
  maps: number;
  rounds: number;
  date_from: string | null;
  date_to: string | null;
  map_name: string;
  map_ids: string[];
  opponents: string[];
};

export type AnalysisRound = {
  map_id: string;
  round_num: number;
  map_name: string;
  start_date: string | null;
  match_name: string;
  event_name: string;
  opponent: string;
  score: string;
  side: "atk" | "def";
  first_kill_s: number | null;
  plant_s: number | null;
  won: boolean;
  result: string;
  got_fk?: boolean;
  lost_fk?: boolean;
  win_type?: string;
  is_pistol?: boolean;
  first_kill_player?: string | null;
  duration_s?: number | null;
};

export type InsightRow = {
  id: string;
  label: string;
  title: string;
  detail: string;
  n: number;
  d: number;
  pct: number;
  bench_pct: number;
  diff_pp: number;
  needs_review: boolean;
  drill: { situation: string; won?: boolean };
};

export type HistBin = { start_s: number; end_s: number; n: number; raw?: number };

export type MapGeometry = {
  map_name: string;
  bounds: { min: { x: number; y: number }; max: { x: number; y: number } };
  sites: number[][];
  atk_spawn: number[] | null;
  def_spawn: number[] | null;
  site_letters?: { letter: string; x: number; y: number }[];
  three_site?: boolean;
  grid?: string[][];
  cluster_threshold?: number;
  occupancy_note?: string;
};

export type AttackPayload = {
  note: string;
  tempo: Record<string, RateStat>;
  histograms: {
    first_contact: HistBin[];
    first_kill: HistBin[];
    plant: HistBin[];
    round_end: HistBin[];
  };
  funnel: {
    atk_rounds: number;
    first_kill: number;
    plant: number;
    win: number;
    first_death: number;
    comeback: number;
  };
  positions: {
    geometry: MapGeometry;
  };
};

export type StancePlayer = { player_id: string; name: string; agent: string };

export type StanceLineup = {
  id: string;
  n_maps: number;
  n_rounds: number;
  player_ids: number[];
};

export type StanceRound = {
  key: string;
  map_id: string;
  round_num: number;
  lineup_id: string;
  end_s: number;
  map_name?: string;
  start_date?: string | null;
  match_name?: string;
  event_name?: string;
  opponent?: string;
  score?: string;
  side?: "atk" | "def";
  first_kill_s?: number | null;
  plant_s?: number | null;
  won?: boolean;
  result?: string;
};

export type StanceRow = {
  t: number;
  round_idx: number;
  player_idx: number;
  x: number;
  y: number;
  z: number;
  area?: string;
};

export type KillSpotRow = {
  t: number;
  round_idx: number;
  player_idx: number;
  x: number;
  y: number;
};

export type EventRegion = { id: string; name: string; original_name: string; group: string; polygon: [number, number][] };
export type AnalysisEvent = {
  id: string; kind: "kill" | "plant"; t: number; round_key: string; map_id: string; round_num: number;
  lineup_id: string; side: "atk" | "def"; actor_id: string; actor_name: string;
  target_id?: string; target_name?: string; actor_xy?: [number, number] | null; target_xy?: [number, number] | null;
  actor_region?: string; target_region?: string; xy?: [number, number] | null; site?: string;
};
export type EventsPayload = {
  geometry: MapGeometry; regions: { version: string; regions: EventRegion[]; sites: EventRegion[]; ambiguous: [number,number][][] };
  players: StancePlayer[]; lineups: { id: string; player_ids: string[] }[];
  rounds: (AnalysisRound & { key: string; lineup_id: string; end_s: number })[];
  events: AnalysisEvent[]; t_max: number; missing_rounds: number;
};

export type StancesPayload = {
  players: StancePlayer[];
  lineups: StanceLineup[];
  rounds: StanceRound[];
  rows: StanceRow[];
  kills: KillSpotRow[];
  deaths: KillSpotRow[];
  life_states: { t: number; round_idx: number; player_idx: number; alive: boolean }[];
  position_max_age_ms?: number;
  geometry: MapGeometry;
  default_lineup_id: string | null;
  t_max: number;
  note: string;
};

export type AnalysisPayload = {
  team: string;
  map_name: string;
  sample: AnalysisSample;
  metrics: RateStat[];
  situations: RateStat[];
  attack: AttackPayload;
  insights: InsightRow[];
};

export type AnalysisQuery = {
  team: string;
  map: string;
  last_n?: number | null;
  date_from?: string;
  date_to?: string;
  tier?: string;
  opponent?: string;
  side?: string;
  situation?: string;
  won?: boolean;
};

export type CurvePoint = {
  t_ms: number;
  action_s: number;
  p_atk: number;
  is_terminal: boolean;
};

export type RoundCurve = {
  model_id: string;
  map_id: string;
  round_num: number;
  points: CurvePoint[];
  terminal_t: number | null;
};

export type PlayerRef = {
  id: string | null;
  name: string | null;
  team: string | null;
  agent: string | null;
};

export type KeyEvent = {
  t_ms: number;
  action_s: number;
  type: string;
  actor: PlayerRef;
  target: PlayerRef | null;
  weapon: string | null;
};

export type ReplayPlayer = {
  id: string;
  name: string;
  team: string;
  agent: string;
};

export type ReplayEvent = {
  t_ms: number;
  action_ms: number;
  type: "kill" | "plant" | "defuse" | "explode" | "ability";
  actor_id: string;
  target_id: string;
  weapon: string | null;
  ability: string | null;
  pos: [number, number] | null;
  target_pos: [number, number] | null;
};

export type ReplayStateTuple = [
  number,
  number,
  number | null,
  number | null,
  string | null,
  (number | null)?,
  (number | null)?,
];

export type ReplayAbilitySnapshot = [number, [string, number][]];

export type RoundReplayPayload = {
  map_id: string;
  map_name: string;
  map_number: number | null;
  series_id: number | string;
  event_name: string;
  match_name: string;
  start_date: string | null;
  teams: string[];
  round_num: number;
  attacker: string;
  winner: string;
  win_type: string;
  score_before: [number, number];
  freeze_ms: number;
  duration_ms: number;
  terminal_action_ms: number | null;
  geometry: MapGeometry;
  players: Record<string, ReplayPlayer>;
  tracks: Record<
    string,
    {
      p: [number, number, number, number | null, number | null][];
      s: ReplayStateTuple[];
      ab?: ReplayAbilitySnapshot[];
      eco?: { money: number | null; loadout: number | null };
    }
  >;
  events: ReplayEvent[];
};

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** True when the local API server is still warming up or temporarily unreachable. */
export function isBackendStartingError(err: unknown): boolean {
  if (err instanceof ApiError) {
    return err.status >= 500 || err.status === 0;
  }
  if (err instanceof TypeError) {
    return true;
  }
  if (err instanceof Error) {
    return /failed to fetch|networkerror|econnrefused|proxy|502|503|504/i.test(err.message);
  }
  return false;
}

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
      throw new ApiError(message || `HTTP ${res.status}`, res.status);
    }
    return res.json() as Promise<T>;
  } catch (err) {
    if (signal?.aborted) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError("加载超时，请稍后重试。", 504);
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

export const api = {
  models: () =>
    getJson<{
      default: string | null;
      models: ModelInfo[];
      loaded_at: string | null;
      source_mtime: string | null;
    }>("/api/models"),
  events: () => getJson<EventRow[]>("/api/events"),
  series: (eventId: number, signal?: AbortSignal) => getJson<SeriesRow[]>(`/api/events/${eventId}/series`, 45_000, signal),
  seriesDetail: (seriesId: string | number, signal?: AbortSignal) => getJson<SeriesDetail>(`/api/series/${seriesId}`, 45_000, signal),
  map: (mapId: string, signal?: AbortSignal) => getJson<MapDetail>(`/api/maps/${mapId}`, 45_000, signal),
  curve: (mapId: string, round: number, model?: string) => {
    const q = model ? `?model=${encodeURIComponent(model)}` : "";
    return getJson<RoundCurve>(`/api/maps/${mapId}/rounds/${round}/curve${q}`);
  },
  eventsForRound: (mapId: string, round: number) =>
    getJson<{ map_id: string; round_num: number; events: KeyEvent[] }>(
      `/api/maps/${mapId}/rounds/${round}/events`,
    ),
  roundReplay: (mapId: string, round: number, signal?: AbortSignal) =>
    getJson<RoundReplayPayload>(`/api/maps/${encodeURIComponent(mapId)}/rounds/${round}/replay`, 45_000, signal),
  teams: (signal?: AbortSignal) => getJson<TeamRow[]>("/api/teams", 45_000, signal),
  teamMaps: (team: string, signal?: AbortSignal) => getJson<TeamMapRow[]>(`/api/teams/${encodeURIComponent(team)}/maps`, 45_000, signal),
  analysis: (q: AnalysisQuery, signal?: AbortSignal) => getJson<AnalysisPayload>(`/api/analysis?${analysisParams(q)}`, 45_000, signal),
  analysisStances: (q: AnalysisQuery, signal?: AbortSignal) =>
    getJson<StancesPayload>(`/api/analysis/stances?${analysisParams(q)}`, 120_000, signal),
  analysisRounds: (q: AnalysisQuery, signal?: AbortSignal) =>
    getJson<{ rounds: AnalysisRound[]; count: number }>(`/api/analysis/rounds?${analysisParams(q)}`, 45_000, signal),
  analysisEvents: (q: AnalysisQuery, signal?: AbortSignal) =>
    getJson<EventsPayload>(`/api/analysis/events?${analysisParams(q)}`, 120_000, signal),
  analysisExportUrl: (q: AnalysisQuery) => `/api/analysis/export.csv?${analysisParams(q)}`,
  playerFilters: (q: PlayerQuery, signal?: AbortSignal) =>
    getJson<PlayerFilterPayload>(`/api/player-filters?${playerParams(q)}`, 45_000, signal),
  players: (q: PlayerQuery, signal?: AbortSignal) => getJson<PlayerListPayload>(`/api/players?${playerParams(q)}`, 45_000, signal),
  player: (id: string, q: PlayerQuery, signal?: AbortSignal) =>
    getJson<PlayerDetailPayload>(`/api/players/${encodeURIComponent(id)}?${playerParams(q)}`, 45_000, signal),
};

export type PlayerQuery = {
  region?: string;
  tier?: string;
  stage_class?: string;
  date_from?: string;
  date_to?: string;
  team?: string;
  q?: string;
  min_rounds?: number;
};

export type PlayerFilterPayload = {
  regions: { id: string; label: string; tier: string }[];
  stage_classes: { id: string; label: string }[];
  teams: string[];
  date_min: string | null;
  date_max: string | null;
};

export type PlayerSample = {
  maps: number;
  rounds: number;
  players: number;
  date_from: string | null;
  date_to: string | null;
};

export type PlayerListRow = {
  player_id: string;
  name: string;
  team: string;
  region: string;
  region_label: string;
  maps: number;
  rounds: number;
  wpa: number;
  wpa_per_round: number;
  kills: number;
  deaths: number;
  clutch_n: number;
  clutch_oe: number;
};

export type PlayerListPayload = {
  sample: PlayerSample;
  players: PlayerListRow[];
  filters: Record<string, string | number | null | undefined>;
};

export type WpaBreakdown = {
  rounds: number;
  per_round: number;
  total: number;
  kill: number;
  death: number;
  plant: number;
  defuse: number;
  ability: number;
  high_leverage_kills: number;
  low_value_kills: number;
  kills: number;
  deaths: number;
};

export type ClutchVsRow = {
  vs: number;
  n: number;
  wins: number;
  win_pct: number | null;
  expected: number;
  overperform: number;
};

export type ClutchCase = {
  map_id: string;
  round_num: number;
  map_name: string;
  start_date: string | null;
  match_name: string;
  opponent: string;
  side: "atk" | "def";
  vs: number;
  planted: boolean;
  p_team: number;
  won: boolean;
  overperform: number;
  action_s: number | null;
};

export type ClutchSummary = {
  n: number;
  wins: number;
  win_pct: number | null;
  expected: number;
  overperform: number;
  by_vs: ClutchVsRow[];
  cases?: ClutchCase[];
};

export type ReviewRound = {
  map_id: string;
  round_num: number;
  map_name: string;
  start_date: string | null;
  match_name: string;
  event_name: string;
  team: string;
  opponent: string;
  side: "atk" | "def";
  won: boolean;
  peak_p_team: number;
  min_p_team: number;
  p_start: number;
  wpa: number;
  agent: string;
};

export type PlayerMapRow = {
  map_id: string;
  map_name: string;
  start_date: string | null;
  match_name: string;
  event_name: string;
  team: string;
  opponent: string;
};

export type PlayerDetailPayload = {
  player: {
    player_id: string;
    name: string;
    team: string;
    region: string;
    region_label: string;
  };
  sample: PlayerSample;
  wpa: WpaBreakdown;
  clutch: ClutchSummary;
  review: ReviewRound[];
  maps: PlayerMapRow[];
};

function playerParams(q: PlayerQuery): string {
  const p = new URLSearchParams();
  if (q.region) p.set("region", q.region);
  if (q.tier) p.set("tier", q.tier);
  if (q.stage_class) p.set("stage_class", q.stage_class);
  if (q.date_from) p.set("date_from", q.date_from);
  if (q.date_to) p.set("date_to", q.date_to);
  if (q.team) p.set("team", q.team);
  if (q.q) p.set("q", q.q);
  if (q.min_rounds != null) p.set("min_rounds", String(q.min_rounds));
  return p.toString();
}

function analysisParams(q: AnalysisQuery): string {
  const p = new URLSearchParams();
  p.set("team", q.team);
  p.set("map", q.map);
  if (q.last_n != null) p.set("last_n", String(q.last_n));
  if (q.date_from) p.set("date_from", q.date_from);
  if (q.date_to) p.set("date_to", q.date_to);
  if (q.tier) p.set("tier", q.tier);
  if (q.opponent) p.set("opponent", q.opponent);
  if (q.side) p.set("side", q.side);
  if (q.situation) p.set("situation", q.situation);
  if (q.won === true) p.set("won", "true");
  if (q.won === false) p.set("won", "false");
  return p.toString();
}

export type {
  VlrEventRow,
  VlrSeriesRow,
  VlrMapRow,
  VlrSeriesDetail,
  VlrPlayerMapStats,
  VlrKillMatrixCell,
  VlrEconomyTeam,
  VlrEconomyRound,
  VlrMapDetail,
  VlrPlayerListRow,
  VlrPlayerDetail,
} from "./vlrApi";
export { vlrApi } from "./vlrApi";
