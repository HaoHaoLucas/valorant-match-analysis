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
  team_order_conflict?: boolean;
  team_order_warning?: string;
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

export type CompSummaryRow = {
  comp: string;
  archetype: string;
  maps: number;
  rounds: number;
  won: number;
  wr: number;
};

export type PlantSiteSummary = {
  site: string;
  n: number;
  d: number;
  pct: number | null;
  win_n: number;
  win_pct: number | null;
};

export type TradeSummary = {
  deaths: number;
  traded: number;
  untraded: number;
  trade_rate: number | null;
  untraded_rate: number | null;
  bench_trade_rate: number | null;
  avg_death_ally_dist: number | null;
  opening_traded_n: number;
  opening_traded_d: number;
};

export type DeathEvidenceRow = {
  map_id: string;
  round_num: number;
  map_name: string;
  start_date: string | null;
  opponent: string;
  score: string;
  side: "atk" | "def";
  won: boolean;
  action_ms: number;
  duration_s?: number | null;
  victim_id: string;
  victim_name: string;
  killer_id: string;
  killer_name: string;
  traded: boolean;
  trader_id: string;
  trader_name: string;
  trade_action_ms: number | null;
  opening: boolean;
};

export type AnalysisRoundsPayload = {
  rounds: AnalysisRound[];
  count: number;
  evidence_unit?: "round" | "death";
  evidence_available?: boolean;
  evidence_warning?: string;
  death_events?: DeathEvidenceRow[];
  evidence_summary?: { hit: number; den: number } | null;
};

export type AnalysisPayload = {
  team: string;
  map_name: string;
  sample: AnalysisSample;
  metrics: RateStat[];
  situations: RateStat[];
  attack: AttackPayload;
  insights: InsightRow[];
  eco_breakdown?: RateStat[];
  comps?: CompSummaryRow[];
  available_patches?: string[];
  plant_sites?: PlantSiteSummary[];
  unclassified_plants?: number;
  def_plant_sites?: PlantSiteSummary[];
  def_unclassified_plants?: number;
  trade_summary?: TradeSummary;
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
  eco?: string;
  comp?: string;
  patch?: string;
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

export type OpeningEconomyTeam = {
  loadout: number | null;
  known_players: number;
  total_players: number;
  buy_tier: "pistol" | "eco" | "semi_eco" | "semi_buy" | "full_buy" | null | string;
  source: "vlr" | "rib" | "unknown" | string;
};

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
  opening_economy?: Record<"A" | "B", OpeningEconomyTeam>;
  team_order_conflict?: boolean;
  team_order_warning?: string;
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
    getJson<AnalysisRoundsPayload>(`/api/analysis/rounds?${analysisParams(q)}`, 45_000, signal),
  analysisEvents: (q: AnalysisQuery, signal?: AbortSignal) =>
    getJson<EventsPayload>(`/api/analysis/events?${analysisParams(q)}`, 120_000, signal),
  analysisExportUrl: (q: AnalysisQuery) => `/api/analysis/export.csv?${analysisParams(q)}`,
  playerFilters: (q: PlayerQuery, signal?: AbortSignal) =>
    getJson<PlayerFilterPayload>(`/api/player-filters?${playerParams(q)}`, 45_000, signal),
  players: (q: PlayerQuery, signal?: AbortSignal) => getJson<PlayerListPayload>(`/api/players?${playerParams(q)}`, 45_000, signal),
  player: (id: string, q: PlayerQuery, signal?: AbortSignal) =>
    getJson<PlayerDetailPayload>(`/api/players/${encodeURIComponent(id)}?${playerParams(q)}`, 45_000, signal),
  teamVeto: (
    team: string,
    params: { event_id?: number; patch?: string; date_from?: string; date_to?: string; last_n_series?: number } = {},
    signal?: AbortSignal,
  ) => {
    const p = new URLSearchParams();
    if (params.event_id != null) p.set("event_id", String(params.event_id));
    if (params.patch) p.set("patch", params.patch);
    if (params.date_from) p.set("date_from", params.date_from);
    if (params.date_to) p.set("date_to", params.date_to);
    if (params.last_n_series != null) p.set("last_n_series", String(params.last_n_series));
    const qs = p.toString();
    return getJson<VetoPayload>(`/api/teams/${encodeURIComponent(team)}/veto${qs ? `?${qs}` : ""}`, 45_000, signal);
  },
  matchup: (
    params: {
      team_a: string;
      team_b: string;
      map?: string;
      last_n?: number;
      eco?: string;
      patch?: string;
      tier?: string;
    },
    signal?: AbortSignal,
  ) => {
    const p = new URLSearchParams();
    p.set("team_a", params.team_a);
    p.set("team_b", params.team_b);
    if (params.map) p.set("map", params.map);
    if (params.last_n != null) p.set("last_n", String(params.last_n));
    if (params.eco) p.set("eco", params.eco);
    if (params.patch) p.set("patch", params.patch);
    if (params.tier) p.set("tier", params.tier);
    return getJson<MatchupPayload>(`/api/matchup?${p.toString()}`, 45_000, signal);
  },
  stories: (
    params: { tier?: string; team?: string; map?: string; date_from?: string; date_to?: string; limit?: number } = {},
    signal?: AbortSignal,
  ) => {
    const p = new URLSearchParams();
    if (params.tier) p.set("tier", params.tier);
    if (params.team) p.set("team", params.team);
    if (params.map) p.set("map", params.map);
    if (params.date_from) p.set("date_from", params.date_from);
    if (params.date_to) p.set("date_to", params.date_to);
    if (params.limit != null) p.set("limit", String(params.limit));
    const qs = p.toString();
    return getJson<StoriesPayload>(`/api/stories${qs ? `?${qs}` : ""}`, 45_000, signal);
  },
  crosswalkSummary: (signal?: AbortSignal) =>
    getJson<CrosswalkSummary>("/api/crosswalk/summary", 30_000, signal),
  crosswalkPlayer: (source: "rib" | "vlr", playerId: string, signal?: AbortSignal) =>
    getJson<CrosswalkPlayerLink>(`/api/crosswalk/player/${source}/${encodeURIComponent(playerId)}`, 30_000, signal),
  crosswalkMap: (mapId: string, signal?: AbortSignal) =>
    getJson<CrosswalkMapLink>(`/api/crosswalk/map/${encodeURIComponent(mapId)}`, 30_000, signal),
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
  if (q.eco) p.set("eco", q.eco);
  if (q.comp) p.set("comp", q.comp);
  if (q.patch) p.set("patch", q.patch);
  if (q.situation) p.set("situation", q.situation);
  if (q.won === true) p.set("won", "true");
  if (q.won === false) p.set("won", "false");
  return p.toString();
}

export type VetoStep = {
  team: string;
  action: "ban" | "pick" | "decider" | string;
  map_name: string;
  side?: "self" | "opp" | "decider" | "unknown";
};

export type VetoMapRow = {
  map_name: string;
  first_bans: number;
  second_bans: number;
  total_bans: number;
  picks: number;
  pick_wins: number;
  pick_losses: number;
  opp_picks: number;
  opp_pick_wins: number;
  opp_pick_losses: number;
  deciders: number;
  decider_wins: number;
  decider_losses: number;
  played: number;
  wins: number;
  losses: number;
  wr: number | null;
};

export type VetoSeriesRow = {
  vlr_match_id: number;
  rib_series_id: string | number | null;
  event_name: string | null;
  stage: string | null;
  played_at: string | null;
  patch: string;
  opponent: string;
  score_for: number | null;
  score_against: number | null;
  won: boolean | null;
  veto_steps: VetoStep[];
};

export type VetoPayload = {
  team: string;
  vlr_team_names?: string[];
  series_count: number;
  maps_played: number;
  per_map: VetoMapRow[];
  recent_series: VetoSeriesRow[];
};

export type VetoCompareRow = {
  map_name: string;
  team_a: VetoMapRow | null;
  team_b: VetoMapRow | null;
  shared_permaban: boolean;
  clash_pick: boolean;
  decider_edge: "A" | "B" | null;
};

export type MatchupMetricCell = { n: number; d: number; pct: number | null };

export type MatchupSideSummary = {
  metrics: Record<string, MatchupMetricCell>;
  tempo: Record<string, number>;
  plant_sites: PlantSiteSummary[];
  unclassified_plants: number;
};

export type MatchupKeyPlayer = {
  rib_player_id: string;
  name: string;
  wpa: number;
  rounds: number;
  vlr: {
    player_id: number;
    maps: number;
    rounds?: number;
    acs: number | null;
    adr: number | null;
  } | null;
};

export type MatchupScope = {
  veto_applicable?: boolean;
  veto_last_n_series: number;
  veto_series_a: number;
  veto_series_b: number;
  tactics_last_n_maps?: number;
  tactics_maps_a?: number;
  tactics_maps_b?: number;
  h2h_total_maps?: number;
  decider_min_sample: number;
};

export type MatchupHistoryRow = {
  map_id: string | null;
  game_id: number | null;
  start_date: string;
  score_a: number;
  score_b: number;
};

export type MatchupPayload = {
  team_a: string;
  team_b: string;
  map: string | null;
  veto_compare: VetoCompareRow[];
  comps_a?: CompSummaryRow[];
  comps_b?: CompSummaryRow[];
  eco_a?: RateStat[];
  eco_b?: RateStat[];
  a_atk_vs_b_def?: { attack: MatchupSideSummary; defense: MatchupSideSummary };
  b_atk_vs_a_def?: { attack: MatchupSideSummary; defense: MatchupSideSummary };
  key_players?: { team_a: MatchupKeyPlayer[]; team_b: MatchupKeyPlayer[] };
  head_to_head?: MatchupHistoryRow[];
  scope?: MatchupScope;
};

export type SwingRoundStory = {
  map_id: string;
  round_num: number;
  map_name: string;
  event_name: string;
  start_date: string;
  team_a: string;
  team_b: string;
  winner: string;
  action_s: number;
  max_delta_wp: number;
  min_winner_wp: number;
  headline_tag: string;
  event_type: string;
  actor_name: string;
};

export type TopClutchStory = {
  map_id: string;
  round_num: number;
  map_name: string;
  start_date: string;
  player_id: string;
  player_name: string;
  team: string;
  opponent: string;
  vs_count: number;
  wpa: number;
  action_s: number;
};

export type OutlierStory = {
  kind: "team" | "player";
  entity: string;
  player_id?: string;
  map_name: string;
  metric_id: string;
  metric_label: string;
  value: number;
  bench: number;
  delta: number;
  z_score: number;
  n: number;
  d: number;
  sample_round: { map_id: string; round_num: number };
};

export type StoriesPayload = {
  swing_rounds: SwingRoundStory[];
  top_clutches: TopClutchStory[];
  outliers: OutlierStory[];
};

export type CrosswalkSummary = {
  catalog_maps?: number;
  maps_read?: number;
  matched_maps?: number;
  ambiguous_maps?: number;
  unmapped_maps?: number | null;
  players?: number;
  player_conflicts?: number;
  teams?: number;
  built_at?: string;
  skipped?: Record<string, string>;
  [key: string]: unknown;
};

export type CrosswalkPlayerLink = {
  rib_player_id: string;
  vlr_player_id: number | string;
  rib_name?: string;
  vlr_name?: string;
  matched_maps?: number;
  [key: string]: unknown;
};

export type CrosswalkMapPlayerEntry = {
  vlr_player_id: number | string;
  rib_name?: string;
  vlr_name?: string;
  agent?: string;
  global_conflict?: boolean;
  [key: string]: unknown;
};

export type CrosswalkMapLink = {
  game_id?: number;
  rib_series_id?: string | number;
  vlr_match_id?: number;
  patch?: string;
  veto?: string;
  rib_teams?: string[];
  vlr_teams?: string[];
  vlr_abbrs?: string[];
  players?: Record<string, CrosswalkMapPlayerEntry>;
  [key: string]: unknown;
};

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
