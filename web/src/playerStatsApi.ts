export type StatsFilters = {
  event_id?: string;
  date_from?: string;
  date_to?: string;
  team?: string;
  agent?: string;
};

export type StatsSort = "acs" | "adr" | "kd" | "kast" | "maps" | "name" | "recent";
export type StatsSummary = {
  maps: number;
  matches: number;
  rounds: number;
  kills: number | null;
  deaths: number | null;
  assists: number | null;
  kd: number | null;
  acs: number | null;
  adr: number | null;
  kast: number | null;
  hs: number | null;
  fk: number | null;
  fd: number | null;
  first_date: string | null;
  last_date: string | null;
};

export type StatsPlayer = StatsSummary & {
  player_id: number;
  player_name: string;
  team: string;
  teams: string[];
  agents: string[];
};
export type StatsAgent = StatsSummary & { agent: string; players: number };
export type StatsEvent = {
  event_id: number;
  name: string;
  maps: number;
  matches: number;
  first_date?: string | null;
  last_date?: string | null;
};
export type StatsFilterPayload = {
  source: string;
  events: StatsEvent[];
  teams: string[];
  agents: string[];
  date_min: string | null;
  date_max: string | null;
  players: number;
  maps: number;
  matches: number;
};
export type StatsDirectory = {
  source: string;
  players: StatsPlayer[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  summary: StatsSummary;
};
export type StatsMatch = StatsSummary & {
  vlr_match_id: number;
  player_side?: "A" | "B" | null;
  opponent?: string | null;
  event_id: number;
  event_name: string;
  stage: string | null;
  played_at: string | null;
  team_a: string;
  team_b: string;
  score_a: number | null;
  score_b: number | null;
  source_url: string;
  team: string;
  agents: string[];
  map_results: {
    game_id: number;
    map_name: string | null;
    map_number: number;
    agent: string | null;
    score_a: number | null;
    score_b: number | null;
    kills: number | null;
    deaths: number | null;
    assists: number | null;
    acs: number | null;
    adr: number | null;
    kast: number | null;
  }[];
};
export type StatsProfile = {
  source: string;
  player: { player_id: number; player_name: string; team: string; teams: string[] };
  summary: StatsSummary;
  agents: StatsAgent[];
  recent_matches: StatsMatch[];
  recent_total: number;
  events: StatsEvent[];
};

type Params = Record<string, string | number | undefined>;

async function request<T>(path: string, params: Params, signal: AbortSignal): Promise<T> {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== "") query.set(key, String(value));
  });
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal.aborted) abort();
  signal.addEventListener("abort", abort, { once: true });
  let timeout = false;
  const timer = window.setTimeout(() => { timeout = true; controller.abort(); }, 25_000);
  try {
    const response = await fetch(`${path}?${query}`, { signal: controller.signal });
    if (!response.ok) {
      if (response.status === 404) throw new Error("未找到这位选手或数据源，请返回选手目录重新选择。");
      if (response.status === 422) throw new Error("筛选条件无效，请检查日期范围后重试。");
      if (response.status === 503) throw new Error("选手数据暂不可用，请稍后重试。");
      throw new Error(`数据读取失败（${response.status}），请重试。`);
    }
    return await response.json() as T;
  } catch (error) {
    if (timeout) throw new Error("数据请求超时，请重试。");
    throw error;
  } finally {
    window.clearTimeout(timer);
    signal.removeEventListener("abort", abort);
  }
}

export const playerStatsApi = {
  filters: (signal: AbortSignal) => request<StatsFilterPayload>("/api/vlr/player-filters", {}, signal),
  directory: (query: StatsFilters & { q?: string; sort?: StatsSort; min_maps?: number; page?: number; page_size?: number }, signal: AbortSignal) =>
    request<StatsDirectory>("/api/vlr/player-directory", query, signal),
  profile: (id: string, query: StatsFilters & { recent_limit?: number; recent_offset?: number }, signal: AbortSignal) =>
    request<StatsProfile>(`/api/vlr/players/${encodeURIComponent(id)}/profile`, query, signal),
  agents: (query: StatsFilters, signal: AbortSignal) => request<{ source: string; agents: StatsAgent[] }>("/api/vlr/agents", query, signal),
};
