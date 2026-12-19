export type View = "home" | "team" | "matchup" | "player" | "replay";
export type ResearchQuery = Record<string, string>;
export type QueryChangeOptions = {
  history?: "push" | "replace";
  scroll?: "top" | "preserve";
  returnToDirectory?: boolean;
};
export type QueryChangeHandler = (query: ResearchQuery, options?: QueryChangeOptions) => void;
export type TeamPanel = "overview" | "mappool" | "spatial" | "clusters" | "tempo" | "situations" | "samples";
export const panels: { id: TeamPanel; label: string }[] = [
  { id: "overview", label: "表现概览" },
  { id: "mappool", label: "地图池 & BP" },
  { id: "spatial", label: "空间观察" },
  { id: "clusters", label: "阵型聚类" },
  { id: "tempo", label: "进攻节奏" },
  { id: "situations", label: "关键局面" },
  { id: "samples", label: "回合样本" },
];

const ECO_VALUES = ["pistol", "full_vs_full", "anti_eco", "force_thrifty", "even_low", "unknown"];

export function readQuery(search = location.search): ResearchQuery {
  const q = Object.fromEntries(new URLSearchParams(search));
  if (!["home", "team", "matchup", "player", "replay"].includes(q.view)) q.view = q.team ? "team" : "home";
  if (q.view === "team" && !panels.some(p => p.id === q.panel)) q.panel = "overview";
  delete q.mode;
  if (q.view === "player") {
    const declaredSource = q.source || q.player_source;
    q.source = declaredSource === "rib" || (!declaredSource && q.player) ? "rib" : "vlr";
    delete q.player_source;
    if (q.source === "rib") {
      delete q.vlr_player;
      delete q.compare_vlr;
    } else {
      delete q.player;
      delete q.compare;
    }
    if (q.profile_tab && !["recent", "agents"].includes(q.profile_tab)) q.profile_tab = "recent";
  }
  const bound = (key: string, min: number, max: number) => {
    if (!(key in q)) return;
    const n = Number(q[key]);
    if (!Number.isFinite(n)) delete q[key];
    else q[key] = String(Math.min(max, Math.max(min, n)));
  };
  bound("radius", 1, 5);
  bound("t", 0, 86400);
  bound("event_t", q.view === "replay" ? -86400 : 0, 86400);
  bound("round", 1, 1000);
  bound("cluster_at", 0, 180);
  for (const key of ["event_from", "event_to", "tempo_bin"]) bound(key, 0, 86400);
  bound("event_radius", 1, 5);
  if (q.cluster_k && !["2", "3", "4"].includes(q.cluster_k)) delete q.cluster_k;
  if (q.space_mode && !["stance", "combat"].includes(q.space_mode)) delete q.space_mode;
  for (const key of ["event_position", "tempo_position"]) {
    if (q[key] && !["actor", "target"].includes(q[key])) delete q[key];
  }
  if (q.event_layer && !["heat", "dots"].includes(q.event_layer)) delete q.event_layer;
  if (q.event_from && q.event_to && Number(q.event_from) > Number(q.event_to)) {
    [q.event_from, q.event_to] = [q.event_to, q.event_from];
  }
  if (q.alive && !/^[0-5]$/.test(q.alive)) delete q.alive;
  if (q.side && !["all", "atk", "def"].includes(q.side)) delete q.side;
  if (q.eco && !ECO_VALUES.includes(q.eco)) delete q.eco;
  if (q.layer && !["heat", "dots"].includes(q.layer)) delete q.layer;
  if (q.perspective && !["atk", "def"].includes(q.perspective)) delete q.perspective;
  if (q.require_alive && !["true", "false"].includes(q.require_alive)) delete q.require_alive;
  if (q.last_n && !["5", "10", "20", "all"].includes(q.last_n)) q.last_n = q.last_n === "0" ? "all" : "10";
  return q;
}

export function queryUrl(q: ResearchQuery) {
  return "?" + new URLSearchParams(Object.entries(q).filter(([k, v]) => v !== "" || ["players", "tempo_players"].includes(k))).toString();
}

export type Source = {
  query: ResearchQuery;
  scroll: number;
  focus?: string;
  scrolls?: { selector: string; top: number; left: number }[];
  evidence?: {
    key: string;
    title: string;
    group: "hit" | "other" | "all";
    picks: unknown[];
    scrollTop: number;
    extra?: Record<string, string>;
  } | null;
  label?: string;
};

export type RecentResearch = { query: ResearchQuery; at: number; title?: string; summary?: string };

export type ReplayReturnContext = {
  teams?: string[];
  mapName?: string;
};

/**
 * Resolve the destination query when returning from RoundReplay.
 * - Preserves Team Analysis / Player Research sources verbatim.
 * - For Home returns, keeps the user's saved team when it belongs to the active replay;
 *   otherwise carries the active replay's team/map into Home instead of snapping back
 *   to an unrelated default team.
 */
export function resolveReplayReturnQuery(
  source: Source | null,
  replayContext?: ReplayReturnContext | null,
): ResearchQuery {
  const saved = source?.query;
  if (saved && saved.view !== "home") {
    return saved;
  }
  const teams = (replayContext?.teams || []).map(t => t.trim()).filter(Boolean);
  const map = (replayContext?.mapName || "").trim().toLowerCase();
  const savedTeam = saved?.team;
  if (savedTeam && (!teams.length || teams.includes(savedTeam))) {
    return {
      view: "home",
      team: savedTeam,
      ...(saved?.map ? { map: saved.map } : map ? { map } : {}),
      ...(saved?.side && saved.side !== "all" ? { side: saved.side } : {}),
    };
  }
  if (teams.length) {
    return {
      view: "home",
      team: teams[0],
      ...(map ? { map } : {}),
    };
  }
  return saved || { view: "home" };
}

/**
 * Resolve the destination query when clicking the top-bar Home / brand link.
 * - From Team Analysis, carries the active team/map/side into Home so switching views stays in sync.
 * - Otherwise preserves saved Home context, falling back to saved Team context.
 */
export function resolveHomeNavQuery(
  current: ResearchQuery,
  savedHome?: ResearchQuery | null,
  savedTeam?: ResearchQuery | null,
): ResearchQuery {
  if (current.view === "team" && current.team) {
    return {
      view: "home",
      team: current.team,
      ...(current.map ? { map: current.map } : {}),
      ...(current.side === "atk" || current.side === "def" ? { side: current.side } : {}),
    };
  }
  if (savedHome?.team) {
    return savedHome;
  }
  if (savedTeam?.team) {
    return {
      view: "home",
      team: savedTeam.team,
      ...(savedTeam.map ? { map: savedTeam.map } : {}),
      ...(savedTeam.side === "atk" || savedTeam.side === "def" ? { side: savedTeam.side } : {}),
    };
  }
  return { view: "home" };
}

export function sourceFromUrl(value: string | undefined): Source | null {
  if (!value || !value.startsWith("?") || value.length > 8000) return null;
  const q = readQuery(value);
  if (!["home", "team", "matchup", "player"].includes(q.view)) return null;
  delete q.return;
  return { query: q, scroll: 0 };
}

export type ThemePreference = "light" | "dark" | "system";
export function parseTheme(value: string | null): ThemePreference {
  return value === "light" || value === "system" ? value : "dark";
}

export function readRecent(): RecentResearch[] {
  try {
    const data = JSON.parse(localStorage.getItem("fieldwork.recent") || "[]");
    return Array.isArray(data) ? data.filter(x => x?.query && typeof x.at === "number").slice(0, 3) : [];
  } catch {
    return [];
  }
}

export function rememberResearch(query: ResearchQuery, display?: { title?: string; summary?: string }) {
  if (query.view === "home") return;
  const records = readRecent().filter(
    r =>
      !(
        r.query.view === query.view &&
        r.query.team === query.team &&
        r.query.team_a === query.team_a &&
        r.query.team_b === query.team_b &&
        r.query.map === query.map &&
        r.query.player === query.player &&
        r.query.vlr_player === query.vlr_player &&
        r.query.source === query.source
      ),
  );
  try {
    localStorage.setItem("fieldwork.recent", JSON.stringify([{ query, at: Date.now(), ...display }, ...records].slice(0, 3)));
  } catch {
    /* Optional local history. */
  }
}
