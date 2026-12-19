import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowDown, ArrowLeft, ArrowRight, CalendarDays, ChevronDown, ChevronLeft, ChevronRight, Crosshair, ExternalLink, Link2, RotateCcw, Search, Users } from "lucide-react";
import { api, type CrosswalkPlayerLink } from "../api";
import { playerStatsApi, type StatsAgent, type StatsFilters, type StatsMatch, type StatsProfile, type StatsSort, type StatsSummary } from "../playerStatsApi";
import { FormSparkline } from "../components/FormSparkline";
import { RadarChart, type RadarAxis } from "../components/RadarChart";
import { Tabs, tabPanelProps } from "../components/Tabs";
import { agentName, mapName } from "../lib/display";
import type { QueryChangeHandler, QueryChangeOptions, ResearchQuery } from "../lib/workspace";
import { AgentAvatar } from "../components/AgentAvatar";
import { DateInput } from "../components/DateInput";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import "./PlayerStats.css";

const PAGE_SIZE = 30;
const RECENT_SIZE = 8;
const SORTS: { value: StatsSort; label: string }[] = [
  { value: "acs", label: "ACS 由高到低" }, { value: "adr", label: "ADR 由高到低" },
  { value: "kd", label: "K/D 由高到低" }, { value: "kast", label: "KAST 由高到低" },
  { value: "maps", label: "出场地图最多" }, { value: "recent", label: "最近出场" }, { value: "name", label: "选手名称 A–Z" },
];
const number = (value: number | null | undefined, digits = 0) => value == null || !Number.isFinite(value) ? "—" : value.toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = (value: number | null | undefined) => value == null ? "—" : `${number(value, 1)}%`;
const date = (value: string | null | undefined) => value ? value.slice(0, 10) : "日期未知";
const score = (a: number | null, b: number | null) => `${number(a)} : ${number(b)}`;
const positiveInt = (value: string | undefined, fallback: number, max = 100000) => Math.min(max, Math.max(1, Math.floor(Number(value)) || fallback));

function useData<T>(key: string, fetcher: (signal: AbortSignal) => Promise<T>, enabled = true) {
  const fetchRef = useRef(fetcher);
  fetchRef.current = fetcher;
  const [retry, setRetry] = useState(0);
  const requestKey = `${key}::${retry}`;
  const [state, setState] = useState<{ key: string; data?: T; error?: string }>({ key: "" });
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    fetchRef.current(controller.signal).then(data => {
      if (!controller.signal.aborted) setState({ key: requestKey, data });
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setState({ key: requestKey, error: error instanceof Error ? error.message : "网络连接失败，请重试。" });
    });
    return () => controller.abort();
  }, [requestKey, enabled]);
  const current = state.key === requestKey && enabled;
  return { data: current ? state.data : undefined, error: current ? state.error : undefined, loading: enabled && !current, retry: () => setRetry(value => value + 1) };
}

function Status({ loading, error, retry, label = "正在读取选手数据…" }: { loading: boolean; error?: string; retry: () => void; label?: string }) {
  if (error) return <div className="ps-status ps-status-error" role="alert"><span>{error}</span><button className="ps-button" onClick={retry}><RotateCcw size={14}/>重新加载</button></div>;
  if (loading) return <div className="ps-loading" role="status"><span className="ps-loading-line"/><span>{label}</span><div className="ps-skeletons">{[0, 1, 2].map(value => <span key={value}/>)}</div></div>;
  return null;
}

function Empty({ title, children, reset }: { title: string; children: ReactNode; reset?: () => void }) {
  return <div className="ps-empty"><Search size={25}/><h3>{title}</h3><p>{children}</p>{reset && <button className="ps-button" onClick={reset}>清除筛选条件</button>}</div>;
}

function Pagination({ page, pages, total, onChange, noun }: { page: number; pages: number; total: number; onChange: (page: number) => void; noun: string }) {
  if (pages <= 1) return total ? <div className="ps-pagination"><span>共 {number(total)} {noun} · 已全部显示</span></div> : null;
  return <nav className="ps-pagination" aria-label={`${noun}分页`}><span>共 {number(total)} {noun}</span><div><button className="ps-button" disabled={page <= 1} onClick={() => onChange(page - 1)} aria-label="上一页"><ChevronLeft size={16}/></button><span>第 {number(page)} / {number(pages)} 页</span><button className="ps-button" disabled={page >= pages} onClick={() => onChange(page + 1)} aria-label="下一页"><ChevronRight size={16}/></button></div></nav>;
}

function Metric({ label, value, note, title }: { label: string; value: string; note: string; title?: string }) {
  return <div className="ps-metric" title={title}><span>{label}</span><strong>{value}</strong><small>{note}</small></div>;
}

function SummaryMetrics({ summary }: { summary: StatsSummary }) {
  return <div className="ps-metrics">
    <Metric label="ACS" value={number(summary.acs, 1)} note="平均战斗评分"/>
    <Metric label="ADR" value={number(summary.adr, 1)} note="回合均伤"/>
    <Metric label="K/D" value={number(summary.kd, 2)} note={`${number(summary.kills)} 击杀 / ${number(summary.deaths)} 死亡`}/>
    <Metric label="KAST" value={percent(summary.kast)} note="击杀 / 助攻 / 存活 / 被补枪"/>
    <Metric label="首杀 / 首死" value={`${number(summary.fk)} / ${number(summary.fd)}`} note="当前范围累计次数"/>
    <Metric label="参赛样本" value={number(summary.maps)} note={`${number(summary.matches)} 场比赛 · ${number(summary.rounds)} 回合`}/>
  </div>;
}

function AgentTable({ rows, onSelect, global = false }: { rows: StatsAgent[]; onSelect: (agent: string) => void; global?: boolean }) {
  return <div className="ps-table-scroll" tabIndex={0} aria-label={global ? "特工统计表，可横向滚动" : "选手特工表现，可横向滚动"}>
    <table className="ps-table ps-agent-table"><thead><tr><th>特工</th><th>{global ? "出场人次" : "地图"}</th>{global && <th>选手</th>}<th>ACS</th><th>ADR</th><th>K/D</th><th>KAST</th><th>首杀 / 首死</th><th><span className="ps-sr-only">查看详情</span></th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.agent}><td><div className="ps-agent-link"><AgentAvatar agent={row.agent} size={30} decorative /><span>{agentName(row.agent)}<small>{row.agent}</small></span></div></td><td>{number(row.maps)}</td>{global && <td>{number(row.players)}</td>}<td className="ps-stat-emphasis">{number(row.acs, 1)}</td><td>{number(row.adr, 1)}</td><td>{number(row.kd, 2)}</td><td>{percent(row.kast)}</td><td>{number(row.fk)} / {number(row.fd)}</td><td><button className="ps-agent-action" onClick={() => onSelect(row.agent)} aria-label={`${global ? "查看使用" : "查看"} ${agentName(row.agent)} ${global ? "的选手" : "的比赛"}`}>{global ? "查看选手" : "查看该特工比赛"}<ArrowRight size={13}/></button></td></tr>)}</tbody>
    </table>
  </div>;
}

function MatchCard({ match }: { match: StatsMatch }) {
  return <details className="ps-match" data-match-id={String(match.vlr_match_id)}>
    <summary><div className="ps-match-date"><time dateTime={match.played_at || undefined}>{date(match.played_at)}</time><span>{match.maps} 张地图</span></div><div className="ps-match-heading"><small>{match.event_name}{match.stage ? ` · ${match.stage}` : ""}</small><div><span>{match.team_a}</span><b>{score(match.score_a, match.score_b)}</b><span>{match.team_b}</span></div><small>代表 {match.team || "未知战队"} · {match.agents.map(agentName).join(" / ") || "特工未知"}</small></div><div className="ps-match-stat"><strong>{number(match.acs, 1)}</strong><small>ACS</small></div><div className="ps-match-stat"><strong>{number(match.kills)} / {number(match.deaths)}</strong><small>K / D</small></div><ChevronDown className="ps-disclosure" size={17}/></summary>
    <div className="ps-match-body"><div className="ps-table-scroll" tabIndex={0} aria-label="逐图比赛数据，可横向滚动"><table className="ps-table"><thead><tr><th>地图</th><th>特工</th><th>比分</th><th>K / D / A</th><th>ACS</th><th>ADR</th><th>KAST</th></tr></thead><tbody>{match.map_results.map(map => <tr key={map.game_id}><td><span className="ps-map-number">{map.map_number.toString().padStart(2, "0")}</span><span className="ps-map-name">{map.map_name ? mapName(map.map_name) : "未知地图"}</span></td><td>{map.agent ? agentName(map.agent) : "—"}</td><td>{score(map.score_a, map.score_b)}</td><td>{number(map.kills)} / {number(map.deaths)} / {number(map.assists)}</td><td className="ps-stat-emphasis">{number(map.acs, 1)}</td><td>{number(map.adr, 1)}</td><td>{percent(map.kast)}</td></tr>)}</tbody></table></div><div className="ps-match-foot"><span>比分顺序：{match.team_a} / {match.team_b}。逐图仅展示当前筛选范围。</span><a href={`https://www.vlr.gg/${match.vlr_match_id}`} target="_blank" rel="noreferrer">比赛详情<ExternalLink size={13}/></a></div></div>
  </details>;
}

function buildVlrRadarAxes(summary: StatsSummary): RadarAxis[] {
  const fkPerMap = summary.maps > 0 && summary.fk != null ? summary.fk / summary.maps : null;
  return [
    { label: "ACS", value: summary.acs ?? null, min: 130, max: 270, display: number(summary.acs, 1) },
    { label: "ADR", value: summary.adr ?? null, min: 90, max: 180, display: number(summary.adr, 1) },
    { label: "K/D", value: summary.kd ?? null, min: 0.6, max: 1.5, display: number(summary.kd, 2) },
    { label: "KAST", value: summary.kast ?? null, min: 55, max: 85, display: percent(summary.kast) },
    { label: "首杀/图", value: fkPerMap, min: 0.5, max: 5.5, display: fkPerMap != null ? number(fkPerMap, 2) : "—" },
    { label: "HS%", value: summary.hs ?? null, min: 12, max: 42, display: percent(summary.hs) },
  ];
}

function Profile({
  profile,
  compareProfile,
  compareId,
  compareCandidates,
  onCompareChange,
  onSelectAgent,
  recentPage,
  onRecentPage,
  section,
  onSectionChange,
  crosswalkLink,
  onJumpToRib,
}: {
  profile: StatsProfile;
  compareProfile?: StatsProfile;
  compareId: string;
  compareCandidates: { player_id: number; player_name: string; team: string | null }[];
  onCompareChange: (id: string) => void;
  onSelectAgent: (agent: string) => void;
  recentPage: number;
  onRecentPage: (value: number) => void;
  section: "recent" | "agents";
  onSectionChange: (value: "recent" | "agents") => void;
  crosswalkLink?: CrosswalkPlayerLink | null;
  onJumpToRib?: (ribId: string) => void;
}) {
  const sparkPoints = useMemo(
    () =>
      [...profile.recent_matches]
        .reverse()
        .filter(m => m.acs != null && Number.isFinite(m.acs))
        .map(m => ({
          id: String(m.vlr_match_id),
          label: m.opponent ? `vs ${m.opponent}` : `${m.team_a} vs ${m.team_b}`,
          sublabel: (m.played_at || "").slice(5, 10) || "—",
          value: m.acs ?? 0,
          formatted: number(m.acs, 1),
        })),
    [profile.recent_matches],
  );
  const focusMatch = (id: string) => {
    const el = document.querySelector<HTMLDetailsElement>(`.ps-match[data-match-id="${CSS.escape(id)}"]`);
    if (el) {
      el.open = true;
      const reduced =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      el.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
    }
  };
  return <>
    <div className="ps-compare-bar">
      <div className="ps-compare-field">
        <span>同范围对比选手</span>
        <Select
          value={compareId || "__none__"}
          onValueChange={v => onCompareChange(v === "__none__" ? "" : v)}
        >
          <SelectTrigger aria-label="对比选手">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="__none__">不对比</SelectItem>
            {compareCandidates
              .filter(c => String(c.player_id) !== String(profile.player.player_id))
              .map(c => (
                <SelectItem key={c.player_id} value={String(c.player_id)}>
                  {c.player_name} ({c.team || "—"})
                </SelectItem>
              ))}
          </SelectContent>
        </Select>
      </div>
      <div className="ts-group" style={{ gap: 10 }}>
        {crosswalkLink &&
          onJumpToRib &&
          String(crosswalkLink.vlr_player_id) === String(profile.player.player_id) && (
            <button
            type="button"
            className="ts-ghost ts-btn-xs"
            title="基于已验证 Crosswalk 映射跳转到该选手的 RIB 回合影响页"
            onClick={() => onJumpToRib(crosswalkLink.rib_player_id)}
          >
            <Link2 size={12} />
            已验证关联 · 查看 RIB 回合影响 →
          </button>
        )}
        {compareProfile && (
          <span className="ts-tiny ts-mono">
            {profile.player.player_name} ({profile.summary.maps} 图) vs {compareProfile.player.player_name} ({compareProfile.summary.maps} 图)
          </span>
        )}
      </div>
    </div>
    {compareProfile && compareProfile.summary.maps > 0 && (
      <section className="ts-compare-band" style={{ border: "1px solid var(--line)", borderRadius: 4, marginBottom: 14 }} aria-label="选手指标对比">
        {(
          [
            { label: "ACS", a: profile.summary.acs ?? 0, b: compareProfile.summary.acs ?? 0, fmtA: number(profile.summary.acs, 1), fmtB: number(compareProfile.summary.acs, 1) },
            { label: "ADR", a: profile.summary.adr ?? 0, b: compareProfile.summary.adr ?? 0, fmtA: number(profile.summary.adr, 1), fmtB: number(compareProfile.summary.adr, 1) },
            { label: "K/D", a: profile.summary.kd ?? 0, b: compareProfile.summary.kd ?? 0, fmtA: number(profile.summary.kd, 2), fmtB: number(compareProfile.summary.kd, 2) },
            { label: "KAST", a: profile.summary.kast ?? 0, b: compareProfile.summary.kast ?? 0, fmtA: percent(profile.summary.kast), fmtB: percent(compareProfile.summary.kast) },
            { label: "首杀 FK", a: profile.summary.fk ?? 0, b: compareProfile.summary.fk ?? 0, fmtA: number(profile.summary.fk), fmtB: number(compareProfile.summary.fk) },
          ] as const
        ).map(row => {
          const max = Math.max(Math.abs(row.a), Math.abs(row.b), 0.01);
          return (
            <div className="ts-compare-line" key={row.label}>
              <div className="ts-compare-side">
                <span className="ts-mono" style={{ textAlign: "right" }}>{row.fmtA}</span>
                <span className="bar left"><i style={{ width: `${Math.min(100, (Math.abs(row.a) / max) * 100)}%` }} /></span>
              </div>
              <span>{row.label}</span>
              <div className="ts-compare-side right-side">
                <span className="bar right"><i style={{ width: `${Math.min(100, (Math.abs(row.b) / max) * 100)}%` }} /></span>
                <span className="ts-mono" style={{ textAlign: "left" }}>{row.fmtB}</span>
              </div>
            </div>
          );
        })}
      </section>
    )}
    <div className="ts-player-visual-row">
      <RadarChart
        axes={buildVlrRadarAxes(profile.summary)}
        compareAxes={compareProfile && compareProfile.summary.maps > 0 ? buildVlrRadarAxes(compareProfile.summary) : undefined}
        primaryLabel={profile.player.player_name}
        compareLabel={compareProfile?.player.player_name}
        size={232}
        ariaLabel={`${profile.player.player_name} 六维能力雷达图`}
      />
      <SummaryMetrics summary={profile.summary}/>
    </div>
    {profile.summary.maps > 0 && <>
      <div className="ps-profile-context"><span><CalendarDays size={14}/>{date(profile.summary.first_date)} — {date(profile.summary.last_date)}</span><span>{profile.events.length} 个赛事</span><span>HS {percent(profile.summary.hs)} <small>单图百分比均值</small></span><span>{number(profile.summary.assists)} 助攻</span></div>
      <Tabs label="选手档案内容" value={section} items={[{ value: "recent", label: `比赛近况 · ${number(profile.recent_total)}` }, { value: "agents", label: `特工数据 · ${profile.agents.length}` }]} onValueChange={value => onSectionChange(value as "recent" | "agents")}/>
      <div {...tabPanelProps("选手档案内容", "recent", section)}>{section === "recent" && <div className="ps-profile-grid"><section className="ps-profile-main"><FormSparkline points={sparkPoints} title="近期 ACS 走势（点击定位比赛）" unit="ACS" average={profile.summary.acs} onSelect={focusMatch} /><p className="ps-subtitle">从最近一场开始 · 展开比赛查看逐图表现</p><div className="ps-match-list">{profile.recent_matches.map(match => <MatchCard key={match.vlr_match_id} match={match}/>)}</div><Pagination page={recentPage} pages={Math.ceil(profile.recent_total / RECENT_SIZE)} total={profile.recent_total} noun="场比赛" onChange={onRecentPage}/></section>
        <aside className="ps-profile-aside"><h3><Crosshair size={15}/>常用特工</h3><p>当前范围内出场最多的特工</p><div className="ps-agent-pool">{[...profile.agents].sort((a, b) => b.maps - a.maps).slice(0, 4).map(row => <div className="ps-agent-summary" key={row.agent}><div><strong>{agentName(row.agent)}</strong><span>{row.maps} 图</span></div><div className="ps-agent-bar"><i style={{ width: `${Math.min(100, row.maps / profile.summary.maps * 100)}%` }}/></div><button className="ps-agent-action" onClick={() => onSelectAgent(row.agent)} aria-label={`查看 ${agentName(row.agent)} 的比赛`}>查看该特工比赛<ArrowRight size={13}/></button></div>)}</div><button className="ps-agent-action ps-all-agents" onClick={() => onSectionChange("agents")}>查看完整特工数据<ArrowRight size={13}/></button></aside>
      </div>}</div><div {...tabPanelProps("选手档案内容", "agents", section)}>{section === "agents" && <section className="ps-profile-main"><p className="ps-subtitle">各特工表现</p><AgentTable rows={profile.agents} onSelect={onSelectAgent}/></section>}</div>
    </>}
  </>;
}

export function PlayerStats({ initial, onQueryChange, onJumpToRib }: { initial: Record<string, string>; onQueryChange: QueryChangeHandler; onJumpToRib?: (ribId: string) => void }) {
  const [scope, setScope] = useState<StatsFilters>({ event_id: initial.event_id || "", date_from: initial.date_from || "", date_to: initial.date_to || "", team: initial.team || "", agent: initial.agent || "" });
  const [search, setSearch] = useState(initial.q || "");
  const [debouncedSearch, setDebouncedSearch] = useState(initial.q || "");
  const [playerId, setPlayerId] = useState(initial.vlr_player || "");
  const [compareId, setCompareId] = useState(initial.compare_vlr || "");
  const [tab, setTab] = useState<"players" | "agents">(initial.stats_tab === "agents" ? "agents" : "players");
  const [sort, setSort] = useState<StatsSort>(SORTS.some(item => item.value === initial.stats_sort) ? initial.stats_sort as StatsSort : "acs");
  const [minimumMaps, setMinimumMaps] = useState(positiveInt(initial.min_maps, 1, 1000));
  const [page, setPage] = useState(positiveInt(initial.stats_page, 1));
  const [recentPage, setRecentPage] = useState(positiveInt(initial.recent_page, 1));
  const [profileTab, setProfileTab] = useState<"recent" | "agents">(initial.profile_tab === "agents" ? "agents" : "recent");
  const emittedQuery = useRef("");
  const identity = useRef<StatsProfile["player"] | null>(null);
  const notify = useRef(onQueryChange);
  notify.current = onQueryChange;
  const validDates = !(scope.date_from && scope.date_to && scope.date_from > scope.date_to);
  const scopeKey = JSON.stringify(scope);
  const directoryQuery = useMemo(() => ({ ...scope, q: debouncedSearch, sort, min_maps: minimumMaps, page, page_size: PAGE_SIZE }), [scope, debouncedSearch, sort, minimumMaps, page]);
  const metadata = useData("stats-filters", signal => playerStatsApi.filters(signal));
  const directory = useData(JSON.stringify(directoryQuery), signal => playerStatsApi.directory(directoryQuery, signal), !playerId && tab === "players" && validDates);
  const compareDirectory = useData(`cmp:${scopeKey}`, signal => playerStatsApi.directory({ ...scope, sort: "acs", min_maps: 1, page: 1, page_size: 60 }, signal), !!playerId && validDates);
  const detail = useData(`${playerId}:${scopeKey}:${recentPage}`, signal => playerStatsApi.profile(playerId, { ...scope, recent_limit: RECENT_SIZE, recent_offset: (recentPage - 1) * RECENT_SIZE }, signal), !!playerId && validDates);
  const compareDetail = useData(`cmp-detail:${compareId}:${scopeKey}`, signal => playerStatsApi.profile(compareId, { ...scope, recent_limit: 1, recent_offset: 0 }, signal), !!playerId && !!compareId && compareId !== playerId && validDates);
  const crosswalk = useData(`cw-vlr:${playerId}`, signal => api.crosswalkPlayer("vlr", playerId, signal).catch(() => null), !!playerId);
  const agents = useData(scopeKey, signal => playerStatsApi.agents(scope, signal), !playerId && tab === "agents" && validDates);
  const data = metadata.data;
  const playerIdentity = detail.data?.player || (identity.current?.player_id === Number(playerId) ? identity.current : null);
  useEffect(() => { if (detail.data) identity.current = detail.data.player; }, [detail.data]);
  const currentEvent = data?.events.find(event => String(event.event_id) === scope.event_id);
  const filterCount = Object.values(scope).filter(Boolean).length;

  useEffect(() => {
    if (directory.data && directory.data.total_pages > 0 && page > directory.data.total_pages) setPage(directory.data.total_pages);
  }, [directory.data, page]);

  useEffect(() => {
    const pages = detail.data ? Math.ceil(detail.data.recent_total / RECENT_SIZE) : 0;
    if (pages > 0 && recentPage > pages) setRecentPage(pages);
  }, [detail.data, recentPage]);

  useEffect(() => {
    const timer = window.setTimeout(() => { setDebouncedSearch(search.trim()); }, 250);
    return () => window.clearTimeout(timer);
  }, [search]);

  const viewQuery = useMemo(() => {
    const query: ResearchQuery = { view: "player", source: "vlr", stats_tab: tab };
    Object.entries(scope).forEach(([key, value]) => { if (value) query[key] = value; });
    if (playerId) { query.vlr_player = playerId; query.profile_tab = profileTab; if (compareId && compareId !== playerId) query.compare_vlr = compareId; }
    if (debouncedSearch) query.q = debouncedSearch;
    if (sort !== "acs") query.stats_sort = sort;
    if (minimumMaps !== 1) query.min_maps = String(minimumMaps);
    if (page > 1) query.stats_page = String(page);
    if (recentPage > 1 && playerId) query.recent_page = String(recentPage);
    return query;
  }, [scopeKey, playerId, compareId, tab, profileTab, debouncedSearch, sort, minimumMaps, page, recentPage]);

  const emitQuery = (query: ResearchQuery, options: QueryChangeOptions = { history: "replace", scroll: "preserve" }) => {
    const canonical = Object.fromEntries(Object.entries(query).filter(([, value]) => value !== "").sort(([a], [b]) => a.localeCompare(b)));
    const key = JSON.stringify(canonical);
    if (key === emittedQuery.current && !options.returnToDirectory) return;
    emittedQuery.current = key;
    notify.current(canonical, options);
  };
  useEffect(() => { emitQuery(viewQuery); }, [viewQuery]);

  const changeTab = (value: string) => {
    if (value === tab) return;
    emitQuery({ ...viewQuery, stats_tab: value }, { history: "push", scroll: "preserve" });
    setTab(value as "players" | "agents");
  };
  const changeProfileTab = (value: "recent" | "agents") => {
    if (value === profileTab) return;
    emitQuery({ ...viewQuery, profile_tab: value }, { history: "push", scroll: "preserve" });
    setProfileTab(value);
  };
  const returnToDirectory = () => {
    const query = { ...viewQuery };
    delete query.vlr_player; delete query.compare_vlr; delete query.profile_tab; delete query.recent_page;
    emitQuery(query, { returnToDirectory: true });
  };

  const changeScope = (patch: Partial<StatsFilters>) => { setScope(current => ({ ...current, ...patch })); setPage(1); setRecentPage(1); };
  const reset = () => { setScope({}); setSearch(""); setDebouncedSearch(""); setMinimumMaps(1); setPage(1); setRecentPage(1); };
  const selectPlayer = (id: number) => {
    const next: ResearchQuery = { ...viewQuery, vlr_player: String(id), profile_tab: "recent" };
    delete next.recent_page;
    emitQuery(next, { history: "push", scroll: "top" });
    setPlayerId(String(id)); setRecentPage(1); setProfileTab("recent");
  };
  const selectAgent = (agent: string) => {
    const next: ResearchQuery = { ...viewQuery, agent };
    delete next.stats_page; delete next.recent_page;
    if (playerId) next.profile_tab = "recent"; else next.stats_tab = "players";
    const changedTab = playerId ? profileTab !== "recent" : tab !== "players";
    emitQuery(next, { history: changedTab ? "push" : "replace", scroll: "preserve" });
    changeScope({ agent }); if (playerId) setProfileTab("recent"); else setTab("players");
  };
  const dateShortcut = (days: number | null) => {
    if (!days) { changeScope({ date_from: "", date_to: "" }); return; }
    const lastDate = (data?.date_max || new Date().toISOString()).slice(0, 10);
    const firstDate = new Date(`${lastDate}T12:00:00Z`);
    firstDate.setUTCDate(firstDate.getUTCDate() - days + 1);
    changeScope({ date_from: firstDate.toISOString().slice(0, 10), date_to: lastDate });
  };

  const researchTitle = playerIdentity ? `${playerIdentity.player_name} · 比赛表现` : tab === "agents" ? "特工总览" : "选手比赛表现";
  const researchSummary = detail.data ? `${detail.data.summary.maps} 张地图 · ${detail.data.summary.matches} 场比赛` : currentEvent?.name || "全部赛事";
  return <div className="ps-page ts-pane-pad" data-research-title={researchTitle} data-research-summary={researchSummary}>
    {playerId && <button className="ps-back" onClick={returnToDirectory}><ArrowLeft size={15}/>返回选手目录</button>}
    <header className="ps-page-header">
      {playerId && (
        <div className="ps-player-identity">
          <div className="ps-monogram" aria-hidden="true">{playerIdentity?.player_name.slice(0, 2) || "…"}</div>
          <div>
            <h2 className="ps-title">{playerIdentity?.player_name || (detail.error ? "选手主页" : "加载中…")}</h2>
            <p>{playerIdentity?.team || "—"}<span>最近效力</span></p>
          </div>
          {playerIdentity && (
            <a className="ps-button" href={`https://www.vlr.gg/player/${playerIdentity.player_id}`} target="_blank" rel="noreferrer">
              VLR 主页<ExternalLink size={13}/>
            </a>
          )}
        </div>
      )}
      <div className="ps-coverage">
        <strong>VCT 2026</strong>
        {data ? (
          <span>{number(data.players)} 名选手 · {number(data.maps)} 张地图 · {data.events.filter(event => event.maps > 0).length} 项赛事</span>
        ) : metadata.loading ? "加载中…" : null}
        {data?.date_max && <span>截至 {date(data.date_max)}</span>}
      </div>
    </header>
    {playerId && <p className="ps-identity-sample">{detail.data ? `当前样本：${number(detail.data.summary.maps)} 张地图 · ${number(detail.data.summary.matches)} 场比赛 · ${date(detail.data.summary.first_date)} — ${date(detail.data.summary.last_date)}` : "正在更新当前范围的样本…"}</p>}
    {metadata.error && <Status loading={false} error={metadata.error} retry={metadata.retry}/>}
    <section className="ps-filters" aria-label="统计范围筛选">
      <div className="ps-filter-fields"><label className="ps-event-filter">赛事<Select value={scope.event_id || "__all__"} onValueChange={value => changeScope({ event_id: value === "__all__" ? "" : value })}><SelectTrigger aria-label="赛事"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="__all__">全部赛事</SelectItem>{scope.event_id && !currentEvent && <SelectItem value={scope.event_id}>赛事 #{scope.event_id}</SelectItem>}{data?.events.map(event => <SelectItem key={event.event_id} value={String(event.event_id)}>{event.name}{event.maps === 0 ? "（暂无比赛统计）" : ""}</SelectItem>)}</SelectContent></Select></label><div className="ps-date-field"><span>开始日期</span><DateInput ariaLabel="开始日期" value={scope.date_from || ""} max={scope.date_to || undefined} onChange={next => changeScope({ date_from: next })}/></div><div className="ps-date-field"><span>结束日期</span><DateInput ariaLabel="结束日期" value={scope.date_to || ""} min={scope.date_from || undefined} onChange={next => changeScope({ date_to: next })}/></div><label>战队<Select value={scope.team || "__all__"} onValueChange={value => changeScope({ team: value === "__all__" ? "" : value })}><SelectTrigger aria-label="战队"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="__all__">全部战队</SelectItem>{scope.team && !data?.teams.includes(scope.team) && <SelectItem value={scope.team}>{scope.team}</SelectItem>}{data?.teams.map(team => <SelectItem key={team} value={team}>{team}</SelectItem>)}</SelectContent></Select></label><label>特工<Select value={scope.agent || "__all__"} onValueChange={value => changeScope({ agent: value === "__all__" ? "" : value })}><SelectTrigger aria-label="特工"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="__all__">全部特工</SelectItem>{scope.agent && !data?.agents.includes(scope.agent) && <SelectItem value={scope.agent}>{agentName(scope.agent)}</SelectItem>}{data?.agents.map(agent => <SelectItem key={agent} value={agent}>{agentName(agent)}</SelectItem>)}</SelectContent></Select></label></div>
      <div className="ps-date-shortcuts"><CalendarDays size={13}/><span>快捷时间</span><button onClick={() => dateShortcut(null)} aria-pressed={!scope.date_from && !scope.date_to}>全部</button><button onClick={() => dateShortcut(30)}>近 30 天</button><button onClick={() => dateShortcut(90)}>近 90 天</button><small>截至最新比赛日，含首尾两天</small><button className="ps-reset-btn" onClick={reset} disabled={!filterCount && !search && minimumMaps === 1}><RotateCcw size={12}/>重置</button></div>
      {!validDates && <p className="ps-date-error" role="alert">开始日期不能晚于结束日期。</p>}
    </section>

    {filterCount > 0 && (
      <div className="ps-scope-line">
        {scope.event_id && <button onClick={() => changeScope({ event_id: "" })}>{currentEvent?.name || `赛事 #${scope.event_id}`} ×</button>}
        {(scope.date_from || scope.date_to) && (
          <button onClick={() => dateShortcut(null)}>{scope.date_from || "最早"} — {scope.date_to || "最新"} ×</button>
        )}
        {scope.team && <button onClick={() => changeScope({ team: "" })} aria-label={`清除战队 ${scope.team}`}>{scope.team} ×</button>}
        {scope.agent && <button onClick={() => changeScope({ agent: "" })} aria-label={`清除特工 ${agentName(scope.agent)}`}>{agentName(scope.agent)} ×</button>}
      </div>
    )}

    {playerId ? <><Status loading={detail.loading} error={detail.error} retry={detail.retry} label="正在读取选手档案…"/>{detail.data && <><Profile profile={detail.data} compareProfile={compareDetail.data} compareId={compareId} compareCandidates={compareDirectory.data?.players || []} onCompareChange={setCompareId} onSelectAgent={selectAgent} recentPage={recentPage} onRecentPage={setRecentPage} section={profileTab} onSectionChange={changeProfileTab} crosswalkLink={crosswalk.data} onJumpToRib={onJumpToRib}/>{detail.data.summary.maps === 0 && <Empty title="这位选手在当前范围内没有出场数据" reset={reset}>已保留 {detail.data.player.player_name} 的主页，请扩大时间范围或更换赛事。</Empty>}</>}</> : <>
      <div className="ps-directory-heading"><Tabs label="研究对象" value={tab} items={[{ value: "players", label: <><Users size={16}/>选手目录{directory.data && <span>{number(directory.data.total)}</span>}</> }, { value: "agents", label: <><Crosshair size={16}/>特工总览</> }]} onValueChange={changeTab}/>{tab === "players" && directory.data && <span className="ps-directory-sample">范围内 {number(directory.data.summary.maps)} 张地图 · {number(directory.data.summary.matches)} 场比赛</span>}</div>
      <div {...tabPanelProps("研究对象", "players", tab)}>{tab === "players" && <><div className="ps-directory-tools"><label className="ps-search"><Search size={17}/><input aria-label="搜索选手名称" placeholder="搜索选手名称" value={search} onChange={event => { setSearch(event.target.value); setPage(1); }} maxLength={100}/>{search && <button onClick={() => { setSearch(""); setPage(1); }} aria-label="清空搜索">×</button>}</label><label>最少出场<Select value={String(minimumMaps)} onValueChange={value => { setMinimumMaps(Number(value)); setPage(1); }}><SelectTrigger aria-label="最少出场"><SelectValue /></SelectTrigger><SelectContent>{![1, 5, 10, 20].includes(minimumMaps) && <SelectItem value={String(minimumMaps)}>{minimumMaps} 张地图</SelectItem>}{[1, 5, 10, 20].map(value => <SelectItem key={value} value={String(value)}>{value} 张地图</SelectItem>)}</SelectContent></Select></label><label>排序<Select value={sort} onValueChange={value => { setSort(value as StatsSort); setPage(1); }}><SelectTrigger aria-label="排序"><SelectValue /></SelectTrigger><SelectContent>{SORTS.map(item => <SelectItem key={item.value} value={item.value}>{item.label}</SelectItem>)}</SelectContent></Select></label></div>
        <Status loading={directory.loading} error={directory.error} retry={directory.retry}/>
        {directory.data && (directory.data.players.length ? <><div className="ps-table-scroll ps-directory-scroll" tabIndex={0} aria-label="选手目录，可横向滚动"><table className="ps-table ps-directory-table"><thead><tr><th className="ps-rank-column">#</th><th><button onClick={() => { setSort("name"); setPage(1); }}>选手 {sort === "name" && <ArrowDown size={12}/>}</button></th>{([{ key: "maps", label: "地图" }, { key: "acs", label: "ACS" }, { key: "adr", label: "ADR" }, { key: "kd", label: "K/D" }, { key: "kast", label: "KAST" }] as const).map(item => <th key={item.key} aria-sort={sort === item.key ? "descending" : "none"}><button onClick={() => { setSort(item.key); setPage(1); }}>{item.label}{sort === item.key && <ArrowDown size={12}/>}</button></th>)}<th>特工</th><th>最近出场</th><th><span className="ps-sr-only">查看主页</span></th></tr></thead><tbody>{directory.data.players.map((player, index) => <tr key={player.player_id}><td className="ps-rank-column">{number((directory.data!.page - 1) * PAGE_SIZE + index + 1)}</td><td><button className="ps-player-link" data-player-key={player.player_id} onClick={() => selectPlayer(player.player_id)}><strong>{player.player_name}</strong><small>{player.team || "未知战队"}{player.teams.length > 1 ? ` · 曾代表 ${player.teams.length} 队` : ""}</small></button></td><td>{number(player.maps)}</td><td className="ps-stat-emphasis">{number(player.acs, 1)}</td><td>{number(player.adr, 1)}</td><td>{number(player.kd, 2)}</td><td>{percent(player.kast)}</td><td><div className="ps-agent-tags" title={player.agents.map(agentName).join("、")}>{player.agents.slice(0, 2).map(agent => <span key={agent}>{agentName(agent)}</span>)}{player.agents.length > 2 && <small>+{player.agents.length - 2}</small>}</div></td><td className="ps-date-cell">{date(player.last_date)}</td><td><button className="ps-open-player" data-player-key={player.player_id} onClick={() => selectPlayer(player.player_id)} aria-label={`打开 ${player.player_name} 的主页`}><ArrowRight size={16}/></button></td></tr>)}</tbody></table></div><Pagination page={directory.data.page} pages={directory.data.total_pages} total={directory.data.total} noun="位选手" onChange={setPage}/></> : <Empty title="当前条件没有匹配的选手" reset={reset}>尝试减少最少出场地图数、清空搜索，或扩大赛事和时间范围。</Empty>)}
      </>}</div><div {...tabPanelProps("研究对象", "agents", tab)}>{tab === "agents" && <><p className="ps-subtitle">按出场人次排序，双方选用同一特工分别计数。</p><Status loading={agents.loading} error={agents.error} retry={agents.retry} label="正在读取特工数据…"/>{agents.data && (agents.data.agents.length ? <AgentTable rows={[...agents.data.agents].sort((a, b) => b.maps - a.maps)} onSelect={selectAgent} global/> : <Empty title="当前范围没有特工数据" reset={reset}>调整赛事或时间范围，查看更多比赛。</Empty>)}</>}</div>
    </>}
    <details className="ps-method"><summary>统计口径<ChevronDown size={13}/></summary><p>数据来自 VLR 比赛记分板。ACS、ADR、KAST 按有效地图回合数加权，K/D 为总击杀除以总死亡。HS 为单图百分比均值，不等同于全样本命中头部比例。缺失统计显示「—」，不计作 0。最少出场与搜索仅筛选目录，不改变选手主页样本。</p><p>比赛近况显示双方名称和原始比分。特工总览按选手出场统计，同一地图双方选用同一特工时分别计数。</p></details>
  </div>;
}
