import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { PanelsTopLeft, Users, UserRound, ChartNoAxesCombined, Database, Sun, Moon, Monitor } from "lucide-react";
import { Home } from "./views/Home";
import { useTheme, type ThemePreference } from "./lib/theme";
import { panels, readQuery, queryUrl, rememberResearch, sourceFromUrl, type QueryChangeOptions, type ResearchQuery, type Source } from "./lib/workspace";
import { mapName } from "./lib/display";

const PlayerResearch = lazy(() => import("./views/PlayerResearch").then(m => ({ default: m.PlayerResearch })));
const RoundReplay = lazy(() => import("./views/RoundReplay").then(m => ({ default: m.RoundReplay })));
const TeamAnalysis = lazy(() => import("./views/TeamAnalysis").then(m => ({ default: m.TeamAnalysis })));

const navigation = [
  { id: "home", label: "工作台", icon: PanelsTopLeft }, { id: "team", label: "战队研究", icon: Users },
  { id: "player", label: "选手研究", icon: UserRound },
  { id: "replay", label: "回合复盘", icon: ChartNoAxesCombined },
];

type DirectoryReturn = Source & { index: number };
function elementSelector(element: HTMLElement) {
  if (element.dataset.playerKey) return `[data-workspace="player"] ${element.classList.contains("ps-open-player") ? ".ps-open-player" : element.classList.contains("ps-player-link") ? ".ps-player-link" : ""}[data-player-key="${CSS.escape(element.dataset.playerKey)}"]`;
  if (element.dataset.roundKey) return `[data-round-key="${CSS.escape(element.dataset.roundKey)}"]`;
  const parts: string[] = [];
  let node: HTMLElement | null = element;
  while (node && node !== document.body) {
    if (node.dataset.workspace) { parts.unshift(`[data-workspace="${node.dataset.workspace}"]`); break; }
    const parent: HTMLElement | null = node.parentElement;
    if (!parent) break;
    parts.unshift(`${node.tagName.toLowerCase()}:nth-child(${Array.from(parent.children).indexOf(node) + 1})`);
    node = parent;
  }
  return parts.join(" > ");
}
function capturePosition(query: ResearchQuery): Source {
  const focused = document.activeElement as HTMLElement | null;
  return {
    query, scroll: window.scrollY,
    focus: focused && focused !== document.body ? elementSelector(focused) : undefined,
    scrolls: Array.from(document.querySelector(`[data-workspace="${query.view}"]`)?.querySelectorAll<HTMLElement>("[aria-label], .fw-table-scroll, .ps-table-scroll, .ev-scroll, .hm-formations") || [])
      .filter(el => el.getClientRects().length && (el.scrollTop > 0 || el.scrollLeft > 0))
      .map(el => ({ selector: elementSelector(el), top: el.scrollTop, left: el.scrollLeft })),
  };
}
function rememberCurrent(query: ResearchQuery) {
  const root = document.querySelector(`[data-workspace="${query.view}"]`);
  const identity = root?.querySelector<HTMLElement>("[data-research-title]");
  const title = identity?.dataset.researchTitle || root?.querySelector("h1")?.textContent?.trim();
  const summary = [
    query.view === "team" ? panels.find(p => p.id === query.panel)?.label : query.view === "player" ? (query.source === "rib" ? "回合影响 · rib.gg" : "比赛表现 · VLR.gg") : "回合复盘",
    query.view === "team" && query.map ? mapName(query.map) : "",
    query.date_from || query.date_to ? `${query.date_from || "最早记录"} — ${query.date_to || "最新记录"}` : "",
    query.agent || "",
    identity?.dataset.researchSummary || "",
  ].filter(Boolean).join(" · ");
  rememberResearch(query, { title, summary });
}

export default function App() {
  const [query, setQuery] = useState(readQuery), current = useRef(query);
  const [epoch, setEpoch] = useState(0), [source, setSource] = useState<Source | null>(() => history.state?.source || sourceFromUrl(readQuery().return));
  const sourceRef = useRef(source), queries = useRef<Record<string, ResearchQuery>>({ [query.view]: query });
  const directory = useRef<DirectoryReturn | null>(history.state?.directory || null);
  const restoration = useRef<number | undefined>(undefined);
  const [visited, setVisited] = useState(() => new Set([query.view]));
  const [seeds, setSeeds] = useState<Record<string, ResearchQuery>>({ [query.view]: query });
  const [replayLink, setReplayLink] = useState(() => query.view === "replay" && query.map ? { mapId: query.map, roundNum: Number(query.round) || 1 } : null);
  const [info, setInfo] = useState(false); const dialog = useRef<HTMLDialogElement>(null);
  const { preference, resolved, setPreference } = useTheme();
  const ThemeIcon = preference === "system" ? Monitor : resolved === "dark" ? Moon : Sun;
  const active = query.view;
  const title = navigation.find(n => n.id === active)?.label || "工作台";
  const subtitle = query.view === "team" ? panels.find(p => p.id === query.panel)?.label : undefined;
  const save = (q: ResearchQuery, push = false, position?: Source) => {
    try { if (sourceRef.current) sessionStorage.setItem("fieldwork.source", JSON.stringify(sourceRef.current)); else sessionStorage.removeItem("fieldwork.source"); } catch { /* Optional recovery backup. */ }
    const old = history.state || {};
    history[push ? "pushState" : "replaceState"]({
      query: q, source: sourceRef.current, directory: directory.current,
      index: (old.index || 0) + (push ? 1 : 0),
      position: position || capturePosition(q),
    }, "", queryUrl(q));
  };
  const updateQuery = useCallback((view: string, q: ResearchQuery, options?: QueryChangeOptions) => {
    if (options?.returnToDirectory) {
      const saved = directory.current;
      const distance = saved ? saved.index - (history.state?.index || 0) : 0;
      if (saved && distance < 0) { history.go(distance); return; }
      const fallback = { ...q };
      delete fallback.vlr_player; delete fallback.profile_tab; delete fallback.recent_page;
      navigate(saved?.query || fallback, true);
      if (saved) restoreScroll(saved);
      return;
    }
    const next = readQuery(queryUrl({ ...q, view, ...(view === "replay" && current.current.return ? { return: current.current.return } : {}), ...(view === "team" ? { panel: current.current.view === view ? current.current.panel || "overview" : queries.current.team?.panel || "overview" } : {}) }));
    queries.current[view] = next;
    if (current.current.view !== view || queryUrl(next) === queryUrl(current.current)) return;
    const push = options?.history === "push";
    const old = current.current;
    if (push) {
      rememberCurrent(old);
      const position = history.state?.position && queryUrl(history.state.position.query) === queryUrl(old) ? history.state.position as Source : capturePosition(old);
      if (view === "player" && old.source === "vlr" && !old.vlr_player && next.vlr_player) {
        directory.current = { ...position, index: history.state?.index || 0 };
      }
      save(old, false, position);
    }
    current.current = next; setQuery(next);
    const position = options?.scroll === "top" ? { query: next, scroll: 0 } : capturePosition(next);
    save(next, push, position);
    if (options?.scroll === "top") { clearInterval(restoration.current); restoration.current = undefined; window.scrollTo(0, 0); }
  }, []);
  const teamChanged = useCallback((q: ResearchQuery) => updateQuery("team", q), [updateQuery]);
  const playerChanged = useCallback((q: ResearchQuery, options?: QueryChangeOptions) => updateQuery("player", q, options), [updateQuery]);
  const replayChanged = useCallback((q: ResearchQuery) => updateQuery("replay", q), [updateQuery]);
  const consumed = useCallback(() => setReplayLink(null), []);
  function navigate(q: ResearchQuery, reset = false) {
    q = readQuery(queryUrl(q));
    if (!reset && queryUrl(q) === queryUrl(current.current)) return;
    clearInterval(restoration.current); restoration.current = undefined;
    rememberCurrent(current.current); save(current.current);
    if (q.view === "replay" && current.current.view !== "replay") {
      sourceRef.current = capturePosition(current.current);
      q = { ...q, return: queryUrl(current.current) };
      setSource(sourceRef.current);
    }
    queries.current[q.view] = q; current.current = q; setQuery(q);
    if (!visited.has(q.view) || reset) setSeeds(s => ({ ...s, [q.view]: q }));
    if (reset) { setEpoch(e => e + 1); setVisited(new Set([q.view])); } else setVisited(v => new Set([...v, q.view]));
    save(q, true, { query: q, scroll: 0 }); window.scrollTo(0, 0);
  }
  const openReplay = (mapId: string, roundNum: number, eventTime?: number) => {
    setReplayLink({ mapId, roundNum });
    navigate({ view: "replay", map: mapId, round: String(roundNum), ...(eventTime != null ? { event_t: String(eventTime) } : {}), ...(queries.current.replay?.model ? { model: queries.current.replay.model } : {}) });
  };
  function restoreScroll(position: Source) {
    clearInterval(restoration.current);
    let attempts = 0;
    restoration.current = window.setInterval(() => {
      window.scrollTo(0, position.scroll);
      const focused = position.focus ? document.querySelector<HTMLElement>(position.focus) : null;
      const containersReady = (position.scrolls || []).every(saved => {
        const el = document.querySelector<HTMLElement>(saved.selector);
        if (!el) return false;
        el.scrollTop = saved.top; el.scrollLeft = saved.left;
        return Math.abs(el.scrollLeft - saved.left) < 2 && Math.abs(el.scrollTop - saved.top) < 2;
      });
      if ((Math.abs(window.scrollY - position.scroll) < 2 && containersReady && (!position.focus || focused?.getClientRects().length)) || ++attempts > 100) {
        clearInterval(restoration.current); restoration.current = undefined;
        focused?.focus({ preventScroll: true });
      }
    }, 100);
  }
  function returnToSource() {
    if (!sourceRef.current) return navigate({ view: "home" });
    const saved = sourceRef.current; sourceRef.current = null; setSource(null);
    navigate(saved.query); restoreScroll(saved);
  }
  useEffect(() => {
    const onPop = () => {
      const q = readQuery(); current.current = q; queries.current[q.view] = q;
      sourceRef.current = history.state?.source || null; setSource(sourceRef.current);
      directory.current = history.state?.directory || null;
      setQuery(q); setSeeds(s => ({ ...s, [q.view]: q })); setVisited(new Set([q.view])); setEpoch(e => e + 1);
      setReplayLink(q.view === "replay" && q.map ? { mapId: q.map, roundNum: Number(q.round) || 1 } : null);
      restoreScroll(history.state?.position || { query: q, scroll: history.state?.scroll || 0 });
    };
    window.addEventListener("popstate", onPop);
    history.scrollRestoration = "manual";
    if (history.state?.position) restoreScroll(history.state.position);
    let pending = 0;
    const onScroll = () => {
      if (restoration.current !== undefined) return;
      window.cancelAnimationFrame(pending);
      pending = window.requestAnimationFrame(() => save(current.current));
    };
    const cancelRestore = () => { clearInterval(restoration.current); restoration.current = undefined; };
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("wheel", cancelRestore, { passive: true });
    window.addEventListener("touchstart", cancelRestore, { passive: true });
    return () => { window.removeEventListener("popstate", onPop); window.removeEventListener("scroll", onScroll, true); window.removeEventListener("wheel", cancelRestore); window.removeEventListener("touchstart", cancelRestore); clearInterval(restoration.current); cancelAnimationFrame(pending); };
  }, []);
  useEffect(() => { document.title = `${title} · FIELDWORK`; }, [title]);
  useEffect(() => { if (info) dialog.current?.showModal(); }, [info]);
  return <div className="fw-app" onClickCapture={() => save(current.current)} onKeyDownCapture={() => save(current.current)}>
    <a className="fw-skip" href="#workspace">跳到主要内容</a>
    <aside className="fw-sidebar"><button className="fw-brand" onClick={() => navigate({ view: "home" })}><PanelsTopLeft/><span><b>FIELDWORK</b><small>战队研究室</small></span></button><span className="fw-nav-label">研究空间</span>
      <nav aria-label="主导航">{navigation.map(n => <button key={n.id} aria-current={active === n.id ? "page" : undefined} onClick={() => {
        if (n.id === "team") navigate({ ...(queries.current.team || {}), view: "team", panel: queries.current.team?.panel || "overview" });
        else navigate(queries.current[n.id] || { view: n.id });
      }}><n.icon/><span>{n.label}</span></button>)}</nav>
      <div className="fw-sidebar-foot"><button onClick={() => setInfo(true)}><Database size={17}/>数据与口径</button><p>VCT / VCL · 2026<br/>rib.gg / VLR.gg</p></div>
    </aside>
    <div className="fw-shell"><header className="fw-topbar"><div><span>研究空间 / </span><strong>{title}</strong>{subtitle && <span> / {subtitle}</span>}</div><div className="fw-top-actions"><button className="fw-mobile-info" aria-label="数据与口径" onClick={() => setInfo(true)}><Database size={18}/></button><label className="fw-theme"><ThemeIcon size={17}/><select aria-label="颜色主题" value={preference} onChange={e => setPreference(e.target.value as ThemePreference)}><option value="light">浅色</option><option value="dark">暗色</option><option value="system">跟随系统</option></select></label></div></header>
      <div className="fw-content" id="workspace" tabIndex={-1}>
        {query.view === "home" && <Home initial={queries.current.team || {}} navigate={q => navigate(q, true)}/>}
        <Suspense fallback={<div role="status" className="py-8 text-text-2">正在加载研究页面…</div>}>
        <div data-workspace="team" hidden={query.view !== "team"}>{visited.has("team") && <TeamAnalysis key={`team-${epoch}`} initial={seeds.team || {}} active={query.view === "team"} panel={query.view === "team" ? query.panel || "overview" : queries.current.team?.panel || "overview"} onPanelChange={panel => navigate({ ...queries.current.team, view: "team", panel })} onQueryChange={teamChanged} onOpenReplay={openReplay}/>}</div>
        <div data-workspace="player" hidden={query.view !== "player"}>{visited.has("player") && <PlayerResearch key={`player-${epoch}`} initial={seeds.player || {}} onQueryChange={playerChanged} onOpenReplay={openReplay}/>}</div>
        <div data-workspace="replay" hidden={query.view !== "replay"}>{query.view === "replay" && <><button className="fw-return" onClick={returnToSource}>← {source ? `返回${source.query.view === "team" ? source.query.panel === "spatial" ? "空间观察" : "战队研究" : source.query.view === "player" ? "选手研究" : "工作台"}` : "返回工作台"}</button><RoundReplay key={`replay-${epoch}`} initial={query} deepLink={replayLink} onDeepLinkConsumed={consumed} onQueryChange={replayChanged}/></>}</div>
        </Suspense>
        <footer className="fw-global-foot"><span>VLR 比赛统计 · rib.gg 二维回放 · 统计口径与来源可追溯</span></footer>
      </div>
    </div>
    <dialog className="fw-dialog" ref={dialog} onClose={() => setInfo(false)}><header><h2>数据与口径</h2><button aria-label="关闭" onClick={() => dialog.current?.close()}>×</button></header><p>选手比赛统计来自 VLR.gg；战队空间分析、回放与 WPA 来自 rib.gg 二维回放。两类来源的选手与比赛 ID 独立，覆盖以各页面样本为准。</p><dl><dt>选手比赛统计</dt><dd>VLR 的 ACS、ADR、KAST 等字段来自比赛记分板；汇总口径和缺失值说明见选手页。</dd><dt>回放记录</dt><dd>二维站位、存活、经济、击杀、安拆包与技能施放位置。</dd><dt>规则分类</dt><dd>节奏与方位分布是推断，不等于区域控制或完整战术。</dd><dt>模型估计</dt><dd>胜率和 WPA 是复盘线索，事件窗口变化不代表因果责任。</dd><dt>同地图参考</dt><dd>按地图、级别与攻防筛选，未按日期、最近 N 张或指定对手裁剪。</dd><dt>回放数据边界</dt><dd>rib.gg 回放不含伤害量、爆头率、真实三维高度或完整技能轨迹。VLR 记分板中的 ADR / HS% 不能反推逐次伤害或射击。</dd></dl></dialog>
  </div>;
}
