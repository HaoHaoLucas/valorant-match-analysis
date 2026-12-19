import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  Bookmark,
  Clapperboard,
  Database,
  Keyboard,
  LayoutDashboard,
  Search,
  Shield,
  Swords,
  UserRound,
} from "lucide-react";

import { Home } from "./views/Home";
import type { FilmSessionInput, ReplayDeepLink } from "./views/RoundReplay";
import {
  BriefModal,
  GlobalSearchModal,
  HelpModal,
  ObservationsModal,
  SourcesModal,
} from "./components/StudioDialogs";
import { formatAllNotesMarkdown } from "./lib/playbookExport";
import { hasOpenModal } from "./lib/modalStack";
import { deleteSnapshot, saveSnapshot } from "./lib/snapshotStore";
import { SegmentedControl } from "./components/ui/segmented";
import { Skeleton } from "./components/ui/skeleton";
import { mapName } from "./lib/display";
import {
  addObservation,
  deleteObservation,
  readObservations,
  type EvidenceDrawerReturn,
  type FilmClipRef,
  type ObservationNote,
  type ObservationSnapshot,
} from "./lib/studioStore";
import { useTheme } from "./lib/theme";
import {
  panels,
  queryUrl,
  readQuery,
  rememberResearch,
  resolveHomeNavQuery,
  resolveReplayReturnQuery,
  sourceFromUrl,
  type QueryChangeOptions,
  type ReplayReturnContext,
  type ResearchQuery,
  type Source,
} from "./lib/workspace";

const PlayerResearch = lazy(() =>
  import("./views/PlayerResearch").then(m => ({ default: m.PlayerResearch })),
);
const RoundReplay = lazy(() =>
  import("./views/RoundReplay").then(m => ({ default: m.RoundReplay })),
);
const TeamAnalysis = lazy(() =>
  import("./views/TeamAnalysis").then(m => ({ default: m.TeamAnalysis })),
);
const MatchupPrep = lazy(() =>
  import("./views/MatchupPrep").then(m => ({ default: m.MatchupPrep })),
);

const navigation = [
  { id: "home", label: "工作台", icon: LayoutDashboard },
  { id: "team", label: "战队", icon: Shield },
  { id: "matchup", label: "对位", icon: Swords },
  { id: "replay", label: "回放", icon: Clapperboard },
  { id: "player", label: "选手", icon: UserRound },
] as const;

type DirectoryReturn = Source & { index: number };

function elementSelector(element: HTMLElement) {
  if (element.dataset.playerKey) {
    return `[data-workspace="player"] ${
      element.classList.contains("ps-open-player")
        ? ".ps-open-player"
        : element.classList.contains("ps-player-link")
          ? ".ps-player-link"
          : ""
    }[data-player-key="${CSS.escape(element.dataset.playerKey)}"]`;
  }
  if (element.dataset.roundKey) {
    return `[data-round-key="${CSS.escape(element.dataset.roundKey)}"]`;
  }
  const parts: string[] = [];
  let node: HTMLElement | null = element;
  while (node && node !== document.body) {
    if (node.dataset.workspace) {
      parts.unshift(`[data-workspace="${node.dataset.workspace}"]`);
      break;
    }
    const parent: HTMLElement | null = node.parentElement;
    if (!parent) break;
    parts.unshift(
      `${node.tagName.toLowerCase()}:nth-child(${Array.from(parent.children).indexOf(node) + 1})`,
    );
    node = parent;
  }
  return parts.join(" > ");
}

function capturePosition(query: ResearchQuery): Source {
  const focused = document.activeElement as HTMLElement | null;
  return {
    query,
    scroll: window.scrollY,
    focus: focused && focused !== document.body ? elementSelector(focused) : undefined,
    scrolls: Array.from(
      document
        .querySelector(`[data-workspace="${query.view}"]`)
        ?.querySelectorAll<HTMLElement>(
          "[aria-label], .ts-table-scroll, .ps-table-scroll, .ev-scroll, .hm-formations, .ts-player-rail",
        ) || [],
    )
      .filter(el => el.getClientRects().length && (el.scrollTop > 0 || el.scrollLeft > 0))
      .map(el => ({ selector: elementSelector(el), top: el.scrollTop, left: el.scrollLeft })),
  };
}

function rememberCurrent(query: ResearchQuery) {
  if (query.view === "home") return;
  const root = document.querySelector(`[data-workspace="${query.view}"]`);
  const identity = root?.querySelector<HTMLElement>("[data-research-title]");
  const title =
    query.view === "matchup" && query.team_a && query.team_b
      ? `${query.team_a} vs ${query.team_b}${query.map ? ` · ${mapName(query.map)}` : ""}`
      : identity?.dataset.researchTitle || root?.querySelector("h1")?.textContent?.trim();
  const summary = [
    query.view === "team"
      ? panels.find(p => p.id === query.panel)?.label
      : query.view === "matchup"
        ? "赛前对位"
        : query.view === "player"
          ? query.source === "rib"
            ? "回合影响"
            : "比赛表现"
          : "回放",
    (query.view === "team" || query.view === "matchup") && query.map ? mapName(query.map) : "",
    query.date_from || query.date_to
      ? `${query.date_from || "最早"} — ${query.date_to || "最新"}`
      : "",
    query.agent || "",
    identity?.dataset.researchSummary || "",
  ]
    .filter(Boolean)
    .join(" · ");
  rememberResearch(query, { title, summary });
}

function defaultSourceLabel(src: Source | null): string {
  if (!src) return "工作台";
  if (src.label) return src.label;
  if (src.query.view === "team") {
    if (src.query.panel === "clusters") return "阵型聚类";
    if (src.query.panel === "spatial") return "空间观察";
    return "战队";
  }
  if (src.query.view === "matchup") return "赛前对位";
  if (src.query.view === "player") return "选手";
  return "工作台";
}

export default function App() {
  const [query, setQuery] = useState(readQuery);
  const current = useRef(query);
  const [epoch, setEpoch] = useState(0);
  const [source, setSource] = useState<Source | null>(
    () => history.state?.source || sourceFromUrl(readQuery().return),
  );
  const sourceRef = useRef(source);
  const queries = useRef<Record<string, ResearchQuery>>({ [query.view]: query });
  const directory = useRef<DirectoryReturn | null>(history.state?.directory || null);
  const restoration = useRef<number | undefined>(undefined);
  const [visited, setVisited] = useState(() => new Set([query.view]));
  const [seeds, setSeeds] = useState<Record<string, ResearchQuery>>({ [query.view]: query });
  const [replayLink, setReplayLink] = useState<ReplayDeepLink | null>(() =>
    query.view === "replay" && query.map
      ? {
          mapId: query.map,
          roundNum: Number(query.round) || 1,
          ms:
            query.event_t != null && Number.isFinite(Number(query.event_t))
              ? Math.max(0, Math.round(Number(query.event_t) * 1000))
              : undefined,
        }
      : null,
  );

  const sessionSeqRef = useRef(0);
  const [filmSession, setFilmSession] = useState<FilmSessionInput | null>(null);
  const [restoreTeamEvidence, setRestoreTeamEvidence] = useState<EvidenceDrawerReturn | null>(null);
  const [restorePlayerEvidence, setRestorePlayerEvidence] = useState<EvidenceDrawerReturn | null>(null);

  const [observations, setObservations] = useState<ObservationNote[]>(() => readObservations());
  const [obsOpen, setObsOpen] = useState(false);
  const [briefId, setBriefId] = useState<string | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [toast, setToast] = useState("");
  const toastTimerRef = useRef<number | undefined>(undefined);

  const { resolved, setPreference } = useTheme();

  // Sliding top-navigation inkbar
  const topnavRef = useRef<HTMLElement>(null);
  const navBtnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const navMountedRef = useRef(false);
  const [navInk, setNavInk] = useState<{ left: number; width: number; ready: boolean; animate: boolean }>({
    left: 0,
    width: 0,
    ready: false,
    animate: false,
  });

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(""), 2400);
  }, []);

  const exportAllNotes = useCallback(() => {
    const md = formatAllNotesMarkdown(observations);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `tactical-studio-notes-${new Date().toISOString().slice(0, 10)}.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showToast(`已导出 ${observations.length} 条复盘笔记 (Markdown)`);
  }, [observations, showToast]);

  const active = query.view;
  const title = navigation.find(n => n.id === active)?.label || "工作台";

  useLayoutEffect(() => {
    const measure = (animate: boolean) => {
      const btn = navBtnRefs.current[active];
      if (!btn || btn.offsetWidth <= 0) {
        setNavInk(prev => (prev.ready ? { ...prev, ready: false } : prev));
        return;
      }
      const nextLeft = btn.offsetLeft + 11;
      const nextWidth = Math.max(0, btn.offsetWidth - 22);
      setNavInk(prev => {
        if (prev.ready && prev.left === nextLeft && prev.width === nextWidth) return prev;
        return { left: nextLeft, width: nextWidth, ready: true, animate };
      });
    };
    const shouldAnim = navMountedRef.current;
    navMountedRef.current = true;
    measure(shouldAnim);
    const nav = topnavRef.current;
    if (!nav || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measure(false));
    ro.observe(nav);
    return () => ro.disconnect();
  }, [active]);

  const save = useCallback((q: ResearchQuery, push = false, position?: Source) => {
    try {
      if (sourceRef.current) {
        sessionStorage.setItem("fieldwork.source", JSON.stringify(sourceRef.current));
      } else {
        sessionStorage.removeItem("fieldwork.source");
      }
    } catch {
      /* Optional recovery backup. */
    }
    const old = history.state || {};
    history[push ? "pushState" : "replaceState"](
      {
        query: q,
        source: sourceRef.current,
        directory: directory.current,
        index: (old.index || 0) + (push ? 1 : 0),
        position: position || capturePosition(q),
      },
      "",
      queryUrl(q),
    );
  }, []);

  function restoreScroll(position: Source) {
    clearInterval(restoration.current);
    let attempts = 0;
    restoration.current = window.setInterval(() => {
      window.scrollTo(0, position.scroll);
      const focused = position.focus ? document.querySelector<HTMLElement>(position.focus) : null;
      const containersReady = (position.scrolls || []).every(saved => {
        const el = document.querySelector<HTMLElement>(saved.selector);
        if (!el) return false;
        el.scrollTop = saved.top;
        el.scrollLeft = saved.left;
        return (
          Math.abs(el.scrollLeft - saved.left) < 2 && Math.abs(el.scrollTop - saved.top) < 2
        );
      });
      if (
        (Math.abs(window.scrollY - position.scroll) < 2 &&
          containersReady &&
          (!position.focus || focused?.getClientRects().length)) ||
        ++attempts > 80
      ) {
        clearInterval(restoration.current);
        restoration.current = undefined;
        focused?.focus({ preventScroll: true });
      }
    }, 80);
  }

  function navigate(
    rawQ: ResearchQuery,
    reset = false,
    sourceOverride?: {
      label?: string;
      evidenceReturn?: EvidenceDrawerReturn | null;
      preserveFilmSession?: boolean;
    },
  ) {
    let q = readQuery(queryUrl(rawQ));
    if (!reset && queryUrl(q) === queryUrl(current.current)) return;
    if (q.view === "replay" && !sourceOverride?.preserveFilmSession) {
      setFilmSession(null);
    }
    clearInterval(restoration.current);
    restoration.current = undefined;
    rememberCurrent(current.current);
    save(current.current);
    if (q.view === "replay" && current.current.view !== "replay") {
      const captured = capturePosition(current.current);
      if (sourceOverride?.label) captured.label = sourceOverride.label;
      if (sourceOverride?.evidenceReturn) captured.evidence = sourceOverride.evidenceReturn;
      sourceRef.current = captured;
      q = { ...q, return: queryUrl(current.current) };
      setSource(captured);
    }
    queries.current[q.view] = q;
    current.current = q;
    setQuery(q);
    if (!visited.has(q.view) || reset) setSeeds(s => ({ ...s, [q.view]: q }));
    if (reset) {
      setEpoch(e => e + 1);
      setVisited(new Set([q.view]));
    } else {
      setVisited(v => new Set([...v, q.view]));
    }
    save(q, true, { query: q, scroll: 0 });
    window.scrollTo(0, 0);
  }

  const updateQuery = useCallback(
    (view: string, q: ResearchQuery, options?: QueryChangeOptions) => {
      if (options?.returnToDirectory) {
        const saved = directory.current;
        const distance = saved ? saved.index - (history.state?.index || 0) : 0;
        if (saved && distance < 0) {
          history.go(distance);
          return;
        }
        const fallback = { ...q };
        delete fallback.vlr_player;
        delete fallback.compare_vlr;
        delete fallback.profile_tab;
        delete fallback.recent_page;
        navigate(saved?.query || fallback, true);
        if (saved) restoreScroll(saved);
        return;
      }
      const next = readQuery(
        queryUrl({
          ...q,
          view,
          ...(view === "replay" && current.current.return ? { return: current.current.return } : {}),
          ...(view === "team"
            ? {
                panel:
                  current.current.view === view
                    ? current.current.panel || "overview"
                    : queries.current.team?.panel || "overview",
              }
            : {}),
        }),
      );
      queries.current[view] = next;
      if (current.current.view !== view || queryUrl(next) === queryUrl(current.current)) return;
      const push = options?.history === "push";
      const old = current.current;
      if (push) {
        rememberCurrent(old);
        const position =
          history.state?.position && queryUrl(history.state.position.query) === queryUrl(old)
            ? (history.state.position as Source)
            : capturePosition(old);
        if (view === "player" && old.source === "vlr" && !old.vlr_player && next.vlr_player) {
          directory.current = { ...position, index: history.state?.index || 0 };
        }
        save(old, false, position);
      }
      current.current = next;
      setQuery(next);
      const position =
        options?.scroll === "top" ? { query: next, scroll: 0 } : capturePosition(next);
      save(next, push, position);
      if (options?.scroll === "top") {
        clearInterval(restoration.current);
        restoration.current = undefined;
        window.scrollTo(0, 0);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [save],
  );

  const homeChanged = useCallback((q: ResearchQuery) => updateQuery("home", q), [updateQuery]);
  const teamChanged = useCallback((q: ResearchQuery) => updateQuery("team", q), [updateQuery]);
  const matchupChanged = useCallback((q: ResearchQuery) => updateQuery("matchup", q), [updateQuery]);
  const playerChanged = useCallback(
    (q: ResearchQuery, options?: QueryChangeOptions) => updateQuery("player", q, options),
    [updateQuery],
  );
  const replayChanged = useCallback((q: ResearchQuery) => updateQuery("replay", q), [updateQuery]);
  const consumed = useCallback(() => setReplayLink(null), []);

  const openReplay = useCallback(
    (mapId: string, roundNum: number, eventTime?: number) => {
      const ms = eventTime != null && Number.isFinite(eventTime) ? Math.max(0, Math.round(eventTime * 1000)) : undefined;
      setFilmSession(null);
      setReplayLink({ mapId, roundNum, ms });
      navigate({
        view: "replay",
        map: mapId,
        round: String(roundNum),
        ...(eventTime != null ? { event_t: String(eventTime) } : {}),
        ...(queries.current.replay?.model ? { model: queries.current.replay.model } : {}),
      });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const launchFilm = useCallback(
    (
      clips: FilmClipRef[],
      index: number,
      snapshot: ObservationSnapshot,
      options?: {
        ms?: number;
        clipMode?: boolean;
        sourceLabel?: string;
        evidenceReturn?: EvidenceDrawerReturn | null;
        drawings?: FilmSessionInput["drawings"];
      },
    ) => {
      if (!clips.length) return;
      const safeIdx = Math.max(0, Math.min(clips.length - 1, index));
      const target = clips[safeIdx];
      const startMs = options?.ms ?? target.startMs;
      sessionSeqRef.current += 1;
      setReplayLink(null);
      setFilmSession({
        id: sessionSeqRef.current,
        queue: clips,
        index: safeIdx,
        ms: startMs,
        clipMode: options?.clipMode,
        snapshot,
        drawings: options?.drawings,
      });
      navigate(
        {
          view: "replay",
          map: target.mapId,
          round: String(target.roundNum),
          ...(startMs > 0 ? { event_t: (startMs / 1000).toFixed(1) } : {}),
          ...(queries.current.replay?.model ? { model: queries.current.replay.model } : {}),
        },
        false,
        {
          label: options?.sourceLabel,
          evidenceReturn: options?.evidenceReturn,
          preserveFilmSession: true,
        },
      );
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  function returnToSource(replayContext?: ReplayReturnContext) {
    const saved = sourceRef.current;
    sourceRef.current = null;
    setSource(null);
    if (saved?.evidence) {
      const ev = saved.evidence as EvidenceDrawerReturn;
      if (saved.query.view === "team") setRestoreTeamEvidence(ev);
      else if (saved.query.view === "player") setRestorePlayerEvidence(ev);
    }
    const target = resolveReplayReturnQuery(saved, replayContext);
    navigate(target);
    if (saved && target.view === saved.query.view && target.team === saved.query.team) {
      restoreScroll(saved);
    }
  }

  useEffect(() => {
    const onPop = () => {
      const q = readQuery();
      current.current = q;
      queries.current[q.view] = q;
      sourceRef.current = history.state?.source || null;
      setSource(sourceRef.current);
      directory.current = history.state?.directory || null;
      setQuery(q);
      setSeeds(s => ({ ...s, [q.view]: q }));
      setVisited(new Set([q.view]));
      setEpoch(e => e + 1);
      setFilmSession(prev => {
        if (q.view !== "replay" || !prev) return null;
        const activeClip = prev.queue[prev.index];
        if (!activeClip || activeClip.mapId !== q.map || String(activeClip.roundNum) !== String(q.round || "")) {
          return null;
        }
        return prev;
      });
      setReplayLink(
        q.view === "replay" && q.map
          ? {
              mapId: q.map,
              roundNum: Number(q.round) || 1,
              ms:
                q.event_t != null && Number.isFinite(Number(q.event_t))
                  ? Math.max(0, Math.round(Number(q.event_t) * 1000))
                  : undefined,
            }
          : null,
      );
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
    const cancelRestore = () => {
      clearInterval(restoration.current);
      restoration.current = undefined;
    };
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("wheel", cancelRestore, { passive: true });
    window.addEventListener("touchstart", cancelRestore, { passive: true });
    return () => {
      window.removeEventListener("popstate", onPop);
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("wheel", cancelRestore);
      window.removeEventListener("touchstart", cancelRestore);
      clearInterval(restoration.current);
      cancelAnimationFrame(pending);
    };
  }, [save]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.isComposing) return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        if (hasOpenModal()) return;
        ev.preventDefault();
        setSearchOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    document.title = `${title} · Tactical Studio`;
  }, [title]);

  const activeBrief = briefId ? observations.find(n => n.id === briefId) || null : null;

  const handleNavClick = (id: (typeof navigation)[number]["id"]) => {
    if (id === "team") {
      navigate({
        ...(queries.current.team || {}),
        view: "team",
        panel: queries.current.team?.panel || "overview",
      });
    } else if (id === "home") {
      navigate(resolveHomeNavQuery(current.current, queries.current.home, queries.current.team));
    } else {
      navigate(queries.current[id] || { view: id });
    }
  };

  return (
    <div
      className={`ts-shell ${active === "replay" ? "filming" : ""}`}
      onClickCapture={() => save(current.current)}
      onKeyDownCapture={() => save(current.current)}
    >
      <a className="ts-skip" href="#workspace">
        跳到主要内容
      </a>

      {/* Single-Row Editorial Top Navigation */}
      <header className="ts-header">
        <div className="ts-header-left">
          <button
            type="button"
            className="ts-brand-btn"
            onClick={() => handleNavClick("home")}
          >
            <span className="ts-brand-bar" aria-hidden="true" />
            <span>Tactical Studio</span>
          </button>

          <nav className="ts-topnav" ref={topnavRef} aria-label="主导航">
            {navigation.map(item => (
              <button
                key={item.id}
                ref={el => {
                  navBtnRefs.current[item.id] = el;
                }}
                type="button"
                className={`ts-topnav-item ${active === item.id ? "active" : ""}`}
                aria-current={active === item.id ? "page" : undefined}
                onClick={() => handleNavClick(item.id)}
              >
                {item.label}
              </button>
            ))}
            {navInk.ready && (
              <span
                aria-hidden="true"
                className={`ts-topnav-ink ${navInk.animate ? "is-animated" : ""}`}
                style={{ transform: `translateX(${navInk.left}px)`, width: navInk.width }}
              />
            )}
          </nav>
        </div>

        <div className="ts-header-right">
          <button
            type="button"
            className="ts-ctrl"
            style={{ color: "var(--ink-2)" }}
            onClick={() => setSearchOpen(true)}
            aria-label="全局搜索"
          >
            <Search size={14} />
            <span className="ts-desktop-only">搜索</span>
            <kbd className="ts-desktop-only">Ctrl K</kbd>
          </button>

          <button
            type="button"
            className="ts-ctrl"
            style={{ color: "var(--ink-2)" }}
            onClick={() => setObsOpen(true)}
            aria-label={`复盘笔记（${observations.length}）`}
          >
            <Bookmark size={14} />
            <span className="ts-desktop-only">笔记</span>
            {observations.length > 0 && <span className="ts-mono">{observations.length}</span>}
          </button>

          <button
            type="button"
            className="ts-iconbtn ts-desktop-only"
            aria-label="快捷键"
            title="快捷键"
            onClick={() => setHelpOpen(true)}
          >
            <Keyboard />
          </button>

          <button
            type="button"
            className="ts-iconbtn ts-desktop-only"
            aria-label="数据口径"
            title="数据口径"
            onClick={() => setSourcesOpen(true)}
          >
            <Database />
          </button>

          <SegmentedControl
            ariaLabel="外观主题"
            value={resolved}
            options={[
              { value: "light", label: "浅色" },
              { value: "dark", label: "深色" },
            ]}
            onValueChange={val => setPreference(val)}
          />
        </div>
      </header>

      {/* Main Workspace Area */}
      <div className="ts-work">
        <div className="ts-content" id="workspace" tabIndex={-1}>
          {query.view === "home" && (
            <Home
              key={`home-${epoch}`}
              initial={
                query.team
                  ? query
                  : queries.current.home?.team
                    ? queries.current.home
                    : queries.current.team || {}
              }
              observations={observations}
              navigate={q => navigate(q, true)}
              onQueryChange={homeChanged}
              onLaunchFilm={launchFilm}
              onOpenReplay={openReplay}
              onOpenBrief={id => setBriefId(id)}
              onOpenObservations={() => setObsOpen(true)}
            />
          )}

          <Suspense
            fallback={
              <div role="status" aria-label="正在加载页面" className="ts-sheet ts-pane-pad" style={{ display: "grid", gap: 16 }}>
                <Skeleton className="h-10 w-64" />
                <div className="ts-headline-strip cols-3">
                  <div className="ts-headline-cell"><Skeleton className="h-12 w-full" /></div>
                  <div className="ts-headline-cell"><Skeleton className="h-12 w-full" /></div>
                  <div className="ts-headline-cell"><Skeleton className="h-12 w-full" /></div>
                </div>
                <Skeleton className="h-64 w-full" />
              </div>
            }
          >
            <div data-workspace="team" hidden={query.view !== "team"}>
              {visited.has("team") && (
                <TeamAnalysis
                  key={`team-${epoch}`}
                  initial={seeds.team || {}}
                  active={query.view === "team"}
                  panel={
                    query.view === "team"
                      ? query.panel || "overview"
                      : queries.current.team?.panel || "overview"
                  }
                  onPanelChange={panel =>
                    navigate({ ...queries.current.team, view: "team", panel })
                  }
                  onQueryChange={teamChanged}
                  onOpenReplay={openReplay}
                  onLaunchFilm={launchFilm}
                  restoreEvidence={restoreTeamEvidence}
                  onRestoreEvidenceConsumed={() => setRestoreTeamEvidence(null)}
                />
              )}
            </div>

            <div data-workspace="matchup" hidden={query.view !== "matchup"}>
              {visited.has("matchup") && (
                <MatchupPrep
                  key={`matchup-${epoch}`}
                  initial={seeds.matchup || {}}
                  onQueryChange={matchupChanged}
                  onOpenReplay={openReplay}
                  onNavigate={q => navigate(q, true)}
                />
              )}
            </div>

            <div data-workspace="player" hidden={query.view !== "player"}>
              {visited.has("player") && (
                <PlayerResearch
                  key={`player-${epoch}`}
                  initial={seeds.player || {}}
                  onQueryChange={playerChanged}
                  onOpenReplay={openReplay}
                  onLaunchFilm={launchFilm}
                  restoreEvidence={restorePlayerEvidence}
                  onRestoreEvidenceConsumed={() => setRestorePlayerEvidence(null)}
                />
              )}
            </div>

            <div data-workspace="replay" hidden={query.view !== "replay"}>
              {query.view === "replay" && (
                <RoundReplay
                  key={`replay-${epoch}`}
                  initial={query}
                  deepLink={replayLink}
                  filmSession={filmSession}
                  sourceLabel={defaultSourceLabel(source)}
                  onReturn={returnToSource}
                  onDeepLinkConsumed={consumed}
                  onQueryChange={replayChanged}
                  onSaveNote={async (note, snapshotDataUrl) => {
                    let finalNote = note;
                    if (snapshotDataUrl) {
                      const key = `snap:${note.id}`;
                      const storedInIdb = await saveSnapshot(key, snapshotDataUrl);
                      if (storedInIdb) {
                        finalNote = { ...note, snapshotKey: key };
                      } else {
                        finalNote = { ...note, snapshotDataUrl };
                      }
                    }
                    const res = addObservation(finalNote);
                    if (!res.ok) {
                      if (finalNote.snapshotKey) void deleteSnapshot(finalNote.snapshotKey);
                      return { ok: false, error: res.error };
                    }
                    setObservations(res.notes);
                    showToast(`已保存：${finalNote.title}`);
                    return { ok: true };
                  }}
                  onOpenSearch={() => setSearchOpen(true)}
                  onToast={showToast}
                />
              )}
            </div>
          </Suspense>
        </div>
      </div>

      {/* Mobile Bottom Navigation */}
      <nav className="ts-mobile-nav" aria-label="移动导航">
        {navigation.map(item => (
          <button
            key={item.id}
            type="button"
            className={active === item.id ? "active" : ""}
            aria-current={active === item.id ? "page" : undefined}
            onClick={() => handleNavClick(item.id)}
          >
            <item.icon />
            <span>{item.label}</span>
          </button>
        ))}
      </nav>

      {/* Global Overlays */}
      {obsOpen && (
        <ObservationsModal
          notes={observations}
          onOpenBrief={id => {
            setObsOpen(false);
            setBriefId(id);
          }}
          onDelete={id => {
            const target = observations.find(n => n.id === id);
            const res = deleteObservation(id);
            if (!res.ok) {
              showToast(res.error || "删除失败");
              return;
            }
            if (target?.snapshotKey) void deleteSnapshot(target.snapshotKey);
            setObservations(res.notes);
            showToast("已删除笔记");
          }}
          onExportAll={exportAllNotes}
          onClose={() => setObsOpen(false)}
        />
      )}

      {activeBrief && (
        <BriefModal
          note={activeBrief}
          theme={resolved}
          onOpenList={() => {
            setBriefId(null);
            setObsOpen(true);
          }}
          onPlayClip={(note, clipIdx) => {
            setBriefId(null);
            const clip = note.clips[clipIdx];
            const matchesAt = Boolean(
              clip &&
                note.at &&
                clip.mapId === note.at.mapId &&
                clip.roundNum === note.at.roundNum,
            );
            launchFilm(note.clips, clipIdx, note.snapshot, {
              ms: matchesAt ? note.at!.ms : clip?.startMs,
              clipMode: note.clips.length > 1,
              sourceLabel: "复盘简报",
              drawings: matchesAt ? note.drawings : undefined,
            });
          }}
          onToast={showToast}
          onClose={() => setBriefId(null)}
        />
      )}

      {searchOpen && (
        <GlobalSearchModal
          resolvedTheme={resolved}
          onSelectTeam={(team, map) =>
            navigate(
              { view: "team", team, ...(map ? { map } : {}), panel: "overview", last_n: "10" },
              true,
            )
          }
          onSelectPlayer={pid =>
            navigate({ view: "player", source: "rib", player: pid }, true)
          }
          onSelectVlrPlayer={pid =>
            navigate({ view: "player", source: "vlr", vlr_player: pid }, true)
          }
          onOpenReplay={(mapId, rn) => openReplay(mapId, rn)}
          onOpenMatchup={() => navigate({ view: "matchup" }, true)}
          onToggleTheme={() => setPreference(resolved === "dark" ? "light" : "dark")}
          onExportAllNotes={observations.length > 0 ? exportAllNotes : undefined}
          onOpenHelp={() => setHelpOpen(true)}
          onNavigate={q => navigate(q, true)}
          onClose={() => setSearchOpen(false)}
        />
      )}

      {helpOpen && <HelpModal onClose={() => setHelpOpen(false)} />}
      {sourcesOpen && <SourcesModal onClose={() => setSourcesOpen(false)} />}

      {toast && (
        <div className="ts-toast" role="status" aria-live="polite">
          {toast}
        </div>
      )}
    </div>
  );
}
