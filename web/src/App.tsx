import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import {
  Bookmark,
  Clapperboard,
  Database,
  Keyboard,
  LayoutDashboard,
  Monitor,
  Moon,
  Search,
  Shield,
  Sun,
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
import { useTheme, type ThemePreference } from "./lib/theme";
import {
  panels,
  queryUrl,
  readQuery,
  rememberResearch,
  sourceFromUrl,
  type QueryChangeOptions,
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

const navigation = [
  { id: "home", label: "工作台", icon: LayoutDashboard },
  { id: "team", label: "战队研究", icon: Shield },
  { id: "replay", label: "回放室", icon: Clapperboard },
  { id: "player", label: "选手档案", icon: UserRound },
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
  const title = identity?.dataset.researchTitle || root?.querySelector("h1")?.textContent?.trim();
  const summary = [
    query.view === "team"
      ? panels.find(p => p.id === query.panel)?.label
      : query.view === "player"
        ? query.source === "rib"
          ? "回合影响 · rib.gg"
          : "比赛表现 · VLR.gg"
        : "回放室",
    query.view === "team" && query.map ? mapName(query.map) : "",
    query.date_from || query.date_to
      ? `${query.date_from || "最早记录"} — ${query.date_to || "最新记录"}`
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
    return "战队研究";
  }
  if (src.query.view === "player") return "选手档案";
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

  // Film session & evidence drawer restoration
  const sessionSeqRef = useRef(0);
  const [filmSession, setFilmSession] = useState<FilmSessionInput | null>(null);
  const [restoreTeamEvidence, setRestoreTeamEvidence] = useState<EvidenceDrawerReturn | null>(null);
  const [restorePlayerEvidence, setRestorePlayerEvidence] = useState<EvidenceDrawerReturn | null>(null);

  // Global overlays & observations
  const [observations, setObservations] = useState<ObservationNote[]>(() => readObservations());
  const [obsOpen, setObsOpen] = useState(false);
  const [briefId, setBriefId] = useState<string | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [toast, setToast] = useState("");
  const toastTimerRef = useRef<number | undefined>(undefined);

  const { preference, resolved, setPreference } = useTheme();
  const ThemeIcon = preference === "system" ? Monitor : resolved === "dark" ? Moon : Sun;

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(""), 2600);
  }, []);

  const active = query.view;
  const title = navigation.find(n => n.id === active)?.label || "工作台";
  const subtitle =
    query.view === "team" ? panels.find(p => p.id === query.panel)?.label : undefined;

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
    sourceOverride?: { label?: string; evidenceReturn?: EvidenceDrawerReturn | null },
  ) {
    let q = readQuery(queryUrl(rawQ));
    if (!reset && queryUrl(q) === queryUrl(current.current)) return;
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

  const teamChanged = useCallback((q: ResearchQuery) => updateQuery("team", q), [updateQuery]);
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
        },
      );
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  function returnToSource() {
    if (!sourceRef.current) return navigate({ view: "home" });
    const saved = sourceRef.current;
    sourceRef.current = null;
    setSource(null);
    if (saved.evidence) {
      const ev = saved.evidence as EvidenceDrawerReturn;
      if (saved.query.view === "team") setRestoreTeamEvidence(ev);
      else if (saved.query.view === "player") setRestorePlayerEvidence(ev);
    }
    navigate(saved.query);
    restoreScroll(saved);
  }

  // Popstate & scroll tracking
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

  // Global Ctrl+K / Cmd+K shortcut
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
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

  const topScopeText =
    query.view === "team" && query.team
      ? `${query.team}${query.map ? ` · ${mapName(query.map)}` : ""}${
          query.side === "atk" ? " · 进攻" : query.side === "def" ? " · 防守" : ""
        }`
      : query.view === "player"
        ? query.source === "rib"
          ? "rib.gg 回合影响"
          : "VLR.gg 比赛表现"
        : "VCT / VCL · 2026";

  return (
    <div
      className={`ts-shell ${active === "replay" ? "filming" : ""}`}
      onClickCapture={() => save(current.current)}
      onKeyDownCapture={() => save(current.current)}
    >
      <a className="ts-skip" href="#workspace">
        跳到主要内容
      </a>

      {/* Left Persistent Tactical Rail (bottom 4-tab bar on mobile <=620px) */}
      <aside className="ts-rail" aria-label="主导航栏">
        <button
          type="button"
          className="ts-wordmark"
          onClick={() => navigate({ view: "home" })}
          title="返回工作台"
        >
          <span className="ts-mark-box" aria-hidden="true" />
          <strong>TACTICAL STUDIO</strong>
        </button>

        <span className="ts-navcaption">工作区</span>
        <nav className="ts-nav" aria-label="主导航">
          {navigation.map(item => (
            <button
              key={item.id}
              type="button"
              className={`ts-navitem ${active === item.id ? "active" : ""}`}
              aria-current={active === item.id ? "page" : undefined}
              title={item.label}
              onClick={() => {
                if (item.id === "team") {
                  navigate({
                    ...(queries.current.team || {}),
                    view: "team",
                    panel: queries.current.team?.panel || "overview",
                  });
                } else {
                  navigate(queries.current[item.id] || { view: item.id });
                }
              }}
            >
              <item.icon />
              <span className="ts-navtext">{item.label}</span>
            </button>
          ))}
        </nav>

        <hr className="ts-railsplit" />

        <div className="ts-aux-nav">
          <button
            type="button"
            className="ts-navitem"
            title="查看已保存的备战观察"
            onClick={() => setObsOpen(true)}
          >
            <Bookmark />
            <span className="ts-navtext">备战观察</span>
            {observations.length > 0 && (
              <span className="ts-tag-count">{observations.length}</span>
            )}
          </button>
        </div>

        <div className="ts-railbottom">
          <button type="button" className="ts-navitem" onClick={() => setHelpOpen(true)} title="快捷键">
            <Keyboard />
            <span className="ts-navtext">快捷键</span>
          </button>
          <button type="button" className="ts-navitem" onClick={() => setSourcesOpen(true)} title="数据口径">
            <Database />
            <span className="ts-navtext">数据口径</span>
          </button>
          <div className="ts-series-note">VCT / VCL · 2026</div>
        </div>
      </aside>

      {/* Main Workspace Area */}
      <div className="ts-work">
        <header className="ts-topbar">
          <div className="ts-crumb">
            <span>TACTICAL STUDIO</span>
            <span>/</span>
            <strong>{title}</strong>
            {subtitle && (
              <>
                <span>/</span>
                <span>{subtitle}</span>
              </>
            )}
          </div>

          <span className="ts-top-scope">{topScopeText}</span>

          <div className="ts-top-actions">
            <button
              type="button"
              className="ts-search-btn"
              onClick={() => setSearchOpen(true)}
              aria-label="全局搜索"
            >
              <Search size={14} />
              <span className="ts-search-long">搜索战队 / 选手 / 360-m1</span>
              <kbd>Ctrl K</kbd>
            </button>

            <button
              type="button"
              className="ts-iconbtn"
              aria-label={`备战观察（${observations.length} 条）`}
              title="备战观察"
              onClick={() => setObsOpen(true)}
            >
              <Bookmark />
            </button>

            <label className="ts-theme-pick" title="界面外观">
              <ThemeIcon size={14} aria-hidden="true" />
              <select
                aria-label="颜色主题"
                value={preference}
                onChange={e => setPreference(e.target.value as ThemePreference)}
              >
                <option value="dark">暗色</option>
                <option value="light">浅色</option>
                <option value="system">跟随系统</option>
              </select>
            </label>
          </div>
        </header>

        <div className="ts-content" id="workspace" tabIndex={-1}>
          {query.view === "home" && (
            <Home
              initial={queries.current.team || {}}
              observations={observations}
              navigate={q => navigate(q, true)}
              onLaunchFilm={launchFilm}
              onOpenBrief={id => setBriefId(id)}
              onOpenObservations={() => setObsOpen(true)}
            />
          )}

          <Suspense
            fallback={
              <div role="status" className="ts-pane-pad ts-tiny">
                正在加载研究工作区…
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
                  onSaveNote={note => {
                    setObservations(addObservation(note));
                    showToast(`已保存观察：${note.title}`);
                  }}
                  onOpenSearch={() => setSearchOpen(true)}
                  onToast={showToast}
                />
              )}
            </div>
          </Suspense>
        </div>
      </div>

      {/* Global Overlays */}
      {obsOpen && (
        <ObservationsModal
          notes={observations}
          onOpenBrief={id => {
            setObsOpen(false);
            setBriefId(id);
          }}
          onDelete={id => {
            setObservations(deleteObservation(id));
            showToast("已删除观察");
          }}
          onClose={() => setObsOpen(false)}
        />
      )}

      {activeBrief && (
        <BriefModal
          note={activeBrief}
          onOpenList={() => {
            setBriefId(null);
            setObsOpen(true);
          }}
          onPlayClip={(note, clipIdx) => {
            setBriefId(null);
            launchFilm(note.clips, clipIdx, note.snapshot, {
              ms: note.clips[clipIdx]?.startMs,
              clipMode: note.clips.length > 1,
              sourceLabel: "备战简报",
            });
          }}
          onClose={() => setBriefId(null)}
        />
      )}

      {searchOpen && (
        <GlobalSearchModal
          onSelectTeam={(team, map) =>
            navigate(
              { view: "team", team, ...(map ? { map } : {}), panel: "overview", last_n: "10" },
              true,
            )
          }
          onSelectPlayer={pid =>
            navigate({ view: "player", source: "rib", player: pid }, true)
          }
          onOpenReplay={(mapId, rn) => openReplay(mapId, rn)}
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
