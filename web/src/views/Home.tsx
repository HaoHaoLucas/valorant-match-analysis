import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Bookmark,
  ChevronRight,
  Clapperboard,
  Download,
  Flame,
  Pause,
  Play,
  RotateCcw,
  Swords,
} from "lucide-react";

import {
  api,
  isBackendStartingError,
  type AnalysisPayload,
  type AnalysisQuery,
  type AnalysisRound,
  type RoundReplayPayload,
  type StoriesPayload,
  type TeamMapRow,
  type TeamRow,
} from "../api";
import { RateHeadline } from "../components/RateHeadline";
import { Combobox } from "../components/ui/combobox";
import { SegmentedControl } from "../components/ui/segmented";
import {
  eventTypeLabel,
  formatClock,
  formatRoundNum,
  mapName as displayMapName,
  teamTag,
  winTypeLabel,
} from "../lib/display";
import { ribToUnit } from "../lib/projection";
import { computeMapFrame } from "../lib/replayFrame";
import {
  drawStudioMap,
  getStudioBasemap,
  type StudioMapSite,
} from "../lib/studioMap";
import {
  buildClipRef,
  readRecentFilm,
  type FilmClipRef,
  type ObservationNote,
  type ObservationSnapshot,
} from "../lib/studioStore";
import { readRecent, type QueryChangeHandler, type ResearchQuery } from "../lib/workspace";

export function Home({
  initial,
  observations,
  navigate,
  onQueryChange,
  onLaunchFilm,
  onOpenReplay,
  onOpenBrief,
  onOpenObservations,
}: {
  initial: ResearchQuery;
  observations: ObservationNote[];
  navigate: (q: ResearchQuery) => void;
  onQueryChange?: QueryChangeHandler;
  onLaunchFilm: (
    clips: FilmClipRef[],
    index: number,
    snapshot: ObservationSnapshot,
    options?: { ms?: number; clipMode?: boolean; sourceLabel?: string },
  ) => void;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
  onOpenBrief: (id: string) => void;
  onOpenObservations: () => void;
}) {
  const recentHistory = useMemo(() => readRecent(), []);
  const recentTeamQuery = recentHistory.find(r => r.query.view === "team" && r.query.team)?.query;
  const recentFilm = useMemo(() => readRecentFilm(), []);

  const [teams, setTeams] = useState<TeamRow[]>([]);
  const [maps, setMaps] = useState<TeamMapRow[]>([]);
  const [mapsTeam, setMapsTeam] = useState("");
  const [team, setTeam] = useState(initial.team || recentTeamQuery?.team || "");
  const [map, setMap] = useState(
    initial.team ? initial.map || "" : initial.map || recentTeamQuery?.map || "",
  );
  const [side, setSide] = useState<"all" | "atk" | "def">(
    initial.side === "atk" || initial.side === "def" ? initial.side : "all",
  );

  useEffect(() => {
    if (!team) return;
    const validMap = mapsTeam === team ? map : "";
    onQueryChange?.({
      view: "home",
      team,
      ...(validMap ? { map: validMap } : {}),
      ...(side !== "all" ? { side } : {}),
    });
  }, [team, map, mapsTeam, side, onQueryChange]);
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [keyRounds, setKeyRounds] = useState<AnalysisRound[]>([]);
  const [selected, setSelected] = useState(0);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [previewError, setPreviewError] = useState(false);
  const [previewReplay, setPreviewReplay] = useState<RoundReplayPayload | null>(null);
  const [previewMs, setPreviewMs] = useState<number>(15_000);
  const [previewPlaying, setPreviewPlaying] = useState(false);
  const previewMsRef = useRef(15_000);
  const [storiesState, setStoriesState] = useState<{ key: string; payload: StoriesPayload | null }>({
    key: "",
    payload: null,
  });
  const [storiesTab, setStoriesTab] = useState<"swing" | "clutch" | "outlier">("swing");
  const [storiesScope, setStoriesScope] = useState<"team" | "league">("team");
  const [storiesLoading, setStoriesLoading] = useState(false);
  const [storiesError, setStoriesError] = useState("");
  const [storiesRetry, setStoriesRetry] = useState(0);
  const activeStoriesKey = `${storiesScope}:${storiesScope === "team" ? team : "league"}`;
  const stories = storiesState.key === activeStoriesKey ? storiesState.payload : null;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [backendStarting, setBackendStarting] = useState(false);
  const [autoRetryCount, setAutoRetryCount] = useState(0);
  const [retry, setRetry] = useState(0);
  const [basemapTick, setBasemapTick] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setError("");
    api
      .teams(ctrl.signal)
      .then(rows => {
        if (ctrl.signal.aborted) return;
        setBackendStarting(false);
        setAutoRetryCount(0);
        setTeams(rows);
        setTeam(cur => (rows.some(r => r.name === cur) ? cur : rows[0]?.name || ""));
        if (!rows.length) setLoading(false);
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        if (isBackendStartingError(e)) {
          setBackendStarting(true);
          setError("");
          setAutoRetryCount(c => c + 1);
        } else {
          setBackendStarting(false);
          setError(e instanceof Error ? e.message : String(e));
        }
        setLoading(false);
      });
    return () => ctrl.abort();
  }, [retry]);

  useEffect(() => {
    if (!backendStarting || autoRetryCount <= 0 || autoRetryCount > 5) return;
    const delayMs = Math.min(6000, 1500 + autoRetryCount * 1000);
    const id = window.setTimeout(() => setRetry(x => x + 1), delayMs);
    return () => window.clearTimeout(id);
  }, [backendStarting, autoRetryCount]);

  useEffect(() => {
    if (!team) return;
    const ctrl = new AbortController();
    setLoading(true);
    setMaps([]);
    setMapsTeam("");
    setError("");
    api
      .teamMaps(team, ctrl.signal)
      .then(rows => {
        if (ctrl.signal.aborted) return;
        setMaps(rows);
        setMapsTeam(team);
        setMap(cur => (rows.some(r => r.map_name === cur) ? cur : rows[0]?.map_name || ""));
      })
      .catch((e: Error) => {
        if (!ctrl.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [team, retry]);

  const analysisQuery = useMemo<AnalysisQuery | null>(
    () => (team && map && mapsTeam === team ? { team, map, last_n: 10, side } : null),
    [team, map, mapsTeam, side],
  );

  useEffect(() => {
    setAnalysis(null);
    setKeyRounds([]);
    setSelected(0);
    setAnalysisError("");
    setAnalyzing(Boolean(analysisQuery));
    if (!analysisQuery) return;
    const ctrl = new AbortController();
    Promise.allSettled([
      api.analysis(analysisQuery, ctrl.signal),
      api.analysisRounds({ ...analysisQuery, situation: "round_wr" }, ctrl.signal),
    ]).then(([summary, results]) => {
      if (ctrl.signal.aborted) return;
      setAnalyzing(false);
      if (summary.status === "fulfilled") setAnalysis(summary.value);
      if (results.status === "fulfilled") {
        const rounds = [...results.value.rounds].sort((a, b) =>
          (b.start_date || "").localeCompare(a.start_date || ""),
        );
        const missed = rounds.filter(r => r.got_fk && !r.won);
        setKeyRounds((missed.length ? missed : rounds).slice(0, 6));
      }
      const failed = [
        summary.status === "rejected" && "指标",
        results.status === "rejected" && "回合",
      ].filter(Boolean);
      if (failed.length) setAnalysisError(failed.join("和") + "加载失败");
    });
    return () => ctrl.abort();
  }, [analysisQuery]);

  const currentRound = keyRounds[selected];
  useEffect(() => {
    setPreviewReplay(null);
    setPreviewError(false);
    setPreviewPlaying(false);
    if (!currentRound) return;
    const ctrl = new AbortController();
    const anchor = currentRound.first_kill_s ?? currentRound.plant_s ?? 15;
    const initMs = Math.max(0, Math.round(anchor * 1000));
    previewMsRef.current = initMs;
    setPreviewMs(initMs);
    api.roundReplay(currentRound.map_id, currentRound.round_num, ctrl.signal)
      .then(rep => {
        if (!ctrl.signal.aborted) setPreviewReplay(rep);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setPreviewError(true);
      });
    return () => ctrl.abort();
  }, [currentRound]);

  // Fetch stories & anomaly radar (degrades gracefully if WPA snapshots unavailable)
  useEffect(() => {
    if (storiesScope === "team" && !team) return;
    const reqKey = `${storiesScope}:${storiesScope === "team" ? team : "league"}`;
    const ctrl = new AbortController();
    setStoriesLoading(true);
    setStoriesError("");
    api
      .stories(
        {
          tier: "VCT",
          ...(storiesScope === "team" && team ? { team } : {}),
          limit: 6,
        },
        ctrl.signal,
      )
      .then(payload => {
        if (!ctrl.signal.aborted) setStoriesState({ key: reqKey, payload });
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setStoriesState({ key: reqKey, payload: null });
          setStoriesError(err instanceof Error ? err.message : "赛事焦点服务暂不可用");
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setStoriesLoading(false);
      });
    return () => ctrl.abort();
  }, [team, storiesScope, storiesRetry]);

  const previewDurationMs = Math.max(1000, previewReplay?.duration_ms || 100_000);

  const drawDossierAt = useCallback(
    (tMs: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const activeMap = previewReplay?.map_name || analysisQuery?.map;
      if (!activeMap) {
        canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }
      const img = getStudioBasemap(activeMap, () => setBasemapTick(t => t + 1));

      let sites: StudioMapSite[] = [];
      let framePlayers: ReturnType<typeof computeMapFrame>["players"] = [];
      let frameMarks: ReturnType<typeof computeMapFrame>["marks"] = [];
      if (previewReplay) {
        const bounds = previewReplay.geometry.bounds;
        sites = (previewReplay.geometry.site_letters || [])
          .filter(s => Number.isFinite(s.x) && Number.isFinite(s.y))
          .map(s => {
            const [ux, uy] = ribToUnit(s.x, s.y, bounds, previewReplay.map_name);
            return { label: s.letter, x: ux, y: uy };
          });
        const frame = computeMapFrame(previewReplay, tMs, { showTrails: true, showCasts: false });
        framePlayers = frame.players;
        frameMarks = frame.marks;
      }

      drawStudioMap(canvas, {
        variant: "cover",
        image: img,
        sites,
        players: framePlayers,
        marks: frameMarks,
        atk: previewReplay?.attacker || "A",
        labels: "selected",
        trails: true,
        facing: true,
        onAssetReady: () => setBasemapTick(t => t + 1),
      });
    },
    [previewReplay, analysisQuery],
  );

  const redrawDossier = useCallback(() => {
    drawDossierAt(previewMsRef.current);
  }, [drawDossierAt]);

  useEffect(() => {
    previewMsRef.current = previewMs;
    drawDossierAt(previewMs);
  }, [previewMs, drawDossierAt, basemapTick]);

  // Smooth 60fps inline mini-replay loop
  useEffect(() => {
    if (!previewPlaying || !previewReplay) return;
    let raf = 0;
    let last = performance.now();
    let lastUi = last;
    const tick = (now: number) => {
      const dt = Math.min(100, now - last);
      last = now;
      const next = Math.min(previewDurationMs, previewMsRef.current + dt);
      previewMsRef.current = next;
      drawDossierAt(next);
      if (next >= previewDurationMs) {
        setPreviewMs(next);
        setPreviewPlaying(false);
        return;
      }
      if (now - lastUi >= 100) {
        lastUi = now;
        setPreviewMs(next);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [previewPlaying, previewReplay, previewDurationMs, drawDossierAt]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => redrawDossier());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [redrawDossier]);

  const byId = useMemo(
    () => Object.fromEntries((analysis?.metrics || []).map(m => [m.id, m])),
    [analysis],
  );
  const roundWr = byId.round_wr;
  const fkRate = byId.fk_rate;
  const fkConvert = byId.fk_convert;

  const openTeamWorkspace = (panel = "overview") => {
    if (!team || !map) return;
    navigate({
      view: "team",
      team,
      map,
      panel,
      last_n: "10",
      ...(side !== "all" ? { side } : {}),
    });
  };

  const launchRoundClip = (round: AnalysisRound) => {
    const anchorS = round.first_kill_s ?? round.plant_s ?? 15;
    const clip = buildClipRef({
      mapId: round.map_id,
      mapName: round.map_name,
      roundNum: round.round_num,
      tMs: anchorS * 1000,
      durationMs: round.duration_s != null ? round.duration_s * 1000 : undefined,
      kind: round.first_kill_s != null ? "kill" : "plant",
      label: round.got_fk && !round.won ? "首杀后失利" : winTypeLabel(round.win_type),
      opponent: round.opponent,
      side: round.side,
      won: round.won,
    });
    const snap: ObservationSnapshot = {
      title: `${team} · ${displayMapName(round.map_name)}`,
      hit: null,
      den: analysis?.sample.rounds || 1,
      unit: "回合",
      scopeLabel: `${teamTag(team)} · ${displayMapName(round.map_name)} · 近 10 图`,
    };
    onLaunchFilm([clip], 0, snap, { ms: clip.startMs, clipMode: false, sourceLabel: "工作台" });
  };

  const teamOptions = useMemo(
    () =>
      teams.map(t => ({
        value: t.name,
        label: t.name,
        meta: `${t.maps} 图`,
        keywords: teamTag(t.name),
      })),
    [teams],
  );

  const pending = loading || analyzing;
  const missed = currentRound?.got_fk && !currentRound.won;

  return (
    <main className="ts-sheet" data-research-title="工作台">
      {/* Header + Inline Selectors */}
      <section className="ts-ed-head">
        <div>
          <div className="ts-ed-meta">
            <span>VCT / VCL 2026</span>
            {analysis && (
              <>
                <span>·</span>
                <span>近 {analysis.sample.maps} 图</span>
                <span>·</span>
                <span>{analysis.sample.rounds} 回合</span>
              </>
            )}
          </div>
          <div className="ts-ed-title-row">
            <h1>{team || "工作台"}</h1>
            {analysisQuery && <span className="ts-ed-map-sub">{displayMapName(map)}</span>}
          </div>
        </div>

        <div className="ts-ed-controls">
          <Combobox
            ariaLabel="战队"
            value={team}
            options={teamOptions}
            placeholder="选择战队"
            searchPlaceholder="筛选战队"
            disabled={!teams.length}
            onValueChange={setTeam}
            className="w-[180px]"
          />
          <SegmentedControl
            ariaLabel="攻防"
            value={side}
            options={[
              { value: "all", label: "全部" },
              { value: "atk", label: "进攻" },
              { value: "def", label: "防守" },
            ]}
            onValueChange={setSide}
          />
          <button
            type="button"
            className="ts-btn"
            disabled={!analysisQuery}
            onClick={() => openTeamWorkspace("overview")}
          >
            战队研究
            <ArrowRight />
          </button>
          {analysisQuery && (
            <a className="ts-text-btn" href={api.analysisExportUrl(analysisQuery)} download>
              <Download />
              导出 CSV
            </a>
          )}
        </div>
      </section>

      {backendStarting && (
        <div className="ts-alert ts-alert-status" role="status">
          <span className="ts-grow">
            {autoRetryCount <= 5
              ? `服务启动中，正在重试（${autoRetryCount}/5）…`
              : "服务未就绪，请检查本地 API 后重试。"}
          </span>
          <button
            type="button"
            className="ts-ghost"
            onClick={() => {
              setAutoRetryCount(0);
              setRetry(x => x + 1);
            }}
          >
            <RotateCcw />
            立即重试
          </button>
        </div>
      )}

      {(error || analysisError) && !backendStarting && (
        <div className="ts-alert" role="alert">
          <span className="ts-grow">{error || analysisError}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(x => x + 1)}>
            <RotateCcw />
            重试
          </button>
        </div>
      )}

      {(maps.length > 0 || recentFilm) && (
        <div className="ts-map-switcher">
          <div className="ts-map-pills" role="group" aria-label="地图">
            {maps.map(m => (
              <button
                key={m.map_name}
                type="button"
                className="ts-map-pill"
                aria-pressed={m.map_name === map}
                onClick={() => setMap(m.map_name)}
              >
                {displayMapName(m.map_name)}
                <span className="ts-mono">{m.maps} 图</span>
              </button>
            ))}
          </div>
          {recentFilm && (
            <button
              type="button"
              className="ts-text-btn"
              onClick={() =>
                onLaunchFilm(recentFilm.queue, recentFilm.index, recentFilm.snapshot, {
                  ms: recentFilm.ms,
                  clipMode: recentFilm.clipMode,
                  sourceLabel: "工作台",
                })
              }
            >
              <Play />
              续看 {recentFilm.label}
            </button>
          )}
        </div>
      )}

      <section className="ts-headline-strip cols-3" aria-label="核心指标">
        {[
          { label: "回合胜率", stat: roundWr },
          { label: "首杀率", stat: fkRate },
          { label: "首杀转化率", stat: fkConvert },
        ].map(({ label, stat }) => (
          <RateHeadline
            key={label}
            label={label}
            stat={stat}
            loading={pending}
            onClick={() => openTeamWorkspace()}
          />
        ))}
      </section>

      <section className="ts-editorial-grid ts-review">
        <div className="ts-ed-col-left">
          <div className="ts-ed-section-head">
            <h2>{missed ? "首杀后失利" : "近期回合"}</h2>
            <button
              type="button"
              className="ts-text-btn"
              disabled={!analysisQuery}
              onClick={() => openTeamWorkspace("samples")}
            >
              全部回合 <ArrowRight />
            </button>
          </div>
          {!keyRounds.length && !analysisError && (
            <p className="ts-empty" role="status">{pending ? "加载回合中…" : "暂无回合"}</p>
          )}
          {keyRounds.map((r, i) => (
            <div key={`${r.map_id}-${r.round_num}`}>
              {keyRounds[i - 1]?.map_id !== r.map_id && (
                <div className="ts-match-group">
                  <strong>对阵 {r.opponent}</strong>
                  <span className="ts-mono">{r.start_date}</span>
                </div>
              )}
              <div className={`ts-review-row ${selected === i ? "active" : ""}`}>
                <button
                  type="button"
                  className="ts-review-select"
                  aria-pressed={selected === i}
                  aria-label={`预览对阵 ${r.opponent} 第 ${r.round_num} 回合，${r.side === "atk" ? "进攻" : "防守"}，局前 ${r.score}，${r.result}`}
                  onClick={() => {
                    setSelected(i);
                    if (window.matchMedia("(max-width: 900px)").matches) {
                      canvasRef.current?.scrollIntoView({ block: "center" });
                    }
                  }}
                >
                  <span className="ts-rnum">{formatRoundNum(r.round_num)}</span>
                  <span>{r.side === "atk" ? "进攻" : "防守"}</span>
                  <span className="ts-mono" title="局前比分，本队在前">{r.score}</span>
                  <span className="ts-review-time">
                    {r.first_kill_s != null ? `首杀 ${formatClock(r.first_kill_s * 1000)}` : "无首杀"}
                  </span>
                  <span className="ts-review-end">{winTypeLabel(r.win_type)}</span>
                  <span className={`ts-result ${r.won ? "win" : "loss"}`}>{r.won ? "胜" : "负"}</span>
                </button>
                <button
                  type="button"
                  className="ts-iconbtn"
                  aria-label={`回放对阵 ${r.opponent} 第 ${r.round_num} 回合`}
                  onClick={() => launchRoundClip(r)}
                >
                  <Play />
                </button>
              </div>
            </div>
          ))}
        </div>

        <aside className="ts-ed-col-right">
          <div className="ts-ed-section-head">
            <h2 aria-live="polite">
              {currentRound ? `${formatRoundNum(currentRound.round_num)} · 对阵 ${currentRound.opponent}` : "站位预览"}
            </h2>
            <button
              type="button"
              className="ts-text-btn"
              disabled={!currentRound}
              onClick={() => currentRound && launchRoundClip(currentRound)}
            >
              <Clapperboard />
              进入回放
            </button>
          </div>
          <div className="ts-map-frame">
            <canvas ref={canvasRef} className="ts-map-canvas" aria-label="当前回合站位预览" />
            {currentRound && (
              <span className="ts-map-hud-tl">
                {previewReplay ? `T+${formatClock(previewMs)}` : previewError ? "预览不可用" : "加载站位中…"}
              </span>
            )}
            {previewReplay && currentRound && (
              <span className="ts-map-hud-br">
                {teamTag(team)} {currentRound.score} {teamTag(currentRound.opponent)}
              </span>
            )}
          </div>
          {previewReplay && currentRound && (
            <div className="ts-home-mini-transport" aria-label="站位预览播放控制">
              <button
                type="button"
                className="ts-iconbtn"
                aria-label={previewPlaying ? "暂停预览" : "播放预览"}
                onClick={() => {
                  if (!previewPlaying && previewMsRef.current >= previewDurationMs - 80) {
                    previewMsRef.current = 0;
                    setPreviewMs(0);
                  }
                  setPreviewPlaying(p => !p);
                }}
              >
                {previewPlaying ? <Pause size={13} /> : <Play size={13} />}
              </button>
              <input
                type="range"
                aria-label="预览行动时钟"
                min={0}
                max={previewDurationMs}
                step={250}
                value={Math.min(previewDurationMs, Math.round(previewMs))}
                onChange={e => {
                  setPreviewPlaying(false);
                  const val = Number(e.target.value);
                  previewMsRef.current = val;
                  setPreviewMs(val);
                }}
              />
              <span className="ts-mono ts-tiny">{formatClock(previewMs)}</span>
            </div>
          )}
          <div className="ts-home-links">
            <button
              className="ts-ghost"
              disabled={!team}
              onClick={() =>
                navigate({
                  view: "matchup",
                  team_a: team,
                  ...(map ? { map } : {}),
                })
              }
            >
              <Swords size={13} />
              赛前对位
            </button>
            <button className="ts-ghost" disabled={!analysisQuery} onClick={() => openTeamWorkspace("clusters")}>
              阵型聚类
            </button>
            <button className="ts-ghost" disabled={!analysisQuery} onClick={() => openTeamWorkspace("spatial")}>
              空间观察
            </button>
            <button className="ts-ghost" onClick={() => navigate({ view: "player", source: "vlr" })}>
              选手档案
            </button>
          </div>
        </aside>
      </section>

      {/* Stories & Anomaly Radar (always keeps scope switcher & retry reachable) */}
      <section className="ts-stories-band" aria-label="赛事焦点与异常">
        <div className="ts-ed-section-head">
          <div className="ts-group" style={{ gap: 10 }}>
            <h2>
              <Flame size={14} className="ts-ico-lead" style={{ color: "var(--signal)" }} />
              赛事焦点与异常
            </h2>
            <SegmentedControl
              ariaLabel="焦点范围"
              value={storiesScope}
              options={[
                { value: "team", label: "当前战队" },
                { value: "league", label: "全联盟 VCT" },
              ]}
              onValueChange={setStoriesScope}
            />
          </div>
          <SegmentedControl
            ariaLabel="焦点类别"
            value={storiesTab}
            options={[
              { value: "swing", label: `胜率反转 ${stories?.swing_rounds.length ?? 0}` },
              { value: "clutch", label: `高价值残局 ${stories?.top_clutches.length ?? 0}` },
              { value: "outlier", label: `数据异常 ${stories?.outliers.length ?? 0}` },
            ]}
            onValueChange={setStoriesTab}
          />
        </div>

        {storiesError ? (
          <div role="alert" className="ts-alert" style={{ marginTop: 10 }}>
            <span className="ts-grow">{storiesError}（可尝试切换全联盟或稍后重试）</span>
            <button type="button" className="ts-ghost" onClick={() => setStoriesRetry(x => x + 1)}>
              <RotateCcw size={13} />
              重试
            </button>
          </div>
        ) : storiesLoading && !stories ? (
          <p className="ts-empty">加载赛事焦点中…</p>
        ) : storiesTab === "swing" ? (
          <div className="ts-stories-grid">
            {(stories?.swing_rounds || []).map(row => (
              <button
                key={`${row.map_id}-${row.round_num}`}
                type="button"
                className="ts-story-card"
                onClick={() =>
                  onOpenReplay(
                    row.map_id,
                    row.round_num,
                    Math.max(0, Math.round((row.action_s - 4) * 10) / 10),
                  )
                }
              >
                <div className="sc-top">
                  <span className={`sc-tag ${row.headline_tag === "逆境翻盘" ? "hot" : ""}`}>
                    {row.headline_tag}
                  </span>
                  <span className="ts-mono sc-delta">±{(row.max_delta_wp * 100).toFixed(0)}%</span>
                </div>
                <div className="sc-title">
                  {teamTag(row.team_a)} vs {teamTag(row.team_b)} · {displayMapName(row.map_name)} {formatRoundNum(row.round_num)}
                </div>
                <div className="sc-sub ts-mono">
                  {row.actor_name} {eventTypeLabel(row.event_type)} · {formatClock(row.action_s * 1000)}
                </div>
              </button>
            ))}
            {stories && stories.swing_rounds.length === 0 && (
              <p className="ts-empty">当前范围暂无高波动反转回合</p>
            )}
          </div>
        ) : storiesTab === "clutch" ? (
          <div className="ts-stories-grid">
            {(stories?.top_clutches || []).map(row => (
              <button
                key={`${row.map_id}-${row.round_num}-${row.player_id}`}
                type="button"
                className="ts-story-card"
                onClick={() =>
                  onOpenReplay(
                    row.map_id,
                    row.round_num,
                    Math.max(0, Math.round((row.action_s - 2) * 10) / 10),
                  )
                }
              >
                <div className="sc-top">
                  <span className="sc-tag clutch">1v{row.vs_count}</span>
                  <span className="ts-mono sc-delta pos">+{(row.wpa * 100).toFixed(0)}% WPA</span>
                </div>
                <div className="sc-title">
                  {row.player_name} ({teamTag(row.team)})
                </div>
                <div className="sc-sub ts-mono">
                  vs {teamTag(row.opponent)} · {displayMapName(row.map_name)} {formatRoundNum(row.round_num)}
                </div>
              </button>
            ))}
            {stories && stories.top_clutches.length === 0 && (
              <p className="ts-empty">当前范围暂无 1v2+ 胜出残局</p>
            )}
          </div>
        ) : (
          <div className="ts-stories-grid">
            {(stories?.outliers || []).map((row, idx) => (
              <button
                key={`${row.kind}-${row.entity}-${row.map_name}-${row.metric_id}-${idx}`}
                type="button"
                className="ts-story-card"
                onClick={() =>
                  onOpenReplay(row.sample_round.map_id, row.sample_round.round_num)
                }
              >
                <div className="sc-top">
                  <span className="sc-tag">{row.kind === "team" ? "战队" : "选手"} · {row.metric_label}</span>
                  <span className={`ts-mono sc-delta ${row.delta >= 0 ? "pos" : "neg"}`}>
                    {row.delta > 0 ? "+" : ""}{row.delta.toFixed(1)} pp
                  </span>
                </div>
                <div className="sc-title">
                  {row.entity} · {displayMapName(row.map_name)}
                </div>
                <div className="sc-sub ts-mono">
                  {Math.round(row.value * 100)}% ({row.n}/{row.d}) · 基准 {Math.round(row.bench * 100)}% · z={row.z_score.toFixed(1)}
                </div>
              </button>
            ))}
            {stories && stories.outliers.length === 0 && (
              <p className="ts-empty">当前范围暂无显著统计异常</p>
            )}
          </div>
        )}
      </section>

      <section className="ts-editorial-grid ts-history">
        <div className="ts-ed-col-left">
          <div className="ts-ed-section-head">
            <h2>复盘笔记</h2>
            <button type="button" className="ts-text-btn" onClick={onOpenObservations}>
              全部笔记 ({observations.length})
            </button>
          </div>
          {observations.length > 0 ? (
            observations.slice(0, 4).map(n => (
              <button
                key={n.id}
                type="button"
                className="ts-obs-row"
                onClick={() => onOpenBrief(n.id)}
              >
                <Bookmark size={14} style={{ color: "var(--ink-3)" }} />
                <span className="ts-grow">
                  <b className="ts-mainline">{n.title}</b>
                  <span className="ts-subline">
                    {n.snapshot.scopeLabel} · {n.clips.length} 段
                  </span>
                </span>
                <ChevronRight size={14} style={{ color: "var(--ink-3)" }} />
              </button>
            ))
          ) : (
            <p className="ts-empty">
              回放时按 <kbd>M</kbd> 保存
            </p>
          )}
        </div>

        {recentHistory.length > 0 && (
          <div className="ts-ed-col-right">
            <div className="ts-ed-section-head">
              <h2>最近访问</h2>
            </div>
            {recentHistory.map((r, i) => (
              <button
                key={`${r.at}-${i}`}
                type="button"
                className="ts-item-row"
                onClick={() => navigate(r.query)}
              >
                <span className="ts-grow">
                  <b className="ts-mainline">
                    {r.title || r.query.team || (r.query.view === "player" ? "选手" : "回放")}
                  </b>
                  <span className="ts-subline">{r.summary || "恢复筛选"}</span>
                </span>
                <ChevronRight size={14} style={{ color: "var(--ink-3)" }} />
              </button>
            ))}
          </div>
        )}
      </section>
    </main>
  );
}
