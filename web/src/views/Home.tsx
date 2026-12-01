import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Bookmark,
  ChevronRight,
  Clapperboard,
  Download,
  Play,
  RotateCcw,
} from "lucide-react";

import {
  api,
  isBackendStartingError,
  type AnalysisPayload,
  type AnalysisQuery,
  type AnalysisRound,
  type RateStat,
  type ReplayStateTuple,
  type RoundReplayPayload,
  type TeamMapRow,
  type TeamRow,
} from "../api";
import { Combobox } from "../components/ui/combobox";
import { SegmentedControl } from "../components/ui/segmented";
import {
  formatClock,
  formatRoundNum,
  mapName as displayMapName,
  teamTag,
  winTypeLabel,
} from "../lib/display";
import { ribHeadingToPlotAngle, ribToUnit } from "../lib/projection";
import {
  drawStudioMap,
  getStudioBasemap,
  type StudioMapPlayer,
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

function pctLabel(stat?: RateStat): string {
  if (!stat || stat.pct == null || stat.d === 0) return "—";
  if (stat.d < 5) return `${stat.n}/${stat.d}`;
  return `${Math.round(stat.pct * 100)}%`;
}

function samplePosAt(
  pts: [number, number, number, number | null, number | null][],
  ms: number,
): { x: number; y: number; vx: number | null; vy: number | null } | null {
  if (!pts.length) return null;
  let best = pts[0];
  for (const row of pts) {
    if (row[0] <= ms) best = row;
    else break;
  }
  return { x: best[1], y: best[2], vx: best[3], vy: best[4] };
}

function sampleAliveAt(rows: ReplayStateTuple[], ms: number): boolean {
  if (!rows.length) return true;
  let alive = rows[0][1] === 1;
  for (const r of rows) {
    if (r[0] <= ms) alive = r[1] === 1;
    else break;
  }
  return alive;
}

export function Home({
  initial,
  observations,
  navigate,
  onQueryChange,
  onLaunchFilm,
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
  const [previewReplay, setPreviewReplay] = useState<RoundReplayPayload | null>(null);
  const [previewMs, setPreviewMs] = useState<number>(15_000);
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
    if (!analysisQuery) {
      setAnalysis(null);
      setKeyRounds([]);
      setPreviewReplay(null);
      return;
    }
    const ctrl = new AbortController();
    Promise.all([
      api.analysis(analysisQuery, ctrl.signal).catch(() => null),
      api
        .analysisRounds({ ...analysisQuery, situation: "round_wr" }, ctrl.signal)
        .catch(() => ({ rounds: [], count: 0 })),
    ]).then(([a, rRes]) => {
      if (ctrl.signal.aborted) return;
      setAnalysis(a);
      const rounds = rRes.rounds || [];
      const fkMissed = rounds.filter(r => r.got_fk && !r.won);
      const featured = fkMissed.length ? fkMissed : rounds;
      setKeyRounds(featured.slice(0, 6));

      const lead = featured[0];
      if (lead) {
        const anchorMs =
          lead.first_kill_s != null ? Math.max(0, Math.round(lead.first_kill_s * 1000)) : 15_000;
        setPreviewMs(anchorMs);
        api
          .roundReplay(lead.map_id, lead.round_num, ctrl.signal)
          .then(rep => {
            if (!ctrl.signal.aborted) setPreviewReplay(rep);
          })
          .catch(() => {
            if (!ctrl.signal.aborted) setPreviewReplay(null);
          });
      } else {
        setPreviewReplay(null);
      }
    });
    return () => ctrl.abort();
  }, [analysisQuery]);

  const redrawDossier = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const activeMap = previewReplay?.map_name || map;
    if (!activeMap) return;
    const img = getStudioBasemap(activeMap, () => setBasemapTick(t => t + 1));

    let sites: StudioMapSite[] = [];
    let players: StudioMapPlayer[] = [];
    if (previewReplay) {
      const bounds = previewReplay.geometry.bounds;
      sites = (previewReplay.geometry.site_letters || [])
        .filter(s => Number.isFinite(s.x) && Number.isFinite(s.y))
        .map(s => {
          const [ux, uy] = ribToUnit(s.x, s.y, bounds, previewReplay.map_name);
          return { label: s.letter, x: ux, y: uy };
        });
      players = Object.values(previewReplay.players)
        .map(p => {
          const track = previewReplay.tracks[p.id];
          const pos = samplePosAt(track?.p || [], previewMs);
          if (!pos) return null;
          const [ux, uy] = ribToUnit(pos.x, pos.y, bounds, previewReplay.map_name);
          const heading =
            pos.vx != null && pos.vy != null
              ? ribHeadingToPlotAngle(pos.vx, pos.vy, bounds, previewReplay.map_name)
              : null;
          return {
            id: p.id,
            name: p.name,
            team: p.team,
            agent: p.agent,
            x: ux,
            y: uy,
            alive: sampleAliveAt(track?.s || [], previewMs),
            heading,
          } as StudioMapPlayer;
        })
        .filter((x): x is StudioMapPlayer => x !== null);
    }

    drawStudioMap(canvas, {
      variant: "cover",
      image: img,
      sites,
      players,
      atk: previewReplay?.attacker || "A",
      labels: "selected",
      facing: true,
      onAssetReady: () => setBasemapTick(t => t + 1),
    });
  }, [previewReplay, previewMs, map]);

  useEffect(() => {
    redrawDossier();
  }, [redrawDossier, basemapTick]);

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
      label: round.got_fk && !round.won ? "首杀未转化" : winTypeLabel(round.win_type),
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

  const mapOptions = useMemo(
    () =>
      maps.map(m => ({
        value: m.map_name,
        label: displayMapName(m.map_name),
        meta: `${m.maps} 图`,
      })),
    [maps],
  );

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
                <span>{analysis.sample.maps} 图</span>
                <span>·</span>
                <span>{analysis.sample.rounds} 回合</span>
              </>
            )}
          </div>
          <div className="ts-ed-title-row">
            <h1>{team || "工作台"}</h1>
            {map && <span className="ts-ed-map-sub">{displayMapName(map)}</span>}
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
          <Combobox
            ariaLabel="地图"
            value={map}
            options={mapOptions}
            placeholder="地图"
            searchable={false}
            disabled={loading || !maps.length}
            onValueChange={setMap}
            className="w-[126px]"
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
            disabled={!team || !map}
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
              ? `后端服务启动中，正在自动重试（第 ${autoRetryCount} / 5 次）…`
              : "后端服务仍未就绪，请确认本地 API 已启动后重试。"}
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

      {error && !backendStarting && (
        <div className="ts-alert" role="alert">
          <span className="ts-grow">{error}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(x => x + 1)}>
            <RotateCcw />
            重试
          </button>
        </div>
      )}

      {/* Quick Map Switcher */}
      {maps.length > 1 && (
        <div
          style={{
            padding: "10px 0",
            borderBottom: "1px solid var(--line)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div className="ts-map-pills">
            {maps.slice(0, 8).map(m => (
              <button
                key={m.map_name}
                type="button"
                className={`ts-map-pill ${m.map_name === map ? "active" : ""}`}
                onClick={() => setMap(m.map_name)}
              >
                <span>{displayMapName(m.map_name)}</span>
                <span className="ts-mono" style={{ opacity: 0.7 }}>
                  {m.maps}
                </span>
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

      {/* Typographic 3-Metric Headline Strip */}
      <section className="ts-headline-strip cols-3" aria-label="核心指标">
        {[
          { label: "回合胜率", stat: roundWr },
          { label: "首杀率", stat: fkRate },
          { label: "首杀转化率", stat: fkConvert },
        ].map(item => {
          const diff =
            item.stat?.pct != null && item.stat?.bench_pct != null
              ? (item.stat.pct - item.stat.bench_pct) * 100
              : null;
          return (
            <button
              key={item.label}
              type="button"
              className="ts-headline-cell"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("overview")}
            >
              <div className="ts-headline-top">
                <span>{item.label}</span>
                <span className="ts-mono">
                  {item.stat ? `${item.stat.n}/${item.stat.d}` : "—"}
                </span>
              </div>
              <div className="ts-headline-val-row">
                <strong className="ts-headline-val">{pctLabel(item.stat)}</strong>
                {diff != null && (
                  <span
                    className="ts-mono"
                    style={{
                      fontSize: 12,
                      fontWeight: 500,
                      color:
                        Math.abs(diff) < 0.5
                          ? "var(--ink-3)"
                          : diff > 0
                            ? "var(--pos)"
                            : "var(--neg)",
                    }}
                  >
                    {diff > 0 ? "+" : ""}
                    {diff.toFixed(1)}%
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </section>

      {/* Main 2-Column Editorial Split */}
      <section className="ts-editorial-grid">
        {/* Left 7 Cols: Key Rounds + Notes + Recent */}
        <div className="ts-ed-col-left" style={{ display: "grid", gap: 24, alignContent: "start" }}>
          <div>
            <div className="ts-ed-section-head">
              <h2>重点复盘回合</h2>
              <button
                type="button"
                className="ts-text-btn"
                disabled={!team || !map}
                onClick={() => openTeamWorkspace("overview")}
              >
                全部指标 →
              </button>
            </div>
            {keyRounds.length > 0 ? (
              <div>
                {keyRounds.map(r => (
                  <button
                    key={`${r.map_id}-${r.round_num}`}
                    type="button"
                    className="ts-round-row"
                    onClick={() => launchRoundClip(r)}
                  >
                    <span className="ts-rnum">{formatRoundNum(r.round_num)}</span>
                    <span className="ts-grow">
                      <b className="ts-mainline">
                        {displayMapName(r.map_name)} vs {r.opponent} ·{" "}
                        {r.got_fk && !r.won ? "首杀未转化" : r.got_fk ? "本队首杀" : "回合样本"}
                      </b>
                      <span className="ts-subline">
                        {r.start_date || "—"} · {r.score} · {r.side === "atk" ? "进攻" : "防守"}
                        {r.first_kill_s != null ? ` · ${formatClock(r.first_kill_s * 1000)}` : ""}
                      </span>
                    </span>
                    <span className={`ts-result ${r.won ? "win" : "loss"}`}>
                      {r.won ? "胜" : "负"}
                    </span>
                  </button>
                ))}
              </div>
            ) : (
              <p className="ts-empty">暂无回合样本</p>
            )}
          </div>

          <div style={{ paddingTop: 20, borderTop: "1px solid var(--line)" }}>
            <div className="ts-ed-section-head">
              <h2>复盘笔记</h2>
              <button type="button" className="ts-text-btn" onClick={onOpenObservations}>
                全部 ({observations.length})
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
                暂无笔记，回放室按 <kbd>M</kbd> 保存
              </p>
            )}
          </div>

          {recentHistory.length > 0 && (
            <div style={{ paddingTop: 20, borderTop: "1px solid var(--line)" }}>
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
        </div>

        {/* Right 5 Cols: Constant-Dark 2D Tactical Preview */}
        <aside className="ts-ed-col-right" style={{ display: "grid", gap: 16, alignContent: "start" }}>
          <div className="ts-ed-section-head" style={{ marginBottom: 0 }}>
            <div className="ts-group" style={{ gap: 8 }}>
              <span className="ts-mono" style={{ fontWeight: 600 }}>
                {previewReplay ? formatRoundNum(previewReplay.round_num) : "—"}
              </span>
              <span className="ts-tiny">
                {previewReplay ? previewReplay.match_name : displayMapName(map) || "二维沙盘"}
              </span>
            </div>
            <button
              type="button"
              className="ts-text-btn"
              disabled={!keyRounds[0]}
              onClick={() => keyRounds[0] && launchRoundClip(keyRounds[0])}
            >
              <Clapperboard />
              进入回放
            </button>
          </div>

          <div className="ts-map-frame">
            <canvas
              ref={canvasRef}
              className="ts-map-canvas"
              aria-label="当前研究地图二维站位预览"
            />
            {previewReplay && (
              <>
                <span className="ts-map-hud-tl">T+{formatClock(previewMs)}</span>
                <span className="ts-map-hud-br">
                  {previewReplay.score_before[0]} : {previewReplay.score_before[1]}
                </span>
              </>
            )}
          </div>

          <div style={{ paddingTop: 12, borderTop: "1px solid var(--line)", display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              className="ts-ghost"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("clusters")}
            >
              阵型聚类
            </button>
            <button
              type="button"
              className="ts-ghost"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("spatial")}
            >
              空间观察
            </button>
            <button
              type="button"
              className="ts-ghost"
              onClick={() => navigate({ view: "player", source: "vlr" })}
            >
              选手档案
            </button>
          </div>
        </aside>
      </section>
    </main>
  );
}
