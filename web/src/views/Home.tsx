import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Bookmark,
  ChevronRight,
  Clapperboard,
  Download,
  Layers,
  Map,
  Play,
  RotateCcw,
  Users,
} from "lucide-react";

import {
  api,
  type AnalysisPayload,
  type AnalysisQuery,
  type AnalysisRound,
  type RateStat,
  type RoundReplayPayload,
  type TeamMapRow,
  type TeamRow,
} from "../api";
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
import { readRecent, type ResearchQuery } from "../lib/workspace";

function pctLabel(stat?: RateStat): string {
  if (!stat || stat.pct == null || stat.d === 0) return "—";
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

function sampleAliveAt(
  rows: [number, number, number | null, number | null, string | null][],
  ms: number,
): boolean {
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
  onLaunchFilm,
  onOpenBrief,
  onOpenObservations,
}: {
  initial: ResearchQuery;
  observations: ObservationNote[];
  navigate: (q: ResearchQuery) => void;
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
  const [team, setTeam] = useState(initial.team || recentTeamQuery?.team || "");
  const [map, setMap] = useState(initial.map || recentTeamQuery?.map || "");
  const [side, setSide] = useState<"all" | "atk" | "def">(
    initial.side === "atk" || initial.side === "def" ? initial.side : "all",
  );
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [keyRounds, setKeyRounds] = useState<AnalysisRound[]>([]);
  const [previewReplay, setPreviewReplay] = useState<RoundReplayPayload | null>(null);
  const [previewMs, setPreviewMs] = useState<number>(15_000);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [basemapTick, setBasemapTick] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Load teams
  useEffect(() => {
    const ctrl = new AbortController();
    setError("");
    api
      .teams(ctrl.signal)
      .then(rows => {
        if (ctrl.signal.aborted) return;
        setTeams(rows);
        setTeam(cur => (rows.some(r => r.name === cur) ? cur : rows[0]?.name || ""));
        if (!rows.length) setLoading(false);
      })
      .catch((e: Error) => {
        if (!ctrl.signal.aborted) {
          setError(e.message);
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, [retry]);

  // Load team maps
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
    () => (team && map ? { team, map, last_n: 10, side } : null),
    [team, map, side],
  );

  // Load real analysis + representative rounds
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
      api.analysisRounds({ ...analysisQuery, situation: "round_wr" }, ctrl.signal).catch(() => ({ rounds: [], count: 0 })),
    ]).then(([a, rRes]) => {
      if (ctrl.signal.aborted) return;
      setAnalysis(a);
      const rounds = rRes.rounds || [];
      const fkLosses = rounds.filter(r => r.got_fk && !r.won);
      const featured = fkLosses.length ? fkLosses : rounds;
      setKeyRounds(featured.slice(0, 6));

      // Fetch real 2D preview for the top featured round
      const lead = featured[0];
      if (lead) {
        const anchorMs = lead.first_kill_s != null ? Math.max(0, Math.round(lead.first_kill_s * 1000)) : 15_000;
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

  // Draw live 2D dossier canvas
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
      sites = (previewReplay.geometry.site_letters || []).map(s => ({
        label: s.letter,
        x: s.x / 100,
        y: s.y / 100,
      }));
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
  const fkRate = byId.fk_rate;
  const roundWr = byId.round_wr;
  const manAdvLoss = byId.man_adv_loss;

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
      label: round.got_fk && !round.won ? "首杀后丢局" : winTypeLabel(round.win_type),
      opponent: round.opponent,
      side: round.side,
      won: round.won,
    });
    const snap: ObservationSnapshot = {
      title: `${team} · ${displayMapName(round.map_name)} 关键回合`,
      hit: null,
      den: analysis?.sample.rounds || 1,
      unit: "回合",
      scopeLabel: `${team} · ${displayMapName(round.map_name)} · 近 10 图`,
    };
    onLaunchFilm([clip], 0, snap, { ms: clip.startMs, clipMode: false, sourceLabel: "工作台" });
  };

  const scopeSummary = analysis
    ? `${analysis.sample.maps} 张图 · ${analysis.sample.rounds} 回合 · ${analysis.sample.date_from || "—"} 至 ${analysis.sample.date_to || "—"}`
    : loading
      ? "正在读取战队与地图覆盖…"
      : "选择战队与地图开始研究";

  return (
    <main className="ts-home-desk" data-research-title="工作台">
      {/* Top Asymmetric Lead: Left Editorial Brief + Right Live 2D Map Dossier */}
      <section className="ts-home-lead">
        <div className="ts-home-brief">
          <div>
            <div className="ts-match-meta-row">
              <span>TACTICAL STUDIO / VCT · VCL 2026</span>
              <span>{teams.length ? `${teams.length} 支归档战队` : "RIB.GG · VLR.GG"}</span>
            </div>

            <div className="ts-home-map-title">
              <h1>{map ? displayMapName(map).toUpperCase() : "战队研究室"}</h1>
              {team && <span className="ts-home-score">{teamTag(team)}</span>}
            </div>
            <p className="ts-subline" style={{ marginTop: 6 }}>
              {team ? `${team} · ${scopeSummary}` : scopeSummary}
            </p>
          </div>

          {/* Inline Team / Map / Side selectors */}
          <div className="ts-home-selectors" role="group" aria-label="快速切换研究范围">
            <label className="ts-field">
              <span>研究战队</span>
              <select
                aria-label="研究战队"
                value={team}
                disabled={!teams.length}
                onChange={e => setTeam(e.target.value)}
              >
                {!teams.length && <option value="">暂无可用战队</option>}
                {teams.map(t => (
                  <option key={t.name} value={t.name}>
                    {t.name} ({t.maps}图)
                  </option>
                ))}
              </select>
            </label>
            <label className="ts-field">
              <span>研究地图</span>
              <select
                aria-label="研究地图"
                value={map}
                disabled={loading || !maps.length}
                onChange={e => setMap(e.target.value)}
              >
                {!maps.length && <option value="">{loading ? "加载中…" : "暂无地图"}</option>}
                {maps.map(m => (
                  <option key={m.map_name} value={m.map_name}>
                    {displayMapName(m.map_name)} ({m.maps}图)
                  </option>
                ))}
              </select>
            </label>
            <label className="ts-field">
              <span>攻防</span>
              <select
                aria-label="研究攻防"
                value={side}
                onChange={e => setSide(e.target.value as "all" | "atk" | "def")}
              >
                <option value="all">全部攻防</option>
                <option value="atk">仅进攻</option>
                <option value="def">仅防守</option>
              </select>
            </label>
          </div>

          {/* Quick map switcher pills for active team */}
          {maps.length > 0 && (
            <div className="ts-map-switcher" aria-label="战队常打地图">
              {maps.slice(0, 6).map(m => (
                <button
                  key={m.map_name}
                  type="button"
                  className={`ts-map-pill ${m.map_name === map ? "active" : ""}`}
                  onClick={() => setMap(m.map_name)}
                >
                  <span>
                    <strong>{displayMapName(m.map_name).toUpperCase()}</strong>
                    <span className="ts-tiny">{m.rounds} 回合</span>
                  </span>
                  <span className="score">{m.maps}图</span>
                </button>
              ))}
            </div>
          )}

          {/* Primary Action Bar */}
          <div className="ts-home-actions">
            <button
              type="button"
              className="ts-btn"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("overview")}
            >
              进入战队研究
              <ArrowRight />
            </button>
            <button
              type="button"
              className="ts-ghost"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("clusters")}
            >
              <Layers />
              阵型聚类
            </button>
            <button
              type="button"
              className="ts-ghost"
              onClick={() => {
                if (keyRounds[0]) launchRoundClip(keyRounds[0]);
                else navigate({ view: "replay" });
              }}
            >
              <Clapperboard />
              进入回放室
            </button>
            {recentFilm && (
              <button
                type="button"
                className="ts-ghost"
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

          {error && (
            <div className="ts-alert" style={{ margin: 0 }} role="alert">
              <span>{error}</span>
              <button type="button" className="ts-ghost" onClick={() => setRetry(x => x + 1)}>
                <RotateCcw />
                重试
              </button>
            </div>
          )}

          <div className="ts-home-scope-foot">
            <span>统计口径可追溯至来源回合 · 仅展示真实归档覆盖范围</span>
            {analysisQuery && (
              <a
                className="ts-text-btn"
                href={api.analysisExportUrl(analysisQuery)}
                download
              >
                <Download size={12} style={{ marginRight: 4, verticalAlign: "-1px" }} />
                导出回合 CSV
              </a>
            )}
          </div>
        </div>

        {/* Right Live 2D Map Dossier */}
        <aside className="ts-home-dossier" aria-label="实时地图切入预览">
          <div className="ts-dossier-head">
            <span className="ts-mono" style={{ color: "var(--amber)", fontWeight: 650 }}>
              LIVE DOSSIER · 切入预览
            </span>
            <span className="ts-tiny ts-mono">
              {previewReplay
                ? `${displayMapName(previewReplay.map_name).toUpperCase()} ${formatRoundNum(previewReplay.round_num)} · ${formatClock(previewMs)}`
                : map
                  ? displayMapName(map).toUpperCase()
                  : "—"}
            </span>
          </div>

          <div className="ts-dossier-stage">
            <canvas
              ref={canvasRef}
              className="ts-map-canvas"
              aria-label="当前研究地图的实时二维站位切入预览"
            />
          </div>

          <div className="ts-dossier-foot">
            <span className="ts-tiny" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {previewReplay
                ? `${previewReplay.match_name} · 局前 ${previewReplay.score_before[0]}:${previewReplay.score_before[1]}`
                : "选择战队与地图查看实景切入"}
            </span>
            <button
              type="button"
              className="ts-text-btn"
              disabled={!keyRounds[0]}
              onClick={() => keyRounds[0] && launchRoundClip(keyRounds[0])}
            >
              进入回放 <ChevronRight size={13} style={{ verticalAlign: "-2px" }} />
            </button>
          </div>
        </aside>
      </section>

      {/* Middle 3-Column Metric Triad Ledger */}
      <section className="ts-metric-ledger" aria-label="核心样本指标">
        <button
          type="button"
          className="ts-metric-cell"
          disabled={!team || !map}
          onClick={() => openTeamWorkspace("overview")}
        >
          <div className="ts-metric-top">
            <span>回合胜率</span>
            <ChevronRight />
          </div>
          <div className="ts-metric-val-row">
            <strong className="ts-metric-val">{pctLabel(roundWr)}</strong>
            <span className="ts-metric-den">
              {roundWr ? `${roundWr.n} / ${roundWr.d} 回合` : "—"}
            </span>
          </div>
          <div className="ts-metric-sub">
            <span>进入表现概览核验来源回合</span>
          </div>
        </button>

        <button
          type="button"
          className="ts-metric-cell"
          disabled={!team || !map}
          onClick={() => openTeamWorkspace("overview")}
        >
          <div className="ts-metric-top">
            <span>首杀率</span>
            <ChevronRight />
          </div>
          <div className="ts-metric-val-row">
            <strong className="ts-metric-val">{pctLabel(fkRate)}</strong>
            <span className="ts-metric-den">
              {fkRate ? `${fkRate.n} / ${fkRate.d} 首杀回合` : "—"}
            </span>
          </div>
          <div className="ts-metric-sub">
            <span>进入概览按首杀胜负分组看片</span>
          </div>
        </button>

        <button
          type="button"
          className="ts-metric-cell loss"
          disabled={!team || !map}
          onClick={() => openTeamWorkspace("overview")}
        >
          <div className="ts-metric-top">
            <span>首杀后丢局率</span>
            <ChevronRight />
          </div>
          <div className="ts-metric-val-row">
            <strong className="ts-metric-val">{pctLabel(manAdvLoss)}</strong>
            <span className="ts-metric-den">
              {manAdvLoss ? `${manAdvLoss.n} / ${manAdvLoss.d} 取得首杀` : "—"}
            </span>
          </div>
          <div className="ts-metric-sub">
            <span>重点复盘线索 · 可同时勾选赢局对照</span>
          </div>
        </button>
      </section>

      {/* Bottom 2-Column Operational Ledger */}
      <section className="ts-home-ledger-grid">
        <div className="ts-ledger-col">
          <div className="ts-section-bar">
            <h2>优先复盘回合与快捷入口</h2>
            <span className="ts-tiny ts-mono">{keyRounds.length} 条线索</span>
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
                      {r.got_fk && !r.won ? "首杀后失利" : r.got_fk ? "本队首杀" : "回合样本"}
                    </b>
                    <span className="ts-subline">
                      {r.start_date || "—"} · {r.score} · {r.side === "atk" ? "进攻" : "防守"}
                      {r.first_kill_s != null ? ` · 首杀 ${formatClock(r.first_kill_s * 1000)}` : ""}
                    </span>
                  </span>
                  <span className={`ts-result ${r.won ? "win" : "loss"}`}>{r.won ? "赢" : "输"}</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="ts-empty">当前筛选下暂无待切入的回合样本。</p>
          )}

          <div className="ts-section-bar" style={{ borderTop: "1px solid var(--line)" }}>
            <h2>四个工作区直达</h2>
          </div>
          <div>
            <button
              type="button"
              className="ts-item-row"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("spatial")}
            >
              <Map size={16} style={{ color: "var(--def)" }} />
              <span className="ts-grow">
                <b className="ts-mainline">空间观察与自定义区域</b>
                <span className="ts-subline">站位热图、交火点、存活人数筛选与自定义区域分析</span>
              </span>
              <ChevronRight size={15} />
            </button>
            <button
              type="button"
              className="ts-item-row"
              disabled={!team || !map}
              onClick={() => openTeamWorkspace("clusters")}
            >
              <Layers size={16} style={{ color: "var(--amber)" }} />
              <span className="ts-grow">
                <b className="ts-mainline">阵型聚类（k-medoids 代表回合）</b>
                <span className="ts-subline">按观察秒与五人完整存活分组，直达代表站位回放</span>
              </span>
              <ChevronRight size={15} />
            </button>
            <button
              type="button"
              className="ts-item-row"
              onClick={() => navigate({ view: "player", source: "vlr" })}
            >
              <Users size={16} style={{ color: "var(--ink-2)" }} />
              <span className="ts-grow">
                <b className="ts-mainline">选手档案（VLR 比赛表现 / RIB 回合影响）</b>
                <span className="ts-subline">对比选手指标、特工表现、残局校准与待复盘回合</span>
              </span>
              <ChevronRight size={15} />
            </button>
          </div>
        </div>

        <div className="ts-ledger-col">
          <div className="ts-section-bar">
            <h2>备战观察与最近研究</h2>
            <button type="button" className="ts-text-btn" onClick={onOpenObservations}>
              全部 ({observations.length})
            </button>
          </div>

          {recentFilm && (
            <button
              type="button"
              className="ts-obs-row"
              onClick={() =>
                onLaunchFilm(recentFilm.queue, recentFilm.index, recentFilm.snapshot, {
                  ms: recentFilm.ms,
                  clipMode: recentFilm.clipMode,
                  sourceLabel: "工作台",
                })
              }
            >
              <Play size={15} style={{ color: "var(--def)" }} />
              <span className="ts-grow">
                <b className="ts-mainline">继续上次看片 · {recentFilm.label}</b>
                <span className="ts-subline">
                  队列 {recentFilm.index + 1}/{recentFilm.queue.length} · {formatClock(recentFilm.ms)} ·{" "}
                  {recentFilm.snapshot.title}
                </span>
              </span>
              <ChevronRight size={15} />
            </button>
          )}

          {observations.length > 0 ? (
            observations.slice(0, 5).map(n => (
              <button
                key={n.id}
                type="button"
                className="ts-obs-row"
                onClick={() => onOpenBrief(n.id)}
              >
                <Bookmark size={15} style={{ color: "var(--amber)" }} />
                <span className="ts-grow">
                  <b className="ts-mainline">{n.title}</b>
                  <span className="ts-subline">
                    {n.snapshot.scopeLabel} · {n.clips.length} 段片段
                  </span>
                </span>
                <ChevronRight size={15} />
              </button>
            ))
          ) : (
            <p className="ts-empty">
              还没有保存的备战观察。看片时按 <kbd>M</kbd> 或点「记观察」，可把带分母和片段的结论留在工作台。
            </p>
          )}

          {recentHistory.length > 0 && (
            <>
              <div className="ts-section-bar" style={{ borderTop: "1px solid var(--line)" }}>
                <h2>最近访问的研究页面</h2>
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
                      {r.title || r.query.team || (r.query.view === "player" ? "选手档案" : "回放室")}
                    </b>
                    <span className="ts-subline">
                      {r.summary || "恢复已保存筛选"} · {new Date(r.at).toLocaleDateString("zh-CN")}
                    </span>
                  </span>
                  <ChevronRight size={15} />
                </button>
              ))}
            </>
          )}
        </div>
      </section>
    </main>
  );
}
