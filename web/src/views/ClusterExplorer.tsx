import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, ListVideo, Play, RotateCcw } from "lucide-react";
import { api, type AnalysisQuery, type StanceRound, type StancesPayload } from "../api";
import { AgentAvatar } from "../components/AgentAvatar";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Skeleton } from "../components/ui/skeleton";
import { computeFormationClusters, type ClusterGroup } from "../lib/clusters";
import {
  agentName,
  formatClock,
  formatRoundNum,
  mapName as displayMapName,
  teamTag,
} from "../lib/display";
import { ribToUnit } from "../lib/projection";
import { drawStudioMap, getStudioBasemap, type StudioMapPlayer } from "../lib/studioMap";
import { buildClipRef, type FilmClipRef, type ObservationSnapshot } from "../lib/studioStore";
import { indexStances } from "./stanceModel";

export type ClusterExplorerProps = {
  query: AnalysisQuery | null;
  initial?: Record<string, string>;
  active: boolean;
  scopeLabel: string;
  onStateChange?: (patch: Record<string, string>) => void;
  onLaunchFilm: (
    clips: FilmClipRef[],
    index: number,
    snapshot: ObservationSnapshot,
    options?: { ms?: number; clipMode?: boolean; sourceLabel?: string },
  ) => void;
};

function pct(n: number, d: number): string {
  return d > 0 ? `${Math.round((100 * n) / d)}%` : "—";
}

function roundToClusterClip(round: StanceRound, seconds: number, mapFallback: string): FilmClipRef {
  const targetMs = Math.max(0, Math.min(Math.round(round.end_s * 1000), seconds * 1000));
  const durMs = Math.max(targetMs + 8000, Math.round(round.end_s * 1000));
  return {
    ...buildClipRef({
      mapId: round.map_id,
      mapName: round.map_name || mapFallback,
      roundNum: round.round_num,
      tMs: targetMs,
      durationMs: durMs,
      kind: "cluster",
      label: `T+${formatClock(targetMs, 0)} 阵型观察`,
      opponent: round.opponent,
      side: round.side,
      won: round.won,
    }),
    startMs: Math.max(0, targetMs - 5000),
    endMs: Math.min(durMs, targetMs + 8000),
  };
}

export function ClusterExplorer({
  query,
  initial = {},
  active,
  scopeLabel,
  onStateChange,
  onLaunchFilm,
}: ClusterExplorerProps) {
  const [payload, setPayload] = useState<StancesPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [basemapTick, setBasemapTick] = useState(0);

  const [lineupId, setLineupId] = useState(initial.cluster_lineup || "");
  const [seconds, setSeconds] = useState(() => {
    const n = Number(initial.cluster_at);
    return Number.isFinite(n) && n >= 0 ? Math.round(n) : 15;
  });
  const [k, setK] = useState(() => {
    const n = Number(initial.cluster_k);
    return [2, 3, 4].includes(n) ? n : 3;
  });
  const [pickedKey, setPickedKey] = useState(initial.cluster_pick || "");

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cbRef = useRef(onStateChange);
  cbRef.current = onStateChange;

  const queryKey = JSON.stringify(query);

  useEffect(() => {
    if (!query || !active) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError("");
    api
      .analysisStances(query, ctrl.signal)
      .then(next => {
        if (ctrl.signal.aborted) return;
        setPayload(next);
        setLineupId(cur =>
          cur && next.lineups.some(l => l.id === cur) ? cur : next.default_lineup_id || next.lineups[0]?.id || "",
        );
      })
      .catch(err => {
        if (!ctrl.signal.aborted) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [queryKey, active, retry]);

  const stanceIndex = useMemo(() => (payload ? indexStances(payload) : null), [payload]);

  const activeLineup = useMemo(() => {
    if (!payload) return null;
    return (
      payload.lineups.find(l => l.id === lineupId) ||
      payload.lineups.find(l => l.id === payload.default_lineup_id) ||
      payload.lineups[0] ||
      null
    );
  }, [payload, lineupId]);

  const maxSec = useMemo(() => {
    if (!payload || !activeLineup) return 60;
    const endTimes = payload.rounds
      .filter(r => r.lineup_id === activeLineup.id)
      .map(r => Math.floor(r.end_s));
    return Math.max(20, ...endTimes);
  }, [payload, activeLineup]);

  const clampedSec = Math.max(0, Math.min(maxSec, seconds));

  const clusterResult = useMemo(() => {
    if (!payload || !stanceIndex) return null;
    const sideOrder: ("def" | "atk")[] = query?.side === "atk" ? ["atk", "def"] : ["def", "atk"];
    return computeFormationClusters(payload, {
      lineupId: activeLineup?.id,
      seconds: clampedSec,
      k,
      sideOrder,
      index: stanceIndex,
    });
  }, [payload, stanceIndex, activeLineup?.id, clampedSec, k, query?.side]);

  const activeCluster: ClusterGroup | null = useMemo(() => {
    if (!clusterResult || !clusterResult.items.length) return null;
    return clusterResult.items.find(g => g.key === pickedKey) || clusterResult.items[0];
  }, [clusterResult, pickedKey]);

  const sideEligible = useMemo(() => {
    if (!clusterResult || !activeCluster) return 0;
    return clusterResult.bySide[activeCluster.side].reduce((sum, g) => sum + g.members.length, 0);
  }, [clusterResult, activeCluster]);

  // Persist cluster URL state
  useEffect(() => {
    if (!active) return;
    cbRef.current?.({
      cluster_at: String(clampedSec),
      cluster_k: String(k),
      cluster_pick: activeCluster?.key || pickedKey || "",
      cluster_lineup: activeLineup?.id || "",
    });
  }, [active, clampedSec, k, activeCluster?.key, pickedKey, activeLineup?.id]);

  const onAssetReady = useCallback(() => setBasemapTick(t => t + 1), []);

  // Draw representative formation canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !payload || !activeCluster || !clusterResult) return;

    const mapKey = payload.geometry.map_name.toLowerCase();
    const basemap = getStudioBasemap(mapKey, onAssetReady);

    const sites = (payload.geometry.site_letters || [])
      .filter(s => Number.isFinite(s.x) && Number.isFinite(s.y))
      .map(s => {
        const [ux, uy] = ribToUnit(s.x, s.y, payload.geometry.bounds, mapKey);
        return { label: s.letter, x: ux, y: uy };
      });

    const teamKey = "focal";
    const players: StudioMapPlayer[] = activeCluster.points.map(pt => ({
      id: pt.playerId,
      name: pt.name,
      team: teamKey,
      agent: pt.agent,
      x: pt.x,
      y: pt.y,
      alive: true,
      heading: null,
      trail: [],
    }));

    const density: [number, number][] = [];
    if (activeCluster.members.length >= 2) {
      for (const ridx of activeCluster.memberIndices) {
        const pts = clusterResult.roundPoints.get(ridx);
        if (!pts) continue;
        for (const p of pts) density.push([p.x, p.y]);
      }
    }

    const paint = () => {
      drawStudioMap(canvas, {
        variant: "replay",
        image: basemap,
        sites,
        players,
        atk: activeCluster.side === "atk" ? teamKey : "other",
        selected: null,
        labels: "none",
        trails: false,
        facing: false,
        density,
        marks: [],
        onAssetReady,
      });
    };

    paint();
    const obs = new ResizeObserver(paint);
    obs.observe(canvas);
    return () => obs.disconnect();
  }, [payload, activeCluster, clusterResult, basemapTick]);

  const openClusterRound = (round: StanceRound, cluster: ClusterGroup) => {
    if (!payload) return;
    const clip = roundToClusterClip(round, clampedSec, payload.geometry.map_name);
    const sideText = cluster.side === "atk" ? "进攻" : "防守";
    onLaunchFilm(
      [clip],
      0,
      {
        title: `阵型聚类 · ${sideText}簇 ${cluster.rank}（T+${formatClock(clampedSec * 1000, 0)}）`,
        hit: cluster.wins,
        den: cluster.members.length,
        scopeLabel,
      },
      { ms: clip.tMs, clipMode: false, sourceLabel: "阵型聚类" },
    );
  };

  const openClusterQueue = (cluster: ClusterGroup) => {
    if (!payload || !cluster.members.length) return;
    const repKey = cluster.representative.key;
    const ordered = [
      cluster.representative,
      ...cluster.members.filter(r => r.key !== repKey),
    ];
    const clips = ordered.map(r => roundToClusterClip(r, clampedSec, payload.geometry.map_name));
    const sideText = cluster.side === "atk" ? "进攻" : "防守";
    onLaunchFilm(
      clips,
      0,
      {
        title: `阵型聚类 · ${sideText}簇 ${cluster.rank}（T+${formatClock(clampedSec * 1000, 0)}）`,
        hit: cluster.wins,
        den: cluster.members.length,
        scopeLabel,
      },
      { ms: clips[0].tMs, clipMode: false, sourceLabel: "阵型聚类" },
    );
  };

  const presets = [5, 10, 15, 25, 35].filter(sec => sec <= maxSec);
  const tag = teamTag(query?.team);
  const sideOrder: ("def" | "atk")[] = query?.side === "atk" ? ["atk", "def"] : ["def", "atk"];

  if (error) {
    return (
      <div className="ts-cluster-empty" role="alert">
        <p>阵型聚类数据读取失败：{error}</p>
        <button type="button" className="ts-ghost" onClick={() => setRetry(v => v + 1)}>
          <RotateCcw />
          重新加载
        </button>
      </div>
    );
  }

  if (loading || !query) {
    return (
      <div className="ts-clusters-view" role="status" aria-label="正在读取阵型聚类数据">
        <div className="ts-cluster-controls">
          <Skeleton className="h-8 w-72" />
          <Skeleton className="h-8 w-56" />
        </div>
        <div className="ts-cluster-grid" style={{ paddingTop: 14 }}>
          <div className="ts-cluster-stage-col" style={{ display: "grid", gap: 12 }}>
            <Skeleton className="h-[380px] w-full" />
            <Skeleton className="h-14 w-full" />
          </div>
          <div className="ts-cluster-list-col" style={{ display: "grid", gap: 10, alignContent: "start" }}>
            <Skeleton className="h-16 w-full" />
            <Skeleton className="h-16 w-full" />
            <Skeleton className="h-16 w-full" />
          </div>
        </div>
      </div>
    );
  }

  if (!payload || !clusterResult) {
    return (
      <div className="ts-cluster-empty">
        <p>当前筛选条件暂无可用的站位数据，请放宽日期、对手或攻防筛选。</p>
      </div>
    );
  }

  return (
    <div className="ts-clusters-view">
      <div className="ts-cluster-controls">
        <div className="ts-cluster-time-ctl">
          <label htmlFor="ts-cluster-time" className="ts-tiny">
            观察时刻
          </label>
          <output id="ts-cluster-time-out" className="ts-chip amber">
            T+{formatClock(clampedSec * 1000, 0)}
          </output>
          <input
            id="ts-cluster-time"
            type="range"
            min={0}
            max={maxSec}
            step={1}
            value={clampedSec}
            aria-label="阵型观察行动秒"
            onChange={e => {
              setSeconds(Number(e.target.value));
              setPickedKey("");
            }}
          />
          <div className="ts-preset-chips">
            {presets.map(sec => (
              <button
                key={sec}
                type="button"
                className={sec === clampedSec ? "active" : ""}
                onClick={() => {
                  setSeconds(sec);
                  setPickedKey("");
                }}
              >
                {sec}s
              </button>
            ))}
          </div>
        </div>

        <div className="ts-cluster-k-ctl">
          {payload.lineups.length > 1 && activeLineup && (
            <div className="ts-group" style={{ gap: 6 }}>
              <span className="ts-tiny">可比阵容</span>
              <Select
                value={activeLineup.id}
                onValueChange={v => {
                  setLineupId(v);
                  setPickedKey("");
                }}
              >
                <SelectTrigger
                  aria-label="选择可比较五人阵容"
                  className="h-[28px] w-auto max-w-[270px] text-[12px]"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {payload.lineups.map((l, i) => (
                    <SelectItem key={l.id} value={l.id}>
                      阵容 {i + 1} · {l.n_maps}图/{l.n_rounds}局 ·{" "}
                      {l.player_ids.map(pid => payload.players[pid]?.name).join("/")}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
          <span className="ts-tiny">目标簇数</span>
          <div className="ts-k-seg" role="group" aria-label="目标簇数">
            {[2, 3, 4].map(val => (
              <button
                key={val}
                type="button"
                className={val === k ? "active" : ""}
                aria-pressed={val === k}
                onClick={() => {
                  setK(val);
                  setPickedKey("");
                }}
              >
                {val} 簇
              </button>
            ))}
          </div>
        </div>
      </div>

      {!clusterResult.total ? (
        <div className="ts-cluster-empty">
          <p>
            当前筛选范围（{scopeLabel}）没有可用于五人阵型聚类的完整阵容回合。
          </p>
        </div>
      ) : !clusterResult.eligible || !activeCluster ? (
        <div className="ts-cluster-empty">
          <p>
            在行动时刻 <b>T+{formatClock(clampedSec * 1000, 0)}</b>，当前{" "}
            <b>{clusterResult.total}</b> 个同阵容样本回合中没有满足「五人完整存活且有新鲜位置」的合格回合（已排除{" "}
            {clusterResult.excluded} 局）。
          </p>
          <button
            type="button"
            className="ts-btn"
            onClick={() => {
              setSeconds(Math.min(15, maxSec));
              setPickedKey("");
            }}
          >
            <RotateCcw />
            回到默认 15s
          </button>
        </div>
      ) : (
        <>
          <div className="ts-cluster-summary">
            <div className="ts-group">
              <span className="ts-chip amber">T+{formatClock(clampedSec * 1000, 0)}</span>
              <span>
                合格样本{" "}
                <b>
                  {clusterResult.eligible} / {clusterResult.total}
                </b>
                {clusterResult.excluded > 0 ? ` · 排除 ${clusterResult.excluded}` : ""}
              </span>
              {payload.lineups.length > 1 && activeLineup && (
                <span className="ts-chip">
                  {activeLineup.n_maps} 图 · {activeLineup.n_rounds} 局
                </span>
              )}
            </div>
          </div>

          <div className="ts-cluster-grid">
            <section className="ts-cluster-stage-col">
              <div className="ts-section-bar">
                <div className="ts-group">
                  <span className={`ts-chip ${activeCluster.side}`}>
                    {activeCluster.side === "atk" ? "ATK" : "DEF"}
                  </span>
                  <h2>
                    {activeCluster.side === "atk" ? "进攻" : "防守"} · 簇 {activeCluster.rank} 代表阵型
                  </h2>
                  <span className="ts-chip amber">
                    {formatRoundNum(activeCluster.representative.round_num)}
                  </span>
                </div>
                <div className="ts-group">
                  <button
                    type="button"
                    className="ts-text-btn"
                    onClick={() => openClusterRound(activeCluster.representative, activeCluster)}
                  >
                    <Play />
                    看代表回合
                  </button>
                  <button
                    type="button"
                    className="ts-text-btn"
                    onClick={() => openClusterQueue(activeCluster)}
                  >
                    <ListVideo />
                    整簇队列 ({activeCluster.members.length})
                  </button>
                </div>
              </div>

              <div className="ts-cluster-map">
                <canvas
                  ref={canvasRef}
                  className="ts-map-canvas"
                  aria-label="所选阵型簇的代表回合五人站位图"
                />
              </div>

              <div className="ts-cluster-metrics">
                <div>
                  <b>
                    {activeCluster.members.length} / {sideEligible}
                  </b>
                  <span>同侧占比 · {pct(activeCluster.members.length, sideEligible)}</span>
                </div>
                <div>
                  <b>
                    {activeCluster.wins} 胜 {activeCluster.losses} 负
                  </b>
                  <span>簇内胜率 · {pct(activeCluster.wins, activeCluster.members.length)}</span>
                </div>
                <div>
                  <b>{formatRoundNum(activeCluster.representative.round_num)}</b>
                  <span>
                    代表回合 · {activeCluster.representative.opponent ? `vs ${teamTag(activeCluster.representative.opponent)}` : "medoid"}
                  </span>
                </div>
                <div>
                  <b>{activeCluster.dispersion.toFixed(3)}</b>
                  <span>平均离散度{activeCluster.members.length === 1 ? " · 单局" : ""}</span>
                </div>
              </div>

              <div className="ts-cluster-roster-strip">
                <span className="ts-tiny">
                  {activeCluster.members.length > 1
                    ? "代表五人（浅底为同簇成员分布）："
                    : "单回合样本（仅 1 局，无多局簇散度）："}
                </span>
                <div className="ts-group">
                  {activeCluster.points.map(pt => (
                    <span key={pt.playerId} className="ts-cluster-player-chip">
                      <AgentAvatar agent={pt.agent} side={activeCluster.side} size={20} decorative />
                      <span>
                        {pt.name}
                        <small className="ts-tiny" style={{ marginLeft: 4 }}>
                          {agentName(pt.agent)}
                        </small>
                      </span>
                    </span>
                  ))}
                </div>
              </div>
            </section>

            <section className="ts-cluster-list-col">
              {sideOrder
                .filter(side => clusterResult.bySide[side].length > 0)
                .map(side => {
                  const list = clusterResult.bySide[side];
                  const sideTotal = list.reduce((sum, g) => sum + g.members.length, 0);
                  const capNote =
                    sideTotal < k
                      ? `合格仅 ${sideTotal} 局，形成 ${list.length} 簇`
                      : `${sideTotal} 合格局 · ${list.length} 簇`;
                  return (
                    <div key={side} className="ts-cluster-side-group">
                      <div className="ts-section-bar">
                        <h2>
                          {side === "atk" ? "进攻" : "防守"}阵型簇 · {tag}
                        </h2>
                        <span className="ts-tiny ts-mono">{capNote}</span>
                      </div>
                      <div className="ts-cluster-cards">
                        {list.map(item => {
                          const selected = item.key === activeCluster.key;
                          const small = item.members.length < 3;
                          const share = sideTotal > 0 ? (100 * item.members.length) / sideTotal : 0;
                          return (
                            <button
                              key={item.key}
                              type="button"
                              className={`ts-cluster-card ${selected ? "active" : ""} ${small ? "low-sample" : ""}`}
                              aria-pressed={selected}
                              onClick={() => setPickedKey(item.key)}
                            >
                              <div className="ts-cluster-card-top">
                                <div className="ts-group">
                                  <span className={`ts-chip ${side}`}>
                                    {side === "atk" ? "ATK" : "DEF"}
                                  </span>
                                  <strong>簇 {item.rank}</strong>
                                  <span className="ts-chip amber">
                                    代表 {formatRoundNum(item.representative.round_num)}
                                  </span>
                                </div>
                                <span className="ts-mono ts-cluster-den">
                                  {item.members.length} / {sideTotal} 局
                                </span>
                              </div>
                              <div className="ts-cluster-share-bar" aria-hidden="true">
                                <i className={side} style={{ width: `${share.toFixed(1)}%` }} />
                              </div>
                              <div className="ts-cluster-card-meta">
                                <span>
                                  {item.wins} 胜 {item.losses} 负（{pct(item.wins, item.members.length)}）
                                </span>
                                <span className="ts-mono">
                                  离散度 {item.dispersion.toFixed(3)}
                                  {small ? " · 小样本" : ""}
                                </span>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}

              <div className="ts-cluster-members">
                <div className="ts-section-bar">
                  <h2>
                    簇 {activeCluster.rank} 成员回合（{activeCluster.members.length}）
                  </h2>
                  <span className="ts-tiny">
                    点击跳转至 T+{formatClock(clampedSec * 1000, 0)} 回放
                  </span>
                </div>
                <div>
                  {activeCluster.members.map(r => {
                    const isRep = r.key === activeCluster.representative.key;
                    const won = Boolean(r.won);
                    return (
                      <button
                        key={r.key}
                        type="button"
                        className="ts-round-row"
                        data-round-key={r.key}
                        onClick={() => openClusterRound(r, activeCluster)}
                      >
                        <span className="ts-rnum">{formatRoundNum(r.round_num)}</span>
                        <span className="ts-grow">
                          <span className="ts-mainline" style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                            {isRep && <span className="ts-chip amber">代表</span>}
                            <span>
                              {displayMapName(r.map_name || payload.geometry.map_name)}
                              {r.opponent ? ` vs ${r.opponent}` : ""}
                            </span>
                          </span>
                          <span className="ts-subline">
                            跳至 T+{formatClock(clampedSec * 1000, 0)} · {r.side === "atk" ? "进攻" : "防守"}
                            {r.score ? ` · ${r.score}` : ""}
                            {r.first_kill_s != null ? ` · 首杀 ${r.first_kill_s.toFixed(1)}s` : ""}
                          </span>
                        </span>
                        <span className={`ts-result ${won ? "win" : "loss"}`}>
                          {won ? "胜" : "负"}
                        </span>
                        <ChevronRight size={15} style={{ color: "var(--ink-3)" }} />
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
