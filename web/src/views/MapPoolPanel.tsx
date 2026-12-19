import { useEffect, useMemo, useState } from "react";
import { ArrowRight, ArrowUpDown, Clapperboard, RotateCcw } from "lucide-react";
import { api, type TeamMapRow, type VetoMapRow, type VetoPayload } from "../api";
import { Skeleton } from "../components/ui/skeleton";
import { mapName as displayMapName, teamTag } from "../lib/display";

type SortKey = "played" | "wr" | "picks" | "bans";

function fmtPct(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${Math.round(v * 100)}%`;
}

function fmtWL(w: number, l: number): string {
  if (w + l === 0) return "—";
  return `${w}-${l}`;
}

export function MapPoolPanel({
  team,
  ribMaps,
  patch,
  onSelectMap,
  onOpenSeries,
}: {
  team: string;
  ribMaps: TeamMapRow[];
  patch?: string;
  onSelectMap: (map: string) => void;
  onOpenSeries?: (seriesId: string | number) => void;
}) {
  const [vetoState, setVetoState] = useState<{ key: string; payload: VetoPayload | null }>({
    key: "",
    payload: null,
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [sortKey, setSortKey] = useState<SortKey>("played");
  const reqKey = `${team}:${patch || ""}`;
  const veto = vetoState.key === reqKey ? vetoState.payload : null;

  useEffect(() => {
    if (!team) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError("");
    api
      .teamVeto(team, { patch: patch || undefined, last_n_series: 24 }, ctrl.signal)
      .then(payload => {
        if (!ctrl.signal.aborted) setVetoState({ key: reqKey, payload });
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setError(err instanceof Error ? err.message : "BP 数据加载失败");
          setVetoState({ key: reqKey, payload: null });
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [team, patch, retry, reqKey]);

  const ribByMap = useMemo(
    () => new Map(ribMaps.map(m => [m.map_name.toLowerCase(), m])),
    [ribMaps],
  );

  const mergedRows = useMemo(() => {
    const vetoByMap = new Map<string, VetoMapRow>(
      (veto?.per_map || []).map(r => [r.map_name.toLowerCase(), r]),
    );
    const allMaps = new Set([...vetoByMap.keys(), ...ribByMap.keys()]);
    const list = Array.from(allMaps).map(map => ({
      map,
      v: vetoByMap.get(map) || null,
      rib: ribByMap.get(map) || null,
    }));
    list.sort((a, b) => {
      if (sortKey === "wr") return (b.v?.wr ?? -1) - (a.v?.wr ?? -1);
      if (sortKey === "picks") return (b.v?.picks ?? 0) - (a.v?.picks ?? 0);
      if (sortKey === "bans") return (b.v?.total_bans ?? 0) - (a.v?.total_bans ?? 0);
      return (b.v?.played ?? b.rib?.maps ?? 0) - (a.v?.played ?? a.rib?.maps ?? 0);
    });
    return list;
  }, [veto, ribByMap, sortKey]);

  const focalTokens = useMemo(() => {
    const names = [team, ...(veto?.vlr_team_names || [])];
    return new Set(names.flatMap(n => [n.toLowerCase().trim(), teamTag(n).toLowerCase()]));
  }, [team, veto]);

  const isSelfStep = (stepTeam: string) => {
    const clean = (stepTeam || "").trim().toLowerCase();
    return focalTokens.has(clean);
  };

  if (loading && !veto) {
    return (
      <section className="ts-pane-pad" style={{ display: "grid", gap: 14 }}>
        <Skeleton className="h-10 w-64" />
        <Skeleton className="h-64 w-full" />
      </section>
    );
  }

  return (
    <section className="ts-pane-pad ts-mappool-pane" aria-label="地图池与 BP 倾向">
      {error && (
        <div role="alert" className="ts-alert">
          <span className="ts-grow">{error}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(x => x + 1)}>
            <RotateCcw size={13} />
            重试
          </button>
        </div>
      )}

      <div className="ts-ed-section-head">
        <div>
          <h2>地图池 &amp; BP 全景矩阵</h2>
          <span className="ts-tiny ts-mono">
            VLR 系列赛 BP 统计：{veto?.series_count ?? 0} 场 · {veto?.maps_played ?? 0} 张计分图
            {patch ? ` · 版本 ${patch}` : ""}
          </span>
        </div>
        <div className="ts-group" role="group" aria-label="矩阵排序">
          <ArrowUpDown size={13} style={{ color: "var(--ink-3)" }} />
          {(
            [
              { id: "played", label: "出场" },
              { id: "wr", label: "胜率" },
              { id: "picks", label: "自选" },
              { id: "bans", label: "禁用" },
            ] as const
          ).map(opt => (
            <button
              key={opt.id}
              type="button"
              className={`ts-ghost ts-btn-xs ${sortKey === opt.id ? "active" : ""}`}
              onClick={() => setSortKey(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {mergedRows.length === 0 ? (
        <p className="ts-empty">当前战队暂无地图池或 BP 记录。</p>
      ) : (
        <div className="ts-table-scroll">
          <table className="ts-table ts-mappool-table">
            <thead>
              <tr>
                <th>地图</th>
                <th className="right">VLR 战绩</th>
                <th>胜率</th>
                <th className="right">首禁 / 总禁</th>
                <th className="right">自选 (胜-负)</th>
                <th className="right">敌选 (胜-负)</th>
                <th className="right">决胜 (胜-负)</th>
                <th className="right">RIB 回放</th>
                <th className="right" />
              </tr>
            </thead>
            <tbody>
              {mergedRows.map(({ map, v, rib }) => {
                const wrPct = v?.wr != null ? Math.round(v.wr * 100) : null;
                return (
                  <tr key={map} className={rib ? "clickable" : ""}>
                    <td className="cell-label">
                      {rib ? (
                        <button
                          type="button"
                          className="ts-row-btn"
                          onClick={() => onSelectMap(map)}
                        >
                          {displayMapName(map)}
                        </button>
                      ) : (
                        displayMapName(map)
                      )}
                    </td>
                    <td className="right ts-mono cell-muted">
                      {v ? fmtWL(v.wins, v.losses) : "—"}
                    </td>
                    <td>
                      <div className="ts-wr-cell">
                        <span className="ts-wr-track" aria-hidden="true">
                          {wrPct != null && (
                            <i
                              className={wrPct >= 55 ? "pos" : wrPct <= 45 ? "neg" : ""}
                              style={{ width: `${wrPct}%` }}
                            />
                          )}
                        </span>
                        <span className="ts-mono ts-wr-val">{fmtPct(v?.wr)}</span>
                      </div>
                    </td>
                    <td className="right ts-mono cell-muted">
                      {v ? `${v.first_bans} / ${v.total_bans}` : "—"}
                    </td>
                    <td className="right ts-mono">
                      {v && v.picks > 0 ? `${v.picks} (${fmtWL(v.pick_wins, v.pick_losses)})` : "—"}
                    </td>
                    <td className="right ts-mono cell-muted">
                      {v && v.opp_picks > 0 ? `${v.opp_picks} (${fmtWL(v.opp_pick_wins, v.opp_pick_losses)})` : "—"}
                    </td>
                    <td className="right ts-mono cell-muted">
                      {v && v.deciders > 0 ? `${v.deciders} (${fmtWL(v.decider_wins, v.decider_losses)})` : "—"}
                    </td>
                    <td className="right ts-mono cell-faint">
                      {rib ? `${rib.maps} 图` : "—"}
                    </td>
                    <td className="right">
                      {rib && (
                        <button
                          type="button"
                          className="ts-text-btn"
                          onClick={() => onSelectMap(map)}
                        >
                          深挖 <ArrowRight size={12} />
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Recent Series Veto Timeline */}
      {veto && veto.recent_series.length > 0 && (
        <div className="ts-ed-divider">
          <div className="ts-ed-section-head">
            <h3>近期系列赛 BP 序列</h3>
            <span className="ts-tiny">实心色标为本队操作，淡色为对手操作</span>
          </div>
          <div className="ts-veto-list">
            {veto.recent_series.slice(0, 12).map(s => (
              <div key={s.vlr_match_id} className="ts-veto-row">
                <div className="ts-veto-meta">
                  <div className="ts-group" style={{ gap: 8 }}>
                    <span className="ts-mono ts-tiny">{(s.played_at || "").slice(0, 10) || "—"}</span>
                    <b className="ts-mainline">vs {s.opponent}</b>
                    {s.score_for != null && s.score_against != null && (
                      <span className={`ts-result ${s.won ? "win" : "loss"}`}>
                        {s.score_for}:{s.score_against}
                      </span>
                    )}
                    {s.patch && <span className="ts-chip ts-mono">{s.patch}</span>}
                  </div>
                  <div className="ts-subline">
                    {s.event_name || "—"}
                    {s.stage ? ` · ${s.stage}` : ""}
                  </div>
                </div>
                <div className="ts-veto-steps">
                  {s.veto_steps.map((st, idx) => {
                    const side =
                      st.side ??
                      (st.action === "decider" ? "decider" : isSelfStep(st.team) ? "self" : "unknown");
                    const cls =
                      side === "decider"
                        ? "decider"
                        : side === "unknown"
                          ? "unknown"
                          : st.action === "pick"
                            ? side === "self"
                              ? "pick-self"
                              : "pick-opp"
                            : side === "self"
                              ? "ban-self"
                              : "ban-opp";
                    const actLabel =
                      st.action === "decider" ? "决" : st.action === "pick" ? "选" : "禁";
                    return (
                      <span
                        key={`${st.map_name}-${idx}`}
                        className={`ts-veto-chip ${cls}`}
                        title={`${st.team} ${st.action} ${displayMapName(st.map_name)}${side === "unknown" ? "（操作方待确认）" : ""}`}
                      >
                        <em>{actLabel}</em>
                        {displayMapName(st.map_name)}
                      </span>
                    );
                  })}
                </div>
                {s.rib_series_id != null && onOpenSeries && (
                  <button
                    type="button"
                    className="ts-ghost ts-btn-xs"
                    onClick={() => onOpenSeries(s.rib_series_id!)}
                  >
                    <Clapperboard size={12} />
                    回放
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
