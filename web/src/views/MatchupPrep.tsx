import { useEffect, useMemo, useState } from "react";
import { ArrowLeftRight, Clapperboard, RotateCcw, Swords, Users } from "lucide-react";
import {
  api,
  type MatchupKeyPlayer,
  type MatchupPayload,
  type MatchupSideSummary,
  type TeamRow,
} from "../api";
import { AgentAvatar } from "../components/AgentAvatar";
import { Combobox } from "../components/ui/combobox";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Skeleton } from "../components/ui/skeleton";
import { mapName as displayMapName, teamTag } from "../lib/display";
import type { QueryChangeHandler, ResearchQuery } from "../lib/workspace";

const KNOWN_MAPS = ["ascent", "bind", "breeze", "fracture", "haven", "lotus", "pearl", "split", "summit", "sunset"];

function pct(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${Math.round(v * 100)}%`;
}

function fmtPp(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const pp = v * 100;
  return `${pp > 0 ? "+" : ""}${pp.toFixed(1)}%`;
}

function TempoStrip({ tempo }: { tempo: Record<string, number> }) {
  const fast = tempo.fast || 0;
  const mid = tempo.mid || 0;
  const slow = tempo.slow || 0;
  const total = fast + mid + slow;
  if (total === 0) return <span className="ts-tiny">暂无节奏样本</span>;
  const pF = Math.round((fast / total) * 100);
  const pM = Math.round((mid / total) * 100);
  const pS = Math.max(0, 100 - pF - pM);
  return (
    <div className="ts-mu-tempo">
      <div className="ts-mu-tempo-bar" aria-label={`快攻 ${pF}%，中速 ${pM}%，慢打 ${pS}%`}>
        {pF > 0 && <i className="fast" style={{ width: `${pF}%` }} />}
        {pM > 0 && <i className="mid" style={{ width: `${pM}%` }} />}
        {pS > 0 && <i className="slow" style={{ width: `${pS}%` }} />}
      </div>
      <div className="ts-mu-tempo-legend ts-mono ts-tiny">
        <span>快 {pF}%</span>
        <span>中 {pM}%</span>
        <span>慢 {pS}%</span>
      </div>
    </div>
  );
}

function AsymmetricCard({
  title,
  atkTag,
  defTag,
  attack,
  defense,
}: {
  title: string;
  atkTag: string;
  defTag: string;
  attack: MatchupSideSummary;
  defense: MatchupSideSummary;
}) {
  const rows = [
    { label: "回合胜率", a: attack.metrics.round_wr, b: defense.metrics.round_wr },
    { label: "首杀率", a: attack.metrics.fk_rate, b: defense.metrics.fk_rate },
    { label: "首杀转化", a: attack.metrics.fk_convert, b: defense.metrics.fk_convert },
    { label: "下包后 vs 回防", a: attack.metrics.plant_wr, b: defense.metrics.retake_wr },
    { label: "补枪率", a: attack.metrics.trade_rate, b: defense.metrics.trade_rate },
  ];

  return (
    <div className="ts-mu-asym-card">
      <div className="ts-mu-asym-head">
        <h3>{title}</h3>
        <span className="ts-mono ts-tiny">
          <b style={{ color: "var(--atk)" }}>{atkTag} 攻</b> vs{" "}
          <b style={{ color: "var(--def)" }}>{defTag} 守</b>
        </span>
      </div>
      <div className="ts-mu-asym-rows">
        {rows.map(r => {
          const pA = r.a?.pct != null ? Math.round(r.a.pct * 100) : 0;
          const pB = r.b?.pct != null ? Math.round(r.b.pct * 100) : 0;
          return (
            <div key={r.label} className="ts-compare-line">
              <div className="ts-compare-side">
                <span className="ts-mono" style={{ textAlign: "right" }}>
                  {r.a?.d ? `${pA}%` : "—"}
                  <small className="ts-tiny" style={{ marginLeft: 4 }}>
                    {r.a?.d ? `${r.a.n}/${r.a.d}` : ""}
                  </small>
                </span>
                <span className="bar left">
                  <i className="atk" style={{ width: `${pA}%` }} />
                </span>
              </div>
              <span>{r.label}</span>
              <div className="ts-compare-side right-side">
                <span className="bar right">
                  <i className="def" style={{ width: `${pB}%` }} />
                </span>
                <span className="ts-mono" style={{ textAlign: "left" }}>
                  {r.b?.d ? `${pB}%` : "—"}
                  <small className="ts-tiny" style={{ marginLeft: 4 }}>
                    {r.b?.d ? `${r.b.n}/${r.b.d}` : ""}
                  </small>
                </span>
              </div>
            </div>
          );
        })}
      </div>
      <div className="ts-mu-subgrid">
        <div>
          <div className="ts-tiny" style={{ marginBottom: 4 }}>{atkTag} 进攻节奏</div>
          <TempoStrip tempo={attack.tempo} />
        </div>
        <div>
          <div className="ts-tiny" style={{ marginBottom: 4 }}>{atkTag} 下包偏好</div>
          <div className="ts-mu-sites ts-mono ts-tiny">
            {attack.plant_sites
              .filter(s => s.n > 0)
              .map(s => (
                <span key={s.site} className="ts-chip">
                  {s.site}: {pct(s.pct)} ({s.n})
                </span>
              ))}
            {attack.plant_sites.every(s => s.n === 0) && <span className="ts-tiny">—</span>}
          </div>
        </div>
      </div>
    </div>
  );
}

function KeyPlayersColumn({
  teamName,
  players,
  onOpenRib,
  onOpenVlr,
}: {
  teamName: string;
  players: MatchupKeyPlayer[];
  onOpenRib: (pid: string) => void;
  onOpenVlr: (pid: number) => void;
}) {
  return (
    <div className="ts-mu-kp-col">
      <div className="ts-ed-section-head">
        <h3>
          <Users size={13} className="ts-ico-lead" />
          {teamTag(teamName)} 核心贡献选手
        </h3>
        <span className="ts-tiny">Top 5 WPA · VLR 整图 ACS</span>
      </div>
      {players.length === 0 ? (
        <p className="ts-empty compact">暂无 WPA 选手样本</p>
      ) : (
        players.map((p, idx) => (
          <div key={p.rib_player_id} className="ts-mu-kp-row">
            <span className="ts-mono ts-tiny" style={{ minWidth: 20 }}>
              {String(idx + 1).padStart(2, "0")}
            </span>
            <button
              type="button"
              className="ts-text-btn ts-grow"
              style={{ justifyContent: "flex-start", fontWeight: 600, color: "var(--ink)" }}
              onClick={() => onOpenRib(p.rib_player_id)}
            >
              {p.name}
            </button>
            <span
              className="ts-mono"
              style={{ fontWeight: 600, color: p.wpa >= 0 ? "var(--pos)" : "var(--neg)" }}
            >
              {fmtPp(p.wpa)}
            </span>
            {p.vlr && (
              <button
                type="button"
                className="ts-chip ts-mono ts-mu-vlr-pill"
                title={`已验证 Crosswalk 关联：VLR ${p.vlr.maps} 图${p.vlr.rounds ? ` / ${p.vlr.rounds} 回合加权` : ""}（不含经济筛选）`}
                onClick={() => onOpenVlr(p.vlr!.player_id)}
              >
                ACS {p.vlr.acs != null ? p.vlr.acs.toFixed(0) : "—"}
              </button>
            )}
          </div>
        ))
      )}
    </div>
  );
}

export function MatchupPrep({
  initial,
  onQueryChange,
  onOpenReplay,
  onNavigate,
}: {
  initial: ResearchQuery;
  onQueryChange: QueryChangeHandler;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
  onNavigate: (q: ResearchQuery) => void;
}) {
  const [teams, setTeams] = useState<TeamRow[]>([]);
  const [teamA, setTeamA] = useState(initial.team_a || "");
  const [teamB, setTeamB] = useState(initial.team_b || "");
  const [map, setMap] = useState(initial.map || "");
  const [lastN, setLastN] = useState(initial.last_n || "10");
  const [tier, setTier] = useState(initial.tier || "");
  const [eco, setEco] = useState(initial.eco || "");
  const [patch, setPatch] = useState(initial.patch || "");
  const [dataState, setDataState] = useState<{ key: string; payload: MatchupPayload | null }>({
    key: "",
    payload: null,
  });
  const [teamsError, setTeamsError] = useState("");
  const [teamsRetry, setTeamsRetry] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const reqKey = `${teamA}|${teamB}|${map}|${lastN}|${tier}|${eco}|${patch}`;
  const data = dataState.key === reqKey ? dataState.payload : null;

  useEffect(() => {
    const ctrl = new AbortController();
    setTeamsError("");
    api
      .teams(ctrl.signal)
      .then(rows => {
        if (ctrl.signal.aborted) return;
        setTeams(rows);
        setTeamA(cur => (cur && rows.some(r => r.name === cur) ? cur : rows[0]?.name || ""));
        setTeamB(cur => {
          if (cur && rows.some(r => r.name === cur)) return cur;
          const fallback = rows.find(r => r.name !== (initial.team_a || rows[0]?.name));
          return fallback?.name || rows[1]?.name || "";
        });
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setTeamsError(err instanceof Error ? err.message : "战队列表加载失败");
        }
      });
    return () => ctrl.abort();
  }, [initial.team_a, teamsRetry]);

  useEffect(() => {
    if (!teamA || !teamB) return;
    onQueryChange({
      view: "matchup",
      team_a: teamA,
      team_b: teamB,
      ...(map ? { map } : {}),
      ...(lastN !== "10" ? { last_n: lastN } : {}),
      ...(tier ? { tier } : {}),
      ...(eco ? { eco } : {}),
      ...(patch ? { patch } : {}),
    });
  }, [teamA, teamB, map, lastN, tier, eco, patch, onQueryChange]);

  useEffect(() => {
    if (!teamA || !teamB || teamA === teamB) {
      setDataState({ key: reqKey, payload: null });
      setLoading(false);
      setError("");
      return;
    }
    const ctrl = new AbortController();
    setLoading(true);
    setError("");
    api
      .matchup(
        {
          team_a: teamA,
          team_b: teamB,
          map: map || undefined,
          last_n: Number(lastN) || 10,
          tier: tier || undefined,
          eco: eco || undefined,
          patch: patch || undefined,
        },
        ctrl.signal,
      )
      .then(res => {
        if (!ctrl.signal.aborted) setDataState({ key: reqKey, payload: res });
      })
      .catch((err: unknown) => {
        if (!ctrl.signal.aborted) {
          setError(err instanceof Error ? err.message : "赛前对位数据加载失败");
          setDataState({ key: reqKey, payload: null });
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [teamA, teamB, map, lastN, tier, eco, patch, retry, reqKey]);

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

  const mapOptions = useMemo(() => {
    const dynamic = (data?.veto_compare || []).map(r => r.map_name);
    const pool = Array.from(new Set([...dynamic, ...KNOWN_MAPS])).sort();
    return [
      { value: "__all__", label: "全部地图 (BP)" },
      ...pool.map(m => ({ value: m, label: displayMapName(m) })),
    ];
  }, [data]);

  const tagA = teamTag(data?.team_a || teamA);
  const tagB = teamTag(data?.team_b || teamB);

  return (
    <main className="ts-sheet" data-research-title="赛前对位室">
      <header className="ts-ed-head">
        <div>
          <div className="ts-ed-meta">
            <span>HEAD-TO-HEAD PREP · VLR BP + RIB 2D</span>
          </div>
          <div className="ts-ed-title-row">
            <h1>
              <Swords size={18} style={{ display: "inline", marginRight: 8, verticalAlign: "-2px" }} />
              {tagA} <span className="ts-ed-map-sub">vs</span> {tagB}
            </h1>
            {map && <span className="ts-ed-map-sub">· {displayMapName(map)}</span>}
          </div>
        </div>

        <div className="ts-ed-controls">
          <Combobox
            ariaLabel="对阵战队 A"
            value={teamA}
            options={teamOptions}
            placeholder="战队 A"
            searchPlaceholder="筛选战队"
            onValueChange={setTeamA}
            className="w-[168px]"
          />
          <button
            type="button"
            className="ts-iconbtn"
            aria-label="互换双方"
            title="互换双方"
            onClick={() => {
              const a = teamA;
              setTeamA(teamB);
              setTeamB(a);
            }}
          >
            <ArrowLeftRight size={15} />
          </button>
          <Combobox
            ariaLabel="对阵战队 B"
            value={teamB}
            options={teamOptions}
            placeholder="战队 B"
            searchPlaceholder="筛选战队"
            onValueChange={setTeamB}
            className="w-[168px]"
          />
          <Combobox
            ariaLabel="对比地图"
            value={map || "__all__"}
            options={mapOptions}
            searchable={false}
            onValueChange={v => setMap(v === "__all__" ? "" : v)}
            className="w-[144px]"
          />
          <Select value={lastN} onValueChange={setLastN}>
            <SelectTrigger aria-label="样本范围" className="w-[108px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="5">{map ? "近 5 图/系列" : "近 5 系列"}</SelectItem>
              <SelectItem value="10">{map ? "近 10 图/系列" : "近 10 系列"}</SelectItem>
              <SelectItem value="20">{map ? "近 20 图/系列" : "近 20 系列"}</SelectItem>
            </SelectContent>
          </Select>
          <Select value={tier || "all"} onValueChange={v => setTier(v === "all" ? "" : v)}>
            <SelectTrigger aria-label="赛事级别" className="w-[92px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">全级别</SelectItem>
              <SelectItem value="VCT">VCT</SelectItem>
              <SelectItem value="VCL">VCL</SelectItem>
            </SelectContent>
          </Select>
          <Select value={eco || "all"} onValueChange={v => setEco(v === "all" ? "" : v)}>
            <SelectTrigger aria-label="经济筛选" className="w-[106px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">全部经济</SelectItem>
              <SelectItem value="full_vs_full">长枪对决</SelectItem>
              <SelectItem value="pistol">手枪局</SelectItem>
              <SelectItem value="force_thrifty">强起翻盘</SelectItem>
            </SelectContent>
          </Select>
          {patch && (
            <button type="button" className="ts-ghost active" onClick={() => setPatch("")}>
              {patch} ×
            </button>
          )}
        </div>
      </header>

      {error && (
        <div role="alert" className="ts-alert">
          <span className="ts-grow">{error}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(x => x + 1)}>
            <RotateCcw size={13} />
            重试
          </button>
        </div>
      )}

      {teamsError && (
        <div role="alert" className="ts-alert" style={{ marginTop: 12 }}>
          <span className="ts-grow">{teamsError}</span>
          <button type="button" className="ts-ghost" onClick={() => setTeamsRetry(x => x + 1)}>
            <RotateCcw size={13} />
            重试
          </button>
        </div>
      )}

      {teamA && teamA === teamB && (
        <p className="ts-empty">请选择两支不同的战队进行赛前对位分析。</p>
      )}

      {loading && !data && (
        <div style={{ display: "grid", gap: 14, paddingTop: 12 }}>
          <Skeleton className="h-56 w-full" />
          <Skeleton className="h-44 w-full" />
        </div>
      )}

      {data && (
        <div className="ts-mu-body ts-anim-in">
          {/* Block 1: BP & Map Pool Clash Matrix */}
          <section className="ts-mu-section">
            <div className="ts-ed-section-head">
              <h2>地图池 &amp; BP 博弈矩阵</h2>
              <span className="ts-tiny ts-mono">
                {data.scope
                  ? (() => {
                      const bpText =
                        data.scope.veto_applicable === false
                          ? "VCL 暂无 VLR BP 记录（仅 VCT）"
                          : `BP 近 ${data.scope.veto_last_n_series} 系列赛（${data.scope.veto_series_a}/${data.scope.veto_series_b}）`;
                      return data.scope.tactics_last_n_maps != null
                        ? `${bpText} · 攻防近 ${data.scope.tactics_last_n_maps} 图（${data.scope.tactics_maps_a ?? 0}/${data.scope.tactics_maps_b ?? 0}）· 交手全量（${data.scope.h2h_total_maps ?? 0}）`
                        : `${bpText} · 点击任意地图进入该图攻防不对称拆解`;
                    })()
                  : "点击任意地图按钮直接进入该图攻防不对称拆解"}
              </span>
            </div>
            <div className="ts-table-scroll">
              <table className="ts-table ts-mu-veto-table">
                <thead>
                  <tr>
                    <th className="right">{tagA} 首禁/总禁</th>
                    <th className="right">自选</th>
                    <th className="right">{tagA} 胜率</th>
                    <th style={{ textAlign: "center" }}>地图与博弈</th>
                    <th>{tagB} 胜率</th>
                    <th>自选</th>
                    <th>{tagB} 首禁/总禁</th>
                  </tr>
                </thead>
                <tbody>
                  {data.veto_compare.map(row => {
                    const isSelected = map === row.map_name;
                    const aWr = row.team_a?.wr != null ? Math.round(row.team_a.wr * 100) : null;
                    const bWr = row.team_b?.wr != null ? Math.round(row.team_b.wr * 100) : null;
                    return (
                      <tr
                        key={row.map_name}
                        className={`clickable ${isSelected ? "active" : ""}`}
                      >
                        <td className="right ts-mono cell-muted">
                          {row.team_a ? `${row.team_a.first_bans}/${row.team_a.total_bans}` : "—"}
                        </td>
                        <td className="right ts-mono">
                          {row.team_a && row.team_a.picks > 0
                            ? `${row.team_a.pick_wins}-${row.team_a.pick_losses}`
                            : "—"}
                        </td>
                        <td>
                          <div className="ts-mu-bar-cell right">
                            <span className="ts-mono">{aWr != null ? `${aWr}%` : "—"}</span>
                            <span className="track">
                              {aWr != null && <i className="atk" style={{ width: `${aWr}%` }} />}
                            </span>
                          </div>
                        </td>
                        <td style={{ textAlign: "center" }}>
                          <button
                            type="button"
                            className="ts-row-btn ts-mu-map-mid"
                            aria-pressed={isSelected}
                            onClick={() => setMap(cur => (cur === row.map_name ? "" : row.map_name))}
                          >
                            <b>{displayMapName(row.map_name)}</b>
                            {row.shared_permaban && <span className="ts-mu-tag ban">共同首禁</span>}
                            {row.clash_pick && <span className="ts-mu-tag clash">抢图冲突</span>}
                            {row.decider_edge && (
                              <span className="ts-mu-tag edge">
                                决胜优势 {row.decider_edge === "A" ? tagA : tagB}
                                {row.team_a?.deciders != null && row.team_b?.deciders != null
                                  ? ` (${row.team_a.decider_wins}-${row.team_a.decider_losses} vs ${row.team_b.decider_wins}-${row.team_b.decider_losses})`
                                  : ""}
                              </span>
                            )}
                          </button>
                        </td>
                        <td>
                          <div className="ts-mu-bar-cell left">
                            <span className="track">
                              {bWr != null && <i className="def" style={{ width: `${bWr}%` }} />}
                            </span>
                            <span className="ts-mono">{bWr != null ? `${bWr}%` : "—"}</span>
                          </div>
                        </td>
                        <td className="ts-mono">
                          {row.team_b && row.team_b.picks > 0
                            ? `${row.team_b.pick_wins}-${row.team_b.pick_losses}`
                            : "—"}
                        </td>
                        <td className="ts-mono cell-muted">
                          {row.team_b ? `${row.team_b.first_bans}/${row.team_b.total_bans}` : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Block 2: Asymmetric Side-by-Side Breakdown (Map Selected) */}
          {map && data.a_atk_vs_b_def && data.b_atk_vs_a_def && (
            <section className="ts-mu-section">
              <div className="ts-ed-section-head">
                <h2>{displayMapName(map)} · 攻防不对称对撞</h2>
                <span className="ts-tiny">对照进攻方数据与对方防守数据</span>
              </div>
              <div className="ts-mu-asym-grid">
                <AsymmetricCard
                  title={`${tagA} 进攻方 vs ${tagB} 防守方`}
                  atkTag={tagA}
                  defTag={tagB}
                  attack={data.a_atk_vs_b_def.attack}
                  defense={data.a_atk_vs_b_def.defense}
                />
                <AsymmetricCard
                  title={`${tagB} 进攻方 vs ${tagA} 防守方`}
                  atkTag={tagB}
                  defTag={tagA}
                  attack={data.b_atk_vs_a_def.attack}
                  defense={data.b_atk_vs_a_def.defense}
                />
              </div>
            </section>
          )}

          {/* Block 3: Economy & Compositions Comparison */}
          {map && (data.eco_a?.length || data.comps_a?.length) && (
            <section className="ts-mu-section ts-mu-two-col">
              <div className="ts-deep-card">
                <div className="ts-ed-section-head">
                  <h3>经济分层对比</h3>
                  <span className="ts-mono ts-tiny">
                    <b style={{ color: "var(--atk)" }}>{tagA}</b> vs{" "}
                    <b style={{ color: "var(--def)" }}>{tagB}</b>
                  </span>
                </div>
                <div className="ts-mu-asym-rows">
                  {(data.eco_a || [])
                    .map(rowA => {
                      const rowB = (data.eco_b || []).find(r => r.id === rowA.id);
                      const pA = rowA.pct != null ? Math.round(rowA.pct * 100) : 0;
                      const pB = rowB?.pct != null ? Math.round(rowB.pct * 100) : 0;
                      if (!rowA.d && !rowB?.d) return null;
                      return (
                        <div key={rowA.id} className="ts-compare-line">
                          <div className="ts-compare-side">
                            <span className="ts-mono" style={{ textAlign: "right" }}>
                              {rowA.d ? `${pA}%` : "—"}
                            </span>
                            <span className="bar left">
                              <i className="atk" style={{ width: `${pA}%` }} />
                            </span>
                          </div>
                          <span>{rowA.label}</span>
                          <div className="ts-compare-side right-side">
                            <span className="bar right">
                              <i className="def" style={{ width: `${pB}%` }} />
                            </span>
                            <span className="ts-mono" style={{ textAlign: "left" }}>
                              {rowB?.d ? `${pB}%` : "—"}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>

              <div className="ts-deep-card">
                <div className="ts-ed-section-head">
                  <h3>常用阵容对照</h3>
                  <span className="ts-tiny">Top 3</span>
                </div>
                <div className="ts-mu-comp-grid">
                  {[
                    { tag: tagA, list: data.comps_a || [] },
                    { tag: tagB, list: data.comps_b || [] },
                  ].map(col => (
                    <div key={col.tag} className="ts-comp-list">
                      <div className="ts-tiny" style={{ fontWeight: 600 }}>{col.tag}</div>
                      {col.list.slice(0, 3).map(c => (
                        <div key={c.comp} className="ts-comp-row static">
                          <span className="ts-comp-avatars">
                            {c.comp.split(",").filter(Boolean).map(ag => (
                              <AgentAvatar key={ag} agent={ag} size={20} decorative />
                            ))}
                          </span>
                          <span className="ts-grow ts-tiny">{c.archetype}</span>
                          <span className="ts-mono" style={{ fontWeight: 600 }}>
                            {pct(c.wr)}
                          </span>
                        </div>
                      ))}
                      {col.list.length === 0 && <span className="ts-tiny">暂无样本</span>}
                    </div>
                  ))}
                </div>
              </div>
            </section>
          )}

          {/* Block 4: Key Players & Verified H2H History */}
          {map && (data.key_players || data.head_to_head) && (
            <section className="ts-mu-section ts-mu-two-col">
              {data.key_players && (
                <div className="ts-deep-card ts-mu-kp-grid">
                  <KeyPlayersColumn
                    teamName={data.team_a}
                    players={data.key_players.team_a}
                    onOpenRib={pid => onNavigate({ view: "player", source: "rib", player: pid })}
                    onOpenVlr={pid => onNavigate({ view: "player", source: "vlr", vlr_player: String(pid) })}
                  />
                  <KeyPlayersColumn
                    teamName={data.team_b}
                    players={data.key_players.team_b}
                    onOpenRib={pid => onNavigate({ view: "player", source: "rib", player: pid })}
                    onOpenVlr={pid => onNavigate({ view: "player", source: "vlr", vlr_player: String(pid) })}
                  />
                </div>
              )}

              <div className="ts-deep-card">
                <div className="ts-ed-section-head">
                  <h3>历史交手记录（{displayMapName(map)}）</h3>
                  <span className="ts-tiny ts-mono">{data.head_to_head?.length || 0} 场</span>
                </div>
                {!data.head_to_head || data.head_to_head.length === 0 ? (
                  <p className="ts-empty compact">两队在该地图暂无历史交手记录</p>
                ) : (
                  <div>
                    {data.head_to_head.map((h, i) => {
                      const src = h.map_id && h.game_id ? "RIB+VLR" : h.map_id ? "RIB" : "VLR";
                      const aWon = h.score_a > h.score_b;
                      return (
                        <div key={`${h.map_id || h.game_id}-${i}`} className="ts-round-row">
                          <span className="ts-mono ts-tiny" style={{ minWidth: 82 }}>
                            {h.start_date || "—"}
                          </span>
                          <span className="ts-grow ts-mono">
                            <b style={{ color: aWon ? "var(--pos)" : "var(--ink-2)" }}>{tagA}</b>{" "}
                            <b>{h.score_a} : {h.score_b}</b>{" "}
                            <b style={{ color: !aWon ? "var(--pos)" : "var(--ink-2)" }}>{tagB}</b>
                          </span>
                          <span className="ts-chip ts-mono">{src}</span>
                          {h.map_id && (
                            <button
                              type="button"
                              className="ts-ghost ts-btn-xs"
                              onClick={() => onOpenReplay(h.map_id!, 1)}
                            >
                              <Clapperboard size={12} />
                              回放
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </section>
          )}
        </div>
      )}
    </main>
  );
}
