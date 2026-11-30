import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { api, type AnalysisQuery, type AnalysisRound, type StancesPayload } from "../api";
import { TacticalMap, type TacticalDot } from "../components/TacticalMap";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { agentName, mapName } from "../lib/display";
import { indexStances, playerColor, sliceStances, stanceToAnalysis, type SliceSample } from "./stanceModel";
import "./HeatmapExplorer.css";
import { CombatExplorer, MapSize } from "./EventExplorer";

const percent = (n: number, d: number) => d ? `${Math.round(n / d * 100)}%` : "—";

export function HeatmapExplorer({ query, onReview, onOpenReplay, initial = {}, onStateChange, active = true, onSamplesChange }: {
  query: AnalysisQuery | null;
  initial?: Record<string, string>;
  onStateChange?: (q: Record<string, string>) => void;
  active?: boolean;
  onSamplesChange?: (rounds: AnalysisRound[]) => void;
  onReview: (title: string, rounds: AnalysisRound[]) => void;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
}) {
  const [payload, setPayload] = useState<StancesPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [lineupId, setLineupId] = useState(initial.lineup || "");
  const [selected, setSelected] = useState<number[]>([]);
  const [localSide, setLocalSide] = useState(initial.space_side === "def" ? "def" : "atk");
  const [time, setTime] = useState(Math.max(0, initial.t !== undefined && Number.isFinite(Number(initial.t)) ? Number(initial.t) : 15));
  const [playing, setPlaying] = useState(false);
  const [aliveCount, setAliveCount] = useState<number | null>(initial.alive != null && /^[0-5]$/.test(initial.alive) ? Number(initial.alive) : null);
  const [requireAlive, setRequireAlive] = useState(initial.require_alive === "true");
  const [formationId, setFormationId] = useState<string | null>(initial.formation || null);
  const [mode, setMode] = useState<"heat" | "dots">(initial.layer === "dots" ? "dots" : "heat");
  const [radius, setRadius] = useState(Math.min(5, Math.max(1, Number(initial.radius) || 2.4)));
  const [spaceMode, setSpaceMode] = useState(initial.space_mode === "combat" ? "combat" : "stance");
  const [showAll, setShowAll] = useState(false);
  const restored = useRef(false);
  const callbacks = useRef({ onStateChange, onSamplesChange }); callbacks.current = { onStateChange, onSamplesChange };
  const currentSide = query?.side && query.side !== "all" ? query.side : localSide;
  const stanceQuery = useMemo(() => query ? { ...query, side: currentSide } : null, [query, currentSide]);
  const selectionRef = useRef({ lineupId, selected, payload });
  selectionRef.current = { lineupId, selected, payload };

  useEffect(() => {
    if (!stanceQuery) return;
    const controller = new AbortController();
    setLoading(true); setError(""); setPayload(null); setPlaying(false); if (restored.current) setFormationId(null);
    const timer = window.setTimeout(() => {
      api.analysisStances(stanceQuery, controller.signal).then(next => {
        if (controller.signal.aborted) return;
        const previous = selectionRef.current;
        const lineup = next.lineups.find(l => l.id === previous.lineupId) || next.lineups[0];
        setPayload(next); setLineupId(lineup?.id || "");
        const same = lineup?.id === previous.lineupId;
        const wanted = initial.players?.split(",") || [];
        // An explicit empty `players=` is a deliberate selection and must not be
        // replaced by the lineup when another spatial filter causes a reload.
        setSelected(initial.players !== undefined
          ? (lineup?.player_ids || []).filter(id => wanted.includes(next.players[id].player_id))
          : same ? previous.selected.filter(id => lineup.player_ids.includes(id)) : [...(lineup?.player_ids || [])]);
        restored.current = true;
        setTime(t => Math.min(t, next.t_max));
      }).catch(err => { if (!controller.signal.aborted) setError(String(err.message || err)); })
        .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    }, 180);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [stanceQuery, retry]);

  const lineup = payload?.lineups.find(l => l.id === lineupId) || payload?.lineups[0];
  const index = useMemo(() => payload ? indexStances(payload) : null, [payload]);
  const tMax = useMemo(() => Math.max(0, ...(payload?.rounds.filter(r => r.lineup_id === lineup?.id).map(r => r.end_s) || [])), [payload, lineup]);
  const clampedTime = Math.min(time, tMax);
  const deferredTime = useDeferredValue(clampedTime);
  const slice = useMemo(() => payload && index && lineup
    ? sliceStances(payload, index, lineup, selected, deferredTime, aliveCount, requireAlive) : null,
    [payload, index, lineup, selected, deferredTime, aliveCount, requireAlive]);
  const formation = slice?.formations.find(f => f.id === formationId);
  const samples = formation?.samples || slice?.samples || [];
  const representative = formation?.representative;
  const dotsFor = (sample: SliceSample, names = false): TacticalDot[] => sample.slots.map(p => ({
    x: p.x, y: p.y, fill: playerColor(lineup?.player_ids.indexOf(p.player_idx) ?? 0),
    r: names ? 1.5 : .65, opacity: names ? 1 : .68,
    name: names ? payload?.players[p.player_idx]?.name : undefined,
  }));
  const dots = useMemo(() => samples.flatMap(s => dotsFor(s)), [slice, formation, lineup]);
  const representativeDots = useMemo(() => representative ? dotsFor(representative, true) : [], [representative, lineup, payload]);
  const record = representative && payload?.rounds[representative.roundIdx];

  useEffect(() => { if (!active || spaceMode === "combat") setPlaying(false); }, [active, spaceMode]);
  useEffect(() => {
    if (!playing || loading || tMax <= 0) return;
    const id = window.setInterval(() => setTime(t => {
      if (t >= tMax) return t;
      return t + 1;
    }), 500);
    return () => window.clearInterval(id);
  }, [playing, loading, tMax]);
  useEffect(() => { if (time >= tMax) setPlaying(false); }, [time, tMax]);
  const changeTime = (next: number) => { setPlaying(false); setTime(Math.max(0, Math.min(tMax, next))); };
  const resetFormation = () => { setFormationId(null); setShowAll(false); };
  useEffect(() => {
    if (!payload || !lineup || !restored.current) return;
    callbacks.current.onStateChange?.({ space_mode: spaceMode, space_side: localSide, lineup: lineup.id, players: selected.map(id => payload.players[id]?.player_id).filter(Boolean).join(","), alive: aliveCount == null ? "" : String(aliveCount), require_alive: String(requireAlive), t: String(clampedTime), layer: mode, radius: String(radius), formation: formationId || "" });
  }, [payload, lineup, selected, aliveCount, requireAlive, clampedTime, mode, radius, formationId, localSide, spaceMode]);
  useEffect(() => { if (payload && slice && spaceMode === "stance") callbacks.current.onSamplesChange?.(samples.map(s => stanceToAnalysis(payload.rounds[s.roundIdx], payload.geometry.map_name))); }, [payload, slice, formation, spaceMode]);
  useEffect(() => { if (slice && deferredTime === clampedTime && formationId && !slice.formations.some(f => f.id === formationId)) setFormationId(null); }, [slice, formationId, deferredTime, clampedTime]);
  const review = () => {
    if (!payload) return;
    onReview(`${currentSide === "atk" ? "进攻" : "防守"} ${deferredTime}s · ${formation?.label || "全部站位"}`,
      samples.map(s => stanceToAnalysis(payload.rounds[s.roundIdx], payload.geometry.map_name)));
  };

  return <section className="heatmap-explorer" aria-labelledby="heatmap-title">
    <div className="hm-heading">
      <div>
        <h2 id="heatmap-title">{spaceMode === "stance" ? "站位观察" : "交火观察"} <span className="hm-badge">{spaceMode === "stance" ? "仅统计存活选手" : "我方对敌击杀"}</span></h2>
        <p>{spaceMode === "stance" ? "沿时间观察站位，筛选残局人数，回到具体回合验证。" : "按选手与时间范围观察交火，回到击杀发生的那一刻。"}</p>
      </div>
      <div className="hm-heading-actions">
        <div className="hm-segment" aria-label="空间观察模式">{(["stance","combat"] as const).map(value => <button key={value} type="button" aria-pressed={spaceMode === value} onClick={() => setSpaceMode(value)}>{value === "stance" ? "站位" : "交火"}</button>)}</div>
        <div className="hm-segment" aria-label="热力图攻防">
          {(["atk", "def"] as const).map(value => <button type="button" key={value} aria-pressed={currentSide === value}
            disabled={Boolean(query?.side && query.side !== "all" && query.side !== value)}
            onClick={() => { setLocalSide(value); resetFormation(); }}>{value === "atk" ? "进攻" : "防守"}</button>)}
        </div>
      </div>
    </div>

    {error ? <div className="hm-empty" role="alert"><strong>热力图暂时未能加载</strong><p>{error}</p><button type="button" onClick={() => setRetry(v => v + 1)}>重新加载</button></div>
      : loading || !query ? <div className="hm-loading" role="status"><div className="hm-loading-map"/><div><strong>正在准备站位样本</strong><p>首次读取比赛需要一些时间，切换时间点无需重新请求。</p></div></div>
      : !payload || !lineup ? <div className="hm-empty"><strong>当前筛选没有可用的站位回合</strong><p>可扩大比赛范围，或切换攻防。</p></div>
      : <>
        <div className="hm-filters">
          <div className="hm-lineup-row">
            <div className="hm-lineup">
              <span className="hm-field-label">比赛阵容</span>
              <Select
                value={lineup.id}
                onValueChange={nextId => {
                  const next = payload.lineups.find(l => l.id === nextId);
                  if (!next) return;
                  setLineupId(next.id); setSelected([...next.player_ids]); setAliveCount(null); resetFormation();
                }}
              >
                <SelectTrigger aria-label="比赛阵容">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {payload.lineups.map((l, i) => (
                    <SelectItem key={l.id} value={l.id}>
                      阵容 {i + 1} · {l.n_maps} 张地图 / {l.n_rounds} 回合 · {l.player_ids.map(id => payload.players[id].name).join(" / ")}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="hm-selection-header"><span>观察选手 <strong>{selected.length} / {lineup.player_ids.length}</strong></span>
              <button type="button" className="hm-text-button" onClick={() => { setSelected([...lineup.player_ids]); resetFormation(); }}>全选</button>
              <button type="button" className="hm-text-button" onClick={() => { setSelected([]); resetFormation(); }}>清空</button></div>
          </div>
          <div className="hm-players">{lineup.player_ids.map((id, slot) => <button type="button" key={id}
            className={`hm-player ${selected.includes(id) ? "is-selected" : ""}`} aria-pressed={selected.includes(id)}
            onClick={() => { setSelected(cur => lineup.player_ids.filter(pid => pid === id ? !cur.includes(pid) : cur.includes(pid))); resetFormation(); }}>
            <i style={{ background: playerColor(slot) }}/><span><strong>{payload.players[id].name}</strong><small>{agentName(payload.players[id].agent)}</small></span>
            <span hidden={spaceMode === "combat"} className="hm-survival">{percent(slice?.playerSurvival.get(id) || 0, (slice?.ongoing || 0) - (slice?.unknown || 0))}<small>该秒存活率</small></span>
          </button>)}</div>
          <div hidden={spaceMode === "combat"} className="hm-life-filters">
            <span>战队存活人数</span><div className="hm-counts" aria-label="战队存活人数筛选">
              <button type="button" aria-pressed={aliveCount === null} onClick={() => { setAliveCount(null); resetFormation(); }}>不限</button>
              {Array.from({ length: lineup.player_ids.length + 1 }, (_, i) => lineup.player_ids.length - i).map(n =>
                <button type="button" key={n} aria-pressed={aliveCount === n} onClick={() => { setAliveCount(n); resetFormation(); }}>{n} 人 <small>{slice?.aliveCounts[n] || 0}</small></button>)}
            </div>
            <label className="hm-checkbox"><input type="checkbox" checked={requireAlive} onChange={e => { setRequireAlive(e.target.checked); resetFormation(); }}/>所选选手必须全部存活</label>
          </div>
        </div>

        {spaceMode === "combat" && <CombatExplorer query={stanceQuery} lineup={lineup.id} players={selected.map(id=>payload.players[id].player_id)} initial={initial} onStateChange={q=>callbacks.current.onStateChange?.(q)} onOpenReplay={onOpenReplay} active={active}/>}
        <div className="hm-workspace" hidden={spaceMode !== "stance"}>
          <div className="hm-main">
            <div className="hm-map-toolbar"><div><strong>{mapName(payload.geometry.map_name)}</strong><span>{formation ? "已筛选站位" : "全部符合条件的回合"}</span></div>
              <div className="hm-segment" aria-label="地图显示方式">{(["heat", "dots"] as const).map(value => <button type="button" key={value} aria-pressed={mode === value} onClick={() => setMode(value)}>{value === "heat" ? "密度" : "选手散点"}</button>)}</div>
            </div>
            <MapSize><div className="hm-canvas-wrap" aria-busy={deferredTime !== clampedTime}>
              <TacticalMap geometry={payload.geometry} points={dots} mode={mode} radius={radius} showSites />
              <div className="hm-time-stamp"><strong>{deferredTime.toString().padStart(2, "0")}</strong><span>秒 · 行动开始后</span></div>
              {!dots.length && <div className="hm-map-empty">{!selected.length ? "选择至少一名选手" : samples.length ? "所选选手在这些回合中均已阵亡" : "当前条件没有可绘制的存活站位"}</div>}
            </div>
            </MapSize><div className="hm-map-legend">{mode === "heat" ? <><span>相对密度</span><span>低</span><i className="hm-gradient"/><span>高</span><label>平滑<input aria-label="热力图平滑半径" type="range" min="1" max="5" step=".2" value={radius} onChange={e => setRadius(Number(e.target.value))}/></label></> : <span>颜色对应上方选手；每个点是一回合该秒的存活位置。</span>}</div>
            <div className="hm-timeline">
              <div className="hm-time-controls"><button type="button" className="hm-play" aria-label={playing ? "暂停时间播放" : "播放时间切片"} disabled={!tMax} onClick={() => { if (time >= tMax) setTime(0); setPlaying(!playing); }}>{playing ? "Ⅱ" : "▶"}</button>
                <button type="button" aria-label="前一秒" disabled={clampedTime <= 0} onClick={() => changeTime(clampedTime - 1)}>−1s</button>
                <output>{clampedTime}s</output><button type="button" aria-label="后一秒" disabled={clampedTime >= tMax} onClick={() => changeTime(clampedTime + 1)}>+1s</button>
                <span>行动时间</span><div className="hm-presets">{[0, 15, 30, 60, 90].filter(t => t <= tMax).map(t => <button type="button" key={t} aria-pressed={clampedTime === t} onClick={() => changeTime(t)}>{t === 0 ? "开局" : `${t}s`}</button>)}</div>
              </div>
              <input aria-label="行动后秒数" type="range" min="0" max={tMax} step="1" value={clampedTime} onChange={e => changeTime(Number(e.target.value))}/>
              <div className="hm-time-ticks"><span>0s</span><span>拖动查看每秒站位 · 空格可切换播放按钮</span><span>{tMax}s</span></div>
            </div>
            <div className="hm-sample-summary"><div><strong>{samples.length}</strong><span>当前回合</span></div><div><strong>{dots.length}</strong><span>存活位置</span></div><div><strong>{slice?.ended || 0}</strong><span>该秒前已结束</span></div>
              <button type="button" disabled={!samples.length} onClick={review}>查看来源回合 ↗</button></div>
            <p className="hm-footnote">{payload.note} 密度颜色按当前画面归一化；跨筛选请结合回合数比较。{Boolean((slice?.missing || 0) + (slice?.unknown || 0)) && ` 已排除 ${slice?.missing || 0} 个位置不完整、${slice?.unknown || 0} 个存活状态不完整的回合。`}</p>
          </div>

          <aside className="hm-formations">
            <div className="hm-aside-heading"><div><h3>站位分布</h3><p>按所选选手的存活位置归类</p></div><span className="hm-badge">方位推断</span></div>
            <button type="button" className={`hm-all ${!formation ? "is-active" : ""}`} aria-pressed={!formation} onClick={() => setFormationId(null)}><span>全部站位</span><strong>{slice?.samples.length || 0} 回合</strong></button>
            <div className="hm-formation-list">{(showAll ? slice?.formations : slice?.formations.slice(0, 6))?.map((f, i) => <button type="button" key={f.id}
              className={`hm-formation ${formation?.id === f.id ? "is-active" : ""}`} aria-pressed={formation?.id === f.id}
              onClick={() => setFormationId(current => current === f.id ? null : f.id)}>
              <span className="hm-rank">{String(i + 1).padStart(2, "0")}</span><span className="hm-formation-copy"><strong>{f.label}</strong>
                <small>{f.dead ? `所选 ${selected.length} 人中 ${f.dead} 人阵亡` : `所选 ${selected.length} 人全部存活`}</small>
                <i className="hm-share-bar"><i style={{ width: percent(f.samples.length, slice?.samples.length || 0) }}/></i></span>
              <span className="hm-share"><strong>{percent(f.samples.length, slice?.samples.length || 0)}</strong><small>{f.samples.length} 回合</small></span>
            </button>)}</div>
            {!slice?.formations.length && <div className="hm-empty"><strong>没有匹配的站位</strong><p>{!selected.length ? "先选择要观察的选手。" : "试试更早的时间，或放宽存活人数限制。"}</p></div>}
            {(slice?.formations.length || 0) > 6 && <button type="button" className="hm-text-button hm-show-all" onClick={() => setShowAll(!showAll)}>{showAll ? "收起" : `查看全部 ${slice?.formations.length} 种分布`}</button>}
            {record ? <div className="hm-representative"><div className="hm-aside-heading"><h3>代表回合 · R{record.round_num}</h3><span>{record.won ? "获胜" : "丢局"}</span></div>
              <TacticalMap geometry={payload.geometry} points={representativeDots} mode="dots" showSites />
              <p>{record.start_date} · vs {record.opponent}</p><button type="button" onClick={() => onOpenReplay(record.map_id, record.round_num)}>打开这个回合 ↗</button>
            </div> : <div className="hm-representative-hint"><span>◎</span><strong>从分布回到比赛</strong><p>点击一种站位，查看实际代表回合和其中的存活选手。</p></div>}
          </aside>
        </div>
      </>}
  </section>;
}
