import { EnrichmentPanel } from "./EnrichmentPanel";
import { agentName, mapName } from "../lib/display";
import "./RoundReplay.css";
import { getEnrichment, type EnrichmentPayload } from "../lib/enrichment";
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, LineChart as LineChartIcon, Zap } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { EmptyState } from "@/components/EmptyState";
import { Field } from "@/components/Field";
import { Panel, PanelHead } from "@/components/Panel";
import { Segmented, SegItem } from "@/components/Segmented";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn } from "@/lib/utils";
import {
  api,
  type CurvePoint,
  type EventRow,
  type KeyEvent,
  type MapDetail,
  type ModelInfo,
  type RoundCurve,
  type RoundSummary,
  type SeriesDetail,
  type SeriesRow,
} from "../api";

export type ReplayDeepLink = { mapId: string; roundNum: number };
const EnrichmentReferences = lazy(() => import('./EnrichmentReferences').then(module => ({ default: module.EnrichmentReferences })));

const TYPE_LABEL: Record<string, string> = {
  kill: "击杀",
  plant: "安包",
  defuse: "拆包（防守胜）",
  explode: "爆炸（进攻胜）",
};

const WIN_TYPE: Record<string, string> = {
  opponentEliminated: "歼灭",
  bombExploded: "爆炸（进攻胜）",
  bombDefused: "拆包（防守胜）",
  timeExpired: "超时",
};

function terminalDot(props: {
  cx?: number;
  cy?: number;
  payload?: CurvePoint & { p?: number };
}) {
  const { cx, cy, payload } = props;
  if (!payload?.is_terminal || cx == null || cy == null) return <g />;
  return (
    <circle
      cx={cx}
      cy={cy}
      r={5}
      fill="var(--warn)"
      stroke="var(--bg-0)"
      strokeWidth={1.5}
    />
  );
}

const VLR_TIER_ORDER = ["VCT", "VCL", "T3", "GC", "CG", "Off"];
const VLR_TIER_SET = new Set(VLR_TIER_ORDER);

function eventTier(ev: EventRow): string {
  return ev.tier || "T3";
}

function playerLabel(p: KeyEvent["actor"] | null) {
  if (!p) return "—";
  const name = p.name || p.id || "?";
  return p.agent ? `${name}（${agentName(p.agent)}）` : name;
}

function eventDeltaAtk(points: CurvePoint[], tMs: number): number | null {
  let before: CurvePoint | undefined;
  let after: CurvePoint | undefined;
  for (const pt of points) {
    if (pt.t_ms < tMs) before = pt;
    else {
      after = pt;
      break;
    }
  }
  if (before == null || after == null) return null;
  return after.p_atk - before.p_atk;
}

function fmtPp(delta: number | null): string {
  if (delta == null || Number.isNaN(delta)) return "—";
  const pp = delta * 100;
  const sign = pp > 0 ? "+" : "";
  return `${sign}${pp.toFixed(1)}pp`;
}

function wpaClass(delta: number | null): string {
  if (delta == null || Number.isNaN(delta) || delta === 0) return "";
  return delta > 0 ? "text-good" : "text-bad";
}

export function RoundReplay({
  deepLink,
  initial = {},
  onDeepLinkConsumed,
  onQueryChange,
}: {
  deepLink: ReplayDeepLink | null;
  initial?: Record<string, string>;
  onDeepLinkConsumed: () => void;
  onQueryChange: (q: Record<string, string>) => void;
}) {
  const boot = useRef(initial).current;
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState<string>(boot.model || "");
  const [events, setEvents] = useState<EventRow[]>([]);
  const [tierId, setTierId] = useState<string>(boot.tier || "all");
  const [eventId, setEventId] = useState<number | "">(boot.event ? Number(boot.event) : "");
  const [seriesList, setSeriesList] = useState<SeriesRow[]>([]);
  const [seriesId, setSeriesId] = useState<string>("");
  const [series, setSeries] = useState<SeriesDetail | null>(null);
  const [mapId, setMapId] = useState<string>("");
  const [map, setMap] = useState<MapDetail | null>(null);
  const [roundNum, setRoundNum] = useState<number | null>(null);
  const [curve, setCurve] = useState<RoundCurve | null>(null);
  const [enrichment, setEnrichment] = useState<EnrichmentPayload | null>(null);
  const [enrichmentError, setEnrichmentError] = useState("");
  const [enrichmentLoading, setEnrichmentLoading] = useState(false);
  const [enrichmentRefresh, setEnrichmentRefresh] = useState(0);
  const [referenceOnly, setReferenceOnly] = useState(boot.enrichment_reference === '1');
  const [keyEvents, setKeyEvents] = useState<KeyEvent[]>([]);
  const [selectedT, setSelectedT] = useState<number | null>(boot.event_t != null ? Number(boot.event_t) : null);
  const [omenSelection, setOmenSelection] = useState({map: boot.map || '', round: boot.round || '', id: boot.omen_smoke || ''});
  const [locationSelection, setLocationSelection] = useState({map: boot.map || '', round: boot.round || '', id: boot.omen_location || ''});
  const [smokeSelection, setSmokeSelection] = useState({map:boot.map||'',round:boot.round||'',id:boot.smoke_location||'',cast:boot.smoke_cast||''});
  const [sideView, setSideView] = useState<"atk" | "def">(boot.perspective === "def" ? "def" : "atk");
  const [error, setError] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [sourceMtime, setSourceMtime] = useState<string | null>(null);
  const [userPickedModel, setUserPickedModel] = useState(Boolean(boot.model));
  const skipEventReset = useRef(false);
  const skipSeriesReset = useRef(false);

  useEffect(() => {
    Promise.all([api.models().catch(() => null), api.events()])
      .then(([m, ev]) => {
        if (m) { setModels(m.models);
          setModelId(m.models.some(row => row.id === boot.model) ? boot.model : m.default || m.models[0]?.id || "");
          setSourceMtime(m.source_mtime); }
        setEvents(ev);
        if (!deepLink && !boot.event && ev[0]) setEventId(ev[0].event_id);
      })
      .catch((err: Error) => setError(err.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      Promise.all([api.models().catch(() => null), api.events()])
        .then(([m, ev]) => {
          setEvents(ev);
          if (!m) return;
          setModels(m.models);
          const ids = new Set(m.models.map((row) => row.id));
          setModelId((current) => {
            if (current && ids.has(current) && userPickedModel) return current;
            if (m.default && ids.has(m.default)) return m.default;
            return m.models[0]?.id || current;
          });
          setSourceMtime((prev) => (prev === m.source_mtime ? prev : m.source_mtime));
        })
        .catch(() => undefined);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [userPickedModel]);

  useEffect(() => {
    if (!deepLink) return;
    let cancelled = false;
    api
      .map(deepLink.mapId)
      .then((detail) => {
        if (cancelled) return;
        skipEventReset.current = true;
        skipSeriesReset.current = true;
        const ev = detail.event_id;
        if (ev != null) setEventId(ev);
        setSeriesId(String(detail.series_id));
        setMapId(detail.map_id);
        setMap(detail);
        const found = detail.rounds.find((r) => r.round_num === deepLink.roundNum);
        setRoundNum(found?.round_num ?? null);
        if (!found) setError("该来源回合已不可用，请返回来源或选择其他回合。");
        onDeepLinkConsumed();
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [deepLink?.mapId, deepLink?.roundNum]);

  const presentTiers = useMemo(() => {
    const have = new Map<string, string>();
    for (const ev of events) {
      const id = eventTier(ev);
      have.set(id, ev.tier_label || id);
    }
    const ordered = VLR_TIER_ORDER.filter((id) => have.has(id)).map((id) => ({
      id,
      label: have.get(id) || id,
    }));
    for (const [id, label] of have) {
      if (!VLR_TIER_SET.has(id)) {
        ordered.push({ id, label });
      }
    }
    return ordered;
  }, [events]);

  const filteredEvents = useMemo(() => {
    if (tierId === "all") return events;
    return events.filter((ev) => eventTier(ev) === tierId);
  }, [events, tierId]);

  useEffect(() => {
    if (!events.length) return;
    if (!filteredEvents.length) {
      if (eventId !== "") setEventId("");
      return;
    }
    if (eventId !== "" && !filteredEvents.some((ev) => ev.event_id === eventId)) {
      setEventId(filteredEvents[0].event_id);
    }
  }, [filteredEvents, eventId, events.length]);

  useEffect(() => {
    if (eventId === "") return;
    const controller = new AbortController();
    const preserve = skipEventReset.current; skipEventReset.current = false;
    if (!preserve) { setSeriesList([]); setSeriesId(""); setSeries(null); setMapId(""); setMap(null); setRoundNum(null); setCurve(null); setKeyEvents([]); }
    api.series(eventId, controller.signal).then(rows => {
      if (controller.signal.aborted) return;
      setSeriesList(rows);
      if (!preserve && rows[0]) setSeriesId(String(eventId) === boot.event && rows.some(r => String(r.series_id) === boot.series) ? boot.series : String(rows[0].series_id));
    }).catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [eventId]);

  useEffect(() => {
    if (!seriesId) return;
    const controller = new AbortController();
    const preserve = skipSeriesReset.current; skipSeriesReset.current = false;
    if (!preserve) { setMapId(""); setMap(null); setRoundNum(null); setCurve(null); setKeyEvents([]); }
    api.seriesDetail(seriesId, controller.signal).then(detail => {
      if (controller.signal.aborted) return;
      setSeries(detail);
      if (!preserve && detail.maps[0]) setMapId(detail.maps.some(r => r.map_id === boot.map) ? boot.map : detail.maps[0].map_id);
    }).catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [seriesId]);

  useEffect(() => {
    if (!mapId) return;
    if (map?.map_id === mapId && map.rounds.length) {
      if (roundNum == null && !deepLink && map.rounds[0]) setRoundNum(map.rounds[0].round_num);
      return;
    }
    const controller = new AbortController();
    setRoundNum(null); setCurve(null); setKeyEvents([]);
    api.map(mapId, controller.signal).then(detail => {
      if (controller.signal.aborted) return;
      setMap(detail);
      const desired = mapId === boot.map ? detail.rounds.find(r => r.round_num === Number(boot.round)) : null;
      setRoundNum(desired?.round_num ?? detail.rounds[0]?.round_num ?? null);
    }).catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [mapId]);

  useEffect(() => {
    setEnrichment(null); setEnrichmentError("");
    if (!mapId || roundNum == null || referenceOnly) { setEnrichmentLoading(false); return; }
    const controller = new AbortController();
    setEnrichmentLoading(true);
    getEnrichment(mapId, roundNum, controller.signal).then(value => {
      if (controller.signal.aborted) return;
      setEnrichment(value);
      setSelectedT(t => t == null ? 0 : Math.min(Math.max(Math.min(0, ...value.ultimate_timeline.map(r => r.start_ms / 1000)), t), value.action_end_ms / 1000));
    }).catch(err => { if (!controller.signal.aborted) setEnrichmentError(err.message); })
      .finally(() => { if (!controller.signal.aborted) setEnrichmentLoading(false); });
    return () => controller.abort();
  }, [mapId, roundNum, enrichmentRefresh, referenceOnly]);

  useEffect(() => {
    setKeyEvents([]);
    if (!mapId || roundNum == null) return;
    let cancelled = false;
    api.eventsForRound(mapId, roundNum).then(ev => { if (!cancelled) setKeyEvents(ev.events); })
      .catch(err => { if (!cancelled) setError(err.message); });
    return () => { cancelled = true; };
  }, [mapId, roundNum]);

  useEffect(() => {
    setCurve(null); setError(""); setLoading(false);
    if (!mapId || roundNum == null || !modelId) return;
    let cancelled = false;
    setLoading(true);
    api.curve(mapId, roundNum, modelId).then(c => { if (!cancelled) setCurve(c); })
      .catch(err => { if (!cancelled) setError(err.message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [mapId, roundNum, modelId, sourceMtime]);

  useEffect(() => {
    const q: Record<string, string> = { view: "replay" };
    if (tierId !== "all") q.tier = tierId;
    if (eventId !== "") q.event = String(eventId);
    if (seriesId) q.series = seriesId;
    if (mapId) q.map = mapId;
    if (roundNum != null) q.round = String(roundNum);
    if (modelId) q.model = modelId;
    q.perspective = sideView;
    if (selectedT != null) q.event_t = String(selectedT);
    if ((!mapId || mapId === boot.map) && (roundNum == null || String(roundNum) === boot.round)) {
      for (const key of ['enrichment_review', 'enrichment_reference', 'utility', 'skill', 'smoke_position']) if (boot[key]) q[key] = boot[key];
    }
    if (omenSelection.id && omenSelection.map === mapId && omenSelection.round === String(roundNum)) q.omen_smoke = omenSelection.id;
    if (locationSelection.id && locationSelection.map === mapId && locationSelection.round === String(roundNum)) q.omen_location = locationSelection.id;
    if (smokeSelection.map===mapId && smokeSelection.round===String(roundNum)) {
      if(smokeSelection.id) q.smoke_location=smokeSelection.id;
      if(smokeSelection.cast) q.smoke_cast=smokeSelection.cast;
    }
    if (referenceOnly) q.enrichment_reference = '1'; else delete q.enrichment_reference;
    onQueryChange(q);
  }, [tierId, eventId, seriesId, mapId, roundNum, modelId, sideView, selectedT, referenceOnly, omenSelection, locationSelection, smokeSelection, onQueryChange]);

  const currentRound: RoundSummary | undefined = useMemo(
    () => map?.rounds.find((r) => r.round_num === roundNum),
    [map, roundNum],
  );

  const chartData = useMemo(() => {
    const src = curve?.points ?? [];
    return src.map((pt) => ({
      ...pt,
      p: sideView === "atk" ? pt.p_atk : 1 - pt.p_atk,
    }));
  }, [curve, sideView]);

  const terminalT = curve?.terminal_t ?? curve?.points.find((p) => p.is_terminal)?.t_ms ?? null;

  const overlayEvents = useMemo(() => {
    if (terminalT == null) return keyEvents;
    return keyEvents.filter((ev) => ev.t_ms <= terminalT + 1);
  }, [keyEvents, terminalT]);

  const eventsWithDelta = useMemo(() => {
    const points = curve?.points ?? [];
    return overlayEvents.map((ev) => {
      const dAtk = eventDeltaAtk(points, ev.t_ms);
      const dwp = dAtk == null ? null : sideView === "atk" ? dAtk : -dAtk;
      return { ...ev, dwp };
    });
  }, [overlayEvents, curve, sideView]);

  const terminalActionS = useMemo(() => {
    const snap = chartData.find((pt) => pt.is_terminal);
    return snap?.action_s ?? null;
  }, [chartData]);

  const pLabel = sideView === "atk" ? "进攻方胜率" : "防守方胜率";
  const currentEnrichment = enrichment?.map_id === mapId && enrichment.round_num === roundNum ? enrichment : null;
  const roundEndS = currentEnrichment ? currentEnrichment.action_end_ms / 1000 : terminalActionS ?? chartData.at(-1)?.action_s ?? 0;

  return (
    <main className="fw-replay" data-research-title={series?.match_name ? `${series.match_name} · ${map ? mapName(map.map_name) : "回合复盘"}` : "回合复盘"} data-research-summary={`第 ${roundNum} 回合`}>
      <header className="fw-page-header flex items-end justify-between gap-5 max-md:flex-col max-md:items-start">
        <div>
          <h1 className="mt-2 text-[27px] font-semibold tracking-[-0.01em]">回合复盘</h1>
          <p className="mt-1.5 max-w-[640px] text-[14px] leading-relaxed text-text-1">
            选择比赛和回合，联动查看胜率、关键事件与二维站位。
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-2.5 pb-1">
          <Segmented label="胜率视角">
            <SegItem tone="atk" active={sideView === "atk"} onClick={() => setSideView("atk")}>
              进攻
            </SegItem>
            <SegItem tone="def" active={sideView === "def"} onClick={() => setSideView("def")}>
              防守
            </SegItem>
          </Segmented>
        </div>
      </header>

      <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="赛事级别">
        <button
          type="button"
          onClick={() => setTierId("all")}
          aria-pressed={tierId === "all"}
          className={cn(
            "cursor-pointer rounded-full border border-line bg-bg-1 px-3.5 py-1.5 text-[12px] font-medium text-text-1 transition-all duration-150 hover:border-line-2 hover:text-text-0",
            tierId === "all" && "border-brand-line bg-brand-soft text-brand-2",
          )}
        >
          全部
        </button>
        {presentTiers.map((tier) => (
          <button
            key={tier.id}
            type="button"
            onClick={() => setTierId(tier.id)}
            aria-pressed={tierId === tier.id}
            className={cn(
              "cursor-pointer rounded-full border border-line bg-bg-1 px-3.5 py-1.5 text-[12px] font-medium text-text-1 transition-all duration-150 hover:border-line-2 hover:text-text-0",
              tierId === tier.id && "border-brand-line bg-brand-soft text-brand-2",
            )}
          >
            {tier.label}
          </button>
        ))}
      </div>

      <section aria-label="选场" className="mb-4 rounded-lg border border-line bg-bg-1 px-4 py-3.5">
        <div className="grid grid-cols-[1.6fr_1.6fr_0.9fr] gap-3 max-lg:grid-cols-2 max-sm:grid-cols-1">
          <Field label="赛事">
            <Select
              value={eventId === "" ? "" : String(eventId)}
              onValueChange={(v) => setEventId(v ? Number(v) : "")}
            >
              <SelectTrigger><SelectValue placeholder="选择赛事" /></SelectTrigger>
              <SelectContent>
                {tierId === "all"
                  ? presentTiers.map((tier) => (
                      <SelectGroup key={tier.id}>
                        <SelectLabel>{tier.label}</SelectLabel>
                        {events
                          .filter((ev) => eventTier(ev) === tier.id)
                          .map((ev) => (
                            <SelectItem key={ev.event_id} value={String(ev.event_id)}>
                              {ev.event_name}
                            </SelectItem>
                          ))}
                      </SelectGroup>
                    ))
                  : filteredEvents.map((ev) => (
                      <SelectItem key={ev.event_id} value={String(ev.event_id)}>
                        {ev.event_name}
                      </SelectItem>
                    ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="比赛">
            <Select value={seriesId} onValueChange={setSeriesId}>
              <SelectTrigger><SelectValue placeholder="选择比赛" /></SelectTrigger>
              <SelectContent>
                {seriesList.map((s) => (
                  <SelectItem key={String(s.series_id)} value={String(s.series_id)}>
                    {s.start_date} · {s.match_name} ({s.stage})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="地图">
            <Select value={mapId} onValueChange={setMapId}>
              <SelectTrigger><SelectValue placeholder="选择地图" /></SelectTrigger>
              <SelectContent>
                {(series?.maps || []).map((m) => (
                  <SelectItem key={m.map_id} value={m.map_id}>
                    地图 {m.map_number} · {mapName(m.map_name)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>

        </div>
      </section>

      <details className="replay-settings">
        <summary>分析设置<span>{models.find(model => model.id === modelId)?.name || '胜率模型'}</span></summary>
        <div className="replay-settings-content">
          <Field label="胜率模型">
            <Select
              value={modelId}
              onValueChange={(v) => {
                setUserPickedModel(true);
                setModelId(v);
              }}
            >
              <SelectTrigger><SelectValue placeholder="选择模型" /></SelectTrigger>
              <SelectContent>
                {models.map((m) => (
                  <SelectItem key={m.id} value={m.id}>
                    {m.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <p>用于比较模型估计。切换模型后，胜率曲线和事件前后的变化会同步更新。</p>
        </div>
      </details>

      {map && currentRound && (
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[14px] text-text-1">
          <strong className="text-text-0">{map.match_name} · {mapName(map.map_name)}</strong>
          <span>
            第 {currentRound.round_num} 回合 · {currentRound.attacker_name} 进攻 vs {currentRound.defender_name}
          </span>
          <Badge variant={currentRound.win_type === "bombDefused" ? "defuse" : currentRound.win_type === "bombExploded" ? "explode" : "kill"}>
            {currentRound.winner_name} · {WIN_TYPE[currentRound.win_type] || currentRound.win_type}
          </Badge>
        </div>
      )}

      {(map?.rounds.length ?? 0) > 0 && (
        <div aria-label="选择回合" className="mb-4 flex flex-wrap gap-1.5 rounded-lg border border-line bg-bg-1 px-3.5 py-3">
          {(map?.rounds || []).map((r) => (
            <button
              key={r.round_num}
              onClick={() => setRoundNum(r.round_num)}
              aria-pressed={roundNum === r.round_num}
              aria-label={`第 ${r.round_num} 回合，${r.winner_name} 获胜`}
              className={cn(
                "relative h-[36px] min-w-[40px] max-sm:h-[44px] max-sm:min-w-[44px] cursor-pointer rounded-sm border border-line bg-bg-0 px-1 font-display text-[12px] font-semibold tracking-[0.04em] text-text-1 transition-all duration-150 hover:border-line-2 hover:text-text-0",
                r.y
                  ? "after:absolute after:inset-x-1.5 after:bottom-0.5 after:h-0.5 after:rounded-sm after:bg-atk"
                  : "after:absolute after:inset-x-1.5 after:bottom-0.5 after:h-0.5 after:rounded-sm after:bg-def",
                roundNum === r.round_num && "border-brand bg-brand text-white after:bg-white/85",
              )}
            >
              R{r.round_num}
            </button>
          ))}
        </div>
      )}

      {error && (
        <div role="alert" className="mb-3.5 flex items-center gap-2.5 rounded-md border border-atk/40 border-l-[3px] bg-atk/7 px-3.5 py-2.5 text-[14px] text-bad">
          <AlertTriangle className="size-[15px] shrink-0" aria-hidden="true" />
          {error}
        </div>
      )}

      <div className="fw-replay-console"><Panel variant="plain" className="mb-4">
        <PanelHead
          title={
            <>
              {pLabel}
              {loading ? <span className="text-text-2"> · 加载中</span> : ""}
            </>
          }
          sub="点击曲线或拖动时间游标，查看同一时刻的站位与事件。"
          icon={<LineChartIcon aria-hidden="true" />}
        />
        {chartData.length === 0 ? (
          <EmptyState
            icon={<LineChartIcon aria-hidden="true" />}
            title={mapId && roundNum != null ? (loading ? "正在加载胜率曲线" : "胜率曲线暂不可用") : "选择一场地图回合后显示曲线"}
            hint={mapId && roundNum != null ? "可继续查看关键事件和二维站位；有视频补充的回合也可浏览证据。" : "从上方依次选择赛事、比赛、地图与回合。"}
          />
        ) : (
          <ResponsiveContainer width="100%" height={320}>
            <LineChart data={chartData} onClick={state => { if (state?.activeLabel != null && Number.isFinite(Number(state.activeLabel))) setSelectedT(Number(state.activeLabel)); }} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
              <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="action_s"
                type="number"
                tickFormatter={(v: number) => `${v.toFixed(0)}s`}
                stroke="var(--chart-axis)"
                tickLine={false}
              />
              <YAxis domain={[0, 1]} stroke="var(--chart-axis)" tickFormatter={(v: number) => v.toFixed(1)} tickLine={false} axisLine={false} />
              <Tooltip
                formatter={(value: number) => [value.toFixed(3), pLabel]}
                labelFormatter={(label: number) => `${Number(label).toFixed(1)}s`}
                contentStyle={{
                  background: "var(--chart-tooltip)", color: "var(--chart-tooltip-text)",
                  border: "1px solid var(--line-2)",
                  borderRadius: 6,
                  fontSize: 12,
                }}
              />
              <ReferenceLine y={0.5} stroke="var(--chart-axis)" strokeDasharray="4 4" />
              {selectedT != null && <ReferenceLine x={selectedT} stroke="var(--chart-cursor)" />}
              {terminalActionS != null && (
                <ReferenceLine x={terminalActionS} stroke="var(--warn)" strokeDasharray="3 3" strokeOpacity={0.7} />
              )}
              {overlayEvents.map((ev, i) => (
                <ReferenceLine
                  key={`${ev.t_ms}-${i}`}
                  x={ev.action_s}
                  stroke={ev.type === "kill" ? "var(--atk)" : ev.type === "plant" ? "var(--good)" : ev.type === "defuse" ? "var(--def)" : "var(--warn)"}
                  strokeOpacity={0.45}
                />
              ))}
              <Line
                isAnimationActive={false}
                type="linear"
                dataKey="p"
                stroke="var(--chart-line)"
                dot={terminalDot}
                strokeWidth={2}
              />
            </LineChart>
          </ResponsiveContainer>
        )}
        {roundEndS > 0 && <label className="fw-cursor">行动时间<input aria-label="回合时间游标" type="range" min={currentEnrichment ? Math.floor(Math.min(0, ...currentEnrichment.ultimate_timeline.map(r => r.start_ms / 1000))) : 0} max={roundEndS} step="0.01" value={selectedT ?? 0} onChange={e => setSelectedT(Number(e.target.value))}/><output>{(selectedT ?? 0).toFixed(2)} s</output></label>}
        {chartData.length > 0 && (selectedT ?? 0) >= 0 && <div className="fw-moment"><div><span>{pLabel}</span><strong>{((chartData.reduce((a,b) => Math.abs(b.action_s - (selectedT ?? 0)) < Math.abs(a.action_s - (selectedT ?? 0)) ? b : a).p) * 100).toFixed(1)}%</strong></div><div><span>最近关键事件</span>{eventsWithDelta.length ? (() => { const ev = eventsWithDelta.reduce((a,b) => Math.abs(b.action_s - (selectedT ?? 0)) < Math.abs(a.action_s - (selectedT ?? 0)) ? b : a); return <>{ev.action_s.toFixed(1)}s · {TYPE_LABEL[ev.type]} · {playerLabel(ev.actor)}<span>胜率变化 {fmtPp(ev.dwp)}</span></>; })() : "—"}</div></div>}
        <details className="replay-method"><summary>胜率与变化如何计算</summary><p>曲线表示模型对当前{sideView === 'atk' ? '进攻' : '防守'}方赢下回合的估计，防守方胜率 = 1 − 进攻方胜率。横轴从行动阶段开始计时，终点按真实回合结果显示。</p><p>胜率变化（ΔWP）是事件前后两个采样点的差值，单位为百分点（pp），随当前攻防视角变化。它用于定位复盘片段，不能单独证明事件造成了变化或归因于某位选手。</p></details>
      </Panel>

      <Panel variant="plain">
        <PanelHead
          title="关键事件"
          sub="选择事件，定位到回合中的对应时刻。"
          icon={<Zap aria-hidden="true" />}
        />
        {overlayEvents.length === 0 ? (
          <EmptyState
            icon={<Zap aria-hidden="true" />}
            title="本回合没有击杀 / 安拆包事件"
            hint="换一个回合看看。"
          />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>时间</TableHead>
                <TableHead>类型</TableHead>
                <TableHead>发起</TableHead>
                <TableHead>目标</TableHead>
                <TableHead>武器</TableHead>
                <TableHead>胜率变化</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {eventsWithDelta.map((ev, i) => (
                <TableRow
                  key={`${ev.t_ms}-${i}`}
                  clickable
                  selected={selectedT === ev.action_s}
                  onClick={() => setSelectedT(ev.action_s)}
                >
                  <TableCell><button type="button" className="replay-event-time" onClick={event => { event.stopPropagation(); setSelectedT(ev.action_s); }} aria-label={`定位到 ${ev.action_s.toFixed(1)} 秒的${TYPE_LABEL[ev.type] || ev.type}`}>{ev.action_s.toFixed(1)}s</button></TableCell>
                  <TableCell>
                    <Badge variant={ev.type === "kill" ? "kill" : ev.type === "plant" ? "plant" : ev.type === "defuse" ? "defuse" : "explode"}>
                      {TYPE_LABEL[ev.type] || ev.type}
                    </Badge>
                  </TableCell>
                  <TableCell>{playerLabel(ev.actor)}</TableCell>
                  <TableCell>{ev.type === "kill" ? playerLabel(ev.target) : "—"}</TableCell>
                  <TableCell className="text-text-1">{ev.weapon || "—"}</TableCell>
                  <TableCell className={wpaClass(ev.dwp)}>{fmtPp(ev.dwp)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Panel></div>
      {referenceOnly && mapId && roundNum != null ? <Suspense fallback={<p role="status">正在加载源视频盲标…</p>}><EnrichmentReferences key={`${mapId}:${roundNum}`} mapId={mapId} roundNum={roundNum} onExit={()=>setReferenceOnly(false)}/></Suspense> : <EnrichmentPanel data={currentEnrichment} error={enrichmentError} loading={enrichmentLoading} time={selectedT ?? 0} onTime={setSelectedT} onData={setEnrichment} onRetry={() => setEnrichmentRefresh(n => n + 1)} onOmenSelect={id=>setOmenSelection({map:mapId,round:String(roundNum),id})} onLocationSelect={id=>setLocationSelection({map:mapId,round:String(roundNum),id})} onSmokeSelect={(id,cast)=>setSmokeSelection({map:mapId,round:String(roundNum),id:id||"",cast:cast||""})}/>}
    </main>
  );
}
