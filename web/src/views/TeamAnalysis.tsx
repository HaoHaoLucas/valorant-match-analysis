import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  AlertTriangle,
  CalendarRange,
  Crosshair,
  Database,
  Download,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { EmptyState } from "@/components/EmptyState";
import { Field } from "@/components/Field";
import { Panel } from "@/components/Panel";
import { Tabs, tabPanelProps } from "@/components/Tabs";
import { DateRange } from "@/components/DateRange";
import { Stat } from "@/components/Stat";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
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
  type AnalysisPayload,
  type AnalysisQuery,
  type AnalysisRound,
  type HistBin,
  type TeamMapRow,
  type TeamRow,
} from "../api";
import { panels, type ResearchQuery } from "../lib/workspace";
import { mapName as displayMapName } from "../lib/display";
import { TempoEvidence } from "./EventExplorer";
import { HeatmapExplorer } from "./HeatmapExplorer";

export type TeamAnalysisQuery = {
  team?: string;
  map?: string;
  last_n?: string;
  date_from?: string;
  date_to?: string;
  tier?: string;
  opponent?: string;
  side?: string;
};

function fmtPct(pct: number | null | undefined): string {
  if (pct == null || Number.isNaN(pct)) return "—";
  return `${Math.round(pct * 100)}%`;
}

function denomLabel(id: string, d: number): string {
  if (id === "map_record") return `${d} 张地图`;
  return `${d} 回合`;
}

function DeltaVsBench({ pct, bench, inverse = false }: { pct: number | null | undefined; bench: number | null | undefined; inverse?: boolean }) {
  if (pct == null || bench == null || Number.isNaN(pct) || Number.isNaN(bench)) return null;
  const diff = (pct - bench) * 100;
  if (Math.abs(diff) < 0.05) return <span className="tnum text-text-2">±0.0pp</span>;
  const Icon = diff > 0 ? TrendingUp : TrendingDown;
  return (
    <span className={cn("tnum inline-flex items-center gap-0.5 font-semibold", (inverse ? diff < 0 : diff > 0) ? "text-good" : "text-bad")}>
      <Icon className="size-[11px]" strokeWidth={2.4} aria-hidden="true" />
      {diff > 0 ? "+" : ""}
      {diff.toFixed(1)}pp
    </span>
  );
}

/** 杂志式分区标题：红色竖条 + 标题 + 可选副注（本视图专用，不改共享 PanelHead）。 */
function SectionHead({ title, sub }: { title: ReactNode; sub?: ReactNode }) {
  return (
    <div className="mb-3.5">
      <h2 className="flex items-center gap-2.5 text-[15px] font-semibold before:block before:h-3.5 before:w-1 before:rounded-sm before:bg-brand">
        {title}
      </h2>
      {sub ? <p className="mt-1 text-[12px] leading-relaxed text-text-2">{sub}</p> : null}
    </div>
  );
}

function HistPanel({
  title,
  bins,
  fill = "var(--chart-line)",
  unit = "回合",
}: {
  title: string;
  bins: HistBin[];
  fill?: string;
  unit?: string;
}) {
  const data = bins.map((b) => ({ t: b.start_s, n: b.n, raw: b.raw }));
  const span = bins[0] ? bins[0].end_s - bins[0].start_s : 5;
  const hasRaw = bins.some((b) => b.raw != null);
  return (
    <div className="rounded-md border border-line bg-bg-0 px-3 pt-3 pb-1.5">
      <h3 className="mb-1.5 text-[12px] font-semibold text-text-1">{title}</h3>
      <ResponsiveContainer width="100%" height={140}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
          <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="t" stroke="var(--chart-axis)" tickFormatter={(v: number) => `${v}s`} tickLine={false} />
          <YAxis stroke="var(--chart-axis)" allowDecimals={!hasRaw} tickLine={false} axisLine={false} />
          <Tooltip
            cursor={{ fill: "var(--brand-soft)" }}
            formatter={(value: number, _name: string, item: { payload?: { raw?: number } }) => {
              const raw = item.payload?.raw;
              if (raw != null) return [raw, unit];
              return [value, unit];
            }}
            labelFormatter={(label: number) =>
              span <= 1 ? `${label}s` : `${label}–${Number(label) + span}s`
            }
            contentStyle={{
              background: "var(--chart-tooltip)", color: "var(--chart-tooltip-text)",
              border: "1px solid var(--line-2)",
              borderRadius: 6,
              fontSize: 12,
            }}
          />
          <Bar isAnimationActive={false} dataKey="n" fill={fill} radius={[2, 2, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function TeamAnalysis({
  initial,
  onQueryChange,
  onOpenReplay,
  panel = "overview",
  active = true,
  onPanelChange,
}: {
  initial: TeamAnalysisQuery & ResearchQuery;
  panel?: string;
  active?: boolean;
  onPanelChange: (panel: string) => void;
  onQueryChange: (q: Record<string, string>) => void;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
}) {
  const [spaceQuery, setSpaceQuery] = useState<ResearchQuery>(() => Object.fromEntries(Object.entries(initial).filter(([k]) => ["space_side","lineup","players","alive","require_alive","t","layer","radius","formation","space_mode","event_position","event_from","event_to","event_layer","event_radius","event_regions","tempo_players","tempo_position","tempo_region","tempo_bin","tempo_site","tempo_percent"].includes(k))));
  const [wholeMap, setWholeMap] = useState<AnalysisPayload | null>(null);
  const [roundScope, setRoundScope] = useState<ResearchQuery>({ source: initial.source || "", situation: initial.situation || "", won: initial.won || "" });
  const [retry, setRetry] = useState(0);
  const [teams, setTeams] = useState<TeamRow[]>([]);
  const [team, setTeam] = useState(initial.team || "");
  const [maps, setMaps] = useState<TeamMapRow[]>([]);
  const [mapsTeam, setMapsTeam] = useState("");
  const [opponentOptions, setOpponentOptions] = useState<string[]>([]);
  const [mapName, setMapName] = useState(initial.map || "");
  const [lastN, setLastN] = useState(initial.last_n ?? "10");
  const [dateFrom, setDateFrom] = useState(initial.date_from || "");
  const [dateTo, setDateTo] = useState(initial.date_to || "");
  const [tier, setTier] = useState(initial.tier || "");
  const [opponent, setOpponent] = useState(initial.opponent || "");
  const [side, setSide] = useState(initial.side || "all");
  const [data, setData] = useState<AnalysisPayload | null>(null);
  const [rounds, setRounds] = useState<AnalysisRound[]>([]);
  const [activeKey, setActiveKey] = useState<string>("");
  const [drawerTitle, setDrawerTitle] = useState("关联回合");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const roundsRequest = useRef<AbortController | null>(null);
  const [roundsLoading, setRoundsLoading] = useState(false);

  const query: AnalysisQuery | null = useMemo(() => {
    if (!team || !mapName || mapsTeam !== team) return null;
    return {
      team,
      map: mapName,
      last_n: lastN === "all" ? 0 : Number(lastN),
      date_from: dateFrom || undefined,
      date_to: dateTo || undefined,
      tier: tier || undefined,
      opponent: opponent || undefined,
      side,
    };
  }, [team, mapsTeam, mapName, lastN, dateFrom, dateTo, tier, opponent, side]);

  useEffect(() => {
    const controller = new AbortController();
    api
      .teams(controller.signal)
      .then((rows) => {
        if (controller.signal.aborted) return;
        setTeams(rows);
        setTeam((current) => current || rows[0]?.name || "");
      })
      .catch((err: Error) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [retry]);

  useEffect(() => {
    if (!team) return;
    const controller = new AbortController();
    api
      .teamMaps(team, controller.signal)
      .then((rows) => {
        if (controller.signal.aborted) return;
        setMaps(rows);
        setMapsTeam(team);
        setMapName((current) => {
          if (current && rows.some((r) => r.map_name === current)) return current;
          return rows[0]?.map_name || "";
        });
      })
      .catch((err: Error) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [team, retry]);

  useEffect(() => {
    roundsRequest.current?.abort();
    setRounds([]); setActiveKey(""); setRoundsLoading(false); setData(null);
    if (!query) return;
    const controller = new AbortController();
    setLoading(true);
    setError("");
    api
      .analysis(query, controller.signal)
      .then((payload) => {
        if (controller.signal.aborted) return;
        setData(payload);
        if (!query.opponent) setOpponentOptions(payload.sample.opponents);
      })
      .catch((err: Error) => {
        if (!controller.signal.aborted) setError(err.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => {
      controller.abort();
      roundsRequest.current?.abort();
    };
  }, [query, retry]);

  useEffect(() => {
    const q: Record<string, string> = { view: "team", ...spaceQuery, ...roundScope };
    if (team) q.team = team;
    if (mapName) q.map = mapName;
    if (lastN) q.last_n = lastN;
    if (dateFrom) q.date_from = dateFrom;
    if (dateTo) q.date_to = dateTo;
    if (tier) q.tier = tier;
    if (opponent) q.opponent = opponent;
    if (side !== "all") q.side = side;
    onQueryChange(q);
  }, [team, mapName, lastN, dateFrom, dateTo, tier, opponent, side, spaceQuery, roundScope, onQueryChange]);

  const loadRounds = useCallback(
    (title: string, key: string, extra: { situation?: string; won?: boolean }) => {
      if (!query) return;
      roundsRequest.current?.abort();
      const controller = new AbortController();
      roundsRequest.current = controller;
      setRoundsLoading(true); setRounds([]);
      setActiveKey(key);
      setDrawerTitle(title);
      setRoundScope({ source: "metric", situation: extra.situation || "", won: extra.won == null ? "" : String(extra.won) });
      if (panel !== "samples") onPanelChange("samples");
      api
        .analysisRounds({ ...query, ...extra, ...(extra.situation === "map_record" ? { side: "all" } : {}) }, controller.signal)
        .then((payload) => { if (!controller.signal.aborted) setRounds(payload.rounds); })
        .catch((err: Error) => { if (!controller.signal.aborted) setError(err.message); })
        .finally(() => { if (!controller.signal.aborted) setRoundsLoading(false); });
    },
    [query, panel, onPanelChange],
  );

  useEffect(() => {
    if (!query) return;
    const controller = new AbortController(); setWholeMap(null);
    api.analysis({ ...query, side: "all" }, controller.signal).then(setWholeMap).catch(() => {});
    return () => controller.abort();
  }, [query?.team, query?.map, query?.last_n, query?.date_from, query?.date_to, query?.tier, query?.opponent]);
  const restoredRounds = useRef(false);
  useEffect(() => {
    if (!query || !data || panel !== "samples" || roundsLoading || rounds.length || restoredRounds.current) return;
    if (roundScope.source === "space") return;
    restoredRounds.current = true;
    loadRounds(roundScope.situation ? "指标来源回合" : "当前研究的全部回合", roundScope.situation || "all", { situation: roundScope.situation || undefined, won: roundScope.won ? roundScope.won === "true" : undefined });
  }, [query, data, panel, roundsLoading, rounds.length, roundScope, loadRounds]);
  const scopeKey = JSON.stringify([team, mapName, lastN, dateFrom, dateTo, tier, opponent, side]);
  const previousScope = useRef(scopeKey);
  useEffect(() => { if (previousScope.current === scopeKey) return; previousScope.current = scopeKey; restoredRounds.current = false; setRoundScope({ source: "", situation: "", won: "" }); }, [scopeKey]);

  const opponents = [...new Set([...opponentOptions, ...(opponent ? [opponent] : [])])].sort();
  const attack = data?.attack;
  const metrics = (data?.metrics ?? []).map(row => row.id === "map_record" ? { ...row, ...(wholeMap?.metrics.find(m => m.id === "map_record") || { n: 0, d: 0, pct: null }), label: "整图胜率", bench_pct: null } : row);
  const heroMetrics = metrics.slice(0, 4);
  const secondaryMetrics = metrics.slice(4);

  const attackBlock = attack && (
    <>
      <p className="mb-3.5 text-[12px] leading-relaxed text-text-2">{attack.note}</p>
      <div className="mb-3.5 grid grid-cols-3 gap-2.5 max-md:grid-cols-1">
        {(["fast", "mid", "slow"] as const).map((key) => {
          const row = attack.tempo[key];
          if (!row) return null;
          return (
            <Stat
              key={key}
              label={`${row.label}（规则分类）`}
              value={fmtPct(row.pct)}
              foot={`${row.n} / ${row.d} 回合`}
            />
          );
        })}
      </div>
      <div className="mb-3.5 grid grid-cols-2 gap-3 max-md:grid-cols-1">
        <HistPanel title="首次接触" bins={attack.histograms.first_contact} />
        <HistPanel title="首次击杀" bins={attack.histograms.first_kill} />
        <HistPanel title="下包时间" bins={attack.histograms.plant} />
        <HistPanel title="回合结束" bins={attack.histograms.round_end} />
      </div>
      <div className="grid grid-cols-[1.2fr_1fr] gap-3 max-md:grid-cols-1">
        <div className="tnum rounded-md border border-line bg-bg-0 px-4 py-3.5 text-[14px]">
          <div>进攻回合 {attack.funnel.atk_rounds}</div>
          <div className="my-1 text-text-2">· 独立计数</div>
          <div>取得首杀 {attack.funnel.first_kill}</div>
          <div className="my-1 text-text-2">· 独立计数</div>
          <div>成功下包 {attack.funnel.plant}</div>
          <div className="my-1 text-text-2">· 独立计数</div>
          <div>赢下回合 {attack.funnel.win}</div>
        </div>
        <div className="tnum rounded-md border border-line bg-bg-0 px-4 py-3.5 text-[14px]">
          <div>先掉人 {attack.funnel.first_death}</div>
          <div className="my-1 text-text-2">→</div>
          <div>翻盘 {attack.funnel.comeback}</div>
        </div>
      </div>
    </>
  );

  const renderObservations = (compact = false) => (
      <Panel variant="plain" className="mt-6">
        <div className="fw-section-actions"><SectionHead title="待核验观察" sub="至少 10 个相关回合，且与同地图参考相差至少 5 个百分点"/>{compact && <Button onClick={() => onPanelChange("situations")}>查看全部关键局面</Button>}</div>
        {!data ? null : data.insights.length === 0 ? (
          <EmptyState
            icon={<Crosshair aria-hidden="true" />}
            title="当前没有达到提示条件的局面"
            hint="提示要求至少 10 个相关回合，且与同地图参考相差至少 5 个百分点。"
          />
        ) : (
          <ol className="grid gap-2.5">
            {(compact ? data.insights.slice(0, 3) : data.insights).map((row) => (
              <li key={row.id} className="flex items-center gap-3.5 rounded-md border border-line border-l-2 border-l-warn bg-bg-0 px-3.5 py-3">
                <div className="min-w-0 flex-1">
                  <div className="text-[14px] font-semibold">{row.title.replaceAll("赛区同地图基准", "同地图参考").replaceAll("赛区基准", "同地图参考")}</div>
                  <div className="mt-1 text-[12px] leading-relaxed text-text-2">{row.detail}</div>
                </div>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() =>
                    loadRounds(row.label, `ins-${row.id}`, {
                      situation: row.drill.situation,
                      won: row.drill.won,
                    })
                  }
                >
                  查看对应回合
                </Button>
              </li>
            ))}
          </ol>
        )}
      </Panel>
  );

  return (
    <main>
      <header className="fw-page-header">
        <span className="eyebrow">战队研究 · rib.gg 二维回放</span>
        <h1>{team || "战队研究"}{mapName ? ` · ${displayMapName(mapName)}` : ""}</h1>
        <p>查看战队表现、站位与关键局面，打开来源回合核对。</p>
      </header>

      <Panel variant="filter" aria-label="筛选条件" className="mb-4">
        <div className="grid grid-cols-[1.5fr_1.1fr_0.95fr_0.85fr_0.85fr_0.75fr_1.1fr_0.75fr] gap-3 max-xl:grid-cols-4 max-md:grid-cols-2">
          <Field label="战队">
            <Select value={team} onValueChange={(v) => { setTeam(v); setOpponent(""); setOpponentOptions([]); }}>
              <SelectTrigger><SelectValue placeholder="加载中…" /></SelectTrigger>
              <SelectContent>
                {teams.map((row) => (
                  <SelectItem key={row.name} value={row.name}>
                    {row.name}（{row.maps} 张）
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="地图">
            <Select value={mapName} disabled={mapsTeam !== team} onValueChange={(v) => { setMapName(v); setOpponent(""); setOpponentOptions([]); }}>
              <SelectTrigger><SelectValue placeholder="选择地图" /></SelectTrigger>
              <SelectContent>
                {maps.map((row) => (
                  <SelectItem key={row.map_name} value={row.map_name}>
                    {displayMapName(row.map_name)}（{row.maps} 张）
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="样本范围">
            <Select value={lastN} onValueChange={setLastN}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="5">最近 5 张</SelectItem>
                <SelectItem value="10">最近 10 张</SelectItem>
                <SelectItem value="20">最近 20 张</SelectItem>
                <SelectItem value="all">全部</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <DateRange from={dateFrom} to={dateTo} onChange={({ from, to }) => {
            if (from && to && from > to) { setError("开始日期不能晚于结束日期"); return; }
            setDateFrom(from); setDateTo(to);
          }}/>
          <Field label="赛事级别">
            <Select value={tier || "all"} onValueChange={(v) => setTier(v === "all" ? "" : v)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部</SelectItem>
                <SelectItem value="VCT">VCT</SelectItem>
                <SelectItem value="VCL">VCL</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <Field label="对手">
            <Select value={opponent || "all"} onValueChange={(v) => setOpponent(v === "all" ? "" : v)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部对手</SelectItem>
                {opponents.map((name) => (
                  <SelectItem key={name} value={name}>
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="攻防">
            <Select value={side} onValueChange={setSide}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部</SelectItem>
                <SelectItem value="atk">进攻</SelectItem>
                <SelectItem value="def">防守</SelectItem>
              </SelectContent>
            </Select>
          </Field>
        </div>
        {data && (
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-dashed border-line pt-3 text-[12px] text-text-2">
            <span>
              <Database className="mr-1.5 inline size-[13px] align-[-2px]" aria-hidden="true" />
              样本：{data.sample.maps} 张 {displayMapName(data.sample.map_name)} · {data.sample.rounds} 回合
            </span>
            <span>
              <CalendarRange className="mr-1.5 inline size-[13px] align-[-2px]" aria-hidden="true" />
              {data.sample.date_from || "—"} 至 {data.sample.date_to || "—"}
            </span>
            <span className="ml-auto" />
            {query && (
              <Button variant="ghost" size="sm" asChild>
                <a href={api.analysisExportUrl(query)}>
                  <Download className="size-3" aria-hidden="true" />
                  导出当前分析 CSV
                </a>
              </Button>
            )}
          </div>
        )}
      </Panel>

      {error && (
        <div role="alert" className="mb-3.5 flex items-center gap-2.5 rounded-md border border-atk/40 border-l-[3px] bg-atk/7 px-3.5 py-2.5 text-[14px] text-bad">
          <AlertTriangle className="size-[15px] shrink-0" aria-hidden="true" />
          {error}
        </div>
      )}

      <Tabs label="战队研究页签" value={panel} items={panels.map(p => ({ value: p.id, label: p.label }))} onValueChange={onPanelChange}/>
      {error && <button className="fw-return" onClick={() => setRetry(v => v + 1)}>重新加载分析</button>}
      <div {...tabPanelProps("战队研究页签", "spatial", panel)}>
        <HeatmapExplorer query={query} initial={spaceQuery} onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))} active={active && panel === "spatial"} onSamplesChange={sourceRounds => { if (roundScope.source === "space") { setRounds(sourceRounds); setDrawerTitle("空间筛选来源回合"); } }} onOpenReplay={onOpenReplay} onReview={(title, sourceRounds) => {
          roundsRequest.current?.abort(); setRoundsLoading(false); setDrawerTitle(title); setRounds(sourceRounds); setActiveKey("heatmap");
          setRoundScope({ source: "space" }); onPanelChange("samples");
        }} />
      </div>
      <div {...tabPanelProps("战队研究页签", "overview", panel)}>
        <div className="fw-metrics">{heroMetrics.map(row => <button key={row.id} onClick={() => loadRounds(row.label, row.id, { situation: row.id })}><small>{row.label}</small><strong>{loading ? "—" : fmtPct(row.pct)}</strong><small className="block mb-1">{row.n} / {denomLabel(row.id, row.d)}</small>{row.id !== "map_record" && <DeltaVsBench inverse={row.id === "man_adv_loss"} pct={row.pct} bench={row.bench_pct}/>}</button>)}</div>
        <div className="fw-map-preview"><img src={`/minimaps/${mapName || "sunset"}.png`} alt=""/><div><h2>{displayMapName(mapName)} · 空间观察</h2><p>沿行动时间观察存活站位，从分布回到来源回合。</p></div><button onClick={() => onPanelChange("spatial")}>进入空间观察 ↗</button></div>
        <h2 className="my-6 text-lg font-semibold">表现与样本</h2>
      {loading && !data ? (
        <div className="mb-4 grid gap-2" aria-hidden="true">
          {Array.from({ length: 3 }, (_, i) => (
            <Skeleton key={i} className="h-9" />
          ))}
        </div>
      ) : secondaryMetrics.length > 0 ? (
        <section aria-label="更多指标" className="mb-4">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>指标</TableHead>
                <TableHead>胜率</TableHead>
                <TableHead>样本</TableHead>
                <TableHead>同地图参考</TableHead>
                <TableHead>Δ</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {secondaryMetrics.map((row) => (
                <TableRow
                  key={row.id}
                  clickable
                  selected={activeKey === row.id}
                  onClick={() => loadRounds(row.label, row.id, { situation: row.id })}
                >
                  <TableCell className="font-medium">{row.label}</TableCell>
                  <TableCell className="tnum">{fmtPct(row.pct)}</TableCell>
                  <TableCell className="tnum text-text-1">{row.n} / {denomLabel(row.id, row.d)}</TableCell>
                  <TableCell className="tnum text-text-2">{fmtPct(row.bench_pct)}</TableCell>
                  <TableCell><DeltaVsBench inverse={row.id === "man_adv_loss"} pct={row.pct} bench={row.bench_pct} /></TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </section>
      ) : null}

        {renderObservations(true)}
      </div>
      <div {...tabPanelProps("战队研究页签", "tempo", panel)}>
        {panel === "tempo" && <>
          <Panel variant="plain" className="my-4">
            <SectionHead title="整体进攻节奏" sub="以整支队伍的进攻回合为样本，观察首次接触、首次击杀与下包时间分布。"/>
            {attackBlock}
          </Panel>
          <TempoEvidence query={query} initial={spaceQuery} onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))} onOpenReplay={onOpenReplay}/>
        </>}
      </div>
      <div {...tabPanelProps("战队研究页签", "situations", panel)}>
        <Panel variant="plain">
          <SectionHead title="关键局面" sub="点击局面，在回合样本页核验组成该数字的来源" />
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>局面</TableHead>
                <TableHead>次数</TableHead>
                <TableHead>胜率</TableHead>
                <TableHead>同地图参考</TableHead>
                <TableHead>Δ</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {(data?.situations || []).map((row) => (
                <TableRow
                  key={row.id}
                  clickable
                  selected={activeKey === `sit-${row.id}`}
                  onClick={() => loadRounds(row.label, `sit-${row.id}`, { situation: row.id })}
                >
                  <TableCell>{row.label}</TableCell>
                  <TableCell>{row.d}</TableCell>
                  <TableCell>{fmtPct(row.pct)}</TableCell>
                  <TableCell className="text-text-2">{fmtPct(row.bench_pct)}</TableCell>
                  <TableCell><DeltaVsBench inverse={row.id === "man_adv_loss"} pct={row.pct} bench={row.bench_pct} /></TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {!loading && data && data.situations.length === 0 && (
            <p className="py-3.5 text-[12px] text-text-2">当前筛选下没有可统计的局面。</p>
          )}
        </Panel>

        {renderObservations()}
      </div>
      <div {...tabPanelProps("战队研究页签", "samples", panel)}>
        <Panel variant="plain" id="source-rounds">
          <SectionHead title={drawerTitle} sub="从数字回到具体回合，直接打开回放验证" />
          {roundsLoading ? (
            <div role="status" aria-label="正在查找来源回合" className="grid gap-2">
              {Array.from({ length: 4 }, (_, i) => (
                <Skeleton key={i} className="h-11" />
              ))}
            </div>
          ) : rounds.length === 0 ? (
            <><EmptyState
              icon={<Crosshair aria-hidden="true" />}
              title={activeKey ? "当前条件没有来源回合" : "选择一个指标开始研究"}
              hint="从表现概览或关键局面选择指标，查看对应回合。"
            /><div className="fw-inline-actions"><Button onClick={() => onPanelChange("overview")}>查看表现概览</Button><Button onClick={() => onPanelChange("situations")}>查看关键局面</Button></div></>
          ) : (
            <ul className="max-h-[560px] overflow-auto">
              {rounds.map((row) => (
                <li key={`${row.map_id}-${row.round_num}`} className="flex items-center justify-between gap-3 border-b border-line px-0.5 py-2.5 last:border-b-0">
                  <div className="min-w-0">
                    <strong className="block text-[14px] font-semibold">
                      <span className="mr-2 inline-grid h-5 min-w-[34px] place-items-center rounded-sm border border-line-2 bg-bg-3 px-1.5 align-[2px] font-display text-[12px] font-bold tracking-[0.06em]">
                        R{row.round_num}
                      </span>
                      {displayMapName(row.map_name)} vs {row.opponent}
                    </strong>
                    <div className="mt-1 text-[12px] leading-relaxed text-text-2">
                      {row.start_date} · {row.score} · {row.side === "atk" ? "进攻" : "防守"} · 首杀{" "}
                      {row.first_kill_s != null ? `${row.first_kill_s.toFixed(1)}s` : "—"} · 下包{" "}
                      {row.plant_s != null ? `${row.plant_s.toFixed(1)}s` : "—"} · {row.result}
                    </div>
                  </div>
                  <Button variant="ghost" size="sm" data-round-key={`${row.map_id}:${row.round_num}`} onClick={() => onOpenReplay(row.map_id, row.round_num)}>
                    回放
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>


    </main>
  );
}
