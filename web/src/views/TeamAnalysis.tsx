import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CalendarRange,
  ChevronRight,
  Crosshair,
  Database,
  Download,
  Filter,
  ListVideo,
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

import {
  api,
  type AnalysisPayload,
  type AnalysisQuery,
  type AnalysisRound,
  type HistBin,
  type MapDetail,
  type RateStat,
  type TeamMapRow,
  type TeamRow,
} from "../api";
import { EvidenceDrawer, type EvidenceRow } from "../components/EvidenceDrawer";
import { RoundRibbon } from "../components/RoundRibbon";
import { EmptyState } from "@/components/EmptyState";
import { Skeleton } from "@/components/ui/skeleton";
import { panels, type ResearchQuery } from "../lib/workspace";
import {
  formatClock,
  formatRoundNum,
  mapName as displayMapName,
  teamTag,
  winTypeLabel,
} from "../lib/display";
import {
  buildClipRef,
  clipRefId,
  type EvidenceDrawerReturn,
  type FilmClipRef,
  type ObservationSnapshot,
} from "../lib/studioStore";
import { ClusterExplorer } from "./ClusterExplorer";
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

type MetricMeta = {
  apiSituation: string;
  hitLabel: string;
  otherLabel: string;
  unit: string;
  desc: string;
  isHit: (r: AnalysisRound) => boolean;
  inverse?: boolean;
};

const METRIC_META: Record<string, MetricMeta> = {
  man_adv_loss: {
    apiSituation: "5v4",
    hitLabel: "丢局",
    otherLabel: "赢局",
    unit: "取得首杀的回合",
    desc: "本队拿到本回合首个击杀后最终输掉该回合（与首杀转化率共享分母，可跨胜负勾选片段）。",
    isHit: r => !r.won,
    inverse: true,
  },
  fk_convert: {
    apiSituation: "5v4",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "取得首杀的回合",
    desc: "本队拿到本回合首个击杀后最终赢下的回合占比。",
    isHit: r => r.won,
  },
  fk_rate: {
    apiSituation: "fk_rate",
    hitLabel: "本队首杀",
    otherLabel: "对手首杀",
    unit: "有首杀记录的回合",
    desc: "行动阶段首个击杀归属本队的回合占比。",
    isHit: r => Boolean(r.got_fk),
  },
  round_wr: {
    apiSituation: "round_wr",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "筛选范围内的回合",
    desc: "当前研究样本中本队赢下的回合占比。",
    isHit: r => r.won,
  },
  atk_wr: {
    apiSituation: "atk_wr",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "进攻回合",
    desc: "进攻半场赢下的回合占比。",
    isHit: r => r.won,
  },
  def_wr: {
    apiSituation: "def_wr",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "防守回合",
    desc: "防守半场赢下的回合占比。",
    isHit: r => r.won,
  },
  pistol: {
    apiSituation: "pistol",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "手枪局",
    desc: "上下半场首回合（R01 / R13）胜率。",
    isHit: r => r.won,
  },
  comeback_4v5: {
    apiSituation: "4v5",
    hitLabel: "翻盘赢局",
    otherLabel: "丢局",
    unit: "先掉人的回合",
    desc: "对手先拿首杀后本队翻盘赢下的回合占比。",
    isHit: r => r.won,
  },
  plant_wr: {
    apiSituation: "plant_atk",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "进攻下包后回合",
    desc: "进攻方成功安装爆能器后赢下的回合占比。",
    isHit: r => r.won,
  },
  map_record: {
    apiSituation: "map_record",
    hitLabel: "赢局",
    otherLabel: "丢局",
    unit: "整图所有回合",
    desc: "组成当前样本整图战绩的全部回合（使用完整攻防范围）。",
    isHit: r => r.won,
  },
};

function metaForSituation(id: string): MetricMeta {
  return (
    METRIC_META[id] || {
      apiSituation: id,
      hitLabel: "赢局",
      otherLabel: "丢局",
      unit: "该局面相关回合",
      desc: "构成该关键局面统计的全部来源回合，可跨胜负勾选进入回放队列。",
      isHit: r => r.won,
    }
  );
}

const FK_BANDS = [
  { lo: 0, hi: 20, label: "0–20s" },
  { lo: 20, hi: 40, label: "20–40s" },
  { lo: 40, hi: 60, label: "40–60s" },
  { lo: 60, hi: Infinity, label: "60s+" },
];

function fmtPct(pct: number | null | undefined): string {
  if (pct == null || Number.isNaN(pct)) return "—";
  return `${Math.round(pct * 100)}%`;
}

function DeltaBadge({
  pct,
  bench,
  inverse = false,
}: {
  pct: number | null | undefined;
  bench: number | null | undefined;
  inverse?: boolean;
}) {
  if (pct == null || bench == null || Number.isNaN(pct) || Number.isNaN(bench)) return null;
  const diff = (pct - bench) * 100;
  if (Math.abs(diff) < 0.05) return <span className="ts-mono ts-tiny">±0.0pp</span>;
  const good = inverse ? diff < 0 : diff > 0;
  const Icon = diff > 0 ? TrendingUp : TrendingDown;
  return (
    <span
      className="ts-mono"
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 3,
        fontSize: 12,
        fontWeight: 600,
        color: good ? "var(--def)" : "var(--atk)",
      }}
    >
      <Icon size={11} strokeWidth={2.4} aria-hidden="true" />
      {diff > 0 ? "+" : ""}
      {diff.toFixed(1)}pp
    </span>
  );
}

function HistPanel({ title, bins, unit = "回合" }: { title: string; bins: HistBin[]; unit?: string }) {
  const data = bins.map(b => ({ t: b.start_s, n: b.n, raw: b.raw }));
  const span = bins[0] ? bins[0].end_s - bins[0].start_s : 5;
  const hasRaw = bins.some(b => b.raw != null);
  return (
    <div style={{ border: "1px solid var(--line)", borderRadius: "var(--r-sm)", background: "var(--desk)", padding: "12px 12px 6px" }}>
      <h3 style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-2)", marginBottom: 6 }}>{title}</h3>
      <ResponsiveContainer width="100%" height={138}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
          <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="t" stroke="var(--chart-axis)" tickFormatter={(v: number) => `${v}s`} tickLine={false} />
          <YAxis stroke="var(--chart-axis)" allowDecimals={!hasRaw} tickLine={false} axisLine={false} />
          <Tooltip
            cursor={{ fill: "var(--amber-soft)" }}
            formatter={(value: number, _name: string, item: { payload?: { raw?: number } }) => [
              item.payload?.raw ?? value,
              unit,
            ]}
            labelFormatter={(label: number) => (span <= 1 ? `${label}s` : `${label}–${Number(label) + span}s`)}
            contentStyle={{
              background: "var(--desk)",
              color: "var(--ink)",
              border: "1px solid var(--line-strong)",
              borderRadius: 4,
              fontSize: 12,
            }}
          />
          <Bar isAnimationActive={false} dataKey="n" fill="var(--amber)" radius={[2, 2, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function roundToEvidenceRow(r: AnalysisRound, isHit: boolean): EvidenceRow {
  const anchorS = r.first_kill_s ?? r.plant_s ?? 0;
  const kind = r.first_kill_s != null ? "kill" : r.plant_s != null ? "plant" : "end";
  const clip = buildClipRef({
    mapId: r.map_id,
    mapName: r.map_name,
    roundNum: r.round_num,
    tMs: anchorS * 1000,
    durationMs: r.duration_s != null ? r.duration_s * 1000 : undefined,
    kind,
    label:
      r.first_kill_s != null
        ? `${r.got_fk ? "本队" : "对手"}首杀 ${formatClock(r.first_kill_s * 1000)}`
        : r.plant_s != null
          ? `下包 ${formatClock(r.plant_s * 1000)}`
          : "回合浏览",
    opponent: r.opponent,
    side: r.side,
    won: r.won,
  });
  const why = r.win_type ? ` · ${winTypeLabel(r.win_type)}` : "";
  const fkLabel =
    r.first_kill_s != null
      ? `${r.got_fk ? "本队" : "对手"}首杀`
      : r.plant_s != null
        ? "下包回合"
        : "无首杀记录";
  return {
    clip,
    mapId: r.map_id,
    mapName: r.map_name,
    roundNum: r.round_num,
    title: `${displayMapName(r.map_name)} vs ${r.opponent} · ${fkLabel}`,
    subtitle: `${r.start_date || "—"} · ${r.score} · ${r.side === "atk" ? "进攻" : "防守"}${why}`,
    clockMs: anchorS * 1000,
    won: r.won,
    hit: isHit,
  };
}

type DrawerState = {
  open: boolean;
  key: string;
  title: string;
  desc: string;
  hitLabel: string;
  otherLabel: string;
  single: boolean;
  rows: EvidenceRow[];
  hitCount: number;
  denCount: number;
  loading: boolean;
  error: string;
  group: "hit" | "other" | "all";
  picks: FilmClipRef[];
  scrollTop: number;
};

const EMPTY_DRAWER: DrawerState = {
  open: false,
  key: "",
  title: "",
  desc: "",
  hitLabel: "赢局",
  otherLabel: "丢局",
  single: false,
  rows: [],
  hitCount: 0,
  denCount: 0,
  loading: false,
  error: "",
  group: "hit",
  picks: [],
  scrollTop: 0,
};

export function TeamAnalysis({
  initial,
  onQueryChange,
  onOpenReplay,
  onLaunchFilm,
  panel = "overview",
  active = true,
  onPanelChange,
  restoreEvidence,
  onRestoreEvidenceConsumed,
}: {
  initial: TeamAnalysisQuery & ResearchQuery;
  panel?: string;
  active?: boolean;
  onPanelChange: (panel: string) => void;
  onQueryChange: (q: Record<string, string>) => void;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
  onLaunchFilm: (
    clips: FilmClipRef[],
    index: number,
    snapshot: ObservationSnapshot,
    options?: {
      ms?: number;
      clipMode?: boolean;
      sourceLabel?: string;
      evidenceReturn?: EvidenceDrawerReturn | null;
    },
  ) => void;
  restoreEvidence?: EvidenceDrawerReturn | null;
  onRestoreEvidenceConsumed?: () => void;
}) {
  const [spaceQuery, setSpaceQuery] = useState<ResearchQuery>(() =>
    Object.fromEntries(
      Object.entries(initial).filter(([k]) =>
        [
          "space_side",
          "lineup",
          "players",
          "alive",
          "require_alive",
          "t",
          "layer",
          "radius",
          "formation",
          "space_mode",
          "event_position",
          "event_from",
          "event_to",
          "event_layer",
          "event_radius",
          "event_regions",
          "tempo_players",
          "tempo_position",
          "tempo_region",
          "tempo_bin",
          "tempo_site",
          "tempo_percent",
          "cluster_at",
          "cluster_k",
          "cluster_pick",
          "cluster_lineup",
        ].includes(k),
      ),
    ),
  );
  const [wholeMap, setWholeMap] = useState<AnalysisPayload | null>(null);
  const [singleMapDetail, setSingleMapDetail] = useState<MapDetail | null>(null);
  const [allSampleRounds, setAllSampleRounds] = useState<AnalysisRound[]>([]);
  const [roundScope, setRoundScope] = useState<ResearchQuery>({
    source: initial.source || "",
    situation: initial.situation || "",
    won: initial.won || "",
  });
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
  const [samplePicks, setSamplePicks] = useState<FilmClipRef[]>([]);
  const [activeKey, setActiveKey] = useState<string>("");
  const [drawerTitle, setDrawerTitle] = useState("关联回合");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const roundsRequest = useRef<AbortController | null>(null);
  const evidenceRequest = useRef<AbortController | null>(null);
  const [roundsLoading, setRoundsLoading] = useState(false);
  const [drawer, setDrawer] = useState<DrawerState>(EMPTY_DRAWER);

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

  const sideText = side === "atk" ? "进攻" : side === "def" ? "防守" : "全部攻防";
  const scopeLabel = useMemo(() => {
    const parts = [
      teamTag(team),
      displayMapName(mapName).toUpperCase(),
      sideText,
      opponent ? `vs ${teamTag(opponent)}` : lastN === "all" ? "全部样本" : `近 ${lastN} 图`,
    ].filter(Boolean);
    return parts.join(" · ");
  }, [team, mapName, sideText, opponent, lastN]);

  useEffect(() => {
    const controller = new AbortController();
    api
      .teams(controller.signal)
      .then(rows => {
        if (controller.signal.aborted) return;
        setTeams(rows);
        setTeam(current => current || rows[0]?.name || "");
      })
      .catch((err: Error) => {
        if (!controller.signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [retry]);

  useEffect(() => {
    if (!team) return;
    const controller = new AbortController();
    api
      .teamMaps(team, controller.signal)
      .then(rows => {
        if (controller.signal.aborted) return;
        setMaps(rows);
        setMapsTeam(team);
        setMapName(current => {
          if (current && rows.some(r => r.map_name === current)) return current;
          return rows[0]?.map_name || "";
        });
      })
      .catch((err: Error) => {
        if (!controller.signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [team, retry]);

  useEffect(() => {
    roundsRequest.current?.abort();
    setRounds([]);
    setSamplePicks([]);
    setActiveKey("");
    setRoundsLoading(false);
    setData(null);
    setSingleMapDetail(null);
    setAllSampleRounds([]);
    if (!query) return;
    const controller = new AbortController();
    setLoading(true);
    setError("");
    Promise.all([
      api.analysis(query, controller.signal),
      api.analysisRounds(query, controller.signal).catch(() => ({ rounds: [], count: 0 })),
    ])
      .then(([payload, roundRes]) => {
        if (controller.signal.aborted) return;
        setData(payload);
        setAllSampleRounds(roundRes.rounds);
        if (!query.opponent) setOpponentOptions(payload.sample.opponents);
        if (payload.sample.map_ids.length === 1) {
          api
            .map(payload.sample.map_ids[0], controller.signal)
            .then(detail => {
              if (!controller.signal.aborted) setSingleMapDetail(detail);
            })
            .catch(() => {});
        }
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
      setRoundsLoading(true);
      setRounds([]);
      setSamplePicks([]);
      setActiveKey(key);
      setDrawerTitle(title);
      setRoundScope({
        source: "metric",
        situation: extra.situation || "",
        won: extra.won == null ? "" : String(extra.won),
      });
      if (panel !== "samples") onPanelChange("samples");
      api
        .analysisRounds(
          { ...query, ...extra, ...(extra.situation === "map_record" ? { side: "all" } : {}) },
          controller.signal,
        )
        .then(payload => {
          if (!controller.signal.aborted) setRounds(payload.rounds);
        })
        .catch((err: Error) => {
          if (!controller.signal.aborted) setError(err.message);
        })
        .finally(() => {
          if (!controller.signal.aborted) setRoundsLoading(false);
        });
    },
    [query, panel, onPanelChange],
  );

  // Open the Tactical Studio Evidence Drawer for any metric/situation
  const openEvidence = useCallback(
    (
      metricId: string,
      title: string,
      options?: {
        initialGroup?: "hit" | "other" | "all";
        initialPicks?: FilmClipRef[];
        initialScrollTop?: number;
        customRows?: EvidenceRow[];
        desc?: string;
        single?: boolean;
      },
    ) => {
      if (!query) return;
      const meta = metaForSituation(metricId);
      if (options?.customRows) {
        const hits = options.customRows.filter(r => r.hit).length;
        setDrawer({
          open: true,
          key: metricId,
          title,
          desc: options.desc || meta.desc,
          hitLabel: meta.hitLabel,
          otherLabel: meta.otherLabel,
          single: Boolean(options.single),
          rows: options.customRows,
          hitCount: hits,
          denCount: options.customRows.length,
          loading: false,
          error: "",
          group: options.initialGroup || (options.single ? "all" : "hit"),
          picks: options.initialPicks || [],
          scrollTop: options.initialScrollTop || 0,
        });
        return;
      }

      evidenceRequest.current?.abort();
      const ctrl = new AbortController();
      evidenceRequest.current = ctrl;
      setDrawer({
        open: true,
        key: metricId,
        title,
        desc: options?.desc || meta.desc,
        hitLabel: meta.hitLabel,
        otherLabel: meta.otherLabel,
        single: Boolean(options?.single),
        rows: [],
        hitCount: 0,
        denCount: 0,
        loading: true,
        error: "",
        group: options?.initialGroup || (options?.single ? "all" : "hit"),
        picks: options?.initialPicks || [],
        scrollTop: options?.initialScrollTop || 0,
      });

      api
        .analysisRounds(
          {
            ...query,
            situation: meta.apiSituation,
            ...(meta.apiSituation === "map_record" ? { side: "all" } : {}),
          },
          ctrl.signal,
        )
        .then(res => {
          if (ctrl.signal.aborted) return;
          const evRows = res.rounds.map(r => roundToEvidenceRow(r, meta.isHit(r)));
          const hitCount = evRows.filter(r => r.hit).length;
          setDrawer(prev => ({
            ...prev,
            rows: evRows,
            hitCount,
            denCount: evRows.length,
            loading: false,
          }));
        })
        .catch((err: Error) => {
          if (!ctrl.signal.aborted) {
            setDrawer(prev => ({ ...prev, loading: false, error: err.message }));
          }
        });
    },
    [query],
  );

  // Restore Evidence Drawer state when returning from Film Room!
  useEffect(() => {
    if (!restoreEvidence || !query || !data) return;
    if (restoreEvidence.key.startsWith("tempo_fk|")) {
      const [, idxStr, who] = restoreEvidence.key.split("|");
      const idx = Number(idxStr);
      const band = FK_BANDS[idx];
      if (band) {
        const matched = allSampleRounds.filter(r => {
          if (r.first_kill_s == null) return false;
          const inBand = r.first_kill_s >= band.lo && r.first_kill_s < band.hi;
          return inBand && (who === "team" ? Boolean(r.got_fk) : Boolean(r.lost_fk));
        });
        openEvidence(restoreEvidence.key, restoreEvidence.title, {
          customRows: matched.map(r => roundToEvidenceRow(r, true)),
          single: true,
          initialGroup: "all",
          initialPicks: restoreEvidence.picks,
          initialScrollTop: restoreEvidence.scrollTop,
          desc: "在当前样本中，行动阶段首杀发生于所选时段且归属该方。",
        });
      }
    } else {
      openEvidence(restoreEvidence.key, restoreEvidence.title, {
        initialGroup: restoreEvidence.group,
        initialPicks: restoreEvidence.picks,
        initialScrollTop: restoreEvidence.scrollTop,
      });
    }
    onRestoreEvidenceConsumed?.();
  }, [restoreEvidence, query, data, allSampleRounds, openEvidence, onRestoreEvidenceConsumed]);

  useEffect(() => {
    if (!query) return;
    const controller = new AbortController();
    setWholeMap(null);
    api
      .analysis({ ...query, side: "all" }, controller.signal)
      .then(setWholeMap)
      .catch(() => {});
    return () => controller.abort();
  }, [query?.team, query?.map, query?.last_n, query?.date_from, query?.date_to, query?.tier, query?.opponent]);

  const restoredRounds = useRef(false);
  useEffect(() => {
    if (!query || !data || panel !== "samples" || roundsLoading || rounds.length || restoredRounds.current) return;
    if (roundScope.source === "space") return;
    restoredRounds.current = true;
    loadRounds(
      roundScope.situation ? "指标来源回合" : "当前研究的全部回合",
      roundScope.situation || "all",
      {
        situation: roundScope.situation || undefined,
        won: roundScope.won ? roundScope.won === "true" : undefined,
      },
    );
  }, [query, data, panel, roundsLoading, rounds.length, roundScope, loadRounds]);

  const scopeKey = JSON.stringify([team, mapName, lastN, dateFrom, dateTo, tier, opponent, side]);
  const previousScope = useRef(scopeKey);
  useEffect(() => {
    if (previousScope.current === scopeKey) return;
    previousScope.current = scopeKey;
    restoredRounds.current = false;
    setRoundScope({ source: "", situation: "", won: "" });
    setDrawer(EMPTY_DRAWER);
  }, [scopeKey]);

  const opponents = [...new Set([...opponentOptions, ...(opponent ? [opponent] : [])])].sort();
  const attack = data?.attack;
  const metrics: RateStat[] = (data?.metrics ?? []).map(row =>
    row.id === "map_record"
      ? {
          ...row,
          ...(wholeMap?.metrics.find(m => m.id === "map_record") || { n: 0, d: 0, pct: null }),
          label: "整图胜率",
          bench_pct: null,
        }
      : row,
  );
  const byId = useMemo(() => Object.fromEntries(metrics.map(m => [m.id, m])), [metrics]);
  const triadIds = ["round_wr", "fk_rate", "man_adv_loss"];
  const triadMetrics = triadIds.map(id => byId[id]).filter(Boolean);

  // Single-map ribbon data
  const singleMapRibbon = useMemo(() => {
    if (!singleMapDetail) return null;
    const isTeamA = singleMapDetail.teams[0] === team;
    const sampleSet = new Set(allSampleRounds.map(r => r.round_num));
    const winners = new Map<number, "A" | "B">();
    const items = singleMapDetail.rounds.map(r => {
      const w = r.winner === "A" ? "A" : "B";
      winners.set(r.round_num, w);
      const focalWon = isTeamA ? w === "A" : w === "B";
      return {
        roundNum: r.round_num,
        won: focalWon,
        winnerLabel: teamTag(r.winner_name),
        inSample: sampleSet.size > 0 ? sampleSet.has(r.round_num) : true,
      };
    });
    const aScore = singleMapDetail.rounds.filter(r => r.winner === "A").length;
    const bScore = singleMapDetail.rounds.length - aScore;
    return {
      items,
      winners,
      score: `${aScore} : ${bScore}`,
      teamALabel: teamTag(singleMapDetail.teams[0]),
      teamBLabel: teamTag(singleMapDetail.teams[1]),
    };
  }, [singleMapDetail, team, allSampleRounds]);

  // First-Kill Tempo Matrix over allSampleRounds
  const fkMatrix = useMemo(() => {
    const mine = FK_BANDS.map(b =>
      allSampleRounds.filter(r => r.got_fk && r.first_kill_s != null && r.first_kill_s >= b.lo && r.first_kill_s < b.hi),
    );
    const opp = FK_BANDS.map(b =>
      allSampleRounds.filter(r => r.lost_fk && r.first_kill_s != null && r.first_kill_s >= b.lo && r.first_kill_s < b.hi),
    );
    const maxCount = Math.max(1, ...mine.map(x => x.length), ...opp.map(x => x.length));
    return { mine, opp, maxCount };
  }, [allSampleRounds]);

  const toggleDrawerPick = (clip: FilmClipRef) => {
    const id = clipRefId(clip);
    setDrawer(prev => {
      const exists = prev.picks.some(p => clipRefId(p) === id);
      return {
        ...prev,
        picks: exists ? prev.picks.filter(p => clipRefId(p) !== id) : [...prev.picks, clip],
      };
    });
  };

  const launchFromDrawer = (clips: FilmClipRef[]) => {
    if (!clips.length) return;
    const evReturn: EvidenceDrawerReturn = {
      key: drawer.key,
      title: drawer.title,
      group: drawer.group,
      picks: drawer.picks,
      scrollTop: drawer.scrollTop,
    };
    const snap: ObservationSnapshot = {
      title: drawer.title,
      hit: drawer.hitCount,
      den: drawer.denCount,
      scopeLabel,
    };
    setDrawer(prev => ({ ...prev, open: false }));
    onLaunchFilm(clips, 0, snap, { sourceLabel: "来源回合", evidenceReturn: evReturn });
  };

  const toggleSamplePick = (r: AnalysisRound) => {
    const clip = roundToEvidenceRow(r, r.won).clip;
    const id = clipRefId(clip);
    setSamplePicks(prev =>
      prev.some(p => clipRefId(p) === id) ? prev.filter(p => clipRefId(p) !== id) : [...prev, clip],
    );
  };

  const renderObservations = (compact = false) => (
    <section style={{ borderTop: "1px solid var(--line)" }}>
      <div className="ts-section-bar">
        <div className="ts-group">
          <h2>待核验观察</h2>
          <span className="ts-tiny">至少 10 个相关回合，且与同地图参考相差 ≥ 5 个百分点</span>
        </div>
        {compact && (
          <button type="button" className="ts-text-btn" onClick={() => onPanelChange("situations")}>
            查看全部关键局面
          </button>
        )}
      </div>
      {!data ? null : data.insights.length === 0 ? (
        <p className="ts-empty">
          当前没有达到提示条件的局面（需至少 10 个相关回合且相对同地图参考相差 ≥ 5pp）。
        </p>
      ) : (
        <div>
          {(compact ? data.insights.slice(0, 3) : data.insights).map(row => (
            <div key={row.id} className="ts-round-row" style={{ cursor: "default" }}>
              <span className="ts-chip amber">{row.diff_pp > 0 ? "+" : ""}{row.diff_pp.toFixed(0)}pp</span>
              <span className="ts-grow">
                <b className="ts-mainline">
                  {row.title.replaceAll("赛区同地图基准", "同地图参考").replaceAll("赛区基准", "同地图参考")}
                </b>
                <span className="ts-subline">
                  {row.detail} · 参考 {fmtPct(row.bench_pct)}
                </span>
              </span>
              <button
                type="button"
                className="ts-text-btn"
                onClick={() =>
                  openEvidence(row.drill.situation, row.label, {
                    initialGroup: row.drill.won === false ? "other" : "hit",
                  })
                }
              >
                查看来源回合
              </button>
            </div>
          ))}
        </div>
      )}
    </section>
  );

  return (
    <main data-research-title={`${team || "战队研究"} · ${displayMapName(mapName)}`} data-research-summary={data ? `${data.sample.maps} 图 · ${data.sample.rounds} 回合` : ""}>
      <header className="ts-sheet-head">
        <div>
          <div className="ts-sheet-kicker">
            TEAM STUDIO · {displayMapName(mapName || "SUNSET").toUpperCase()}
          </div>
          <h1>{team || "战队研究"}</h1>
        </div>
        <div className="ts-group">
          {query && (
            <a className="ts-ghost" href={api.analysisExportUrl(query)}>
              <Download />
              导出当前分析 CSV
            </a>
          )}
          <button type="button" className="ts-btn" onClick={() => onPanelChange("clusters")}>
            阵型聚类
          </button>
        </div>
      </header>

      <section className="ts-filter-bar" aria-label="研究筛选条件">
        <div className="ts-filter-grid">
          <label className="ts-field">
            <span>研究战队</span>
            <select
              aria-label="研究战队"
              value={team}
              onChange={e => {
                setTeam(e.target.value);
                setOpponent("");
                setOpponentOptions([]);
                setSpaceQuery(cur => {
                  const next = { ...cur };
                  delete next.lineup;
                  delete next.players;
                  delete next.formation;
                  delete next.cluster_lineup;
                  delete next.cluster_pick;
                  return next;
                });
              }}
            >
              {!teams.length && <option value="">加载中…</option>}
              {teams.map(row => (
                <option key={row.name} value={row.name}>
                  {row.name}（{row.maps} 张）
                </option>
              ))}
            </select>
          </label>

          <label className="ts-field">
            <span>地图</span>
            <select
              aria-label="研究地图"
              value={mapName}
              disabled={mapsTeam !== team}
              onChange={e => {
                setMapName(e.target.value);
                setOpponent("");
                setOpponentOptions([]);
                setSpaceQuery(cur => {
                  const next = { ...cur };
                  delete next.lineup;
                  delete next.players;
                  delete next.formation;
                  delete next.cluster_lineup;
                  delete next.cluster_pick;
                  return next;
                });
              }}
            >
              {!maps.length && <option value="">加载中…</option>}
              {maps.map(row => (
                <option key={row.map_name} value={row.map_name}>
                  {displayMapName(row.map_name)}（{row.maps} 张）
                </option>
              ))}
            </select>
          </label>

          <label className="ts-field">
            <span>样本范围</span>
            <select aria-label="样本范围" value={lastN} onChange={e => setLastN(e.target.value)}>
              <option value="5">最近 5 张</option>
              <option value="10">最近 10 张</option>
              <option value="20">最近 20 张</option>
              <option value="all">全部</option>
            </select>
          </label>

          <label className="ts-field">
            <span>开始日期</span>
            <input
              aria-label="开始日期"
              type="date"
              value={dateFrom}
              onChange={e => {
                const v = e.target.value;
                if (v && dateTo && v > dateTo) {
                  setError("开始日期不能晚于结束日期");
                  return;
                }
                setError("");
                setDateFrom(v);
              }}
            />
          </label>

          <label className="ts-field">
            <span>结束日期</span>
            <input
              aria-label="结束日期"
              type="date"
              value={dateTo}
              min={dateFrom || undefined}
              onChange={e => {
                const v = e.target.value;
                if (dateFrom && v && dateFrom > v) {
                  setError("开始日期不能晚于结束日期");
                  return;
                }
                setError("");
                setDateTo(v);
              }}
            />
          </label>

          <label className="ts-field">
            <span>赛事级别</span>
            <select aria-label="赛事级别" value={tier || "all"} onChange={e => setTier(e.target.value === "all" ? "" : e.target.value)}>
              <option value="all">全部</option>
              <option value="VCT">VCT</option>
              <option value="VCL">VCL</option>
            </select>
          </label>

          <label className="ts-field">
            <span>对手</span>
            <select
              aria-label="对手筛选"
              value={opponent || "all"}
              onChange={e => setOpponent(e.target.value === "all" ? "" : e.target.value)}
            >
              <option value="all">全部对手</option>
              {opponents.map(name => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>

          <label className="ts-field">
            <span>攻防</span>
            <select aria-label="攻防筛选" value={side} onChange={e => setSide(e.target.value)}>
              <option value="all">全部</option>
              <option value="atk">进攻</option>
              <option value="def">防守</option>
            </select>
          </label>
        </div>
      </section>

      <div className="ts-scope-strip">
        <div className="ts-scope-strip-main">
          <Filter size={14} />
          <b>{scopeLabel}</b>
          {data && (
            <span className="ts-tiny">
              <CalendarRange size={13} style={{ display: "inline", verticalAlign: "-2px", marginRight: 4 }} />
              {data.sample.date_from || "—"} 至 {data.sample.date_to || "—"}
            </span>
          )}
        </div>
        <span className="ts-tiny ts-mono">
          <Database size={13} style={{ display: "inline", verticalAlign: "-2px", marginRight: 4 }} />
          {data
            ? `样本分母：${data.sample.maps} 图 · ${data.sample.rounds} 回合`
            : loading
              ? "正在加载样本…"
              : "等待筛选"}
        </span>
      </div>

      {error && (
        <div role="alert" className="ts-alert">
          <AlertTriangle size={15} />
          <span className="ts-grow">{error}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(v => v + 1)}>
            重新加载
          </button>
        </div>
      )}

      <div className="ts-tabs" role="tablist" aria-label="战队研究页签">
        {panels.map(p => (
          <button
            key={p.id}
            type="button"
            role="tab"
            aria-selected={panel === p.id}
            className={`ts-tab ${panel === p.id ? "active" : ""}`}
            onClick={() => onPanelChange(p.id)}
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* TAB 1: OVERVIEW */}
      {panel === "overview" && (
        <div>
          <div className="ts-metric-ledger">
            {triadMetrics.length > 0
              ? triadMetrics.map(row => {
                  const meta = metaForSituation(row.id);
                  const small = row.d > 0 && row.d < 5;
                  const title = row.id === "man_adv_loss" ? "首杀后丢局率（5v4 丢局）" : row.label;
                  const dots = allSampleRounds.slice(0, 14);
                  return (
                    <button
                      key={row.id}
                      type="button"
                      className={`ts-metric-cell ${row.id === "man_adv_loss" ? "loss" : ""}`}
                      onClick={() => openEvidence(row.id, title)}
                    >
                      <span className="ts-metric-top">
                        <span>{title}</span>
                        <ArrowUpRight />
                      </span>
                      <div className="ts-metric-val-row">
                        <b className="ts-metric-val">
                          {loading ? "—" : small ? `${row.n}/${row.d}` : fmtPct(row.pct)}
                        </b>
                        <span className="ts-metric-den">
                          {row.n} / {row.d} 回合
                        </span>
                        <DeltaBadge pct={row.pct} bench={row.bench_pct} inverse={meta.inverse} />
                      </div>
                      <div className="ts-metric-sub">
                        <span>{meta.unit}</span>
                        <span className="ts-dot-strip" aria-hidden="true">
                          {dots.map(r => (
                            <i key={`${r.map_id}-${r.round_num}`} className={meta.isHit(r) ? "hit" : ""} />
                          ))}
                        </span>
                      </div>
                    </button>
                  );
                })
              : Array.from({ length: 3 }, (_, i) => (
                  <div key={i} className="ts-metric-cell">
                    <Skeleton className="h-16" />
                  </div>
                ))}
          </div>

          {singleMapRibbon && singleMapDetail && (
            <section className="ts-tape-band">
              <div className="ts-tape-head">
                <div className="ts-group">
                  <h2>全图回合走势 · {singleMapDetail.match_name}</h2>
                  <span className="ts-chip">{singleMapRibbon.score}</span>
                </div>
                <div className="ts-legend">
                  <span>{teamTag(team)} 赢局</span>
                  <span className="atk">{teamTag(team)} 丢局</span>
                  <span className="gray">样本外回合</span>
                </div>
              </div>
              <RoundRibbon
                rounds={singleMapRibbon.items}
                roundWinners={singleMapRibbon.winners}
                teamALabel={singleMapRibbon.teamALabel}
                teamBLabel={singleMapRibbon.teamBLabel}
                onSelect={rn => onOpenReplay(singleMapDetail.map_id, rn)}
              />
            </section>
          )}

          <section>
            <div className="ts-section-bar">
              <h2>指标明细与分母</h2>
              <div className="ts-group">
                <span className="ts-tiny">点击「查看回合」打开来源回合抽屉，跨胜负勾选组成队列</span>
                <button type="button" className="ts-text-btn" onClick={() => onPanelChange("spatial")}>
                  空间观察 ↗
                </button>
                <button type="button" className="ts-text-btn" onClick={() => onPanelChange("clusters")}>
                  阵型聚类 ↗
                </button>
              </div>
            </div>
            {loading && !data ? (
              <div className="ts-pane-pad">
                <Skeleton className="h-32" />
              </div>
            ) : (
              <div className="ts-table-scroll">
                <table className="ts-table">
                  <thead>
                    <tr>
                      <th>指标</th>
                      <th>统计口径</th>
                      <th className="right">命中 / 分母</th>
                      <th className="right">比例</th>
                      <th className="right">同地图参考</th>
                      <th className="right">Δ</th>
                      <th className="right">来源证据</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.map(row => {
                      const meta = metaForSituation(row.id);
                      const small = row.d > 0 && row.d < 5;
                      const unit = row.id === "map_record" ? "张地图" : "回合";
                      return (
                        <tr key={row.id} className={small ? "low-sample" : ""}>
                          <td>
                            <b>{row.id === "man_adv_loss" ? "首杀后丢局率（5v4 丢局）" : row.label}</b>
                          </td>
                          <td className="ts-muted">{meta.unit}</td>
                          <td className="right ts-mono">
                            {row.n} / {row.d} {unit}
                          </td>
                          <td className="right ts-mono" style={{ fontWeight: 600 }}>
                            {fmtPct(row.pct)}
                          </td>
                          <td className="right ts-mono ts-muted">
                            {row.id === "map_record" ? "—" : fmtPct(row.bench_pct)}
                          </td>
                          <td className="right">
                            {row.id === "map_record" ? (
                              "—"
                            ) : (
                              <DeltaBadge pct={row.pct} bench={row.bench_pct} inverse={meta.inverse} />
                            )}
                          </td>
                          <td className="right">
                            <button
                              type="button"
                              className="ts-text-btn"
                              disabled={row.d === 0}
                              onClick={() => openEvidence(row.id, row.label)}
                            >
                              查看回合
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {renderObservations(true)}
        </div>
      )}

      {/* TAB 2: SPATIAL (Preserves full HeatmapExplorer + CombatExplorer + CustomRegionEditor) */}
      <div hidden={panel !== "spatial"} className="ts-pane-pad">
        <HeatmapExplorer
          query={query}
          initial={spaceQuery}
          onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))}
          active={active && panel === "spatial"}
          onSamplesChange={sourceRounds => {
            if (roundScope.source === "space") {
              setRounds(sourceRounds);
              setDrawerTitle("空间筛选来源回合");
            }
          }}
          onOpenReplay={onOpenReplay}
          onReview={(title, sourceRounds) => {
            roundsRequest.current?.abort();
            setRoundsLoading(false);
            setDrawerTitle(title);
            setRounds(sourceRounds);
            setActiveKey("heatmap");
            setRoundScope({ source: "space" });
            onPanelChange("samples");
          }}
        />
      </div>

      {/* TAB 3: FORMATION CLUSTERING (Dedicated k-medoids tab) */}
      {panel === "clusters" && (
        <ClusterExplorer
          query={query}
          initial={spaceQuery}
          active={active && panel === "clusters"}
          scopeLabel={scopeLabel}
          onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))}
          onLaunchFilm={onLaunchFilm}
        />
      )}

      {/* TAB 4: TEMPO (First-Kill Band Matrix + Attack Histograms + Site/Region TempoEvidence) */}
      {panel === "tempo" && (
        <div>
          <section style={{ borderBottom: "1px solid var(--line)" }}>
            <div className="ts-section-bar">
              <h2>首杀时段矩阵</h2>
              <span className="ts-tiny">行动开始计 · 点击数字打开来源回合抽屉</span>
            </div>
            <div className="ts-pane-pad" style={{ paddingBlock: 14 }}>
              <table className="ts-tempo-matrix">
                <thead>
                  <tr>
                    <th>首杀方</th>
                    {FK_BANDS.map(b => (
                      <th key={b.label}>{b.label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {[
                    { key: "team", label: teamTag(team), buckets: fkMatrix.mine, mine: true },
                    { key: "opp", label: opponent ? teamTag(opponent) : "对手", buckets: fkMatrix.opp, mine: false },
                  ].map(row => (
                    <tr key={row.key}>
                      <th>{row.label}</th>
                      {FK_BANDS.map((band, i) => {
                        const list = row.buckets[i];
                        const n = list.length;
                        const alpha = n ? (0.12 + 0.34 * (n / fkMatrix.maxCount)).toFixed(2) : "0";
                        return (
                          <td key={band.label}>
                            <button
                              type="button"
                              disabled={!n}
                              style={
                                n
                                  ? {
                                      background: row.mine
                                        ? `rgba(79,196,182,${alpha})`
                                        : `rgba(232,130,100,${alpha})`,
                                      borderColor: row.mine ? "var(--def-line)" : "var(--atk-line)",
                                    }
                                  : undefined
                              }
                              onClick={() =>
                                openEvidence(`tempo_fk|${i}|${row.key}`, `${row.label} · ${band.label} 首杀`, {
                                  customRows: list.map(r => roundToEvidenceRow(r, true)),
                                  single: true,
                                  desc: "在当前样本中，行动阶段首杀发生于所选时段且归属该方。",
                                })
                              }
                            >
                              {n}
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {attack && (
            <section style={{ borderBottom: "1px solid var(--line)" }}>
              <div className="ts-section-bar">
                <h2>整体进攻节奏</h2>
                <span className="ts-tiny">{attack.note}</span>
              </div>
              <div className="ts-pane-pad">
                <div className="ts-metric-ledger" style={{ border: "1px solid var(--line)", marginBottom: 14 }}>
                  {(["fast", "mid", "slow"] as const).map(key => {
                    const row = attack.tempo[key];
                    if (!row) return null;
                    return (
                      <div key={key} className="ts-metric-cell" style={{ cursor: "default" }}>
                        <span className="ts-metric-top">{row.label}（规则分类）</span>
                        <div className="ts-metric-val-row">
                          <b className="ts-metric-val">{fmtPct(row.pct)}</b>
                          <span className="ts-metric-den">
                            {row.n} / {row.d} 回合
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
                    gap: 12,
                    marginBottom: 14,
                  }}
                >
                  <HistPanel title="首次接触" bins={attack.histograms.first_contact} />
                  <HistPanel title="首次击杀" bins={attack.histograms.first_kill} />
                  <HistPanel title="下包时间" bins={attack.histograms.plant} />
                  <HistPanel title="回合结束" bins={attack.histograms.round_end} />
                </div>
                <div className="ts-stat-grid" style={{ border: "1px solid var(--line)" }}>
                  <div>
                    <b>{attack.funnel.atk_rounds}</b>
                    <span>进攻回合</span>
                  </div>
                  <div>
                    <b>{attack.funnel.first_kill}</b>
                    <span>取得首杀（独立计数）</span>
                  </div>
                  <div>
                    <b>{attack.funnel.plant}</b>
                    <span>成功下包（独立计数）</span>
                  </div>
                  <div>
                    <b>{attack.funnel.win}</b>
                    <span>赢下回合（独立计数）</span>
                  </div>
                  <div>
                    <b>
                      {attack.funnel.comeback} / {attack.funnel.first_death}
                    </b>
                    <span>先掉人 → 翻盘</span>
                  </div>
                </div>
              </div>
            </section>
          )}

          <div className="ts-pane-pad">
            <TempoEvidence
              query={query}
              initial={spaceQuery}
              onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))}
              onOpenReplay={onOpenReplay}
            />
          </div>
        </div>
      )}

      {/* TAB 5: SITUATIONS */}
      {panel === "situations" && (
        <div>
          <section>
            <div className="ts-section-bar">
              <h2>关键局面</h2>
              <span className="ts-tiny">点击「查看回合」在抽屉跨胜负勾选片段，或直接进入完整样本表</span>
            </div>
            <div className="ts-table-scroll">
              <table className="ts-table">
                <thead>
                  <tr>
                    <th>局面</th>
                    <th className="right">胜 / 样本</th>
                    <th className="right">胜率</th>
                    <th className="right">同地图参考</th>
                    <th className="right">Δ</th>
                    <th className="right">操作</th>
                  </tr>
                </thead>
                <tbody>
                  {(data?.situations || []).map(row => (
                    <tr key={row.id} className={row.d > 0 && row.d < 5 ? "low-sample" : ""}>
                      <td>
                        <b>{row.label}</b>
                      </td>
                      <td className="right ts-mono">
                        {row.n} / {row.d}
                      </td>
                      <td className="right ts-mono" style={{ fontWeight: 600 }}>
                        {fmtPct(row.pct)}
                      </td>
                      <td className="right ts-mono ts-muted">{fmtPct(row.bench_pct)}</td>
                      <td className="right">
                        <DeltaBadge pct={row.pct} bench={row.bench_pct} />
                      </td>
                      <td className="right">
                        <button
                          type="button"
                          className="ts-text-btn"
                          disabled={row.d === 0}
                          onClick={() => openEvidence(row.id, row.label)}
                        >
                          查看回合
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {!loading && data && data.situations.length === 0 && (
              <p className="ts-empty">当前筛选下没有可统计的关键局面。</p>
            )}
          </section>
          {renderObservations(false)}
        </div>
      )}

      {/* TAB 6: SAMPLES */}
      {panel === "samples" && (
        <section id="source-rounds">
          <div className="ts-section-bar">
            <div className="ts-group">
              <h2>
                {drawerTitle}（{rounds.length}）
              </h2>
              {roundScope.source === "space" && <span className="ts-chip amber">来自空间筛选</span>}
              {roundScope.situation && <span className="ts-chip">{roundScope.situation}</span>}
            </div>
            <div className="ts-group">
              {samplePicks.length > 0 && (
                <button
                  type="button"
                  className="ts-btn"
                  onClick={() =>
                    onLaunchFilm(
                      samplePicks,
                      0,
                      { title: drawerTitle, hit: null, den: rounds.length, scopeLabel },
                      { sourceLabel: "回合样本" },
                    )
                  }
                >
                  <ListVideo />
                  播放已选 {samplePicks.length} 段
                </button>
              )}
              {query && (
                <a className="ts-text-btn" href={api.analysisExportUrl(query)}>
                  <Download />
                  导出 CSV
                </a>
              )}
            </div>
          </div>
          {roundsLoading ? (
            <div className="ts-pane-pad">
              <Skeleton className="h-28" />
            </div>
          ) : rounds.length === 0 ? (
            <div className="ts-pane-pad">
              <EmptyState
                icon={<Crosshair aria-hidden="true" />}
                title={activeKey ? "当前条件没有来源回合" : "选择一个指标开始研究"}
                hint="从表现概览或关键局面点击指标，查看并筛选对应回合。"
              />
            </div>
          ) : (
            <div>
              {rounds.map(row => {
                const evRow = roundToEvidenceRow(row, row.won);
                const checked = samplePicks.some(p => clipRefId(p) === clipRefId(evRow.clip));
                return (
                  <div key={`${row.map_id}-${row.round_num}`} className="ts-round-row">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSamplePick(row)}
                      aria-label={`勾选 ${displayMapName(row.map_name)} R${row.round_num}`}
                      style={{ accentColor: "var(--amber)", width: 15, height: 15 }}
                    />
                    <span className="ts-rnum">{formatRoundNum(row.round_num)}</span>
                    <span className="ts-grow">
                      <b className="ts-mainline">
                        {displayMapName(row.map_name)} vs {row.opponent}
                      </b>
                      <span className="ts-subline">
                        {row.start_date || "—"} · {row.score} · {row.side === "atk" ? "进攻" : "防守"} · 首杀{" "}
                        {row.first_kill_s != null ? `${row.first_kill_s.toFixed(1)}s` : "—"} · 下包{" "}
                        {row.plant_s != null ? `${row.plant_s.toFixed(1)}s` : "—"}
                      </span>
                    </span>
                    <span className={`ts-result ${row.won ? "win" : "loss"}`}>
                      {row.won ? "赢局" : "丢局"}
                    </span>
                    <button
                      type="button"
                      className="ts-ghost"
                      data-round-key={`${row.map_id}:${row.round_num}`}
                      onClick={() =>
                        onLaunchFilm(
                          [evRow.clip],
                          0,
                          { title: drawerTitle, hit: null, den: rounds.length, scopeLabel },
                          { sourceLabel: "回合样本" },
                        )
                      }
                    >
                      回放
                      <ChevronRight size={14} />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      <EvidenceDrawer
        open={drawer.open}
        title={drawer.title}
        desc={drawer.desc}
        scopeLabel={scopeLabel}
        hitCount={drawer.hitCount}
        denCount={drawer.denCount}
        hitLabel={drawer.hitLabel}
        otherLabel={drawer.otherLabel}
        single={drawer.single}
        rows={drawer.rows}
        loading={drawer.loading}
        error={drawer.error}
        group={drawer.group}
        onGroupChange={group => setDrawer(prev => ({ ...prev, group }))}
        picks={drawer.picks}
        onTogglePick={toggleDrawerPick}
        onClearPicks={() => setDrawer(prev => ({ ...prev, picks: [] }))}
        initialScrollTop={drawer.scrollTop}
        onScrollTopChange={scrollTop => setDrawer(prev => ({ ...prev, scrollTop }))}
        onLaunchQueue={launchFromDrawer}
        onOpenSamples={
          !drawer.key.startsWith("tempo_fk|")
            ? () => {
                const key = drawer.key;
                const title = drawer.title;
                const meta = metaForSituation(key);
                setDrawer(prev => ({ ...prev, open: false }));
                loadRounds(title, key, { situation: meta.apiSituation });
              }
            : undefined
        }
        onClose={() => setDrawer(prev => ({ ...prev, open: false }))}
      />
    </main>
  );
}
