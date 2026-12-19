import { pointDifference, RateHeadline } from "../components/RateHeadline";
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ChevronRight,
  Crosshair,
  Download,
  ListVideo,
  Play,
  SlidersHorizontal,
} from "lucide-react";

import {
  api,
  isBackendStartingError,
  type AnalysisPayload,
  type AnalysisQuery,
  type AnalysisRound,
  type DeathEvidenceRow,
  type HistBin,
  type MapDetail,
  type RateStat,
  type ReplayStateTuple,
  type RoundReplayPayload,
  type TeamMapRow,
  type TeamRow,
} from "../api";
import { AgentAvatar } from "../components/AgentAvatar";
import { DateInput } from "../components/DateInput";
import { EvidenceDrawer, type EvidenceRow } from "../components/EvidenceDrawer";
import { RoundRibbon } from "../components/RoundRibbon";
import { EmptyState } from "@/components/EmptyState";
import { Combobox } from "@/components/ui/combobox";
import { SegmentedControl } from "@/components/ui/segmented";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { panels, type ResearchQuery } from "../lib/workspace";
import {
  agentName,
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
  clipRefId,
  type EvidenceDrawerReturn,
  type FilmClipRef,
  type ObservationSnapshot,
} from "../lib/studioStore";
import { TempoEvidence } from "./EventExplorer";
import { HeatmapExplorer } from "./HeatmapExplorer";
import { MapPoolPanel } from "./MapPoolPanel";

const ClusterExplorer = lazy(() => import("./ClusterExplorer").then(m => ({ default: m.ClusterExplorer })));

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
  isHit: (r: AnalysisRound) => boolean;
};

const METRIC_META: Record<string, MetricMeta> = {
  fk_convert: {
    apiSituation: "5v4",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "取得首杀",
    isHit: r => r.won,
  },
  man_adv_loss: {
    apiSituation: "5v4",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "取得首杀",
    isHit: r => r.won,
  },
  fk_rate: {
    apiSituation: "fk_rate",
    hitLabel: "本队首杀",
    otherLabel: "对手首杀",
    unit: "有首杀记录",
    isHit: r => Boolean(r.got_fk),
  },
  round_wr: {
    apiSituation: "round_wr",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "全部回合",
    isHit: r => r.won,
  },
  atk_wr: {
    apiSituation: "atk_wr",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "进攻回合",
    isHit: r => r.won,
  },
  def_wr: {
    apiSituation: "def_wr",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "防守回合",
    isHit: r => r.won,
  },
  pistol: {
    apiSituation: "pistol",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "手枪局",
    isHit: r => r.won,
  },
  comeback_4v5: {
    apiSituation: "4v5",
    hitLabel: "翻盘",
    otherLabel: "落败",
    unit: "先掉人",
    isHit: r => r.won,
  },
  plant_wr: {
    apiSituation: "plant_atk",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "进攻下包后",
    isHit: r => r.won,
  },
  retake: {
    apiSituation: "retake",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "防守回防",
    isHit: r => r.won,
  },
  map_record: {
    apiSituation: "map_record",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "整图",
    isHit: r => r.won,
  },
  full_buy_wr: {
    apiSituation: "full_vs_full",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "长枪对决",
    isHit: r => r.won,
  },
  full_vs_full: {
    apiSituation: "full_vs_full",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "长枪对决",
    isHit: r => r.won,
  },
  pistol_convert: {
    apiSituation: "pistol_convert",
    hitLabel: "转化",
    otherLabel: "失利",
    unit: "赢手枪局下回合",
    isHit: r => r.won,
  },
  thrifty_rate: {
    apiSituation: "force_thrifty",
    hitLabel: "翻盘",
    otherLabel: "落败",
    unit: "强起/半起打长枪",
    isHit: r => r.won,
  },
  force_thrifty: {
    apiSituation: "force_thrifty",
    hitLabel: "翻盘",
    otherLabel: "落败",
    unit: "强起/半起打长枪",
    isHit: r => r.won,
  },
  anti_eco: {
    apiSituation: "anti_eco",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "反经济局",
    isHit: r => r.won,
  },
  even_low: {
    apiSituation: "even_low",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "低装对决",
    isHit: r => r.won,
  },
  trade_rate: {
    apiSituation: "trade_rate",
    hitLabel: "被补",
    otherLabel: "未补",
    unit: "阵亡",
    isHit: r => r.won,
  },
  traded_death: {
    apiSituation: "traded_death",
    hitLabel: "被补",
    otherLabel: "未补",
    unit: "阵亡",
    isHit: r => r.won,
  },
  untraded_death_rate: {
    apiSituation: "untraded_death_rate",
    hitLabel: "未补",
    otherLabel: "被补",
    unit: "阵亡",
    isHit: r => r.won,
  },
  untraded_death: {
    apiSituation: "untraded_death",
    hitLabel: "未补",
    otherLabel: "被补",
    unit: "阵亡",
    isHit: r => r.won,
  },
  opening_death: {
    apiSituation: "opening_death",
    hitLabel: "被补",
    otherLabel: "未补",
    unit: "首死",
    isHit: r => r.won,
  },
  opening_traded: {
    apiSituation: "opening_traded",
    hitLabel: "被补",
    otherLabel: "未补",
    unit: "首死",
    isHit: r => r.won,
  },
  untraded_fk: {
    apiSituation: "untraded_fk",
    hitLabel: "未补",
    otherLabel: "被补",
    unit: "首死",
    isHit: r => r.won,
  },
  site_a: {
    apiSituation: "site_a",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "进攻A点下包",
    isHit: r => r.won,
  },
  site_b: {
    apiSituation: "site_b",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "进攻B点下包",
    isHit: r => r.won,
  },
  site_c: {
    apiSituation: "site_c",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "进攻C点下包",
    isHit: r => r.won,
  },
  def_site_a: {
    apiSituation: "def_site_a",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "防守遇A点下包",
    isHit: r => r.won,
  },
  def_site_b: {
    apiSituation: "def_site_b",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "防守遇B点下包",
    isHit: r => r.won,
  },
  def_site_c: {
    apiSituation: "def_site_c",
    hitLabel: "胜",
    otherLabel: "负",
    unit: "防守遇C点下包",
    isHit: r => r.won,
  },
};

function metaForSituation(id: string): MetricMeta {
  return (
    METRIC_META[id] || {
      apiSituation: id,
      hitLabel: "胜",
      otherLabel: "负",
      unit: "相关回合",
      isHit: r => r.won,
    }
  );
}

const FK_BANDS = [
  { lo: 0, hi: 15, label: "0–15s" },
  { lo: 15, hi: 22, label: "15–22s" },
  { lo: 22, hi: 30, label: "22–30s" },
  { lo: 30, hi: 40, label: "30–40s" },
  { lo: 40, hi: Infinity, label: "40s+" },
];

const PANEL_SHORT_LABELS: Record<string, string> = {
  overview: "概览",
  mappool: "地图池 & BP",
  spatial: "空间观察",
  clusters: "阵型聚类",
  tempo: "进攻节奏",
  situations: "关键局面",
  samples: "回合样本",
};

function fmtPct(pct: number | null | undefined): string {
  if (pct == null || Number.isNaN(pct)) return "—";
  return `${Math.round(pct * 100)}%`;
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

function DeviationCell({
  pct,
  bench,
}: {
  pct: number | null | undefined;
  bench: number | null | undefined;
}) {
  if (pct == null || bench == null || Number.isNaN(pct) || Number.isNaN(bench)) {
    return <span className="ts-mono ts-tiny">—</span>;
  }
  const diff = (pct - bench) * 100;
  const clamped = Math.max(-35, Math.min(35, diff));
  const widthPct = Math.round((Math.abs(clamped) / 35) * 50);
  const pos = diff >= 0;
  const col = Math.abs(diff) < 0.5 ? "var(--ink-3)" : pos ? "var(--pos)" : "var(--neg)";
  return (
    <span className="ts-dev-cell">
      <span className="ts-dev-track ts-desktop-only" aria-hidden="true">
        <span className="ts-dev-zero" />
        <span
          className="ts-dev-fill"
          style={{
            background: col,
            ...(pos ? { left: "50%", width: `${widthPct}%` } : { right: "50%", width: `${widthPct}%` }),
          }}
        />
      </span>
      <span className="ts-mono ts-dev-val" style={{ color: col }}>
        {pointDifference(pct, bench)}
      </span>
    </span>
  );
}

function HistPanel({ title, bins, unit = "回合" }: { title: string; bins: HistBin[]; unit?: string }) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const span = bins[0] ? bins[0].end_s - bins[0].start_s : 5;
  const maxVal = useMemo(() => Math.max(1, ...bins.map(b => b.n || 0)), [bins]);
  const midVal = Math.round(maxVal / 2);
  const hovered = hoveredIdx != null ? bins[hoveredIdx] : null;
  const total = useMemo(() => bins.reduce((acc, b) => acc + (b.raw ?? b.n ?? 0), 0), [bins]);
  const xTicks = useMemo(() => {
    if (!bins.length) return [];
    const last = bins[bins.length - 1];
    const step = Math.max(1, Math.floor((bins.length - 1) / 4));
    const labels: string[] = [];
    for (let i = 0; i < bins.length; i += step) {
      labels.push(`${bins[i].start_s}s`);
    }
    const endLabel = `${last.start_s}s`;
    if (labels[labels.length - 1] !== endLabel) labels.push(endLabel);
    return labels;
  }, [bins]);

  const activeText = hovered
    ? `${span <= 1 ? `${hovered.start_s}s` : `${hovered.start_s}–${hovered.start_s + span}s`} · ${hovered.raw ?? hovered.n} ${unit}`
    : `${total} ${unit}`;

  return (
    <div className="ts-hist-card">
      <div className="ts-hist-head">
        <h3>{title}</h3>
        <span className="ts-hist-readout">{activeText}</span>
      </div>
      <div className="ts-hist-plot">
        <div className="ts-hist-yaxis" aria-hidden="true">
          <span>{maxVal}</span>
          <span>{midVal > 0 && midVal < maxVal ? midVal : ""}</span>
          <span>0</span>
        </div>
        <div className="ts-hist-bars-wrap" onMouseLeave={() => setHoveredIdx(null)}>
          <div className="ts-hist-gridlines" aria-hidden="true">
            <i />
            <i />
            <i />
          </div>
          <div className="ts-hist-bars" role="img" aria-label={`${title}时间分布直方图`}>
            {bins.map((b, idx) => {
              const pct = b.n > 0 ? Math.max(3, Math.round((b.n / maxVal) * 100)) : 0;
              const rangeLabel = span <= 1 ? `${b.start_s}s` : `${b.start_s}–${b.start_s + span}s`;
              return (
                <div
                  key={`${b.start_s}-${idx}`}
                  className={`ts-hist-col ${hoveredIdx === idx ? "active" : ""}`}
                  title={`${rangeLabel}: ${b.raw ?? b.n} ${unit}`}
                  onMouseEnter={() => setHoveredIdx(idx)}
                >
                  {pct > 0 && <span className="ts-hist-bar" style={{ height: `${pct}%` }} />}
                </div>
              );
            })}
          </div>
          <div className="ts-hist-xaxis" aria-hidden="true">
            {xTicks.map((t, i) => (
              <span key={`${t}-${i}`}>{t}</span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

const PLANT_ANCHOR_SITUATIONS = new Set([
  "plant_atk",
  "plant_wr",
  "retake",
  "site_a",
  "site_b",
  "site_c",
  "def_site_a",
  "def_site_b",
  "def_site_c",
]);

function roundToEvidenceRow(r: AnalysisRound, isHit: boolean, situation?: string): EvidenceRow {
  const preferPlant = Boolean(situation && PLANT_ANCHOR_SITUATIONS.has(situation) && r.plant_s != null);
  const anchorS = preferPlant ? r.plant_s! : (r.first_kill_s ?? r.plant_s ?? 0);
  const kind = preferPlant
    ? "plant"
    : r.first_kill_s != null
      ? "kill"
      : r.plant_s != null
        ? "plant"
        : "end";
  const clip = buildClipRef({
    mapId: r.map_id,
    mapName: r.map_name,
    roundNum: r.round_num,
    tMs: anchorS * 1000,
    durationMs: r.duration_s != null ? r.duration_s * 1000 : undefined,
    kind,
    label: preferPlant
      ? `下包 ${formatClock(r.plant_s! * 1000)}`
      : r.first_kill_s != null
        ? `${r.got_fk ? "本队" : "对手"}首杀 ${formatClock(r.first_kill_s * 1000)}`
        : r.plant_s != null
          ? `下包 ${formatClock(r.plant_s * 1000)}`
          : "回合",
    opponent: r.opponent,
    side: r.side,
    won: r.won,
  });
  const why = r.win_type ? ` · ${winTypeLabel(r.win_type)}` : "";
  return {
    clip,
    mapId: r.map_id,
    mapName: r.map_name,
    roundNum: r.round_num,
    title: `${displayMapName(r.map_name)} vs ${r.opponent}`,
    subtitle: `${r.start_date || "—"} · ${r.side === "atk" ? "进攻" : "防守"}${why}`,
    clockMs: anchorS * 1000,
    won: r.won,
    hit: isHit,
  };
}

function deathEventToEvidenceRow(ev: DeathEvidenceRow, invertHit: boolean): EvidenceRow {
  const isHit = invertHit ? !ev.traded : ev.traded;
  const clip = buildClipRef({
    mapId: ev.map_id,
    mapName: ev.map_name,
    roundNum: ev.round_num,
    tMs: ev.action_ms,
    durationMs: ev.duration_s != null ? ev.duration_s * 1000 : undefined,
    kind: "kill",
    actorId: ev.killer_id,
    targetId: ev.victim_id,
    label: `${ev.victim_name} 阵亡${ev.traded ? `（${ev.trader_name} 补枪）` : "（未补）"}`,
    opponent: ev.opponent,
    side: ev.side,
    won: ev.won,
  });
  return {
    clip,
    mapId: ev.map_id,
    mapName: ev.map_name,
    roundNum: ev.round_num,
    title: `${ev.victim_name} ← ${ev.killer_name}`,
    subtitle: `${displayMapName(ev.map_name)} vs ${ev.opponent} · ${ev.traded ? `${ev.trader_name} 补枪` : "未补"}${ev.opening ? " · 首死" : ""}`,
    clockMs: ev.action_ms,
    won: ev.won,
    hit: isHit,
  };
}

type DrawerState = {
  open: boolean;
  key: string;
  title: string;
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
  hitLabel: "胜",
  otherLabel: "负",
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
  const [wholeMapLoading, setWholeMapLoading] = useState(false);
  const [singleMapDetail, setSingleMapDetail] = useState<MapDetail | null>(null);
  const [allSampleRounds, setAllSampleRounds] = useState<AnalysisRound[]>([]);
  const [sampleDeaths, setSampleDeaths] = useState<DeathEvidenceRow[]>([]);
  const [sampleEvidenceUnit, setSampleEvidenceUnit] = useState<"round" | "death">("round");
  const [sampleWarning, setSampleWarning] = useState("");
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
  const [eco, setEco] = useState(initial.eco || "");
  const [patch, setPatch] = useState(initial.patch || "");
  const [comp, setComp] = useState(initial.comp || "");
  const [side, setSide] = useState<"all" | "atk" | "def">(
    initial.side === "atk" || initial.side === "def" ? initial.side : "all",
  );
  const [moreFilters, setMoreFilters] = useState(
    Boolean(
      initial.date_from ||
        initial.date_to ||
        initial.tier ||
        initial.opponent ||
        initial.eco ||
        initial.patch ||
        initial.comp,
    ),
  );

  const [data, setData] = useState<AnalysisPayload | null>(null);
  const [rounds, setRounds] = useState<AnalysisRound[]>([]);
  const [samplePicks, setSamplePicks] = useState<FilmClipRef[]>([]);
  const [activeKey, setActiveKey] = useState<string>("");
  const [drawerTitle, setDrawerTitle] = useState("回合样本");
  const [error, setError] = useState("");
  const [backendStarting, setBackendStarting] = useState(false);
  const [autoRetryCount, setAutoRetryCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const roundsRequest = useRef<AbortController | null>(null);
  const evidenceRequest = useRef<AbortController | null>(null);
  const [roundsLoading, setRoundsLoading] = useState(false);
  const [plantView, setPlantView] = useState<"atk" | "def">("atk");
  const [drawer, setDrawer] = useState<DrawerState>(EMPTY_DRAWER);

  // Overview Right-Column Live 2D Tactical Preview state
  const [previewTarget, setPreviewTarget] = useState<AnalysisRound | null>(null);
  const [previewReplay, setPreviewReplay] = useState<RoundReplayPayload | null>(null);
  const [previewMs, setPreviewMs] = useState(15_000);
  const [showTrails, setShowTrails] = useState(true);
  const [showCones, setShowCones] = useState(true);
  const [basemapTick, setBasemapTick] = useState(0);
  const previewCanvasRef = useRef<HTMLCanvasElement>(null);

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
      eco: eco || undefined,
      patch: patch || undefined,
      comp: comp || undefined,
      side,
    };
  }, [team, mapsTeam, mapName, lastN, dateFrom, dateTo, tier, opponent, eco, patch, comp, side]);

  const sideText = side === "atk" ? "进攻" : side === "def" ? "防守" : "全部";
  const scopeLabel = useMemo(() => {
    const ecoText =
      eco === "full_vs_full"
        ? "长枪对决"
        : eco === "pistol"
          ? "手枪局"
          : eco === "anti_eco"
            ? "反经济局"
            : eco === "even_low"
              ? "低装对决"
              : eco === "force_thrifty"
                ? "强起翻盘"
                : eco === "unknown"
                  ? "经济未知"
                  : eco;
    return [
      teamTag(team),
      displayMapName(mapName),
      sideText,
      opponent ? `vs ${teamTag(opponent)}` : lastN === "all" ? "全部" : `近 ${lastN} 图`,
      tier || "",
      ecoText || "",
      patch ? `v${patch}` : "",
      comp ? `阵容:${comp}` : "",
      dateFrom || dateTo ? `${dateFrom || "…"}~${dateTo || "…"}` : "",
    ]
      .filter(Boolean)
      .join(" · ");
  }, [team, mapName, sideText, opponent, lastN, tier, eco, patch, comp, dateFrom, dateTo]);

  useEffect(() => {
    const controller = new AbortController();
    api
      .teams(controller.signal)
      .then(rows => {
        if (controller.signal.aborted) return;
        setBackendStarting(false);
        setAutoRetryCount(0);
        setTeams(rows);
        setTeam(current => current || rows[0]?.name || "");
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        if (isBackendStartingError(err)) {
          setBackendStarting(true);
          setError("");
          setAutoRetryCount(c => c + 1);
        } else {
          setBackendStarting(false);
          setError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => controller.abort();
  }, [retry]);

  useEffect(() => {
    if (!backendStarting || autoRetryCount <= 0 || autoRetryCount > 5) return;
    const delayMs = Math.min(6000, 1500 + autoRetryCount * 1000);
    const id = window.setTimeout(() => setRetry(v => v + 1), delayMs);
    return () => window.clearTimeout(id);
  }, [backendStarting, autoRetryCount]);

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
    setSampleDeaths([]);
    setSampleEvidenceUnit("round");
    setSampleWarning("");
    setSamplePicks([]);
    setActiveKey("");
    setRoundsLoading(false);
    setData(null);
    setSingleMapDetail(null);
    setAllSampleRounds([]);
    setPreviewTarget(null);
    setPreviewReplay(null);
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
        const lead =
          roundRes.rounds.find(r => r.got_fk && !r.won) || roundRes.rounds[0] || null;
        if (lead) {
          setPreviewTarget(lead);
          setPreviewMs(
            lead.first_kill_s != null ? Math.max(0, Math.round(lead.first_kill_s * 1000)) : 15_000,
          );
        }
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

  // Load 2D replay for previewTarget
  useEffect(() => {
    if (!previewTarget || panel !== "overview") return;
    const ctrl = new AbortController();
    api
      .roundReplay(previewTarget.map_id, previewTarget.round_num, ctrl.signal)
      .then(rep => {
        if (!ctrl.signal.aborted) setPreviewReplay(rep);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setPreviewReplay(null);
      });
    return () => ctrl.abort();
  }, [previewTarget, panel]);

  const redrawPreview = useCallback(() => {
    const canvas = previewCanvasRef.current;
    if (!canvas) return;
    const activeMap = previewReplay?.map_name || mapName;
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
          const pts = track?.p || [];
          const pos = samplePosAt(pts, previewMs);
          if (!pos) return null;
          const [ux, uy] = ribToUnit(pos.x, pos.y, bounds, previewReplay.map_name);
          const heading =
            pos.vx != null && pos.vy != null
              ? ribHeadingToPlotAngle(pos.vx, pos.vy, bounds, previewReplay.map_name)
              : null;
          const trail = showTrails
            ? pts
                .filter(pt => pt[0] <= previewMs && pt[0] >= Math.max(0, previewMs - 10_000))
                .map(pt => ribToUnit(pt[1], pt[2], bounds, previewReplay.map_name))
            : [];
          return {
            id: p.id,
            name: p.name,
            team: p.team,
            agent: p.agent,
            x: ux,
            y: uy,
            alive: sampleAliveAt(track?.s || [], previewMs),
            heading,
            trail,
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
      trails: showTrails,
      facing: showCones,
      onAssetReady: () => setBasemapTick(t => t + 1),
    });
  }, [previewReplay, previewMs, mapName, showTrails, showCones]);

  useEffect(() => {
    redrawPreview();
  }, [redrawPreview, basemapTick]);

  useEffect(() => {
    const canvas = previewCanvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => redrawPreview());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [redrawPreview]);

  useEffect(() => {
    const q: Record<string, string> = { view: "team", ...spaceQuery, ...roundScope };
    if (team) q.team = team;
    if (mapName) q.map = mapName;
    if (lastN) q.last_n = lastN;
    if (dateFrom) q.date_from = dateFrom;
    if (dateTo) q.date_to = dateTo;
    if (tier) q.tier = tier;
    if (opponent) q.opponent = opponent;
    if (eco) q.eco = eco;
    if (patch) q.patch = patch;
    if (comp) q.comp = comp;
    if (side !== "all") q.side = side;
    onQueryChange(q);
  }, [team, mapName, lastN, dateFrom, dateTo, tier, opponent, eco, patch, comp, side, spaceQuery, roundScope, onQueryChange]);

  const loadRounds = useCallback(
    (title: string, key: string, extra: { situation?: string; won?: boolean }) => {
      if (!query) return;
      roundsRequest.current?.abort();
      const controller = new AbortController();
      roundsRequest.current = controller;
      setRoundsLoading(true);
      setRounds([]);
      setSampleDeaths([]);
      setSampleEvidenceUnit("round");
      setSampleWarning("");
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
          if (controller.signal.aborted) return;
          setRounds(payload.rounds);
          if (payload.evidence_unit === "death") {
            setSampleEvidenceUnit("death");
            if (payload.evidence_available === false) {
              setSampleDeaths([]);
              setSampleWarning(payload.evidence_warning || "逐阵亡补枪明细不可用，请重建事实表。");
            } else {
              setSampleDeaths(payload.death_events || []);
              setSampleWarning("");
            }
          } else {
            setSampleEvidenceUnit("round");
            setSampleDeaths([]);
            setSampleWarning("");
          }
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

  const openEvidence = useCallback(
    (
      metricId: string,
      title: string,
      options?: {
        initialGroup?: "hit" | "other" | "all";
        initialPicks?: FilmClipRef[];
        initialScrollTop?: number;
        customRows?: EvidenceRow[];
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
          if (res.evidence_unit === "death") {
            if (res.evidence_available === false) {
              setDrawer(prev => ({
                ...prev,
                rows: [],
                hitCount: 0,
                denCount: 0,
                loading: false,
                error: res.evidence_warning || "逐阵亡补枪明细不可用，请重建 rounds.parquet。",
              }));
              return;
            }
            if (Array.isArray(res.death_events)) {
              const invertHit =
                meta.apiSituation === "untraded_death" ||
                meta.apiSituation === "untraded_death_rate" ||
                meta.apiSituation === "untraded_fk";
              const evRows = res.death_events.map(ev => deathEventToEvidenceRow(ev, invertHit));
              const hitCount = res.evidence_summary?.hit ?? evRows.filter(r => r.hit).length;
              const denCount = res.evidence_summary?.den ?? evRows.length;
              setDrawer(prev => ({
                ...prev,
                rows: evRows,
                hitCount,
                denCount,
                loading: false,
              }));
              return;
            }
          }
          const evRows = res.rounds.map(r =>
            roundToEvidenceRow(r, meta.isHit(r), meta.apiSituation),
          );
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
          if (who === "all") return inBand;
          return inBand && (who === "team" ? Boolean(r.got_fk) : Boolean(r.lost_fk));
        });
        openEvidence(restoreEvidence.key, restoreEvidence.title, {
          customRows: matched.map(r => roundToEvidenceRow(r, true)),
          single: true,
          initialGroup: "all",
          initialPicks: restoreEvidence.picks,
          initialScrollTop: restoreEvidence.scrollTop,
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
    if (!query) {
      setWholeMapLoading(false);
      return;
    }
    const controller = new AbortController();
    setWholeMap(null);
    setWholeMapLoading(true);
    api
      .analysis({ ...query, side: "all" }, controller.signal)
      .then(res => {
        if (!controller.signal.aborted) setWholeMap(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!controller.signal.aborted) setWholeMapLoading(false);
      });
    return () => controller.abort();
  }, [
    query?.team,
    query?.map,
    query?.last_n,
    query?.date_from,
    query?.date_to,
    query?.tier,
    query?.opponent,
    query?.eco,
    query?.patch,
    query?.comp,
    retry,
  ]);

  const restoredRounds = useRef(false);
  useEffect(() => {
    if (!query || !data || panel !== "samples" || roundsLoading || rounds.length || restoredRounds.current) return;
    if (roundScope.source === "space") return;
    restoredRounds.current = true;
    loadRounds(
      roundScope.situation ? "指标回合" : "全部回合",
      roundScope.situation || "all",
      {
        situation: roundScope.situation || undefined,
        won: roundScope.won ? roundScope.won === "true" : undefined,
      },
    );
  }, [query, data, panel, roundsLoading, rounds.length, roundScope, loadRounds]);

  const scopeKey = JSON.stringify([team, mapName, lastN, dateFrom, dateTo, tier, opponent, eco, patch, comp, side]);
  const previousScope = useRef(scopeKey);
  useEffect(() => {
    if (previousScope.current === scopeKey) return;
    previousScope.current = scopeKey;
    evidenceRequest.current?.abort();
    roundsRequest.current?.abort();
    restoredRounds.current = false;
    setRounds([]);
    setRoundScope({ source: "", situation: "", won: "" });
    setDrawer(EMPTY_DRAWER);
  }, [scopeKey]);

  const opponents = [...new Set([...opponentOptions, ...(opponent ? [opponent] : [])])].sort();
  const attack = data?.attack;

  // Clean positive-rate metrics (explicitly exclude redundant man_adv_loss / "丢局率")
  const wholeMapRecord = wholeMap?.metrics.find(m => m.id === "map_record");
  const wholeMapPending = side !== "all" && wholeMapLoading && !wholeMapRecord;

  const rawMetrics: RateStat[] = useMemo(() => {
    const base = (data?.metrics ?? [])
      .filter(row => row.id !== "man_adv_loss")
      .map(row =>
        row.id === "map_record"
          ? {
              ...row,
              ...(wholeMapRecord || (side === "all" ? {} : { n: 0, d: 0, pct: null })),
              label: "整图胜率",
              bench_pct: null,
            }
          : row.id === "pistol"
            ? { ...row, label: "手枪局胜率" }
            : row,
      );
    const retakeSit = data?.situations?.find(s => s.id === "retake");
    if (retakeSit && !base.some(m => m.id === "retake")) {
      base.push({ ...retakeSit, label: "回防胜率" });
    }
    return base;
  }, [data, wholeMapRecord, side]);

  const byId = useMemo(() => Object.fromEntries(rawMetrics.map(m => [m.id, m])), [rawMetrics]);

  // 6-item typographic headline strip (positive rates only)
  const headlineMetrics = useMemo(() => {
    const postPlantId = side === "def" ? "retake" : "plant_wr";
    const order = ["round_wr", "fk_rate", "fk_convert", "comeback_4v5", postPlantId, "pistol"];
    return order.map(id => byId[id]).filter((x): x is RateStat => Boolean(x));
  }, [byId, side]);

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

  const fkMatrix = useMemo(() => {
    const mine = FK_BANDS.map(b =>
      allSampleRounds.filter(r => r.got_fk && r.first_kill_s != null && r.first_kill_s >= b.lo && r.first_kill_s < b.hi),
    );
    const opp = FK_BANDS.map(b =>
      allSampleRounds.filter(r => r.lost_fk && r.first_kill_s != null && r.first_kill_s >= b.lo && r.first_kill_s < b.hi),
    );
    const maxCount = Math.max(1, ...mine.map(x => x.length), ...opp.map(x => x.length));
    const maxStack = Math.max(1, ...FK_BANDS.map((_, i) => mine[i].length + opp[i].length));
    return { mine, opp, maxCount, maxStack };
  }, [allSampleRounds]);

  const fkMissedRounds = useMemo(
    () => allSampleRounds.filter(r => r.got_fk && !r.won).slice(0, 6),
    [allSampleRounds],
  );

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
    onLaunchFilm(clips, 0, snap, { sourceLabel: "回合样本", evidenceReturn: evReturn });
  };

  const toggleSamplePick = (r: AnalysisRound) => {
    const clip = roundToEvidenceRow(r, r.won, roundScope.situation || undefined).clip;
    const id = clipRefId(clip);
    setSamplePicks(prev =>
      prev.some(p => clipRefId(p) === id) ? prev.filter(p => clipRefId(p) !== id) : [...prev, clip],
    );
  };

  const toggleSampleClipPick = (clip: FilmClipRef) => {
    const id = clipRefId(clip);
    setSamplePicks(prev =>
      prev.some(p => clipRefId(p) === id) ? prev.filter(p => clipRefId(p) !== id) : [...prev, clip],
    );
  };

  const resetSpaceSelection = () => {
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
  };

  const teamOptions = useMemo(
    () =>
      teams.map(r => ({
        value: r.name,
        label: r.name,
        meta: `${r.maps} 图`,
        keywords: teamTag(r.name),
      })),
    [teams],
  );

  const mapOptions = useMemo(
    () =>
      maps.map(r => ({
        value: r.map_name,
        label: displayMapName(r.map_name),
        meta: `${r.maps} 图`,
      })),
    [maps],
  );

  const filterCount = [dateFrom, dateTo, tier, opponent, eco, patch, comp].filter(Boolean).length;
  const rangeOptions = [
    { value: "5", label: "近 5 图" },
    { value: "10", label: "近 10 图" },
    { value: "20", label: "近 20 图" },
    { value: "all", label: "全部" },
  ];

  const previewDurMs = Math.max(1000, previewReplay?.duration_ms || 100_000);

  return (
    <main
      className="ts-sheet"
      data-research-title={`${team || "战队"} · ${displayMapName(mapName)}`}
      data-research-summary={data ? `${data.sample.maps} 图 · ${data.sample.rounds} 回合` : ""}
    >
      {/* Identity + Inline Controls */}
      <header className="ts-ed-head">
        <div>
          <div className="ts-ed-meta">
            <span>{tier || "VCT / VCL"}</span>
            {data && (
              <>
                <span>·</span>
                <span>{data.sample.maps} 图</span>
                <span>·</span>
                <span>{data.sample.rounds} 回合</span>
                {data.sample.date_from && (
                  <>
                    <span>·</span>
                    <span>
                      {data.sample.date_from} — {data.sample.date_to}
                    </span>
                  </>
                )}
              </>
            )}
          </div>
          <div className="ts-ed-title-row">
            <h1>{team || "战队"}</h1>
            {mapName && <span className="ts-ed-map-sub">{displayMapName(mapName)}</span>}
          </div>
        </div>

        <div className="ts-ed-controls">
          <Combobox
            ariaLabel="研究战队"
            value={team}
            options={teamOptions}
            placeholder="选择战队"
            searchPlaceholder="筛选战队"
            onValueChange={val => {
              setTeam(val);
              resetSpaceSelection();
            }}
            className="w-[180px]"
          />

          <Combobox
            ariaLabel="研究地图"
            value={mapName}
            options={mapOptions}
            placeholder="地图"
            searchable={false}
            disabled={mapsTeam !== team}
            onValueChange={val => {
              setMapName(val);
              resetSpaceSelection();
            }}
            className="w-[122px]"
          />

          <Combobox
            ariaLabel="样本范围"
            value={lastN}
            options={rangeOptions}
            searchable={false}
            onValueChange={setLastN}
            className="w-[100px]"
            menuClassName="ts-range-menu"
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
            className={`ts-ghost ${moreFilters ? "active" : ""}`}
            onClick={() => setMoreFilters(v => !v)}
            aria-expanded={moreFilters}
          >
            <SlidersHorizontal />
            更多筛选{filterCount > 0 && ` (${filterCount})`}
          </button>

          {query && (
            <a className="ts-text-btn" href={api.analysisExportUrl(query)}>
              <Download />
              导出 CSV
            </a>
          )}
        </div>
      </header>

      {/* Optional Extended Filters Row (Date / Tier / Opponent / Eco / Patch / Comp) */}
      {moreFilters && (
        <section className="ts-ed-more-filters ts-anim-in" aria-label="更多筛选">
          <div className="ts-field">
            <span>开始日期</span>
            <DateInput
              ariaLabel="开始日期"
              value={dateFrom}
              max={dateTo || undefined}
              onChange={v => {
                if (v && dateTo && v > dateTo) {
                  setError("开始日期不能晚于结束日期");
                  return;
                }
                setError("");
                setDateFrom(v);
              }}
            />
          </div>
          <div className="ts-field">
            <span>结束日期</span>
            <DateInput
              ariaLabel="结束日期"
              value={dateTo}
              min={dateFrom || undefined}
              onChange={v => {
                if (dateFrom && v && dateFrom > v) {
                  setError("开始日期不能晚于结束日期");
                  return;
                }
                setError("");
                setDateTo(v);
              }}
            />
          </div>
          <div className="ts-field">
            <span>赛事级别</span>
            <Select
              value={tier || "all"}
              onValueChange={v => setTier(v === "all" ? "" : v)}
            >
              <SelectTrigger aria-label="赛事级别">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部</SelectItem>
                <SelectItem value="VCT">VCT</SelectItem>
                <SelectItem value="VCL">VCL</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="ts-field">
            <span>对手</span>
            <Select
              value={opponent || "all"}
              onValueChange={v => setOpponent(v === "all" ? "" : v)}
            >
              <SelectTrigger aria-label="对手筛选">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部对手</SelectItem>
                {opponents.map(name => (
                  <SelectItem key={name} value={name}>
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="ts-field">
            <span>经济层级</span>
            <Select
              value={eco || "all"}
              onValueChange={v => setEco(v === "all" ? "" : v)}
            >
              <SelectTrigger aria-label="经济层级">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部经济</SelectItem>
                <SelectItem value="pistol">手枪局</SelectItem>
                <SelectItem value="full_vs_full">长枪对决</SelectItem>
                <SelectItem value="anti_eco">反经济局</SelectItem>
                <SelectItem value="force_thrifty">强起翻盘</SelectItem>
                <SelectItem value="even_low">低装对决</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="ts-field">
            <span>版本</span>
            <Select
              value={patch || "all"}
              onValueChange={v => setPatch(v === "all" ? "" : v)}
            >
              <SelectTrigger aria-label="版本筛选">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部版本</SelectItem>
                {(data?.available_patches || []).map(p => (
                  <SelectItem key={p} value={p}>
                    {p}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          {comp && (
            <button
              type="button"
              className="ts-ghost active"
              onClick={() => setComp("")}
              title="清除当前阵容筛选"
            >
              阵容：{comp.split(",").map(agentName).join("/").slice(0, 14)} ×
            </button>
          )}
          <button
            type="button"
            className="ts-ghost"
            disabled={!filterCount}
            onClick={() => {
              setDateFrom("");
              setDateTo("");
              setTier("");
              setOpponent("");
              setEco("");
              setPatch("");
              setComp("");
            }}
          >
            清除更多筛选
          </button>
        </section>
      )}

      {backendStarting && (
        <div role="status" className="ts-alert ts-alert-status">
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
              setRetry(v => v + 1);
            }}
          >
            立即重试
          </button>
        </div>
      )}

      {error && !backendStarting && (
        <div role="alert" className="ts-alert">
          <AlertTriangle size={15} />
          <span className="ts-grow">{error}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(v => v + 1)}>
            重试
          </button>
        </div>
      )}

      {/* Understated Hairline Sub-Tabs */}
      <div className="ts-tabs">
        <div className="ts-tabs-list" role="tablist" aria-label="战队研究页签">
          {panels.map(p => (
            <button
              key={p.id}
              type="button"
              role="tab"
              aria-selected={panel === p.id}
              className={`ts-tab ${panel === p.id ? "active" : ""}`}
              onClick={() => onPanelChange(p.id)}
            >
              {PANEL_SHORT_LABELS[p.id] || p.label}
            </button>
          ))}
        </div>
      </div>

      {/* ================= TAB 1: OVERVIEW ================= */}
      {panel === "overview" && (
        <div>
          {/* 6-Item Typographic Headline Strip */}
          <section className="ts-headline-strip" aria-label="核心指标">
            {headlineMetrics.length > 0
              ? headlineMetrics.map(row => (
                  <RateHeadline
                    key={row.id}
                    label={row.label}
                    stat={row}
                    loading={loading}
                    onClick={() => openEvidence(row.id, row.label)}
                  />
                ))
              : Array.from({ length: 6 }, (_, i) => (
                  <div key={i} className="ts-headline-cell">
                    <Skeleton className="h-12" />
                  </div>
                ))}
          </section>

          {/* Single-Map Broadcast Round Tape */}
          {singleMapRibbon && singleMapDetail && (
            <section className="ts-tape-band">
              <div className="ts-group">
                <strong className="ts-tape-title">{singleMapDetail.match_name}</strong>
                <span className="ts-mono ts-tiny">{singleMapRibbon.score}</span>
              </div>
              <RoundRibbon
                rounds={singleMapRibbon.items}
                activeRound={previewTarget?.map_id === singleMapDetail.map_id ? previewTarget.round_num : null}
                roundWinners={singleMapRibbon.winners}
                teamALabel={singleMapRibbon.teamALabel}
                teamBLabel={singleMapRibbon.teamBLabel}
                onSelect={rn => {
                  const found = allSampleRounds.find(r => r.round_num === rn);
                  if (found) {
                    setPreviewTarget(found);
                    setPreviewMs(found.first_kill_s != null ? Math.round(found.first_kill_s * 1000) : 15_000);
                  } else {
                    onOpenReplay(singleMapDetail.map_id, rn);
                  }
                }}
              />
            </section>
          )}

          {/* Main 2-Column Editorial Grid */}
          <section className="ts-editorial-grid">
            {/* Left 7 Cols: Comparative Metrics Table + First-Kill Timing Chart */}
            <div className="ts-ed-col-left">
              <div>
                <div className="ts-ed-section-head">
                  <h2>同图对比</h2>
                  <button type="button" className="ts-text-btn" onClick={() => onPanelChange("situations")}>
                    关键局面 →
                  </button>
                </div>

                {loading && !data ? (
                  <Skeleton className="h-48" />
                ) : (
                  <div className="ts-table-scroll">
                    <table className="ts-table">
                      <thead>
                        <tr>
                          <th>指标</th>
                          <th className="right">命中 / 样本</th>
                          <th className="right">比率</th>
                          <th className="right ts-desktop-only">同图均值</th>
                          <th className="right">差值（百分点）</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rawMetrics.map(row => {
                          const isPendingMapRecord = row.id === "map_record" && wholeMapPending;
                          const small = !isPendingMapRecord && row.d > 0 && row.d < 5;
                          return (
                            <tr
                              key={row.id}
                              className={`clickable ${small ? "low-sample" : ""}`}
                              onClick={() => !isPendingMapRecord && row.d > 0 && openEvidence(row.id, row.label)}
                            >
                              <td className="cell-label">{row.label}</td>
                              <td className="right ts-mono cell-muted">
                                {isPendingMapRecord ? "…" : `${row.n} / ${row.d}`}
                              </td>
                              <td className="right ts-mono cell-strong">
                                {isPendingMapRecord ? "…" : small ? "—" : fmtPct(row.pct)}
                              </td>
                              <td className="right ts-mono ts-desktop-only cell-faint">
                                {row.id === "map_record" ? "—" : fmtPct(row.bench_pct)}
                              </td>
                              <td className="right">
                                {row.id === "map_record" ? (
                                  <span className="ts-mono ts-tiny">—</span>
                                ) : (
                                  <DeviationCell pct={row.pct} bench={row.bench_pct} />
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* Minimalist Monochrome First-Kill Histogram */}
              <div className="ts-ed-divider">
                <div className="ts-ed-section-head">
                  <h2>首杀时段分布</h2>
                  <div className="ts-ed-legend">
                    <span className="ts-ed-legend-item">
                      <i className="ts-ed-swatch" />
                      本队
                    </span>
                    <span className="ts-ed-legend-item">
                      <i className="ts-ed-swatch alt" />
                      对手
                    </span>
                  </div>
                </div>

                <div className="ts-fk-bars">
                  {FK_BANDS.map((band, i) => {
                    const teamCount = fkMatrix.mine[i].length;
                    const oppCount = fkMatrix.opp[i].length;
                    const total = teamCount + oppCount;
                    const tH = Math.round((teamCount / fkMatrix.maxStack) * 76);
                    const oH = Math.round((oppCount / fkMatrix.maxStack) * 76);
                    const bandRounds = [...fkMatrix.mine[i], ...fkMatrix.opp[i]];
                    return (
                      <button
                        key={band.label}
                        type="button"
                        disabled={!total}
                        className="ts-fk-col"
                        onClick={() =>
                          openEvidence(`tempo_fk|${i}|all`, `${band.label} 首杀`, {
                            customRows: bandRounds.map(r => roundToEvidenceRow(r, Boolean(r.got_fk))),
                            single: true,
                          })
                        }
                      >
                        <span className="ts-mono ts-tiny ts-fk-count">
                          {total || ""}
                        </span>
                        <span className="ts-fk-stack">
                          {oppCount > 0 && <i className="ts-fk-bar opp" style={{ height: oH }} />}
                          {teamCount > 0 && <i className="ts-fk-bar" style={{ height: tH }} />}
                        </span>
                        <span className="ts-mono ts-fk-label">
                          {band.label}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Right 5 Cols: Constant-Dark Live 2D Tactical Map + Unconverted FK Rounds */}
            <aside className="ts-ed-col-right">
              <div className="ts-preview-card">
                <div className="ts-preview-head">
                  <div className="ts-group">
                    <span className="ts-mono ts-preview-rnum">
                      {previewTarget ? formatRoundNum(previewTarget.round_num) : "—"}
                    </span>
                    <span className="ts-tiny">
                      {previewTarget
                        ? `${previewTarget.got_fk && !previewTarget.won ? "首杀后失利" : previewTarget.won ? "胜" : "负"}${previewTarget.win_type ? ` · ${winTypeLabel(previewTarget.win_type)}` : ""}`
                        : displayMapName(mapName)}
                    </span>
                  </div>
                  <div className="ts-group">
                    <button
                      type="button"
                      className={`ts-text-btn ts-toggle-link ${showTrails ? "active" : ""}`}
                      onClick={() => setShowTrails(v => !v)}
                    >
                      轨迹
                    </button>
                    <button
                      type="button"
                      className={`ts-text-btn ts-toggle-link ${showCones ? "active" : ""}`}
                      onClick={() => setShowCones(v => !v)}
                    >
                      朝向
                    </button>
                  </div>
                </div>

                <div className="ts-map-frame">
                  <canvas
                    ref={previewCanvasRef}
                    className="ts-map-canvas"
                    aria-label="当前回合二维站位预览"
                  />
                  <span className="ts-map-hud-tl">T+{formatClock(previewMs)}</span>
                  {previewReplay && (
                    <span className="ts-map-hud-br">
                      {previewReplay.score_before[0]} : {previewReplay.score_before[1]}
                    </span>
                  )}
                </div>

                <div className="ts-preview-scrubber">
                  <input
                    type="range"
                    min={0}
                    max={previewDurMs}
                    step={500}
                    value={Math.min(previewMs, previewDurMs)}
                    onChange={e => setPreviewMs(Number(e.target.value))}
                    aria-label="预览时间轴"
                    className="ts-preview-range"
                  />
                  <button
                    type="button"
                    className="ts-ghost"
                    disabled={!previewTarget}
                    onClick={() =>
                      previewTarget &&
                      onOpenReplay(previewTarget.map_id, previewTarget.round_num, previewMs / 1000)
                    }
                  >
                    <Play size={12} />
                    回放
                  </button>
                </div>
              </div>

              {/* Unconverted First-Kill Rounds */}
              <div className="ts-ed-divider-sm">
                <div className="ts-ed-section-head">
                  <h3>首杀后失利</h3>
                  <button
                    type="button"
                    className="ts-text-btn"
                    onClick={() => openEvidence("fk_convert", "首杀转化率", { initialGroup: "other" })}
                  >
                    全部 →
                  </button>
                </div>
                {fkMissedRounds.length === 0 ? (
                  <p className="ts-empty compact">
                    没有首杀后失利的回合
                  </p>
                ) : (
                  <div>
                    {fkMissedRounds.map(r => {
                      const activeRow =
                        previewTarget?.map_id === r.map_id && previewTarget?.round_num === r.round_num;
                      return (
                        <button
                          key={`${r.map_id}:${r.round_num}`}
                          type="button"
                          className={`ts-round-row ${activeRow ? "active" : ""}`}
                          onClick={() => {
                            setPreviewTarget(r);
                            setPreviewMs(r.first_kill_s != null ? Math.round(r.first_kill_s * 1000) : 15_000);
                          }}
                        >
                          <span className={`ts-rnum ${activeRow ? "is-active" : ""}`}>
                            {formatRoundNum(r.round_num)}
                          </span>
                          <span className="ts-mono ts-tiny">
                            {r.first_kill_s != null ? `T+${formatClock(r.first_kill_s * 1000)}` : "—"}
                          </span>
                          <span className="ts-grow ts-tiny ts-row-meta">
                            vs {r.opponent}
                            {r.win_type ? ` · ${winTypeLabel(r.win_type)}` : ""}
                          </span>
                          <ChevronRight size={14} className="ts-row-chev" />
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </aside>
          </section>

          {/* Deep Analytics: Economy / Trade / Plant Sites / Compositions */}
          {data && (data.eco_breakdown?.length || data.trade_summary || data.comps?.length) ? (
            <section className="ts-deep-grid" aria-label="深度战术拆解">
              {/* Economy Tiers */}
              {data.eco_breakdown && data.eco_breakdown.some(e => e.d > 0) && (
                <div className="ts-deep-card">
                  <div className="ts-ed-section-head">
                    <h3>经济分层胜率</h3>
                    <span className="ts-tiny">竖线为同图基准</span>
                  </div>
                  <div className="ts-eco-rows">
                    {data.eco_breakdown
                      .filter(row => row.d > 0)
                      .map(row => {
                        const pctVal = row.pct != null ? Math.round(row.pct * 100) : 0;
                        const benchVal = row.bench_pct != null ? Math.round(row.bench_pct * 100) : null;
                        const small = row.d < 5;
                        return (
                          <button
                            key={row.id}
                            type="button"
                            className="ts-eco-row"
                            onClick={() => openEvidence(row.id, row.label)}
                          >
                            <span className="eco-label">{row.label}</span>
                            <span className="eco-track" aria-hidden="true">
                              <i
                                className={
                                  benchVal != null && pctVal > benchVal
                                    ? "pos"
                                    : benchVal != null && pctVal < benchVal
                                      ? "neg"
                                      : ""
                                }
                                style={{ width: `${pctVal}%` }}
                              />
                              {benchVal != null && <b className="eco-bench" style={{ left: `${benchVal}%` }} />}
                            </span>
                            <span className="ts-mono eco-val">
                              {small ? "—" : `${pctVal}%`}
                            </span>
                            <span className="ts-mono ts-tiny eco-ratio">
                              {row.n}/{row.d}
                            </span>
                          </button>
                        );
                      })}
                  </div>
                </div>
              )}

              {/* Trade Efficiency & Spacing */}
              {data.trade_summary && data.trade_summary.deaths > 0 && (
                <div className="ts-deep-card">
                  <div className="ts-ed-section-head">
                    <h3>补枪与阵亡协同</h3>
                    <button
                      type="button"
                      className="ts-text-btn"
                      onClick={() => openEvidence("untraded_death_rate", "未补阵亡")}
                    >
                      查看未补 →
                    </button>
                  </div>
                  <div className="ts-trade-tiles">
                    <button
                      type="button"
                      className="ts-trade-tile"
                      onClick={() => openEvidence("trade_rate", "补枪率")}
                    >
                      <span className="tt-label">补枪率</span>
                      <strong className="ts-mono">
                        {fmtPct(data.trade_summary.trade_rate)}
                      </strong>
                      <small className="ts-mono">
                        {data.trade_summary.traded}/{data.trade_summary.deaths} 阵亡
                        {data.trade_summary.bench_trade_rate != null &&
                          ` · 较基准 ${pointDifference(data.trade_summary.trade_rate ?? 0, data.trade_summary.bench_trade_rate)} pp`}
                      </small>
                    </button>
                    <button
                      type="button"
                      className="ts-trade-tile"
                      onClick={() => openEvidence("opening_death", "首死被补")}
                    >
                      <span className="tt-label">首死被补</span>
                      <strong className="ts-mono">
                        {data.trade_summary.opening_traded_d > 0
                          ? `${data.trade_summary.opening_traded_n}/${data.trade_summary.opening_traded_d}`
                          : "—"}
                      </strong>
                      <small className="ts-mono">
                        {data.trade_summary.opening_traded_d > 0
                          ? fmtPct(data.trade_summary.opening_traded_n / data.trade_summary.opening_traded_d)
                          : "无首死记录"}
                      </small>
                    </button>
                    <div className="ts-trade-tile static">
                      <span className="tt-label">阵亡队友间距</span>
                      <strong className="ts-mono">
                        {data.trade_summary.avg_death_ally_dist != null
                          ? data.trade_summary.avg_death_ally_dist.toFixed(1)
                          : "—"}
                      </strong>
                      <small>归一化地图单位 (越小越紧凑)</small>
                    </div>
                  </div>
                </div>
              )}

              {/* Plant Sites A / B / C (strictly split by ATK plant vs DEF faced plant) */}
              {(() => {
                const activeMode: "atk" | "def" =
                  side === "def" ? "def" : side === "atk" ? "atk" : plantView;
                const activeSites =
                  activeMode === "def" ? data.def_plant_sites || [] : data.plant_sites || [];
                const activeUnclassified =
                  activeMode === "def"
                    ? data.def_unclassified_plants || 0
                    : data.unclassified_plants || 0;
                const hasAny =
                  activeSites.some(s => s.n > 0) ||
                  activeUnclassified > 0 ||
                  (side === "all" &&
                    ((data.plant_sites || []).some(s => s.n > 0) ||
                      (data.def_plant_sites || []).some(s => s.n > 0) ||
                      (data.unclassified_plants || 0) > 0 ||
                      (data.def_unclassified_plants || 0) > 0));
                if (!hasAny) return null;
                return (
                  <div className="ts-deep-card">
                    <div className="ts-ed-section-head">
                      <h3>{activeMode === "def" ? "防守遭遇下包点" : "进攻下包点倾向"}</h3>
                      <div className="ts-group" style={{ gap: 8 }}>
                        {activeUnclassified > 0 && (
                          <span className="ts-tiny">未归类 {activeUnclassified} 次</span>
                        )}
                        {side === "all" && (
                          <SegmentedControl
                            ariaLabel="下包点攻防视角"
                            value={activeMode}
                            options={[
                              { value: "atk", label: "进攻下包" },
                              { value: "def", label: "防守遇包" },
                            ]}
                            onValueChange={setPlantView}
                          />
                        )}
                      </div>
                    </div>
                    <div className="ts-site-strip">
                      {activeSites
                        .filter(s => s.n > 0 || s.site !== "C")
                        .map(s => (
                          <button
                            key={`${activeMode}-${s.site}`}
                            type="button"
                            className="ts-site-card"
                            disabled={s.n === 0}
                            onClick={() =>
                              openEvidence(
                                activeMode === "def"
                                  ? `def_site_${s.site.toLowerCase()}`
                                  : `site_${s.site.toLowerCase()}`,
                                activeMode === "def"
                                  ? `防守遇 ${s.site} 点下包`
                                  : `进攻 ${s.site} 点下包`,
                              )
                            }
                          >
                            <div className="st-head">
                              <span className="st-letter">{s.site}</span>
                              <span className="ts-mono ts-tiny">{s.n} 次</span>
                            </div>
                            <strong className="ts-mono">{fmtPct(s.pct)}</strong>
                            <small className="ts-mono">
                              {activeMode === "def" ? "回防胜率" : "下包胜率"}{" "}
                              {s.n > 0 ? `${fmtPct(s.win_pct)} (${s.win_n}/${s.n})` : "—"}
                            </small>
                          </button>
                        ))}
                    </div>
                  </div>
                );
              })()}

              {/* Top Agent Compositions */}
              {data.comps && data.comps.length > 0 && (
                <div className="ts-deep-card">
                  <div className="ts-ed-section-head">
                    <h3>常用阵容</h3>
                    <span className="ts-tiny">点击按阵容筛选</span>
                  </div>
                  <div className="ts-comp-list">
                    {data.comps.slice(0, 4).map(row => {
                      const activeComp = comp === row.comp;
                      return (
                        <button
                          key={row.comp}
                          type="button"
                          className={`ts-comp-row ${activeComp ? "active" : ""}`}
                          onClick={() => setComp(cur => (cur === row.comp ? "" : row.comp))}
                        >
                          <span className="ts-comp-avatars">
                            {row.comp.split(",").filter(Boolean).map(ag => (
                              <AgentAvatar key={ag} agent={ag} size={22} decorative />
                            ))}
                          </span>
                          <span className="ts-chip">{row.archetype}</span>
                          <span className="ts-grow ts-mono ts-tiny" style={{ textAlign: "right" }}>
                            {row.maps} 图 · {row.rounds} 回合
                          </span>
                          <span className="ts-mono" style={{ fontWeight: 600, minWidth: 38, textAlign: "right" }}>
                            {fmtPct(row.wr)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </section>
          ) : null}
        </div>
      )}

      {/* ================= TAB: MAP POOL & BP ================= */}
      {panel === "mappool" && (
        <MapPoolPanel
          team={team}
          ribMaps={maps}
          patch={patch}
          onSelectMap={nextMap => {
            setMapName(nextMap);
            resetSpaceSelection();
            onPanelChange("overview");
          }}
          onOpenSeries={sid => {
            api
              .seriesDetail(sid)
              .then(detail => {
                if (detail.maps[0]) onOpenReplay(detail.maps[0].map_id, 1);
              })
              .catch(() => {});
          }}
        />
      )}

      {/* ================= TAB 2: SPATIAL ================= */}
      <div hidden={panel !== "spatial"} className="ts-pane-pad">
        <HeatmapExplorer
          query={query}
          initial={spaceQuery}
          onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))}
          active={active && panel === "spatial"}
          onSamplesChange={sourceRounds => {
            if (roundScope.source === "space") {
              setSampleEvidenceUnit("round");
              setSampleDeaths([]);
              setSampleWarning("");
              setSamplePicks([]);
              setRounds(sourceRounds);
              setDrawerTitle("空间筛选回合");
            }
          }}
          onOpenReplay={onOpenReplay}
          onReview={(title, sourceRounds) => {
            roundsRequest.current?.abort();
            setRoundsLoading(false);
            setSampleEvidenceUnit("round");
            setSampleDeaths([]);
            setSampleWarning("");
            setSamplePicks([]);
            setDrawerTitle(title);
            setRounds(sourceRounds);
            setActiveKey("heatmap");
            setRoundScope({ source: "space" });
            onPanelChange("samples");
          }}
        />
      </div>

      {/* ================= TAB 3: CLUSTERS ================= */}
      {panel === "clusters" && (
        <Suspense fallback={<div className="ts-pane-pad"><Skeleton className="h-64" /></div>}>
          <ClusterExplorer
            query={query}
            initial={spaceQuery}
            active={active && panel === "clusters"}
            scopeLabel={scopeLabel}
            onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))}
            onLaunchFilm={onLaunchFilm}
          />
        </Suspense>
      )}

      {/* ================= TAB 4: TEMPO ================= */}
      {panel === "tempo" && (
        <div className="ts-pane-pad ts-tempo-pane">
          <section>
            <div className="ts-ed-section-head">
              <h2>首杀时段矩阵</h2>
            </div>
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
                      const pct = n ? Math.round(12 + 30 * (n / fkMatrix.maxCount)) : 0;
                      return (
                        <td key={band.label}>
                          <button
                            type="button"
                            disabled={!n}
                            style={
                              n
                                ? {
                                    background: row.mine
                                      ? `color-mix(in srgb, var(--pos) ${pct}%, transparent)`
                                      : `color-mix(in srgb, var(--neg) ${pct}%, transparent)`,
                                    borderColor: row.mine ? "var(--pos-line)" : "var(--neg-line)",
                                  }
                                : undefined
                            }
                            onClick={() =>
                              openEvidence(`tempo_fk|${i}|${row.key}`, `${row.label} · ${band.label} 首杀`, {
                                customRows: list.map(r => roundToEvidenceRow(r, true)),
                                single: true,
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
          </section>

          {attack && (
            <section className="ts-tempo-section">
              <div className="ts-headline-strip cols-3 flush">
                {(["fast", "mid", "slow"] as const).map(key => {
                  const row = attack.tempo[key];
                  if (!row) return null;
                  return (
                    <div key={key} className="ts-headline-cell">
                      <div className="ts-headline-top">
                        <span>{row.label}</span>
                        <span className="ts-mono">
                          {row.n}/{row.d}
                        </span>
                      </div>
                      <strong className="ts-headline-val">{fmtPct(row.pct)}</strong>
                    </div>
                  );
                })}
              </div>
              <div className="ts-hist-grid">
                <HistPanel title="首次接触" bins={attack.histograms.first_contact} />
                <HistPanel title="首次击杀" bins={attack.histograms.first_kill} />
                <HistPanel title="下包时间" bins={attack.histograms.plant} />
                <HistPanel title="回合结束" bins={attack.histograms.round_end} />
              </div>
            </section>
          )}

          <TempoEvidence
            query={query}
            initial={spaceQuery}
            onStateChange={q => setSpaceQuery(prev => ({ ...prev, ...q }))}
            onOpenReplay={onOpenReplay}
          />
        </div>
      )}

      {/* ================= TAB 5: SITUATIONS ================= */}
      {panel === "situations" && (
        <section className="ts-pane-pad">
          <div className="ts-table-scroll">
            <table className="ts-table">
              <thead>
                <tr>
                  <th>局面</th>
                  <th className="right">胜 / 样本</th>
                  <th className="right">胜率</th>
                  <th className="right ts-desktop-only">同图均值</th>
                  <th className="right">差值（百分点）</th>
                  <th className="right" />
                </tr>
              </thead>
              <tbody>
                {(data?.situations || []).map(row => (
                  <tr
                    key={row.id}
                    className={`clickable ${row.d > 0 && row.d < 5 ? "low-sample" : ""}`}
                    onClick={() => row.d > 0 && openEvidence(row.id, row.label)}
                  >
                    <td className="cell-label">{row.label}</td>
                    <td className="right ts-mono cell-muted">
                      {row.n} / {row.d}
                    </td>
                    <td className="right ts-mono cell-strong">
                      {row.d < 5 ? "—" : fmtPct(row.pct)}
                    </td>
                    <td className="right ts-mono ts-desktop-only cell-faint">
                      {fmtPct(row.bench_pct)}
                    </td>
                    <td className="right">
                      <DeviationCell pct={row.pct} bench={row.bench_pct} />
                    </td>
                    <td className="right">
                      <span className="ts-text-btn">查看回合 →</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!loading && data && data.situations.length === 0 && (
            <p className="ts-empty">暂无关键局面数据</p>
          )}
        </section>
      )}

      {/* ================= TAB 6: SAMPLES ================= */}
      {panel === "samples" && (
        <section id="source-rounds" className="ts-pane-pad">
          <div className="ts-section-bar flush">
            <div className="ts-group">
              <h2>
                {drawerTitle} ({sampleEvidenceUnit === "death" ? sampleDeaths.length : rounds.length})
              </h2>
              {roundScope.source === "space" && <span className="ts-chip">空间筛选</span>}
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
                      {
                        title: drawerTitle,
                        hit: null,
                        den: sampleEvidenceUnit === "death" ? sampleDeaths.length : rounds.length,
                        unit: sampleEvidenceUnit === "death" ? "阵亡" : "回合",
                        scopeLabel,
                      },
                      { sourceLabel: sampleEvidenceUnit === "death" ? "阵亡证据" : "回合样本" },
                    )
                  }
                >
                  <ListVideo />
                  进入回放 ({samplePicks.length})
                </button>
              )}
            </div>
          </div>
          {sampleWarning && (
            <div className="ts-alert" role="alert" style={{ marginBottom: 10 }}>
              {sampleWarning}
            </div>
          )}
          {roundsLoading ? (
            <Skeleton className="mt-4 h-28" />
          ) : sampleEvidenceUnit === "death" ? (
            sampleDeaths.length === 0 ? (
              <EmptyState
                icon={<Crosshair aria-hidden="true" />}
                title={sampleWarning ? "明细不可用" : "暂无匹配阵亡事件"}
              />
            ) : (
              <div>
                {sampleDeaths.map((ev, idx) => {
                  const invertHit =
                    roundScope.situation === "untraded_death" ||
                    roundScope.situation === "untraded_death_rate" ||
                    roundScope.situation === "untraded_fk";
                  const evRow = deathEventToEvidenceRow(ev, invertHit);
                  const id = clipRefId(evRow.clip);
                  const checked = samplePicks.some(p => clipRefId(p) === id);
                  return (
                    <div key={`${id}-${idx}`} className="ts-round-row">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleSampleClipPick(evRow.clip)}
                        aria-label={`勾选 ${ev.victim_name} R${ev.round_num}`}
                        className="ts-check-sm"
                      />
                      <span className="ts-rnum">{formatRoundNum(ev.round_num)}</span>
                      <span className="ts-grow">
                        <b className="ts-mainline">{evRow.title}</b>
                        <span className="ts-subline">
                          {evRow.subtitle} · {formatClock(ev.action_ms)}
                        </span>
                      </span>
                      <span className={`ts-result ${evRow.hit ? "win" : "loss"}`}>
                        {evRow.hit ? (invertHit ? "未补" : "已补") : invertHit ? "已补" : "未补"}
                      </span>
                      <button
                        type="button"
                        className="ts-ghost"
                        onClick={() =>
                          onLaunchFilm(
                            [evRow.clip],
                            0,
                            {
                              title: drawerTitle,
                              hit: null,
                              den: sampleDeaths.length,
                              unit: "阵亡",
                              scopeLabel,
                            },
                            { sourceLabel: "阵亡证据" },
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
            )
          ) : rounds.length === 0 ? (
            <EmptyState
              icon={<Crosshair aria-hidden="true" />}
              title={activeKey ? "暂无匹配回合" : "点击指标查看回合"}
            />
          ) : (
            <div>
              {rounds.map(row => {
                const evRow = roundToEvidenceRow(row, row.won, roundScope.situation || undefined);
                const checked = samplePicks.some(p => clipRefId(p) === clipRefId(evRow.clip));
                return (
                  <div key={`${row.map_id}-${row.round_num}`} className="ts-round-row">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSamplePick(row)}
                      aria-label={`勾选 ${displayMapName(row.map_name)} R${row.round_num}`}
                      className="ts-check-sm"
                    />
                    <span className="ts-rnum">{formatRoundNum(row.round_num)}</span>
                    <span className="ts-grow">
                      <b className="ts-mainline">
                        {displayMapName(row.map_name)} vs {row.opponent}
                      </b>
                      <span className="ts-subline">
                        {row.start_date || "—"} · {row.score} · {row.side === "atk" ? "进攻" : "防守"}
                        {row.first_kill_s != null ? ` · 首杀 ${row.first_kill_s.toFixed(1)}s` : ""}
                        {row.plant_s != null ? ` · 下包 ${row.plant_s.toFixed(1)}s` : ""}
                      </span>
                    </span>
                    <span className={`ts-result ${row.won ? "win" : "loss"}`}>
                      {row.won ? "胜" : "负"}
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
        onSelectGroup={clips =>
          setDrawer(prev => {
            const seen = new Set(prev.picks.map(clipRefId));
            const next = [...prev.picks];
            for (const c of clips) {
              const id = clipRefId(c);
              if (!seen.has(id)) {
                seen.add(id);
                next.push(c);
              }
            }
            return { ...prev, picks: next };
          })
        }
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
