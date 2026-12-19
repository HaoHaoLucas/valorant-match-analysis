import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Bookmark,
  Camera,
  ChevronLeft,
  ChevronRight,
  Circle,
  Clapperboard,
  Columns2,
  Database,
  ExternalLink,
  Film,
  FolderOpen,
  Layers,
  ListFilter,
  LocateFixed,
  MapPin,
  Minus,
  MoveUpRight,
  Pause,
  PenTool,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Route,
  Search,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Trash2,
  TrendingUp,
  Tv,
  Undo2,
  Users,
  X,
} from "lucide-react";

import {
  api,
  type AnalysisRound,
  type EventRow,
  type MapDetail,
  type ModelInfo,
  type ReplayEvent,
  type ReplayPlayer,
  type RoundCurve,
  type RoundReplayPayload,
  type SeriesDetail,
  type SeriesRow,
} from "../api";
import { AgentAvatar } from "../components/AgentAvatar";
import { FilmProbabilityBand, type AliveSnapshot } from "../components/FilmProbabilityBand";
import { RoundRibbon, type RoundRibbonItem } from "../components/RoundRibbon";
import { ModalFrame, SaveNoteModal } from "../components/StudioDialogs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import {
  broadcastVideoSec,
  formatBroadcastTime,
  getBroadcastInfo,
} from "../lib/broadcast";
import {
  abilityName,
  eventTypeLabel,
  formatClock,
  formatCredits,
  formatRoundNum,
  mapName,
  teamTag,
  weaponName,
  winTypeLabel,
} from "../lib/display";
import { getEnrichment, ultAt, type EnrichmentPayload, type UltObservation } from "../lib/enrichment";
import { ribToUnit } from "../lib/projection";
import {
  abilitiesAt,
  clampViewport,
  computeMapFrame,
  computeStoryboardFrame,
  DEFAULT_VIEWPORT,
  findHitPlayer,
  hasDiscreteEventBetween,
  MAX_ZOOM,
  MIN_ZOOM,
  resolveEventWpAttribution,
  stateAt,
  zoomViewportAt,
} from "../lib/replayFrame";
import {
  drawStudioMap,
  getStudioBasemap,
  type StudioMapHit,
  type StudioMapSite,
  type StudioMapViewport,
} from "../lib/studioMap";
import {
  buildCompositeFrameDataUrl,
  canvasPointToUnit,
  downloadDataUrl,
  TELESTRATOR_COLORS,
  type TelestratorColor,
  type TelestratorStroke,
  type TelestratorTool,
} from "../lib/telestrator";
import {
  buildClipRef,
  clipRefId,
  writeRecentFilm,
  type FilmClipRef,
  type ObservationNote,
  type ObservationSnapshot,
} from "../lib/studioStore";
import type { ReplayReturnContext, ResearchQuery } from "../lib/workspace";
import { EnrichmentPanel } from "./EnrichmentPanel";

const EnrichmentReferences = lazy(() =>
  import("./EnrichmentReferences").then(m => ({ default: m.EnrichmentReferences })),
);

export type ReplayDeepLink = {
  mapId: string;
  roundNum: number;
  ms?: number;
};

export type FilmSessionInput = {
  id: number;
  queue: FilmClipRef[];
  index: number;
  ms?: number;
  clipMode?: boolean;
  snapshot: ObservationSnapshot;
  drawings?: TelestratorStroke[];
};

type ViewMode = "map" | "vod" | "split";

const VLR_TIER_ORDER = ["VCT", "VCL", "T3", "GC", "CG", "Off"];
const VLR_TIER_SET = new Set(VLR_TIER_ORDER);

function eventTier(ev: EventRow): string {
  return ev.tier || "T3";
}

function buildAliveSeries(replay: RoundReplayPayload | null): AliveSnapshot[] {
  if (!replay) return [];
  const playerIds = Object.keys(replay.players);
  if (!playerIds.length) return [];
  const timeSet = new Set<number>([0]);
  for (const pid of playerIds) {
    const rows = replay.tracks[pid]?.s || [];
    for (const r of rows) timeSet.add(Math.max(0, r[0]));
  }
  const times = Array.from(timeSet).sort((a, b) => a - b);
  return times.map(tMs => {
    let atk = 0;
    let def = 0;
    for (const pid of playerIds) {
      const p = replay.players[pid];
      const st = stateAt(replay.tracks[pid]?.s || [], tMs);
      if (!st.alive) continue;
      if (p.team === replay.attacker) atk++;
      else def++;
    }
    return { tMs, atk, def };
  });
}

function buyTierLabel(tier: string | null | undefined): string {
  if (tier === "pistol") return "手枪";
  if (tier === "eco") return "Eco";
  if (tier === "semi_eco") return "半起/Eco";
  if (tier === "semi_buy") return "强起/半起";
  if (tier === "full_buy") return "长枪";
  return "开局未知";
}

function ecoSourceLabel(source: string | null | undefined): string {
  if (source === "vlr") return "VLR 分级";
  if (source === "rib") return "RIB 开局装（20k 阈值）";
  return "数据不足";
}

function fmtPp(delta: number | null): string {
  if (delta == null || Number.isNaN(delta)) return "—";
  const pp = delta * 100;
  return `${pp > 0 ? "+" : ""}${pp.toFixed(1)}%`;
}

function formatEventText(ev: ReplayEvent, players: Record<string, ReplayPlayer>): string {
  const actor = players[ev.actor_id]?.name || ev.actor_id || "未知";
  const target = players[ev.target_id]?.name || ev.target_id || "";
  if (ev.type === "kill") {
    const wp = ev.weapon ? ` (${weaponName(ev.weapon)})` : "";
    return `${actor} → ${target || "对手"}${wp}`;
  }
  if (ev.type === "plant") return `${actor} 安放爆能器`;
  if (ev.type === "defuse") return `${actor} 拆除爆能器`;
  if (ev.type === "explode") return "爆能器引爆";
  if (ev.type === "ability") return `${actor} 施放 ${ev.ability ? abilityName(ev.ability) : "技能"}`;
  return `${actor} ${eventTypeLabel(ev.type)}`;
}

function ShieldGlyph({ heavy }: { heavy: boolean }) {
  return (
    <svg
      className={`ts-shield-icon ${heavy ? "heavy" : "light"}`}
      viewBox="0 0 14 14"
      width="11"
      height="11"
      aria-hidden="true"
    >
      <path
        d="M7 1.3 12 3.1v3.7c0 3.1-2.1 5.1-5 6-2.9-.9-5-2.9-5-6V3.1L7 1.3Z"
        fill={heavy ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinejoin="round"
      />
      {!heavy && (
        <path
          d="M7 1.9v10.2c-2.5-.8-4.3-2.5-4.3-5.3V3.5L7 1.9Z"
          fill="currentColor"
          opacity="0.88"
        />
      )}
    </svg>
  );
}

function SpikeGlyph({ label = "持有爆能器" }: { label?: string }) {
  return (
    <span className="ts-spike-badge" title={label} aria-label={label}>
      <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
        <path
          d="M8 1.2 9.4 4.2 12.6 5.2 10.6 8.2 12.2 12.2 8 10.5 3.8 12.2 5.4 8.2 3.4 5.2 6.6 4.2Z"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.25"
          strokeLinejoin="round"
        />
        <polygon points="8,4.6 10.2,7.8 8,10.6 5.8,7.8" fill="currentColor" />
        <line x1="8" y1="11.2" x2="8" y2="14.5" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
      </svg>
    </span>
  );
}

function RosterVitals({
  alive,
  hp,
  armor,
  weapon,
}: {
  alive: boolean;
  hp: number | null;
  armor: number | null;
  weapon: string | null;
}) {
  if (!alive) {
    return (
      <span className="ts-roster-meta">
        <small className="ts-vitals-dead">阵亡</small>
        <span className="ts-hp-bar" aria-hidden="true">
          <span className="ts-hp-seg"><i style={{ width: "0%" }} /></span>
          <span className="ts-sh-seg"><i style={{ width: "0%" }} /></span>
        </span>
      </span>
    );
  }
  const safeHp = Math.max(0, Math.min(100, hp ?? 100));
  const safeArmor = Math.max(0, Math.min(50, armor ?? 0));
  const hasSpike = (weapon || "").trim().toLowerCase() === "spike";
  const gun = weapon && !hasSpike ? weaponName(weapon) : "";
  const lowHp = safeHp <= 30;
  return (
    <span className="ts-roster-meta">
      <span className="ts-vitals-row">
        {hasSpike && <SpikeGlyph />}
        {gun && <span className="ts-weapon-tag">{gun}</span>}
        <span className={`ts-hp-num ${lowHp ? "low" : ""}`} title={`生命值 ${safeHp}`}>
          {safeHp}
        </span>
        {safeArmor > 0 && (
          <span className="ts-sh-num" title={`护盾 ${safeArmor}（${safeArmor > 25 ? "重甲" : "轻甲"}）`}>
            <ShieldGlyph heavy={safeArmor > 25} />
            {safeArmor}
          </span>
        )}
      </span>
      <span
        className="ts-hp-bar"
        aria-label={`生命 ${safeHp}${safeArmor > 0 ? `，护盾 ${safeArmor}` : ""}`}
      >
        <span className="ts-hp-seg">
          <i className={lowHp ? "low" : ""} style={{ width: `${safeHp}%` }} />
        </span>
        <span className="ts-sh-seg">
          <i style={{ width: `${Math.round((safeArmor / 50) * 100)}%` }} />
        </span>
      </span>
    </span>
  );
}

import { hasOpenModal, isEditableTarget } from "../lib/modalStack";

export function RoundReplay({
  deepLink,
  filmSession,
  initial = {},
  sourceLabel = "工作台",
  onReturn,
  onDeepLinkConsumed,
  onQueryChange,
  onSaveNote,
  onOpenSearch,
  onToast,
}: {
  deepLink: ReplayDeepLink | null;
  filmSession?: FilmSessionInput | null;
  initial?: ResearchQuery;
  sourceLabel?: string;
  onReturn: (context?: ReplayReturnContext) => void;
  onDeepLinkConsumed: () => void;
  onQueryChange: (q: ResearchQuery) => void;
  onSaveNote: (
    note: ObservationNote,
    snapshotDataUrl?: string,
  ) => Promise<{ ok: boolean; error?: string }> | { ok: boolean; error?: string };
  onOpenSearch: () => void;
  onToast?: (msg: string) => void;
}) {
  const boot = useRef(initial).current;

  // Match/catalog picker state
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState<string>(boot.model || "");
  const [modelsStatus, setModelsStatus] = useState<"loading" | "ready" | "unavailable">("loading");
  const [userPickedModel, setUserPickedModel] = useState(Boolean(boot.model));
  const [sourceMtime, setSourceMtime] = useState<string | null>(null);
  const [eventsCatalog, setEventsCatalog] = useState<EventRow[]>([]);
  const [tierId, setTierId] = useState<string>(boot.tier || "all");
  const [eventId, setEventId] = useState<number | "">(boot.event ? Number(boot.event) : "");
  const [seriesList, setSeriesList] = useState<SeriesRow[]>([]);
  const [seriesId, setSeriesId] = useState<string>(boot.series || "");
  const [series, setSeries] = useState<SeriesDetail | null>(null);

  // Active map & round
  const [mapId, setMapId] = useState<string>(
    filmSession?.queue[filmSession.index]?.mapId || deepLink?.mapId || boot.map || "",
  );
  const [roundNum, setRoundNum] = useState<number | null>(
    filmSession?.queue[filmSession.index]?.roundNum ??
      deepLink?.roundNum ??
      (boot.round ? Number(boot.round) : null),
  );
  const [mapDetail, setMapDetail] = useState<MapDetail | null>(null);
  const [replay, setReplay] = useState<RoundReplayPayload | null>(null);
  const [curve, setCurve] = useState<RoundCurve | null>(null);
  const [loadingCurve, setLoadingCurve] = useState(false);
  const [curveFailed, setCurveFailed] = useState(false);
  const [loadingReplay, setLoadingReplay] = useState(false);
  const [error, setError] = useState("");

  // Film queue & snapshot
  const [queue, setQueue] = useState<FilmClipRef[]>(() => filmSession?.queue || []);
  const [queueIndex, setQueueIndex] = useState<number>(() => filmSession?.index || 0);
  const [snapshot, setSnapshot] = useState<ObservationSnapshot | null>(() => filmSession?.snapshot || null);
  const [clipMode, setClipMode] = useState<boolean>(() => Boolean(filmSession?.clipMode));

  // Playback clock & map layers
  const initialMsFromProps =
    filmSession?.ms ??
    filmSession?.queue[filmSession.index]?.startMs ??
    deepLink?.ms ??
    (boot.event_t != null && Number.isFinite(Number(boot.event_t)) ? Math.max(0, Math.round(Number(boot.event_t) * 1000)) : 0);
  const [ms, setMs] = useState<number>(initialMsFromProps);
  const msRef = useRef(ms);
  const drawMapAtRef = useRef<(tMs: number) => void>(() => {});
  const syncMs = useCallback((next: number) => {
    msRef.current = next;
    setMs(next);
    drawMapAtRef.current(next);
  }, []);
  const pendingSeekMsRef = useRef<number | null>(initialMsFromProps > 0 ? initialMsFromProps : null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [perspective, setPerspective] = useState<"atk" | "def">(boot.perspective === "def" ? "def" : "atk");
  const [selectedPlayerId, setSelectedPlayerId] = useState<string | null>(null);
  const [showTrails, setShowTrails] = useState(true);
  const [showFacing, setShowFacing] = useState(true);
  const [showLabels, setShowLabels] = useState(false);
  const [showCasts, setShowCasts] = useState(false);
  const [showStoryboard, setShowStoryboard] = useState(false);
  const [followSelected, setFollowSelected] = useState(false);
  const [basemapTick, setBasemapTick] = useState(0);
  const [zoomLevel, setZoomLevel] = useState(1);
  const [hoverCard, setHoverCard] = useState<{ id: string; x: number; y: number } | null>(null);
  const viewportRef = useRef<StudioMapViewport>(DEFAULT_VIEWPORT);
  const viewportAnimRef = useRef<number>(0);
  const hoveredPlayerRef = useRef<string | null>(null);
  const dragStateRef = useRef<{
    active: boolean;
    pointerId: number;
    startX: number;
    startY: number;
    originPanX: number;
    originPanY: number;
    moved: boolean;
  }>({ active: false, pointerId: -1, startX: 0, startY: 0, originPanX: 0, originPanY: 0, moved: false });
  const suppressClickRef = useRef(false);

  // Tactical Telestrator state (strictly scoped by active clip ID or mapId:roundNum)
  const [drawMode, setDrawMode] = useState(false);
  const [drawTool, setDrawTool] = useState<TelestratorTool>("arrow");
  const [drawColor, setDrawColor] = useState<TelestratorColor>("obj");
  const activeClip = useMemo<FilmClipRef | null>(() => {
    const c = queue[queueIndex];
    if (c && c.mapId === mapId && c.roundNum === roundNum) return c;
    return null;
  }, [queue, queueIndex, mapId, roundNum]);
  const strokeContextKey = activeClip ? clipRefId(activeClip) : `${mapId}:${roundNum}`;
  const [strokesByContext, setStrokesByContext] = useState<Record<string, TelestratorStroke[]>>(() => {
    const initClip = filmSession?.queue[filmSession.index] || filmSession?.queue[0];
    if (initClip && filmSession?.drawings?.length) {
      return { [clipRefId(initClip)]: filmSession.drawings };
    }
    return {};
  });
  const strokes = useMemo(
    () => strokesByContext[strokeContextKey] || [],
    [strokesByContext, strokeContextKey],
  );
  const strokeContextKeyRef = useRef(strokeContextKey);
  strokeContextKeyRef.current = strokeContextKey;
  const setStrokes = useCallback(
    (updater: TelestratorStroke[] | ((prev: TelestratorStroke[]) => TelestratorStroke[])) => {
      const key = strokeContextKeyRef.current;
      setStrokesByContext(all => {
        const prev = all[key] || [];
        const next = typeof updater === "function" ? updater(prev) : updater;
        return { ...all, [key]: next };
      });
    },
    [],
  );
  const strokesRef = useRef<TelestratorStroke[]>(strokes);
  strokesRef.current = strokes;
  const draftStrokeRef = useRef<TelestratorStroke | null>(null);
  const drawPointerRef = useRef<{ active: boolean; pointerId: number; start: [number, number] }>({
    active: false,
    pointerId: -1,
    start: [0, 0],
  });
  const cancelDrawing = useCallback(() => {
    if (drawPointerRef.current.active) {
      const pid = drawPointerRef.current.pointerId;
      drawPointerRef.current.active = false;
      drawPointerRef.current.pointerId = -1;
      try {
        mapCanvasRef.current?.releasePointerCapture(pid);
      } catch {
        /* ignore if already released */
      }
    }
    if (draftStrokeRef.current) {
      draftStrokeRef.current = null;
      drawMapAtRef.current(msRef.current);
    }
  }, []);
  useEffect(() => {
    cancelDrawing();
    return () => cancelDrawing();
  }, [strokeContextKey, cancelDrawing]);
  const noteSnapshotUrlRef = useRef<string | undefined>(undefined);

  // Stage mode: pure 3-col map | broadcast VOD | local video split
  const [viewMode, setViewMode] = useState<ViewMode>("map");
  const [smallPane, setSmallPane] = useState<"map" | "video">("map");
  const [vodMountSec, setVodMountSec] = useState<number | null>(null);
  const [vodFrameKey, setVodFrameKey] = useState(0);

  // Local video file split mode
  const [localVideoUrl, setLocalVideoUrl] = useState<string>("");
  const [localVideoName, setLocalVideoName] = useState<string>("");
  const [localVideoOffset, setLocalVideoOffset] = useState<number | null>(null);
  const localVideoRef = useRef<HTMLVideoElement>(null);
  const localFileInputRef = useRef<HTMLInputElement>(null);

  // Modals & drawers inside Film Room
  const [pickerOpen, setPickerOpen] = useState(false);
  const [noteOpen, setNoteOpen] = useState(false);
  const [deltaModalOpen, setDeltaModalOpen] = useState(false);
  const [similarOpen, setSimilarOpen] = useState(false);
  const [similarLoading, setSimilarLoading] = useState(false);
  const [similarRounds, setSimilarRounds] = useState<AnalysisRound[]>([]);
  const [lineupModalOpen, setLineupModalOpen] = useState(false);

  // Preserved VOD enrichment & blind reference support
  const hasBootEnrichmentParam = Boolean(
    boot.enrichment_review ||
      boot.enrichment_reference ||
      boot.utility ||
      boot.skill ||
      boot.smoke_position ||
      boot.omen_smoke ||
      boot.omen_location ||
      boot.smoke_location,
  );
  const [enrichmentOpen, setEnrichmentOpen] = useState(hasBootEnrichmentParam);
  const [referenceOnly, setReferenceOnly] = useState(boot.enrichment_reference === "1");
  const [enrichment, setEnrichment] = useState<EnrichmentPayload | null>(null);
  const [enrichmentError, setEnrichmentError] = useState("");
  const [enrichmentLoading, setEnrichmentLoading] = useState(false);
  const [enrichmentRefresh, setEnrichmentRefresh] = useState(0);
  const [omenSelection, setOmenSelection] = useState({ map: boot.map || "", round: boot.round || "", id: boot.omen_smoke || "" });
  const [locationSelection, setLocationSelection] = useState({ map: boot.map || "", round: boot.round || "", id: boot.omen_location || "" });
  const [smokeSelection, setSmokeSelection] = useState({ map: boot.map || "", round: boot.round || "", id: boot.smoke_location || "", cast: boot.smoke_cast || "" });

  const skipEventReset = useRef(false);
  const skipSeriesReset = useRef(false);
  const mapCanvasRef = useRef<HTMLCanvasElement>(null);
  const mapHitsRef = useRef<StudioMapHit[]>([]);

  // Consume new filmSession updates when user launches from another view while mounted
  const lastSessionId = useRef<number | null>(filmSession?.id ?? null);
  useEffect(() => {
    if (!filmSession || filmSession.id === lastSessionId.current) return;
    lastSessionId.current = filmSession.id;
    const clip = filmSession.queue[filmSession.index] || filmSession.queue[0];
    setQueue(filmSession.queue);
    setQueueIndex(filmSession.index);
    setSnapshot(filmSession.snapshot);
    setClipMode(Boolean(filmSession.clipMode));
    setPlaying(false);
    if (clip) {
      const targetMs = filmSession.ms ?? clip.startMs;
      pendingSeekMsRef.current = targetMs;
      syncMs(targetMs);
      setMapId(clip.mapId);
      setRoundNum(clip.roundNum);
      if (filmSession.drawings?.length) {
        const key = clipRefId(clip);
        setStrokesByContext(all => ({ ...all, [key]: filmSession.drawings! }));
      }
      setVodMountSec(broadcastVideoSec(clip.mapId, clip.roundNum, targetMs));
      setVodFrameKey(k => k + 1);
    }
  }, [filmSession]);

  // Consume deepLink updates
  useEffect(() => {
    if (!deepLink) return;
    setPlaying(false);
    const targetMs = deepLink.ms ?? 0;
    pendingSeekMsRef.current = targetMs;
    syncMs(targetMs);
    setMapId(deepLink.mapId);
    setRoundNum(deepLink.roundNum);
    setVodMountSec(broadcastVideoSec(deepLink.mapId, deepLink.roundNum, targetMs));
    setVodFrameKey(k => k + 1);
    onDeepLinkConsumed();
  }, [deepLink, onDeepLinkConsumed]);

  // Load models & events catalog, then chain 5s serial refresh (single chain: no overlap or lost default init)
  const userPickedModelRef = useRef(userPickedModel);
  userPickedModelRef.current = userPickedModel;
  const pollSeqRef = useRef(0);
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let isInitial = true;
    const scheduleNext = () => {
      if (cancelled) return;
      timer = window.setTimeout(runFetch, 5000);
    };
    const runFetch = () => {
      const seq = ++pollSeqRef.current;
      const initial = isInitial;
      isInitial = false;
      Promise.all([api.models().catch(() => null), api.events().catch(() => null)])
        .then(([m, ev]) => {
          if (cancelled || seq !== pollSeqRef.current) return;
          if (ev) {
            setEventsCatalog(ev);
            if (initial && !mapId && !deepLink && !filmSession && !boot.map && !boot.event && ev[0]) {
              setEventId(ev[0].event_id);
            }
          } else if (initial) {
            setEventsCatalog([]);
          }
          if (!m || m.models.length === 0) {
            setModelsStatus("unavailable");
            setModels([]);
            return;
          }
          setModelsStatus("ready");
          setModels(m.models);
          const ids = new Set(m.models.map(r => r.id));
          if (initial) {
            setModelId(cur =>
              m.models.some(row => row.id === (cur || boot.model))
                ? cur || boot.model
                : m.default || m.models[0]?.id || "",
            );
            setSourceMtime(m.source_mtime);
          } else {
            setModelId(current => {
              if (current && ids.has(current) && userPickedModelRef.current) return current;
              if (current && ids.has(current)) return current;
              if (m.default && ids.has(m.default)) return m.default;
              return m.models[0]?.id || current;
            });
            setSourceMtime(prev => (prev === m.source_mtime ? prev : m.source_mtime));
          }
        })
        .finally(scheduleNext);
    };
    runFetch();
    return () => {
      cancelled = true;
      if (timer != null) window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const presentTiers = useMemo(() => {
    const have = new Map<string, string>();
    for (const ev of eventsCatalog) {
      const id = eventTier(ev);
      have.set(id, ev.tier_label || id);
    }
    const ordered = VLR_TIER_ORDER.filter(id => have.has(id)).map(id => ({ id, label: have.get(id) || id }));
    for (const [id, label] of have) {
      if (!VLR_TIER_SET.has(id)) ordered.push({ id, label });
    }
    return ordered;
  }, [eventsCatalog]);

  const filteredEvents = useMemo(
    () => (tierId === "all" ? eventsCatalog : eventsCatalog.filter(ev => eventTier(ev) === tierId)),
    [eventsCatalog, tierId],
  );

  useEffect(() => {
    if (!eventsCatalog.length) return;
    if (!filteredEvents.length) {
      if (eventId !== "") setEventId("");
      return;
    }
    if (eventId !== "" && !filteredEvents.some(ev => ev.event_id === eventId)) {
      setEventId(filteredEvents[0].event_id);
    }
  }, [filteredEvents, eventId, eventsCatalog.length]);

  useEffect(() => {
    if (eventId === "") return;
    const ctrl = new AbortController();
    const preserve = skipEventReset.current;
    skipEventReset.current = false;
    api
      .series(eventId, ctrl.signal)
      .then(rows => {
        if (ctrl.signal.aborted) return;
        setSeriesList(rows);
        if (!preserve && rows[0]) {
          const picked =
            String(eventId) === boot.event && rows.some(r => String(r.series_id) === boot.series)
              ? boot.series
              : String(rows[0].series_id);
          setSeriesId(picked);
        }
      })
      .catch(() => {});
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [eventId]);

  useEffect(() => {
    if (!seriesId) return;
    const ctrl = new AbortController();
    const preserve = skipSeriesReset.current;
    skipSeriesReset.current = false;
    api
      .seriesDetail(seriesId, ctrl.signal)
      .then(detail => {
        if (ctrl.signal.aborted) return;
        setSeries(detail);
        if (!preserve && detail.maps[0]) {
          const nextMap = detail.maps.some(m => m.map_id === boot.map) ? boot.map : detail.maps[0].map_id;
          setMapId(nextMap);
          setRoundNum(null);
        }
      })
      .catch(() => {});
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seriesId]);

  // Fetch map metadata
  useEffect(() => {
    if (!mapId) return;
    const ctrl = new AbortController();
    api
      .map(mapId, ctrl.signal)
      .then(detail => {
        if (ctrl.signal.aborted) return;
        setMapDetail(detail);
        if (detail.event_id != null && detail.event_id !== eventId) {
          skipEventReset.current = true;
          setEventId(detail.event_id);
        }
        if (String(detail.series_id) !== seriesId) {
          skipSeriesReset.current = true;
          setSeriesId(String(detail.series_id));
        }
        setRoundNum(cur => {
          if (cur != null && detail.rounds.some(r => r.round_num === cur)) return cur;
          return detail.rounds[0]?.round_num ?? null;
        });
      })
      .catch((err: Error) => {
        if (!ctrl.signal.aborted) setError(err.message);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mapId]);

  // Fetch full 2D round replay
  useEffect(() => {
    if (!mapId || roundNum == null) return;
    const ctrl = new AbortController();
    setLoadingReplay(true);
    setError("");
    api
      .roundReplay(mapId, roundNum, ctrl.signal)
      .then(payload => {
        if (ctrl.signal.aborted) return;
        setReplay(payload);
        setSelectedPlayerId(null);
        const target =
          pendingSeekMsRef.current != null
            ? Math.max(0, Math.min(payload.duration_ms, pendingSeekMsRef.current))
            : 0;
        pendingSeekMsRef.current = null;
        syncMs(target);
        if (viewMode === "vod") {
          setVodMountSec(broadcastVideoSec(mapId, roundNum, target));
          setVodFrameKey(k => k + 1);
        }
      })
      .catch((err: Error) => {
        if (!ctrl.signal.aborted) {
          setReplay(null);
          setError(err.message);
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoadingReplay(false);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mapId, roundNum]);

  // Fetch win-probability curve
  useEffect(() => {
    setCurve(null);
    setCurveFailed(false);
    if (!mapId || roundNum == null || !modelId) {
      setLoadingCurve(false);
      return;
    }
    let cancelled = false;
    setLoadingCurve(true);
    api
      .curve(mapId, roundNum, modelId)
      .then(c => {
        if (!cancelled) {
          setCurve(c);
          setCurveFailed(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setCurve(null);
          setCurveFailed(true);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingCurve(false);
      });
    return () => {
      cancelled = true;
    };
  }, [mapId, roundNum, modelId, sourceMtime]);

  // On-demand VOD enrichment fetch (only when drawer opened or blind reference mode)
  useEffect(() => {
    if (!enrichmentOpen || referenceOnly || !mapId || roundNum == null) {
      setEnrichmentLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setEnrichmentLoading(true);
    setEnrichmentError("");
    getEnrichment(mapId, roundNum, ctrl.signal)
      .then(val => {
        if (!ctrl.signal.aborted) setEnrichment(val);
      })
      .catch((err: Error) => {
        if (!ctrl.signal.aborted) setEnrichmentError(err.message);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setEnrichmentLoading(false);
      });
    return () => ctrl.abort();
  }, [enrichmentOpen, referenceOnly, mapId, roundNum, enrichmentRefresh]);

  // Sync URL query
  useEffect(() => {
    const q: ResearchQuery = { view: "replay" };
    if (tierId !== "all") q.tier = tierId;
    if (eventId !== "") q.event = String(eventId);
    if (seriesId) q.series = seriesId;
    if (mapId) q.map = mapId;
    if (roundNum != null) q.round = String(roundNum);
    if (modelId) q.model = modelId;
    q.perspective = perspective;
    if (ms > 0) q.event_t = (ms / 1000).toFixed(1);
    if ((!mapId || mapId === boot.map) && (roundNum == null || String(roundNum) === boot.round)) {
      for (const key of ["enrichment_review", "enrichment_reference", "utility", "skill", "smoke_position"]) {
        if (boot[key]) q[key] = boot[key];
      }
    }
    if (omenSelection.id && omenSelection.map === mapId && omenSelection.round === String(roundNum)) {
      q.omen_smoke = omenSelection.id;
    }
    if (locationSelection.id && locationSelection.map === mapId && locationSelection.round === String(roundNum)) {
      q.omen_location = locationSelection.id;
    }
    if (smokeSelection.map === mapId && smokeSelection.round === String(roundNum)) {
      if (smokeSelection.id) q.smoke_location = smokeSelection.id;
      if (smokeSelection.cast) q.smoke_cast = smokeSelection.cast;
    }
    if (referenceOnly) q.enrichment_reference = "1";
    else delete q.enrichment_reference;
    onQueryChange(q);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tierId, eventId, seriesId, mapId, roundNum, modelId, perspective, referenceOnly, omenSelection, locationSelection, smokeSelection, onQueryChange]);

  // Clean up object URL for local video
  useEffect(() => {
    return () => {
      if (localVideoUrl) URL.revokeObjectURL(localVideoUrl);
    };
  }, [localVideoUrl]);

  // Derived data
  const durationMs = replay?.duration_ms || 100_000;
  const replayMatchesContext = Boolean(replay && replay.map_id === mapId && replay.round_num === roundNum);

  const manualClip = useMemo<FilmClipRef | null>(() => {
    if (activeClip || !mapId || roundNum == null) return null;
    return buildClipRef({
      mapId,
      mapName: replay?.map_name || mapDetail?.map_name,
      roundNum,
      tMs: ms,
      durationMs,
      kind: "manual",
      label: "单回合浏览",
    });
  }, [activeClip, mapId, roundNum, replay?.map_name, mapDetail?.map_name, ms, durationMs]);

  const manualSnapshot = useMemo<ObservationSnapshot>(() => {
    const mName = replay?.map_name || mapDetail?.map_name || mapId;
    return {
      title: replay?.match_name || mapDetail?.match_name || "回放观察",
      hit: null,
      den: mapDetail?.rounds.length || 1,
      unit: "回合",
      scopeLabel: `${replay?.match_name || mapDetail?.match_name || mapId} · ${mapName(mName)}`,
    };
  }, [replay, mapDetail, mapId]);

  const effectiveQueue = useMemo<FilmClipRef[]>(() => {
    if (activeClip) return queue;
    return manualClip ? [manualClip] : [];
  }, [activeClip, queue, manualClip]);

  const effectiveActiveIndex = activeClip ? queueIndex : 0;

  const effectiveSnapshot = useMemo<ObservationSnapshot>(() => {
    if (activeClip && snapshot) return snapshot;
    return manualSnapshot;
  }, [activeClip, snapshot, manualSnapshot]);

  const saveResume = useCallback(
    (nextMs: number) => {
      if (!replayMatchesContext || !effectiveQueue.length) return;
      writeRecentFilm({
        queue: effectiveQueue,
        index: Math.min(effectiveActiveIndex, effectiveQueue.length - 1),
        ms: Math.round(nextMs),
        clipMode: Boolean(activeClip && clipMode),
        snapshot: effectiveSnapshot,
        label: `${mapName(replay?.map_name || mapDetail?.map_name || mapId).toUpperCase()} ${roundNum != null ? formatRoundNum(roundNum) : ""}`,
        at: Date.now(),
      });
    },
    [replayMatchesContext, effectiveQueue, effectiveActiveIndex, activeClip, clipMode, effectiveSnapshot, replay?.map_name, mapDetail?.map_name, mapId, roundNum],
  );

  const saveResumeRef = useRef(saveResume);
  saveResumeRef.current = saveResume;

  // Reset zoom/pan when switching map or round
  useEffect(() => {
    viewportRef.current = DEFAULT_VIEWPORT;
    hoveredPlayerRef.current = null;
    setZoomLevel(1);
  }, [mapId, roundNum]);

  // Playback loop: draw canvas at 60fps directly from msRef, throttle React UI state to ~10Hz
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let lastFrame = performance.now();
    let lastUiSync = lastFrame;
    let lastUiMs = msRef.current;
    const stopAt = clipMode && activeClip ? Math.min(durationMs, activeClip.endMs) : durationMs;
    const events = replay?.events || [];

    const tick = (now: number) => {
      const dt = Math.min(120, now - lastFrame) * speed;
      lastFrame = now;
      const next = Math.min(stopAt, msRef.current + dt);
      msRef.current = next;
      drawMapAtRef.current(next);

      const crossedDiscrete = hasDiscreteEventBetween(events, lastUiMs, next);
      if (next >= stopAt) {
        setMs(next);
        setPlaying(false);
        saveResumeRef.current(next);
        return;
      }
      if (crossedDiscrete || now - lastUiSync >= 100) {
        lastUiSync = now;
        lastUiMs = next;
        setMs(next);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      setMs(msRef.current);
    };
  }, [playing, speed, clipMode, activeClip, durationMs, replay]);

  // Sync local video element if aligned
  useEffect(() => {
    if (viewMode !== "split" || localVideoOffset == null) return;
    const vid = localVideoRef.current;
    if (!vid) return;
    const targetSec = Math.max(0, ms / 1000 + localVideoOffset);
    if (Math.abs(vid.currentTime - targetSec) > 0.35) {
      try {
        vid.currentTime = targetSec;
      } catch {
        /* ignore while metadata loads */
      }
    }
    if (playing && vid.paused) vid.play().catch(() => {});
    if (!playing && !vid.paused) vid.pause();
    vid.playbackRate = speed;
  }, [viewMode, localVideoOffset, ms, playing, speed]);

  // Map data & sites
  const sites = useMemo<StudioMapSite[]>(() => {
    const bounds = replay?.geometry?.bounds;
    if (!bounds || !replay) return [];
    const letters = replay.geometry.site_letters;
    if (letters && letters.length) {
      return letters
        .filter(s => Number.isFinite(s.x) && Number.isFinite(s.y))
        .map(s => {
          const [ux, uy] = ribToUnit(s.x, s.y, bounds, replay.map_name);
          return { label: s.letter, x: ux, y: uy };
        });
    }
    const rawSites = replay.geometry.sites || [];
    if (!rawSites.length) return [];
    return rawSites.map((pt, i) => {
      const [ux, uy] = ribToUnit(pt[0], pt[1], bounds, replay.map_name);
      return { label: String.fromCharCode(65 + i), x: ux, y: uy };
    });
  }, [replay]);

  const aliveSeries = useMemo(() => buildAliveSeries(replay), [replay]);

  const keyEvents = useMemo(
    () => (replay?.events || []).filter(e => ["kill", "plant", "defuse", "explode"].includes(e.type)),
    [replay],
  );
  const visibleEvents = useMemo(
    () => (replay?.events || []).filter(e => e.type !== "ability" || showCasts),
    [replay, showCasts],
  );

  type RosterPlayerState = ReplayPlayer & {
    alive: boolean;
    hp: number | null;
    armor: number | null;
    weapon: string | null;
    money: number | null;
    loadout: number | null;
    abilities: [string, number][];
    ult: UltObservation | null;
  };

  // Compute current roster state at ~10Hz React clock `ms`
  const { atkPlayers, defPlayers, atkAlive, defAlive, atkLoadout, defLoadout } = useMemo(() => {
    if (!replay) {
      return {
        atkPlayers: [] as RosterPlayerState[],
        defPlayers: [] as RosterPlayerState[],
        atkAlive: 0,
        defAlive: 0,
        atkLoadout: 0,
        defLoadout: 0,
      };
    }
    const atkList: RosterPlayerState[] = [];
    const defList: RosterPlayerState[] = [];
    let aAlive = 0;
    let dAlive = 0;
    let aLoad = 0;
    let dLoad = 0;
    const roundEnrich =
      enrichment && enrichment.map_id === replay.map_id && enrichment.round_num === replay.round_num
        ? enrichment
        : null;

    const sortedPlayers = Object.values(replay.players).sort((a, b) => a.name.localeCompare(b.name));
    for (const p of sortedPlayers) {
      const track = replay.tracks[p.id];
      const st = stateAt(track?.s || [], ms);
      const ab = abilitiesAt(track?.ab, ms);
      const ult = roundEnrich ? ultAt(roundEnrich.ultimate_timeline, p.id, ms) || null : null;
      const money = st.money ?? track?.eco?.money ?? null;
      const loadout = st.loadout ?? track?.eco?.loadout ?? null;
      const isAtk = p.team === replay.attacker;
      if (st.alive) {
        if (isAtk) aAlive++;
        else dAlive++;
      }
      if (loadout != null) {
        if (isAtk) aLoad += loadout;
        else dLoad += loadout;
      }
      const row: RosterPlayerState = {
        ...p,
        alive: st.alive,
        hp: st.hp,
        armor: st.armor,
        weapon: st.weapon,
        money,
        loadout,
        abilities: ab,
        ult,
      };
      if (isAtk) atkList.push(row);
      else defList.push(row);
    }
    return {
      atkPlayers: atkList,
      defPlayers: defList,
      atkAlive: aAlive,
      defAlive: dAlive,
      atkLoadout: aLoad,
      defLoadout: dLoad,
    };
  }, [replay, ms, enrichment]);

  const bumpBasemapTick = useCallback(() => setBasemapTick(t => t + 1), []);
  const storyboardFrame = useMemo(
    () => (showStoryboard ? computeStoryboardFrame(replay) : null),
    [showStoryboard, replay],
  );

  // Direct canvas draw for any timestamp `tMs` (called at 60fps in rAF and on UI option changes)
  const drawMapAt = useCallback(
    (tMs: number) => {
      const canvas = mapCanvasRef.current;
      if (!canvas || !replay) return;
      const img = getStudioBasemap(replay.map_name, bumpBasemapTick);
      const { players, marks } = computeMapFrame(replay, tMs, { showTrails, showCasts });

      // Smooth follow-player camera when zoomed and follow mode is enabled
      if (followSelected && selectedPlayerId && viewportRef.current.zoom > 1.01) {
        const target = players.find(p => p.id === selectedPlayerId);
        if (target) {
          const cssW = canvas.clientWidth || 500;
          const cssH = canvas.clientHeight || 500;
          const baseSide = Math.max(40, Math.floor(Math.min(cssW - 8, cssH - 8)));
          const side = baseSide * viewportRef.current.zoom;
          const desiredPanX = -(target.x - 0.5) * side;
          const desiredPanY = -(target.y - 0.5) * side;
          viewportRef.current = clampViewport(
            {
              zoom: viewportRef.current.zoom,
              panX: viewportRef.current.panX + (desiredPanX - viewportRef.current.panX) * 0.22,
              panY: viewportRef.current.panY + (desiredPanY - viewportRef.current.panY) * 0.22,
            },
            cssW,
            cssH,
          );
        }
      }

      mapHitsRef.current = drawStudioMap(canvas, {
        variant: "replay",
        image: img,
        sites,
        players,
        atk: replay.attacker,
        selected: selectedPlayerId,
        hovered: hoveredPlayerRef.current,
        labels: showLabels ? "all" : "none",
        trails: showTrails,
        facing: showFacing,
        marks: storyboardFrame ? [...storyboardFrame.marks, ...marks] : marks,
        storyboard: storyboardFrame?.tracks,
        telestrator: { strokes: strokesRef.current, draft: draftStrokeRef.current },
        spotlightDim: true,
        viewport: viewportRef.current,
        onAssetReady: bumpBasemapTick,
      });
    },
    [
      replay,
      sites,
      selectedPlayerId,
      showLabels,
      showTrails,
      showFacing,
      showCasts,
      storyboardFrame,
      followSelected,
      bumpBasemapTick,
    ],
  );

  drawMapAtRef.current = drawMapAt;

  // Match JSX canvas mount condition so ResizeObserver & wheel listeners always rebind after round switches
  const hasReplayCanvas = !referenceOnly && !(error && !replay) && !loadingReplay && replayMatchesContext;

  // Redraw when static options, selection, basemap, layout, strokes, zoom, or canvas mount change
  useEffect(() => {
    if (!hasReplayCanvas) return;
    drawMapAt(msRef.current);
  }, [drawMapAt, basemapTick, viewMode, smallPane, zoomLevel, strokes, referenceOnly, hasReplayCanvas]);

  // Mount ResizeObserver ONCE per canvas mount (never reconnect on playback ticks)
  useEffect(() => {
    const canvas = mapCanvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      viewportRef.current = clampViewport(viewportRef.current, canvas.clientWidth, canvas.clientHeight);
      drawMapAtRef.current(msRef.current);
    });
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [viewMode, hasReplayCanvas]);

  // Non-passive wheel listener for cursor-anchored smooth map zoom
  useEffect(() => {
    const canvas = mapCanvasRef.current;
    if (!canvas) return;
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const cx = ev.clientX - rect.left;
      const cy = ev.clientY - rect.top;
      const factor = ev.deltaY < 0 ? 1.18 : 1 / 1.18;
      const next = zoomViewportAt(
        viewportRef.current,
        viewportRef.current.zoom * factor,
        cx,
        cy,
        rect.width,
        rect.height,
      );
      viewportRef.current = next;
      setZoomLevel(Number(next.zoom.toFixed(2)));
      drawMapAtRef.current(msRef.current);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [viewMode, hasReplayCanvas]);

  const animateViewportTo = useCallback((target: StudioMapViewport) => {
    cancelAnimationFrame(viewportAnimRef.current);
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      viewportRef.current = target;
      setZoomLevel(Number(target.zoom.toFixed(2)));
      drawMapAtRef.current(msRef.current);
      return;
    }
    const start = { ...viewportRef.current };
    const t0 = performance.now();
    const dur = 190;
    const step = (now: number) => {
      const p = Math.min(1, (now - t0) / dur);
      const e = 1 - Math.pow(1 - p, 3);
      viewportRef.current = {
        zoom: start.zoom + (target.zoom - start.zoom) * e,
        panX: start.panX + (target.panX - start.panX) * e,
        panY: start.panY + (target.panY - start.panY) * e,
      };
      drawMapAtRef.current(msRef.current);
      if (p < 1) {
        viewportAnimRef.current = requestAnimationFrame(step);
      } else {
        viewportRef.current = target;
        setZoomLevel(Number(target.zoom.toFixed(2)));
      }
    };
    viewportAnimRef.current = requestAnimationFrame(step);
  }, []);

  useEffect(() => () => cancelAnimationFrame(viewportAnimRef.current), []);

  const stepZoom = useCallback(
    (delta: number) => {
      const canvas = mapCanvasRef.current;
      const w = canvas?.clientWidth || 500;
      const h = canvas?.clientHeight || 500;
      const next = zoomViewportAt(viewportRef.current, viewportRef.current.zoom + delta, w / 2, h / 2, w, h);
      animateViewportTo(next);
    },
    [animateViewportTo],
  );

  const resetZoom = useCallback(() => {
    setFollowSelected(false);
    animateViewportTo(DEFAULT_VIEWPORT);
  }, [animateViewportTo]);

  const exportMapFramePng = useCallback(() => {
    const canvas = mapCanvasRef.current;
    if (!canvas || !replay || !replayMatchesContext) return;
    const aTag = teamTag(replay.teams[0] || "A");
    const bTag = teamTag(replay.teams[1] || "B");
    const url = buildCompositeFrameDataUrl(canvas, {
      matchLabel: replay.match_name || `${aTag} vs ${bTag}`,
      mapLabel: mapName(replay.map_name),
      roundLabel: formatRoundNum(replay.round_num),
      scoreLabel: `${aTag} ${replay.score_before[0]}:${replay.score_before[1]} ${bTag}`,
      clockLabel: formatClock(msRef.current),
    });
    if (!url) {
      onToast?.("导出失败：画布不可用");
      return;
    }
    downloadDataUrl(url, `${replay.map_id}-R${String(replay.round_num).padStart(2, "0")}-${Math.round(msRef.current / 1000)}s.png`);
    onToast?.("已导出高清战术帧 PNG");
  }, [replay, replayMatchesContext, onToast]);

  const captureNoteSnapshot = useCallback(() => {
    const canvas = mapCanvasRef.current;
    if (!canvas || !replay || !replayMatchesContext) return undefined;
    const aTag = teamTag(replay.teams[0] || "A");
    const bTag = teamTag(replay.teams[1] || "B");
    return (
      buildCompositeFrameDataUrl(
        canvas,
        {
          matchLabel: replay.match_name || `${aTag} vs ${bTag}`,
          mapLabel: mapName(replay.map_name),
          roundLabel: formatRoundNum(replay.round_num),
          scoreLabel: `${aTag} ${replay.score_before[0]}:${replay.score_before[1]} ${bTag}`,
          clockLabel: formatClock(msRef.current),
        },
        720,
      ) || undefined
    );
  }, [replay, replayMatchesContext]);

  const openSaveNote = useCallback(() => {
    if (!replayMatchesContext) {
      onToast?.("当前回合数据加载中，请稍候再保存笔记");
      return;
    }
    setPlaying(false);
    noteSnapshotUrlRef.current = captureNoteSnapshot();
    setNoteOpen(true);
  }, [replayMatchesContext, captureNoteSnapshot, onToast]);

  // Navigation & queue actions
  const selectRound = useCallback(
    (nextRound: number, seekMs = 0) => {
      setPlaying(false);
      setClipMode(false);
      pendingSeekMsRef.current = seekMs;
      syncMs(seekMs);
      setRoundNum(nextRound);
      if (viewMode === "vod" && mapId) {
        setVodMountSec(broadcastVideoSec(mapId, nextRound, seekMs));
        setVodFrameKey(k => k + 1);
      }
    },
    [viewMode, mapId],
  );

  const jumpQueue = useCallback(
    (delta: number) => {
      if (queue.length < 2) return;
      const nextIdx = (queueIndex + delta + queue.length) % queue.length;
      const clip = queue[nextIdx];
      setPlaying(false);
      setQueueIndex(nextIdx);
      pendingSeekMsRef.current = clip.startMs;
      syncMs(clip.startMs);
      setMapId(clip.mapId);
      setRoundNum(clip.roundNum);
      if (viewMode === "vod") {
        setVodMountSec(broadcastVideoSec(clip.mapId, clip.roundNum, clip.startMs));
        setVodFrameKey(k => k + 1);
      }
    },
    [queue, queueIndex, viewMode],
  );

  const jumpEvent = useCallback(
    (dir: -1 | 1) => {
      if (!keyEvents.length || !replayMatchesContext) return;
      setPlaying(false);
      if (dir > 0) {
        const next = keyEvents.find(e => e.action_ms > msRef.current + 120);
        if (next) syncMs(next.action_ms);
      } else {
        const prev = [...keyEvents].reverse().find(e => e.action_ms < msRef.current - 120);
        if (prev) syncMs(prev.action_ms);
      }
    },
    [keyEvents, replayMatchesContext],
  );

  const toggleVodMode = useCallback(() => {
    if (viewMode === "vod") {
      setViewMode("map");
      return;
    }
    setPlaying(false);
    const sec = mapId && roundNum != null ? broadcastVideoSec(mapId, roundNum, msRef.current) : null;
    setVodMountSec(sec);
    setVodFrameKey(k => k + 1);
    setViewMode("vod");
    setSmallPane("video");
  }, [viewMode, mapId, roundNum]);

  const syncVodToMapClock = useCallback(() => {
    if (!mapId || roundNum == null) return;
    const sec = broadcastVideoSec(mapId, roundNum, msRef.current);
    setVodMountSec(sec);
    setVodFrameKey(k => k + 1);
    if (sec != null) {
      onToast?.(`已回到当前地图时刻（转播约 ${formatBroadcastTime(sec)}）`);
    }
  }, [mapId, roundNum, onToast]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (
        ev.defaultPrevented ||
        ev.isComposing ||
        hasOpenModal() ||
        isEditableTarget(ev.target) ||
        pickerOpen ||
        noteOpen ||
        deltaModalOpen ||
        similarOpen ||
        lineupModalOpen ||
        enrichmentOpen
      ) {
        return;
      }
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "z" && !ev.shiftKey) {
        if (strokesRef.current.length > 0) {
          ev.preventDefault();
          setStrokes(prev => prev.slice(0, -1));
        }
        return;
      }
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      if (ev.key === "Escape" && drawMode) {
        ev.preventDefault();
        cancelDrawing();
        setDrawMode(false);
        return;
      }
      if (ev.code === "Space") {
        ev.preventDefault();
        setPlaying(p => !p);
      } else if (ev.key === "d" || ev.key === "D") {
        ev.preventDefault();
        setPlaying(false);
        setDrawMode(v => {
          if (v) cancelDrawing();
          return !v;
        });
        setHoverCard(null);
      } else if (ev.key === "j" || ev.key === "J") {
        jumpQueue(1);
      } else if (ev.key === "k" || ev.key === "K") {
        jumpQueue(-1);
      } else if (ev.key === "[") {
        jumpEvent(-1);
      } else if (ev.key === "]") {
        jumpEvent(1);
      } else if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        ev.preventDefault();
        setPlaying(false);
        const step = (ev.shiftKey ? 5000 : 1000) * (ev.key === "ArrowRight" ? 1 : -1);
        syncMs(Math.max(0, Math.min(durationMs, msRef.current + step)));
      } else if (ev.key === "v" || ev.key === "V") {
        setViewMode(m => (m === "split" ? "map" : "split"));
      } else if (ev.key === "m" || ev.key === "M") {
        ev.preventDefault();
        openSaveNote();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    pickerOpen,
    noteOpen,
    deltaModalOpen,
    similarOpen,
    lineupModalOpen,
    enrichmentOpen,
    drawMode,
    cancelDrawing,
    openSaveNote,
    jumpQueue,
    jumpEvent,
    durationMs,
  ]);

  // Broadcast info for current map + round
  const broadcastBase = useMemo(
    () => (mapId ? getBroadcastInfo(mapId, roundNum, ms) : null),
    [mapId, roundNum, ms],
  );
  const activeVodEmbedUrl = useMemo(() => {
    if (!broadcastBase) return "";
    const tPart = vodMountSec != null ? `&t=${vodMountSec}` : "";
    return `https://player.bilibili.com/player.html?bvid=${broadcastBase.bvid}&cid=${broadcastBase.cid}&page=${broadcastBase.page}${tPart}&autoplay=0`;
  }, [broadcastBase, vodMountSec]);

  // Team tags & names
  const teamAName = replay?.teams[0] || mapDetail?.teams[0] || "Team A";
  const teamBName = replay?.teams[1] || mapDetail?.teams[1] || "Team B";
  const tagA = teamTag(teamAName);
  const tagB = teamTag(teamBName);
  const attackerTag = replay?.attacker === "B" ? tagB : tagA;
  const defenderTag = replay?.attacker === "B" ? tagA : tagB;

  // Ribbon items
  const { ribbonItems, roundWinners } = useMemo(() => {
    const winners = new Map<number, "A" | "B">();
    const items: RoundRibbonItem[] = (mapDetail?.rounds || []).map(r => {
      const w = r.winner === "B" ? "B" : "A";
      winners.set(r.round_num, w);
      return {
        roundNum: r.round_num,
        won: w === "A",
        winnerLabel: r.winner_name,
        inSample: true,
      };
    });
    return { ribbonItems: items, roundWinners: winners };
  }, [mapDetail]);

  // Active event highlight index
  const activeEventIdx = useMemo(() => {
    let best = -1;
    for (let i = 0; i < visibleEvents.length; i++) {
      if (visibleEvents[i].action_ms <= ms + 150) best = i;
    }
    return best;
  }, [visibleEvents, ms]);

  // Load similar rounds on demand
  const openSimilarModal = useCallback(() => {
    setSimilarOpen(true);
    if (!replay) return;
    setSimilarLoading(true);
    const focusTeam = replay.attacker === "A" ? teamAName : teamBName;
    api
      .analysisRounds({ team: focusTeam, map: replay.map_name, side: "atk", last_n: 20 })
      .then(res => setSimilarRounds(res.rounds.filter(r => !(r.map_id === mapId && r.round_num === roundNum)).slice(0, 12)))
      .catch(() => setSimilarRounds([]))
      .finally(() => setSimilarLoading(false));
  }, [replay, teamAName, teamBName, mapId, roundNum]);

  // Shared snapshot-window ΔWP attribution (matches FilmProbabilityBand turning points)
  const eventWpMap = useMemo(
    () => resolveEventWpAttribution(curve?.points || [], replay?.events || [], perspective),
    [curve, replay?.events, perspective],
  );

  // Event ΔWP rows for modal
  const deltaRows = useMemo(() => {
    return keyEvents.map(ev => {
      const attr = eventWpMap.get(ev);
      return {
        ev,
        dView: attr ? attr.deltaView : null,
        sharedCount: attr ? attr.sharedCount : 0,
      };
    });
  }, [eventWpMap, keyEvents]);

  // Broadcast Kill-Feed Ticker: kills active within [action_ms, action_ms + 5500ms]
  const liveKillFeed = useMemo(() => {
    if (!replay) return [];
    return replay.events
      .filter(ev => ev.type === "kill" && ms >= ev.action_ms - 80 && ms <= ev.action_ms + 5500)
      .slice(-4)
      .map(ev => {
        const attr = eventWpMap.get(ev);
        return {
          ev,
          actor: replay.players[ev.actor_id],
          target: replay.players[ev.target_id],
          dView: attr ? attr.deltaView : null,
          sharedCount: attr ? attr.sharedCount : 0,
        };
      });
  }, [replay, ms, eventWpMap]);

  // 45.0s Precision Spike Countdown HUD
  const activeSpike = useMemo(() => {
    if (!replay) return null;
    const plant = replay.events.find(ev => ev.type === "plant" && ms >= ev.action_ms);
    if (!plant) return null;
    const resolved = replay.events.some(
      ev => (ev.type === "defuse" || ev.type === "explode") && ev.action_ms >= plant.action_ms && ms >= ev.action_ms,
    );
    if (resolved) return null;
    const elapsedS = Math.max(0, (ms - plant.action_ms) / 1000);
    if (elapsedS > 46) return null;
    const remainS = Math.max(0, 45 - elapsedS);
    return {
      remainS,
      pct: Math.max(0, Math.min(100, (remainS / 45) * 100)),
      urgent: remainS <= 7,
      critical: remainS <= 3.5,
    };
  }, [replay, ms]);

  const hoveredRosterPlayer = useMemo(() => {
    if (!hoverCard || drawMode) return null;
    return [...atkPlayers, ...defPlayers].find(p => p.id === hoverCard.id) || null;
  }, [hoverCard, drawMode, atkPlayers, defPlayers]);

  const currentModelName = models.find(m => m.id === modelId)?.name || modelId || "Enhanced";
  const currentEnrichment = enrichment?.map_id === mapId && enrichment.round_num === roundNum ? enrichment : null;

  const handleReturn = useCallback(() => {
    const activeReplay = replay?.map_id === mapId ? replay : null;
    const activeMapDetail = mapDetail?.map_id === mapId ? mapDetail : null;
    onReturn({
      teams: activeReplay?.teams || activeMapDetail?.teams,
      mapName: activeReplay?.map_name || activeMapDetail?.map_name,
    });
  }, [onReturn, mapId, replay, mapDetail]);

  // Blind enrichment reference mode (preserved deep link)
  if (referenceOnly && mapId && roundNum != null) {
    return (
      <main className="ts-pane-pad">
        <div className="ts-group" style={{ marginBottom: 12 }}>
          <button type="button" className="ts-ghost" onClick={handleReturn}>
            <ArrowLeft />
            返回{sourceLabel}
          </button>
          <button type="button" className="ts-ghost" onClick={() => setReferenceOnly(false)}>
            退出盲标并打开二维回放
          </button>
        </div>
        <Suspense fallback={<p role="status">正在加载源视频盲标…</p>}>
          <EnrichmentReferences
            key={`${mapId}:${roundNum}`}
            mapId={mapId}
            roundNum={roundNum}
            onExit={() => setReferenceOnly(false)}
          />
        </Suspense>
      </main>
    );
  }

  const hasConflict = Boolean(replay?.team_order_conflict || mapDetail?.team_order_conflict);

  return (
    <main
      className={`ts-film ${hasConflict ? "has-conflict" : ""}`}
      data-research-title={
        replay?.match_name
          ? `${replay.match_name} · ${mapName(replay.map_name)}`
          : mapDetail?.match_name || "回放室"
      }
      data-research-summary={roundNum != null ? `第 ${roundNum} 回合` : ""}
    >
      {/* Row 1: Compact 38px NLE Header */}
      <header className="ts-film-head">
        <div className="ts-group">
          <button type="button" className="ts-ghost" onClick={handleReturn}>
            <ArrowLeft />
            返回{sourceLabel}
          </button>
          <h1>
            {mapName(replay?.map_name || mapDetail?.map_name || mapId || "回放室").toUpperCase()}
            {roundNum != null && <span className="ts-chip amber">{formatRoundNum(roundNum)}</span>}
          </h1>
          {replay && (
            <span className="ts-film-score-pill">
              局前 {tagA} {replay.score_before[0]}:{replay.score_before[1]} {tagB}
            </span>
          )}
          <button
            type="button"
            className="ts-ghost"
            onClick={() => setPickerOpen(true)}
            title="切换赛事、比赛与地图"
          >
            <SlidersHorizontal />
            选场
          </button>
        </div>

        <div className="ts-group">
          {queue.length > 1 && (
            <>
              <button
                type="button"
                className="ts-iconbtn"
                title="队列上一段 (K)"
                aria-label="队列上一段"
                onClick={() => jumpQueue(-1)}
              >
                <ChevronLeft />
              </button>
              <span className="ts-mono ts-tiny" style={{ whiteSpace: "nowrap" }}>
                队列 {queueIndex + 1}/{queue.length}
              </span>
              <button
                type="button"
                className="ts-iconbtn"
                title="队列下一段 (J)"
                aria-label="队列下一段"
                onClick={() => jumpQueue(1)}
              >
                <ChevronRight />
              </button>
            </>
          )}

          <button
            type="button"
            className={`ts-ghost ${viewMode === "split" ? "active" : ""}`}
            aria-pressed={viewMode === "split"}
            onClick={() => {
              setViewMode(m => (m === "split" ? "map" : "split"));
              setSmallPane("video");
            }}
            title="并排查看本地视频 (V)"
          >
            <Columns2 />
            <span className="ts-desktop-only">并排查看</span>
          </button>

          <button
            type="button"
            className={`ts-vod-btn ${viewMode === "vod" ? "on" : ""}`}
            aria-pressed={viewMode === "vod"}
            onClick={toggleVodMode}
            title={
              broadcastBase
                ? broadcastBase.anchored
                  ? `打开赛事录像（已核实锚点 · ${broadcastBase.mapLabel}）`
                  : `打开赛事录像（逐图入口 · ${broadcastBase.mapLabel}）`
                : "查看赛事录像来源"
            }
          >
            <Tv />
            赛事录像
            {broadcastBase && (
              <span className="ts-tiny ts-mono" style={{ opacity: 0.85 }}>
                {broadcastBase.anchored ? "·锚点" : "·逐图"}
              </span>
            )}
          </button>

          <button
            type="button"
            className="ts-film-note-btn"
            disabled={!replayMatchesContext}
            onClick={openSaveNote}
            title="保存复盘笔记 (M)"
          >
            <Bookmark />
            笔记
          </button>

          <button
            type="button"
            className="ts-ghost ts-desktop-only"
            onClick={() => setEnrichmentOpen(true)}
            title="查看本回合视频补充证据（技能/烟雾核验）"
          >
            <Database />
            补充数据
          </button>

          <button
            type="button"
            className="ts-iconbtn"
            aria-label="全局搜索"
            title="全局搜索 (Ctrl+K)"
            onClick={onOpenSearch}
          >
            <Search />
          </button>
        </div>
      </header>

      {/* Row 2: Frameless 30px Round Ribbon */}
      {(replay?.team_order_conflict || mapDetail?.team_order_conflict) && (
        <div className="ts-alert" role="status" style={{ margin: "6px 12px 0" }}>
          <AlertTriangle size={14} />
          <span>
            {replay?.team_order_warning ||
              mapDetail?.team_order_warning ||
              "该地图在跨源校验中存在队序冲突，已暂用 A/B 代号展示。"}
          </span>
        </div>
      )}
      <div className="ts-film-rounds">
        {ribbonItems.length > 0 ? (
          <RoundRibbon
            rounds={ribbonItems}
            activeRound={roundNum}
            teamALabel={tagA}
            teamBLabel={tagB}
            roundWinners={roundWinners}
            onSelect={rn => selectRound(rn, 0)}
          />
        ) : (
          <div className="ts-ribbon-skeleton" role="status" aria-label="正在加载回合条">
            {Array.from({ length: 12 }, (_, idx) => (
              <span key={idx} className="skeleton-shimmer" />
            ))}
          </div>
        )}
      </div>

      {/* Row 3: Stage — Pure 2D 3-Column OR Split Broadcast VOD / Local Video */}
      <section
        className={`ts-film-stage ${viewMode !== "map" ? "split" : ""}`}
        data-pane={smallPane}
        aria-label="回放舞台"
      >
        {/* Left Column: 10-Player Roster (Pure 2D mode) */}
        {viewMode === "map" && (
          <aside className="ts-film-panel ts-film-roster" aria-label="选手状态">
            <div className="ts-inspect-head">
              <span>选手状态</span>
              <span className="ts-mono ts-tiny">
                <b style={{ color: "var(--atk)" }}>{atkAlive}</b> v{" "}
                <b style={{ color: "var(--def)" }}>{defAlive}</b>
              </span>
            </div>
            {(atkLoadout > 0 || defLoadout > 0 || replay?.opening_economy) && (() => {
              const atkSide = replay?.attacker === "B" ? "B" : "A";
              const defSide = atkSide === "A" ? "B" : "A";
              const atkEco = replay?.opening_economy?.[atkSide];
              const defEco = replay?.opening_economy?.[defSide];
              return (
                <div className="ts-eco-bar" aria-label="双方开局购买与实时装备">
                  <div className="ts-eco-bar-head ts-mono">
                    <span
                      style={{ color: "var(--atk)" }}
                      title={`开局判定：${ecoSourceLabel(atkEco?.source)}${atkEco?.loadout != null ? `（开局装 ${(atkEco.loadout / 1000).toFixed(1)}k，${atkEco.known_players}/${atkEco.total_players} 人）` : ""} · 实时装备 ${(atkLoadout / 1000).toFixed(1)}k`}
                    >
                      {buyTierLabel(atkEco?.buy_tier)} · 现 {(atkLoadout / 1000).toFixed(1)}k
                    </span>
                    <span
                      style={{ color: "var(--def)" }}
                      title={`开局判定：${ecoSourceLabel(defEco?.source)}${defEco?.loadout != null ? `（开局装 ${(defEco.loadout / 1000).toFixed(1)}k，${defEco.known_players}/${defEco.total_players} 人）` : ""} · 实时装备 ${(defLoadout / 1000).toFixed(1)}k`}
                    >
                      现 {(defLoadout / 1000).toFixed(1)}k · {buyTierLabel(defEco?.buy_tier)}
                    </span>
                  </div>
                  <div className="ts-eco-bar-track">
                    <i
                      className="atk"
                      style={{
                        width: `${Math.round((atkLoadout / Math.max(1, atkLoadout + defLoadout)) * 100)}%`,
                      }}
                    />
                    <i
                      className="def"
                      style={{
                        width: `${Math.round((defLoadout / Math.max(1, atkLoadout + defLoadout)) * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              );
            })()}
            <div className="ts-roster-scroll">
              <div className="ts-roster-group is-atk">
                <div className="ts-roster-head atk">
                  <span>{attackerTag} · 进攻</span>
                  <span>
                    {atkAlive}/5{atkLoadout > 0 ? ` · 装 ${(atkLoadout / 1000).toFixed(1)}k` : ""}
                  </span>
                </div>
                {atkPlayers.map(p => (
                  <button
                    key={p.id}
                    type="button"
                    className={`ts-roster-row ${!p.alive ? "dead" : ""} ${selectedPlayerId === p.id ? "chosen" : ""}`}
                    onClick={() => setSelectedPlayerId(cur => (cur === p.id ? null : p.id))}
                  >
                    <div className="ts-roster-main">
                      <AgentAvatar agent={p.agent} side="atk" />
                      <b>{p.name}</b>
                      <RosterVitals alive={p.alive} hp={p.hp} armor={p.armor} weapon={p.weapon} />
                    </div>
                    {(p.money != null || p.loadout != null || p.abilities.length > 0 || p.ult) && (
                      <div className="ts-roster-sub">
                        {p.money != null && <span title="剩余经济">剩 {formatCredits(p.money)}</span>}
                        {p.loadout != null && <span title="装备价值">装 {formatCredits(p.loadout)}</span>}
                        {p.ult && (p.ult.ready || p.ult.points != null) && (
                          <span className={`ts-ult-tag ${p.ult.ready ? "ready" : ""}`} title="HUD 大招点数">
                            {p.ult.ready
                              ? "大招满"
                              : `大招 ${p.ult.points}${p.ult.required != null ? `/${p.ult.required}` : ""}`}
                          </span>
                        )}
                        {p.abilities.map(([aid, chg]) => (
                          <span key={aid} className={`ts-ab-pill ${chg === 0 ? "empty" : ""}`}>
                            {abilityName(aid)} {chg}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                ))}
              </div>

              <div className="ts-roster-group">
                <div className="ts-roster-head">
                  <span>{defenderTag} · 防守</span>
                  <span>
                    {defAlive}/5{defLoadout > 0 ? ` · 装 ${(defLoadout / 1000).toFixed(1)}k` : ""}
                  </span>
                </div>
                {defPlayers.map(p => (
                  <button
                    key={p.id}
                    type="button"
                    className={`ts-roster-row ${!p.alive ? "dead" : ""} ${selectedPlayerId === p.id ? "chosen" : ""}`}
                    onClick={() => setSelectedPlayerId(cur => (cur === p.id ? null : p.id))}
                  >
                    <div className="ts-roster-main">
                      <AgentAvatar agent={p.agent} side="def" />
                      <b>{p.name}</b>
                      <RosterVitals alive={p.alive} hp={p.hp} armor={p.armor} weapon={p.weapon} />
                    </div>
                    {(p.money != null || p.loadout != null || p.abilities.length > 0 || p.ult) && (
                      <div className="ts-roster-sub">
                        {p.money != null && <span title="剩余经济">剩 {formatCredits(p.money)}</span>}
                        {p.loadout != null && <span title="装备价值">装 {formatCredits(p.loadout)}</span>}
                        {p.ult && (p.ult.ready || p.ult.points != null) && (
                          <span className={`ts-ult-tag ${p.ult.ready ? "ready" : ""}`} title="HUD 大招点数">
                            {p.ult.ready
                              ? "大招满"
                              : `大招 ${p.ult.points}${p.ult.required != null ? `/${p.ult.required}` : ""}`}
                          </span>
                        )}
                        {p.abilities.map(([aid, chg]) => (
                          <span key={aid} className={`ts-ab-pill ${chg === 0 ? "empty" : ""}`}>
                            {abilityName(aid)} {chg}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                ))}
              </div>
            </div>
          </aside>
        )}

        {/* Center (or Left in Split): Constant-Dark 2D Tactical Map */}
        <div className="ts-film-map">
          <div className="ts-film-tools">
            <span className="ts-side-legend">
              <span>
                <i className="sq" />
                {attackerTag} 攻
              </span>
              <span>
                <i className="ci" />
                {defenderTag} 守
              </span>
              {replay && (
                <span className="ts-tiny ts-mono ts-desktop-only">
                  · {replay.winner === "A" ? tagA : tagB} {winTypeLabel(replay.win_type)}
                </span>
              )}
              {selectedPlayerId && replay?.players[selectedPlayerId] && (
                <button
                  type="button"
                  className="ts-chip amber"
                  onClick={() => setSelectedPlayerId(null)}
                  title="点击取消选中选手"
                >
                  {replay.players[selectedPlayerId].name} ×
                </button>
              )}
            </span>

            <div className="ts-group">
              {viewMode !== "map" && (
                <>
                  <button
                    type="button"
                    className="ts-tooltoggle"
                    onClick={() => setLineupModalOpen(true)}
                    title="查看 10 人状态"
                  >
                    <Users size={12} className="ts-ico-lead" />
                    {atkAlive}v{defAlive}
                  </button>
                  <button
                    type="button"
                    className="ts-tooltoggle ts-small-pane-switch"
                    onClick={() => setSmallPane("video")}
                  >
                    切到录像
                  </button>
                </>
              )}
              <button
                type="button"
                className={`ts-tooltoggle ${showTrails ? "on" : ""}`}
                aria-pressed={showTrails}
                onClick={() => setShowTrails(v => !v)}
              >
                轨迹
              </button>
              <button
                type="button"
                className={`ts-tooltoggle ${showFacing ? "on" : ""}`}
                aria-pressed={showFacing}
                onClick={() => setShowFacing(v => !v)}
              >
                朝向
              </button>
              <button
                type="button"
                className={`ts-tooltoggle ${showLabels ? "on" : ""}`}
                aria-pressed={showLabels}
                onClick={() => setShowLabels(v => !v)}
              >
                姓名
              </button>
              <button
                type="button"
                className={`ts-tooltoggle ${showCasts ? "on" : ""}`}
                aria-pressed={showCasts}
                onClick={() => setShowCasts(v => !v)}
              >
                施放
              </button>
              <button
                type="button"
                className={`ts-tooltoggle ${showStoryboard ? "on" : ""}`}
                aria-pressed={showStoryboard}
                title="叠加显示整回合全员移动路线"
                onClick={() => setShowStoryboard(v => !v)}
              >
                <Route size={12} className="ts-ico-lead" />
                全景路线
              </button>
              <button
                type="button"
                className={`ts-tooltoggle ${drawMode ? "on" : ""}`}
                aria-pressed={drawMode}
                title="战术画板 (D)"
                onClick={() => {
                  setPlaying(false);
                  setDrawMode(v => {
                    if (v) cancelDrawing();
                    return !v;
                  });
                  setHoverCard(null);
                }}
              >
                <PenTool size={12} className="ts-ico-lead" />
                画板
                {strokes.length > 0 && <span className="ts-mono" style={{ marginLeft: 3 }}>{strokes.length}</span>}
              </button>
              {viewMode === "map" && broadcastBase && (
                <button
                  type="button"
                  className="ts-tooltoggle ts-vod-stage-btn"
                  onClick={toggleVodMode}
                >
                  <Tv />
                  转播
                </button>
              )}
            </div>
          </div>

          <div className={`ts-film-map-wrap ${drawMode ? "drawing" : ""}`}>
            {error && !replay ? (
              <div className="ts-video-empty ts-video-empty-pad">
                <AlertTriangle size={24} className="ts-ico-danger" />
                <p>{error}</p>
                <button type="button" className="ts-ghost" onClick={() => setPickerOpen(true)}>
                  选择其他比赛
                </button>
              </div>
            ) : loadingReplay || !replayMatchesContext ? (
              <div className="ts-video-empty ts-video-empty-pad">
                <p className="ts-mono">加载回合轨迹中…</p>
              </div>
            ) : (
              <>
                <canvas
                  ref={mapCanvasRef}
                  className="ts-map-canvas"
                  style={{ cursor: drawMode ? "crosshair" : zoomLevel > 1 ? "grab" : undefined }}
                  aria-label="二维战术回放地图，支持滚轮缩放、拖拽平移，点击选手标记可高亮该选手轨迹与朝向"
                  onPointerDown={e => {
                    suppressClickRef.current = false;
                    if (e.button !== 0 || !replayMatchesContext) return;
                    const canvas = e.currentTarget;
                    if (drawMode) {
                      const rect = canvas.getBoundingClientRect();
                      const pt = canvasPointToUnit(
                        e.clientX - rect.left,
                        e.clientY - rect.top,
                        rect.width,
                        rect.height,
                        viewportRef.current,
                        "replay",
                      );
                      const id = `s-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
                      if (drawTool === "pin") {
                        const pinIdx = strokesRef.current.filter(s => s.kind === "pin").length + 1;
                        setStrokes(prev => [...prev, { id, kind: "pin", color: drawColor, pos: pt, index: pinIdx }]);
                        return;
                      }
                      canvas.setPointerCapture(e.pointerId);
                      drawPointerRef.current = { active: true, pointerId: e.pointerId, start: pt };
                      if (drawTool === "arrow") {
                        draftStrokeRef.current = { id, kind: "arrow", color: drawColor, from: pt, to: pt };
                      } else if (drawTool === "freehand") {
                        draftStrokeRef.current = { id, kind: "freehand", color: drawColor, points: [pt] };
                      } else {
                        draftStrokeRef.current = { id, kind: "zone", color: drawColor, center: pt, radius: 0.03 };
                      }
                      drawMapAtRef.current(msRef.current);
                      return;
                    }
                    if (viewportRef.current.zoom <= 1.001) return;
                    canvas.setPointerCapture(e.pointerId);
                    dragStateRef.current = {
                      active: true,
                      pointerId: e.pointerId,
                      startX: e.clientX,
                      startY: e.clientY,
                      originPanX: viewportRef.current.panX,
                      originPanY: viewportRef.current.panY,
                      moved: false,
                    };
                    canvas.style.cursor = "grabbing";
                  }}
                  onPointerMove={e => {
                    const canvas = e.currentTarget;
                    if (drawMode) {
                      if (drawPointerRef.current.active && drawPointerRef.current.pointerId === e.pointerId && draftStrokeRef.current) {
                        const rect = canvas.getBoundingClientRect();
                        const pt = canvasPointToUnit(
                          e.clientX - rect.left,
                          e.clientY - rect.top,
                          rect.width,
                          rect.height,
                          viewportRef.current,
                          "replay",
                        );
                        const d = draftStrokeRef.current;
                        if (d.kind === "arrow") {
                          draftStrokeRef.current = { ...d, to: pt };
                        } else if (d.kind === "freehand") {
                          const last = d.points[d.points.length - 1];
                          if (!last || Math.hypot(pt[0] - last[0], pt[1] - last[1]) > 0.008) {
                            draftStrokeRef.current = { ...d, points: [...d.points, pt] };
                          }
                        } else if (d.kind === "zone") {
                          draftStrokeRef.current = {
                            ...d,
                            radius: Math.max(0.025, Math.min(0.28, Math.hypot(pt[0] - d.center[0], pt[1] - d.center[1]))),
                          };
                        }
                        drawMapAtRef.current(msRef.current);
                      }
                      return;
                    }
                    const drag = dragStateRef.current;
                    if (drag.active && drag.pointerId === e.pointerId) {
                      const dx = e.clientX - drag.startX;
                      const dy = e.clientY - drag.startY;
                      if (!drag.moved && Math.hypot(dx, dy) > 4) {
                        drag.moved = true;
                        suppressClickRef.current = true;
                      }
                      if (drag.moved) {
                        setFollowSelected(false);
                        viewportRef.current = clampViewport(
                          {
                            zoom: viewportRef.current.zoom,
                            panX: drag.originPanX + dx,
                            panY: drag.originPanY + dy,
                          },
                          canvas.clientWidth,
                          canvas.clientHeight,
                        );
                        drawMapAtRef.current(msRef.current);
                      }
                      return;
                    }
                    const rect = canvas.getBoundingClientRect();
                    const mx = e.clientX - rect.left;
                    const my = e.clientY - rect.top;
                    const hit = findHitPlayer(mapHitsRef.current, mx, my);
                    const nextHover = hit?.id ?? null;
                    canvas.style.cursor = nextHover ? "pointer" : viewportRef.current.zoom > 1.001 ? "grab" : "default";
                    if (nextHover !== hoveredPlayerRef.current) {
                      hoveredPlayerRef.current = nextHover;
                      drawMapAtRef.current(msRef.current);
                    }
                    if (hit) {
                      setHoverCard({ id: hit.id, x: mx, y: my });
                    } else {
                      setHoverCard(cur => (cur ? null : cur));
                    }
                  }}
                  onPointerUp={e => {
                    if (drawPointerRef.current.active && drawPointerRef.current.pointerId === e.pointerId) {
                      const wasDrawing = drawMode;
                      drawPointerRef.current.active = false;
                      drawPointerRef.current.pointerId = -1;
                      try {
                        e.currentTarget.releasePointerCapture(e.pointerId);
                      } catch {
                        /* ignore */
                      }
                      const finished = draftStrokeRef.current;
                      draftStrokeRef.current = null;
                      if (wasDrawing && finished) {
                        const valid =
                          finished.kind === "arrow"
                            ? Math.hypot(finished.to[0] - finished.from[0], finished.to[1] - finished.from[1]) > 0.015
                            : finished.kind === "freehand"
                              ? finished.points.length >= 2
                              : true;
                        if (valid) setStrokes(prev => [...prev, finished]);
                        else drawMapAtRef.current(msRef.current);
                      } else if (finished) {
                        drawMapAtRef.current(msRef.current);
                      }
                      return;
                    }
                    const drag = dragStateRef.current;
                    if (drag.active && drag.pointerId === e.pointerId) {
                      drag.active = false;
                      try {
                        e.currentTarget.releasePointerCapture(e.pointerId);
                      } catch {
                        /* ignore if already released */
                      }
                      e.currentTarget.style.cursor = viewportRef.current.zoom > 1.001 ? "grab" : "default";
                    }
                  }}
                  onPointerCancel={e => {
                    if (drawPointerRef.current.active && drawPointerRef.current.pointerId === e.pointerId) {
                      drawPointerRef.current.active = false;
                      draftStrokeRef.current = null;
                      drawMapAtRef.current(msRef.current);
                    }
                    const drag = dragStateRef.current;
                    if (drag.active && drag.pointerId === e.pointerId) {
                      drag.active = false;
                      suppressClickRef.current = false;
                      try {
                        e.currentTarget.releasePointerCapture(e.pointerId);
                      } catch {
                        /* ignore if already released */
                      }
                      e.currentTarget.style.cursor = viewportRef.current.zoom > 1.001 ? "grab" : "default";
                    }
                  }}
                  onPointerLeave={() => {
                    setHoverCard(null);
                    if (hoveredPlayerRef.current !== null) {
                      hoveredPlayerRef.current = null;
                      drawMapAtRef.current(msRef.current);
                    }
                  }}
                  onDoubleClick={() => {
                    if (!drawMode) resetZoom();
                  }}
                  onClick={e => {
                    if (drawMode) return;
                    if (suppressClickRef.current) {
                      suppressClickRef.current = false;
                      return;
                    }
                    const rect = e.currentTarget.getBoundingClientRect();
                    const best = findHitPlayer(mapHitsRef.current, e.clientX - rect.left, e.clientY - rect.top);
                    setSelectedPlayerId(cur => (best ? (cur === best.id ? null : best.id) : null));
                  }}
                />

                {/* 45.0s Precision Spike Countdown HUD */}
                {activeSpike && (
                  <div
                    className={`ts-spike-hud ${activeSpike.urgent ? "urgent" : ""} ${activeSpike.critical ? "critical" : ""}`}
                    role="status"
                    aria-label={`爆能器剩余 ${activeSpike.remainS.toFixed(1)} 秒`}
                  >
                    <div className="ts-spike-hud-row">
                      <SpikeGlyph label="爆能器已安放" />
                      <span className="ts-spike-hud-label">SPIKE</span>
                      <strong className="ts-mono">{activeSpike.remainS.toFixed(1)}s</strong>
                    </div>
                    <div className="ts-spike-hud-track">
                      <i className="fill" style={{ width: `${activeSpike.pct}%` }} />
                      <span className="notch full" style={{ left: `${(7 / 45) * 100}%` }} title="7.0s 完整拆包临界点" />
                      <span className="notch half" style={{ left: `${(3.5 / 45) * 100}%` }} title="3.5s 半拆临界点" />
                    </div>
                  </div>
                )}

                {/* Broadcast Kill-Feed Ticker */}
                {liveKillFeed.length > 0 && (
                  <div className="ts-killfeed" aria-label="实时击杀播报">
                    {liveKillFeed.map(({ ev, actor, target, dView, sharedCount }, idx) => {
                      const actorIsAtk = actor?.team === replay?.attacker;
                      const targetIsAtk = target?.team === replay?.attacker;
                      return (
                        <button
                          key={`${ev.action_ms}-${ev.actor_id}-${ev.target_id}-${idx}`}
                          type="button"
                          className="ts-killfeed-item"
                          onClick={() => setSelectedPlayerId(actor?.id || null)}
                        >
                          <span className={`kf-name ${actorIsAtk ? "atk" : "def"}`}>
                            <AgentAvatar agent={actor?.agent} size={18} decorative />
                            {actor?.name || "?"}
                          </span>
                          <span className="kf-wp ts-mono">{ev.weapon ? weaponName(ev.weapon) : "技能"}</span>
                          <span className={`kf-name ${targetIsAtk ? "atk" : "def"}`}>
                            {target?.name || "?"}
                            <AgentAvatar agent={target?.agent} size={18} decorative />
                          </span>
                          {dView != null && Math.abs(dView) >= 0.01 && (
                            <span
                              className={`kf-delta ts-mono ${dView > 0 ? "pos" : "neg"}`}
                              title={
                                sharedCount > 1
                                  ? `同快照窗口共 ${sharedCount} 个事件共同变化`
                                  : "事件前后相邻模型快照胜率变化"
                              }
                            >
                              {fmtPp(dView)}
                              {sharedCount > 1 ? `×${sharedCount}` : ""}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Tactical Telestrator Left-Edge Tool Rail */}
                {drawMode && (
                  <div className="ts-telestrator-rail" role="toolbar" aria-label="战术画板工具">
                    {(
                      [
                        { id: "arrow", label: "箭头", icon: MoveUpRight },
                        { id: "freehand", label: "路线", icon: PenTool },
                        { id: "zone", label: "区域", icon: Circle },
                        { id: "pin", label: "标点", icon: MapPin },
                      ] as const
                    ).map(t => (
                      <button
                        key={t.id}
                        type="button"
                        className={drawTool === t.id ? "active" : ""}
                        title={t.label}
                        aria-label={t.label}
                        aria-pressed={drawTool === t.id}
                        onClick={() => {
                          cancelDrawing();
                          setDrawTool(t.id);
                        }}
                      >
                        <t.icon size={14} />
                      </button>
                    ))}
                    <span className="ts-tr-sep" aria-hidden="true" />
                    {(Object.keys(TELESTRATOR_COLORS) as TelestratorColor[]).map(cid => (
                      <button
                        key={cid}
                        type="button"
                        className={`ts-tr-swatch ${drawColor === cid ? "active" : ""}`}
                        title={TELESTRATOR_COLORS[cid].label}
                        aria-label={TELESTRATOR_COLORS[cid].label}
                        onClick={() => {
                          cancelDrawing();
                          setDrawColor(cid);
                        }}
                      >
                        <i style={{ background: TELESTRATOR_COLORS[cid].stroke }} />
                      </button>
                    ))}
                    <span className="ts-tr-sep" aria-hidden="true" />
                    <button
                      type="button"
                      disabled={strokes.length === 0}
                      title="撤销 (Ctrl+Z)"
                      aria-label="撤销"
                      onClick={() => {
                        cancelDrawing();
                        setStrokes(prev => prev.slice(0, -1));
                      }}
                    >
                      <Undo2 size={14} />
                    </button>
                    <button
                      type="button"
                      disabled={strokes.length === 0}
                      title="清空画板"
                      aria-label="清空画板"
                      onClick={() => {
                        cancelDrawing();
                        setStrokes([]);
                      }}
                    >
                      <Trash2 size={14} />
                    </button>
                    <button
                      type="button"
                      disabled={!replayMatchesContext}
                      title="导出当前战术帧 PNG"
                      aria-label="导出战术帧 PNG"
                      onClick={exportMapFramePng}
                    >
                      <Camera size={14} />
                    </button>
                  </div>
                )}

                {/* Floating Tactical Hover Card */}
                {hoveredRosterPlayer && hoverCard && (
                  <div
                    className="ts-map-hovercard"
                    style={{
                      left: Math.min(Math.max(12, hoverCard.x + 16), Math.max(12, (mapCanvasRef.current?.clientWidth || 400) - 210)),
                      top: Math.min(Math.max(12, hoverCard.y + 16), Math.max(12, (mapCanvasRef.current?.clientHeight || 400) - 108)),
                    }}
                    aria-hidden="true"
                  >
                    <div className="hc-head">
                      <AgentAvatar
                        agent={hoveredRosterPlayer.agent}
                        side={hoveredRosterPlayer.team === replay?.attacker ? "atk" : "def"}
                        size={24}
                        decorative
                      />
                      <div>
                        <b>{hoveredRosterPlayer.name}</b>
                        <small>{hoveredRosterPlayer.alive ? (hoveredRosterPlayer.weapon ? weaponName(hoveredRosterPlayer.weapon) : "存活") : "已阵亡"}</small>
                      </div>
                      {hoveredRosterPlayer.alive && (
                        <span className="hc-hp ts-mono">
                          {hoveredRosterPlayer.hp ?? 100}
                          {hoveredRosterPlayer.armor ? `+${hoveredRosterPlayer.armor}` : ""}
                        </span>
                      )}
                    </div>
                    {(hoveredRosterPlayer.money != null || hoveredRosterPlayer.loadout != null) && (
                      <div className="hc-eco ts-mono">
                        <span>剩 {formatCredits(hoveredRosterPlayer.money)}</span>
                        <span>装 {formatCredits(hoveredRosterPlayer.loadout)}</span>
                      </div>
                    )}
                    {hoveredRosterPlayer.abilities.length > 0 && (
                      <div className="hc-abs">
                        {hoveredRosterPlayer.abilities.map(([aid, chg]) => (
                          <span key={aid} className={chg === 0 ? "empty" : ""}>
                            {abilityName(aid)} {chg}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                <div className="ts-map-zoom" role="group" aria-label="地图缩放控制">
                  <button
                    type="button"
                    aria-label="缩小地图"
                    title="缩小地图"
                    disabled={zoomLevel <= MIN_ZOOM}
                    onClick={() => stepZoom(-0.4)}
                  >
                    <Minus size={13} />
                  </button>
                  <span className="ts-mono" title="滚轮缩放 · 放大后可拖拽平移 · 双击重置">
                    {zoomLevel.toFixed(1)}×
                  </span>
                  <button
                    type="button"
                    aria-label="放大地图"
                    title="放大地图"
                    disabled={zoomLevel >= MAX_ZOOM}
                    onClick={() => stepZoom(0.4)}
                  >
                    <Plus size={13} />
                  </button>
                  {selectedPlayerId && zoomLevel > 1.01 && (
                    <button
                      type="button"
                      className={followSelected ? "is-on" : ""}
                      aria-label="跟随选中选手"
                      aria-pressed={followSelected}
                      title="缩放视角跟随选中选手"
                      onClick={() => setFollowSelected(v => !v)}
                    >
                      <LocateFixed size={12} />
                    </button>
                  )}
                  <button
                    type="button"
                    aria-label="导出当前战术帧 PNG"
                    title="导出当前战术帧 PNG"
                    onClick={exportMapFramePng}
                  >
                    <Camera size={12} />
                  </button>
                  {zoomLevel > 1.01 && (
                    <button
                      type="button"
                      aria-label="重置缩放"
                      title="重置缩放（双击地图）"
                      onClick={resetZoom}
                    >
                      <RotateCcw size={12} />
                    </button>
                  )}
                </div>
              </>
            )}
          </div>
        </div>

        {/* Right Column (Pure 2D): Key Events List */}
        {viewMode === "map" && (
          <aside className="ts-film-panel ts-film-events" aria-label="关键事件">
            <div className="ts-inspect-head">
              <span>关键事件</span>
              <span className="ts-tiny ts-mono">{visibleEvents.length} 条</span>
            </div>
            <div className="ts-events-mini">
              {visibleEvents.length === 0 ? (
                <p className="ts-empty">本回合暂无事件</p>
              ) : (
                visibleEvents.map((ev, idx) => (
                  <button
                    key={`${ev.action_ms}-${ev.type}-${idx}`}
                    type="button"
                    className="ts-event-line"
                    disabled={!replayMatchesContext}
                    aria-current={idx === activeEventIdx ? "time" : undefined}
                    onClick={() => {
                      if (!replayMatchesContext) return;
                      setPlaying(false);
                      syncMs(ev.action_ms);
                      saveResume(ev.action_ms);
                    }}
                  >
                    <span className="ev-t">{formatClock(ev.action_ms)}</span>
                    <span className="ev-d">
                      {ev.type === "kill" ? (
                        <>
                          {replay?.players?.[ev.actor_id]?.name || ev.actor_id || "未知"} →{" "}
                          {replay?.players?.[ev.target_id]?.name || ev.target_id || "对手"}
                          {ev.weapon && <span className="ev-wp"> ({weaponName(ev.weapon)})</span>}
                        </>
                      ) : (
                        formatEventText(ev, replay?.players || {})
                      )}
                    </span>
                    <span
                      className={`ev-tag ${
                        ev.type === "ability" ? "cast" : ev.type !== "kill" ? "key" : ""
                      }`}
                    >
                      {eventTypeLabel(ev.type)}
                    </span>
                  </button>
                ))
              )}
            </div>
          </aside>
        )}

        {/* Right Pane (Broadcast VOD Mode) */}
        {viewMode === "vod" && (
          <section className="ts-video-pane" aria-label="真实赛事录像">
            <div className="ts-video-head">
              <div className="ts-group">
                <button
                  type="button"
                  className="ts-tooltoggle ts-small-pane-switch"
                  onClick={() => setSmallPane("map")}
                >
                  切回地图
                </button>
                <Tv size={14} className="ts-ico-accent" />
                <span>真实赛事录像</span>
                {broadcastBase && (
                  <span className="ts-tiny ts-mono">
                    {broadcastBase.matchLabel} · {broadcastBase.mapLabel}
                  </span>
                )}
              </div>
              <div className="ts-group">
                {broadcastBase && (
                  <a
                    className="ts-text-btn"
                    href={broadcastBase.externalUrl}
                    target="_blank"
                    rel="noreferrer"
                  >
                    B站原页
                    <ExternalLink size={12} className="ts-ico-trail" />
                  </a>
                )}
                {broadcastBase?.youtubeUrl && (
                  <a
                    className="ts-text-btn"
                    href={broadcastBase.youtubeUrl}
                    target="_blank"
                    rel="noreferrer"
                  >
                    YouTube 备用
                    <ExternalLink size={12} className="ts-ico-trail" />
                  </a>
                )}
                <button
                  type="button"
                  className="ts-ghost ts-btn-xs"
                  onClick={() => setViewMode("split")}
                >
                  本机录像
                </button>
                <button
                  type="button"
                  className="ts-iconbtn"
                  aria-label="关闭转播并返回三栏地图"
                  onClick={() => setViewMode("map")}
                >
                  <X />
                </button>
              </div>
            </div>

            {broadcastBase ? (
              <>
                <div className="ts-vod-notice" role="status">
                  <div className="ts-vod-notice-text">
                    {broadcastBase.anchored ? (
                      <>
                        <b>已定位到本回合附近，两个播放器独立播放</b>
                        <span className="ts-mono">
                          {roundNum != null ? formatRoundNum(roundNum) : ""}
                          {replay ? `（局前 ${tagA} ${replay.score_before[0]}:${replay.score_before[1]} ${tagB}）` : ""}
                          · 地图 {formatClock(ms)} → 转播约{" "}
                          {broadcastBase.formattedTime || (vodMountSec != null ? formatBroadcastTime(vodMountSec) : "—")}
                        </span>
                      </>
                    ) : (
                      <>
                        <b>逐图入口，两个播放器独立播放</b>
                        <span>
                          当前 {roundNum != null ? formatRoundNum(roundNum) : ""} 仅有地图级来源（{broadcastBase.mapLabel} · P{broadcastBase.page}），尚未登记回合锚点，请在同图录像中查找对应回合。
                        </span>
                      </>
                    )}
                  </div>
                  {broadcastBase.anchored && (
                    <button
                      type="button"
                      className="ts-text-btn ts-vod-sync-btn"
                      onClick={syncVodToMapClock}
                    >
                      <RefreshCw size={12} className="ts-ico-lead" />
                      回到当前地图时刻（{broadcastBase.formattedTime}）
                    </button>
                  )}
                </div>

                <div className="ts-video-body">
                  <iframe
                    key={`${mapId}-${roundNum}-${vodMountSec ?? "map"}-${vodFrameKey}`}
                    className="ts-vod-iframe"
                    src={activeVodEmbedUrl}
                    title={`赛事转播 ${broadcastBase.matchLabel} ${broadcastBase.mapLabel}`}
                    allow="autoplay; fullscreen"
                    allowFullScreen
                    referrerPolicy="no-referrer"
                  />
                </div>

                <div className="ts-video-details">
                  <span className="ts-video-foot">
                    来源：{broadcastBase.castLabel}（BV {broadcastBase.bvid} · P{broadcastBase.page}）
                  </span>
                  <span className="ts-video-foot">
                    联动边界：外部转播播放器与二维行动时钟独立运行，仅按需外链加载；项目不存储视频文件。
                  </span>
                </div>
              </>
            ) : (
              <div className="ts-video-body">
                <div className="ts-video-empty">
                  <Tv size={28} className="ts-video-empty-icon" />
                  <h3 className="ts-video-empty-title">
                    当前比赛暂无已登记的赛事录像
                  </h3>
                  <p>
                    项目只保存公开赛事来源链接、地图分 P 映射与已核实的时间锚点（当前已登记样例：360-m1 Sunset / 360-m2 Haven）。对于尚未登记转播的比赛，你可以载入本机视频文件手动对齐，或返回三栏地图回放。
                  </p>
                  <div className="ts-group ts-group-center">
                    <button type="button" className="ts-btn" onClick={() => setViewMode("split")}>
                      <FolderOpen />
                      载入本机录像
                    </button>
                    <button type="button" className="ts-ghost" onClick={() => setViewMode("map")}>
                      返回三栏地图
                    </button>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {/* Right Pane (Local Video Split Mode) */}
        {viewMode === "split" && (
          <section className="ts-video-pane" aria-label="本机赛事录像">
            <div className="ts-video-head">
              <div className="ts-group">
                <button
                  type="button"
                  className="ts-tooltoggle ts-small-pane-switch"
                  onClick={() => setSmallPane("map")}
                >
                  切回地图
                </button>
                <Film size={14} className="ts-ico-accent" />
                <span>本机录像并排查看</span>
                {localVideoName && <span className="ts-tiny ts-mono">{localVideoName}</span>}
              </div>
              <div className="ts-group">
                {localVideoUrl && (
                  <button
                    type="button"
                    className="ts-ghost ts-btn-xs"
                    onClick={() => localFileInputRef.current?.click()}
                  >
                    <FolderOpen size={13} />
                    更换文件
                  </button>
                )}
                {localVideoUrl && (
                  <button
                    type="button"
                    className="ts-ghost ts-btn-xs"
                    onClick={() => {
                      const vid = localVideoRef.current;
                      if (!vid) return;
                      setLocalVideoOffset(vid.currentTime - ms / 1000);
                      onToast?.(`已对齐：视频 ${formatClock(vid.currentTime * 1000)} ↔ 地图 ${formatClock(ms)}`);
                    }}
                  >
                    对准当前时刻
                  </button>
                )}
                {localVideoOffset != null && (
                  <button
                    type="button"
                    className="ts-ghost ts-btn-xs"
                    onClick={() => setLocalVideoOffset(null)}
                  >
                    解除对齐
                  </button>
                )}
                <button
                  type="button"
                  className="ts-iconbtn"
                  aria-label="关闭并排看片"
                  onClick={() => setViewMode("map")}
                >
                  <X />
                </button>
              </div>
            </div>

            <input
              ref={localFileInputRef}
              type="file"
              accept="video/*"
              hidden
              onChange={e => {
                const file = e.target.files?.[0];
                if (!file) return;
                if (localVideoUrl) URL.revokeObjectURL(localVideoUrl);
                setLocalVideoUrl(URL.createObjectURL(file));
                setLocalVideoName(file.name);
                setLocalVideoOffset(null);
              }}
            />

            <div className="ts-video-body">
              {localVideoUrl ? (
                <video ref={localVideoRef} src={localVideoUrl} controls playsInline />
              ) : (
                <div className="ts-video-empty">
                  <Film size={28} className="ts-video-empty-icon" />
                  <h3 className="ts-video-empty-title">
                    载入本机录像与二维地图对照
                  </h3>
                  <p>
                    视频仅在本浏览器本地读取，不上传服务器。载入后把视频停在任意已确认事件画面，点「对准当前时刻」即可联动跟随。
                  </p>
                  <div className="ts-group ts-group-center">
                    <button
                      type="button"
                      className="ts-btn"
                      onClick={() => localFileInputRef.current?.click()}
                    >
                      <FolderOpen />
                      选择本机视频
                    </button>
                    {broadcastBase && (
                      <button type="button" className="ts-ghost" onClick={toggleVodMode}>
                        改看在线赛事录像
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="ts-video-details">
              <span className="ts-video-foot">
                {localVideoOffset != null
                  ? `已对齐偏移：${localVideoOffset >= 0 ? "+" : ""}${localVideoOffset.toFixed(2)}s`
                  : "尚未对齐：拖动视频至对应回合画面后点「对准当前时刻」。"}
              </span>
              <span className="ts-video-foot">本地文件不会离开本机浏览器</span>
            </div>
          </section>
        )}
      </section>

      {/* Row 4: Bottom NLE Transport + Full-Width Win-Probability Band */}
      <footer className="ts-timeline" aria-label="播放控制与胜率曲线">
        <div className="ts-transport">
          <div className="ts-group">
            <button
              type="button"
              className="ts-btn"
              onClick={() => {
                const stopAt = clipMode && activeClip ? Math.min(durationMs, activeClip.endMs) : durationMs;
                if (!playing && msRef.current >= stopAt - 50) {
                  syncMs(clipMode && activeClip ? activeClip.startMs : 0);
                }
                setPlaying(p => !p);
              }}
            >
              {playing ? <Pause /> : <Play />}
              {playing ? "暂停" : "播放"}
            </button>
            <button
              type="button"
              className="ts-iconbtn"
              title="上一个关键事件 ([)"
              aria-label="上一个关键事件"
              onClick={() => jumpEvent(-1)}
            >
              <SkipBack />
            </button>
            <button
              type="button"
              className="ts-iconbtn"
              title="下一个关键事件 (])"
              aria-label="下一个关键事件"
              onClick={() => jumpEvent(1)}
            >
              <SkipForward />
            </button>
            <span className="ts-film-clock ts-mono">
              {formatClock(ms)} <span className="ts-tiny">/ {formatClock(durationMs)}</span>
            </span>
          </div>

          <div className="ts-group">
            <Select value={String(speed)} onValueChange={v => setSpeed(Number(v))}>
              <SelectTrigger id="ts-speed-sel" aria-label="播放倍速" className="ts-transport-select">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="0.5">0.5×</SelectItem>
                <SelectItem value="1">1×</SelectItem>
                <SelectItem value="1.5">1.5×</SelectItem>
                <SelectItem value="2">2×</SelectItem>
              </SelectContent>
            </Select>

            {activeClip && activeClip.endMs > activeClip.startMs && (
              <button
                type="button"
                className={`ts-tooltoggle ${clipMode ? "on" : ""}`}
                onClick={() => setClipMode(v => !v)}
                title="按片段窗口播放或完整播放整回合"
              >
                {clipMode ? "按片段" : "整回合"}
              </button>
            )}

            <button
              type="button"
              className="ts-tooltoggle"
              onClick={() => setPerspective(p => (p === "atk" ? "def" : "atk"))}
              title="切换攻守胜率视角"
            >
              {perspective === "atk" ? "攻方视角" : "守方视角"}
            </button>

            {models.length > 0 && (
              <Select
                value={modelId}
                onValueChange={v => {
                  setUserPickedModel(true);
                  setModelId(v);
                }}
              >
                <SelectTrigger aria-label="胜率模型" className="ts-transport-select wide">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {models.map(m => (
                    <SelectItem key={m.id} value={m.id}>
                      {m.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}

            <button
              type="button"
              className="ts-tooltoggle ts-desktop-only"
              onClick={() => setDeltaModalOpen(true)}
            >
              <TrendingUp size={12} style={{ marginRight: 3, verticalAlign: "-1px" }} />
              事件胜率
            </button>

            <button
              type="button"
              className="ts-tooltoggle ts-desktop-only"
              onClick={openSimilarModal}
            >
              <Layers size={12} style={{ marginRight: 3, verticalAlign: "-1px" }} />
              找同类回合
            </button>
          </div>
        </div>

        <FilmProbabilityBand
          attackerTag={attackerTag}
          defenderTag={defenderTag}
          perspective={perspective}
          modelName={currentModelName}
          points={curve?.points || []}
          durationMs={durationMs}
          currentMs={ms}
          clip={activeClip}
          events={replay?.events || []}
          players={replay?.players}
          showCasts={showCasts}
          aliveSeries={aliveSeries}
          loading={loadingCurve || loadingReplay || modelsStatus === "loading"}
          emptyMessage={
            modelsStatus === "unavailable"
              ? "胜率模型当前不可用（2D 回放正常可用）"
              : curveFailed
                ? "当前回合胜率曲线加载失败（2D 回放正常可用）"
                : undefined
          }
          onPauseForScrub={() => setPlaying(false)}
          onSeek={nextMs => syncMs(nextMs)}
          onSeekCommit={() => saveResume(msRef.current)}
        />
      </footer>

      {/* Modal 1: Match & Model Picker */}
      {pickerOpen && (
        <ModalFrame
          title="选择比赛和地图"
          wide
          onClose={() => setPickerOpen(false)}
          footer={
            <>
              <span className="ts-tiny ts-mono">
                当前：{mapId || "—"} {roundNum != null ? formatRoundNum(roundNum) : ""}
              </span>
              <button type="button" className="ts-btn" onClick={() => setPickerOpen(false)}>
                完成
              </button>
            </>
          }
        >
          <div className="ts-filters" role="group" aria-label="赛事级别">
            <button
              type="button"
              className={tierId === "all" ? "active" : ""}
              onClick={() => setTierId("all")}
            >
              全部级别
            </button>
            {presentTiers.map(t => (
              <button
                key={t.id}
                type="button"
                className={tierId === t.id ? "active" : ""}
                onClick={() => setTierId(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="ts-form">
            <div className="ts-field">
              <span>赛事</span>
              <Select
                value={eventId === "" ? undefined : String(eventId)}
                onValueChange={v => setEventId(v ? Number(v) : "")}
              >
                <SelectTrigger aria-label="赛事">
                  <SelectValue placeholder="选择赛事" />
                </SelectTrigger>
                <SelectContent>
                  {filteredEvents.map(ev => (
                    <SelectItem key={ev.event_id} value={String(ev.event_id)}>
                      {ev.event_name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="ts-field">
              <span>比赛系列赛</span>
              <Select value={seriesId || undefined} onValueChange={setSeriesId}>
                <SelectTrigger aria-label="比赛系列赛">
                  <SelectValue placeholder="选择系列赛" />
                </SelectTrigger>
                <SelectContent>
                  {seriesList.map(s => (
                    <SelectItem key={String(s.series_id)} value={String(s.series_id)}>
                      {s.start_date || "—"} · {s.match_name} ({s.stage || "—"})
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="ts-field">
              <span>地图</span>
              <Select
                value={mapId || undefined}
                onValueChange={nextMap => {
                  setMapId(nextMap);
                  setRoundNum(1);
                  setQueue([]);
                  setQueueIndex(0);
                  setSnapshot(null);
                  pendingSeekMsRef.current = 0;
                }}
              >
                <SelectTrigger aria-label="地图">
                  <SelectValue placeholder="选择地图" />
                </SelectTrigger>
                <SelectContent>
                  {(series?.maps || []).map(m => (
                    <SelectItem key={m.map_id} value={m.map_id}>
                      地图 {m.map_number} · {mapName(m.map_name)} ({m.rounds} 回合)
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            {models.length > 0 && (
              <div className="ts-field">
                <span>胜率模型</span>
                <Select
                  value={modelId || undefined}
                  onValueChange={v => {
                    setUserPickedModel(true);
                    setModelId(v);
                  }}
                >
                  <SelectTrigger aria-label="胜率模型">
                    <SelectValue placeholder="选择模型" />
                  </SelectTrigger>
                  <SelectContent>
                    {models.map(m => (
                      <SelectItem key={m.id} value={m.id}>
                        {m.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>
        </ModalFrame>
      )}

      {/* Modal 2: Save Observation Note (M) */}
      {noteOpen && (
        <SaveNoteModal
          snapshot={effectiveSnapshot}
          clips={effectiveQueue}
          activeIndex={Math.min(effectiveActiveIndex, Math.max(0, effectiveQueue.length - 1))}
          currentMs={ms}
          durationMs={durationMs}
          drawings={strokes.length > 0 ? strokes : undefined}
          snapshotDataUrl={noteSnapshotUrlRef.current}
          onSave={async (note, snap) => {
            const res = await onSaveNote(note, snap);
            if (res.ok) {
              noteSnapshotUrlRef.current = undefined;
              setNoteOpen(false);
            }
            return res;
          }}
          onClose={() => {
            noteSnapshotUrlRef.current = undefined;
            setNoteOpen(false);
          }}
        />
      )}

      {/* Modal 3: Event-by-Event ΔWP */}
      {deltaModalOpen && (
        <ModalFrame
          title={`关键事件胜率变化（${perspective === "atk" ? "攻方视角" : "守方视角"} · ${currentModelName}）`}
          wide
          onClose={() => setDeltaModalOpen(false)}
        >
          <p className="ts-tiny" style={{ marginBottom: 10 }}>
            ΔWP 为事件前后相邻模型快照（间隔 ≤ 1.5s）的胜率变化（%），点击行跳转到对应时刻。
          </p>
          {deltaRows.length === 0 ? (
            <p className="ts-empty">本回合无击杀或安拆包事件</p>
          ) : (
            deltaRows.map(({ ev, dView, sharedCount }, i) => (
              <button
                key={`${ev.action_ms}-${i}`}
                type="button"
                className="ts-round-row inset"
                onClick={() => {
                  syncMs(ev.action_ms);
                  setDeltaModalOpen(false);
                }}
              >
                <span className="ts-mono ts-tiny ts-round-time">
                  {formatClock(ev.action_ms)}
                </span>
                <span className="ts-grow ts-mainline">
                  {formatEventText(ev, replay?.players || {})}
                </span>
                <span
                  className={`ts-ev-delta ${dView != null && dView > 0 ? "def" : dView != null && dView < 0 ? "atk" : ""}`}
                  title={
                    dView == null
                      ? "快照缺失或前后间隔超过 1.5s，无法归因"
                      : sharedCount > 1
                        ? `同快照窗口共 ${sharedCount} 个事件共同变化`
                        : undefined
                  }
                >
                  {dView == null ? "不可归因" : `${fmtPp(dView)}${sharedCount > 1 ? ` · 共${sharedCount}事` : ""}`}
                </span>
              </button>
            ))
          )}
        </ModalFrame>
      )}

      {/* Modal 4: Similar Rounds */}
      {similarOpen && (
        <ModalFrame
          titleNode={
            <>
              <ListFilter size={15} className="ts-ico-lead-md" />
              同图进攻回合样本（{replay ? mapName(replay.map_name) : ""}）
            </>
          }
          wide
          onClose={() => setSimilarOpen(false)}
        >
          {similarLoading ? (
            <p className="ts-empty">查找同队同图回合中…</p>
          ) : similarRounds.length === 0 ? (
            <p className="ts-empty">没有更多同图回合</p>
          ) : (
            similarRounds.map(r => (
              <button
                key={`${r.map_id}-${r.round_num}`}
                type="button"
                className="ts-round-row inset"
                onClick={() => {
                  setSimilarOpen(false);
                  setPlaying(false);
                  setClipMode(false);
                  if (r.map_id !== mapId) {
                    setQueue([]);
                    setQueueIndex(0);
                    setSnapshot(null);
                  }
                  pendingSeekMsRef.current = r.first_kill_s != null ? Math.max(0, (r.first_kill_s - 5) * 1000) : 0;
                  syncMs(pendingSeekMsRef.current);
                  setMapId(r.map_id);
                  setRoundNum(r.round_num);
                }}
              >
                <span className="ts-rnum">{formatRoundNum(r.round_num)}</span>
                <span className="ts-grow">
                  <b className="ts-mainline">
                    {r.match_name} · {r.score}
                  </b>
                  <span className="ts-subline">
                    {r.start_date || "—"} · 首杀 {r.first_kill_s != null ? `${r.first_kill_s.toFixed(1)}s` : "—"} · 下包{" "}
                    {r.plant_s != null ? `${r.plant_s.toFixed(1)}s` : "—"}
                  </span>
                </span>
                <span className={`ts-result ${r.won ? "win" : "loss"}`}>{r.won ? "胜" : "负"}</span>
              </button>
            ))
          )}
        </ModalFrame>
      )}

      {/* Modal 5: Split Mode 10-Player Lineup Inspector */}
      {lineupModalOpen && (
        <ModalFrame
          title={`选手实时状态（${formatClock(ms)} · ${atkAlive} v ${defAlive}）`}
          bodyClassName="flush"
          onClose={() => setLineupModalOpen(false)}
        >
          <div className="ts-roster-group is-atk">
            <div className="ts-roster-head atk">
              <span>{attackerTag} · 进攻</span>
              <span>{atkAlive} / 5</span>
            </div>
            {atkPlayers.map(p => (
              <button
                key={p.id}
                type="button"
                className={`ts-roster-row ${!p.alive ? "dead" : ""} ${selectedPlayerId === p.id ? "chosen" : ""}`}
                onClick={() => {
                  setSelectedPlayerId(cur => (cur === p.id ? null : p.id));
                  setLineupModalOpen(false);
                }}
              >
                <div className="ts-roster-main">
                  <AgentAvatar agent={p.agent} side="atk" />
                  <b>{p.name}</b>
                  <RosterVitals alive={p.alive} hp={p.hp} armor={p.armor} weapon={p.weapon} />
                </div>
                {(p.money != null || p.loadout != null || p.abilities.length > 0) && (
                  <div className="ts-roster-sub">
                    {p.money != null && <span>剩 {formatCredits(p.money)}</span>}
                    {p.loadout != null && <span>装 {formatCredits(p.loadout)}</span>}
                    {p.abilities.map(([aid, chg]) => (
                      <span key={aid} className={`ts-ab-pill ${chg === 0 ? "empty" : ""}`}>
                        {abilityName(aid)} {chg}
                      </span>
                    ))}
                  </div>
                )}
              </button>
            ))}
          </div>
          <div className="ts-roster-head">
            <span>{defenderTag} · 防守</span>
            <span>{defAlive} / 5</span>
          </div>
          {defPlayers.map(p => (
            <button
              key={p.id}
              type="button"
              className={`ts-roster-row ${!p.alive ? "dead" : ""} ${selectedPlayerId === p.id ? "chosen" : ""}`}
              onClick={() => {
                setSelectedPlayerId(cur => (cur === p.id ? null : p.id));
                setLineupModalOpen(false);
              }}
            >
              <div className="ts-roster-main">
                <AgentAvatar agent={p.agent} side="def" />
                <b>{p.name}</b>
                <RosterVitals alive={p.alive} hp={p.hp} armor={p.armor} weapon={p.weapon} />
              </div>
              {(p.money != null || p.loadout != null || p.abilities.length > 0) && (
                <div className="ts-roster-sub">
                  {p.money != null && <span>剩 {formatCredits(p.money)}</span>}
                  {p.loadout != null && <span>装 {formatCredits(p.loadout)}</span>}
                  {p.abilities.map(([aid, chg]) => (
                    <span key={aid} className={`ts-ab-pill ${chg === 0 ? "empty" : ""}`}>
                      {abilityName(aid)} {chg}
                    </span>
                  ))}
                </div>
              )}
            </button>
          ))}
        </ModalFrame>
      )}

      {/* Drawer 6: Preserved VOD Enrichment Evidence Panel */}
      {enrichmentOpen && (
        <ModalFrame
          titleNode={
            <>
              <Clapperboard size={16} className="ts-ico-lead-md" />
              视频补充数据（{mapId} {roundNum != null ? formatRoundNum(roundNum) : ""}）
            </>
          }
          backdropClassName="drawer-backdrop"
          dialogClassName="drawer drawer-wide"
          onClose={() => setEnrichmentOpen(false)}
        >
          <EnrichmentPanel
            data={currentEnrichment}
            error={enrichmentError}
            loading={enrichmentLoading}
            time={ms / 1000}
            onTime={sec => syncMs(Math.max(0, Math.round(sec * 1000)))}
            onData={setEnrichment}
            onRetry={() => setEnrichmentRefresh(n => n + 1)}
            onOmenSelect={id => setOmenSelection({ map: mapId, round: String(roundNum), id })}
            onLocationSelect={id => setLocationSelection({ map: mapId, round: String(roundNum), id })}
            onSmokeSelect={(id, cast) =>
              setSmokeSelection({ map: mapId, round: String(roundNum), id: id || "", cast: cast || "" })
            }
          />
        </ModalFrame>
      )}
    </main>
  );
}
