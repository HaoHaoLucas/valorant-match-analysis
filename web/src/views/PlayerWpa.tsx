import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CalendarRange,
  ChevronRight,
  Crosshair,
  Inbox,
  Link2,
  ListVideo,
  Play,
  Users,
} from "lucide-react";

import {
  api,
  type ClutchCase,
  type CrosswalkPlayerLink,
  type PlayerDetailPayload,
  type PlayerFilterPayload,
  type PlayerListPayload,
  type PlayerQuery,
  type ReviewRound,
} from "../api";
import { DateInput } from "../components/DateInput";
import { EvidenceDrawer, type EvidenceRow } from "../components/EvidenceDrawer";
import { RadarChart, type RadarAxis } from "../components/RadarChart";
import { EmptyState } from "@/components/EmptyState";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { formatRoundNum, mapName } from "../lib/display";
import {
  buildClipRef,
  clipRefId,
  type EvidenceDrawerReturn,
  type FilmClipRef,
  type ObservationSnapshot,
} from "../lib/studioStore";
import type { QueryChangeHandler, QueryChangeOptions, ResearchQuery } from "../lib/workspace";

export type PlayerViewQuery = {
  player?: string;
  compare?: string;
  region?: string;
  tier?: string;
  stage_class?: string;
  date_from?: string;
  date_to?: string;
  team?: string;
  q?: string;
};

function fmtPct(pct: number | null | undefined): string {
  if (pct == null || Number.isNaN(pct)) return "—";
  return `${Math.round(pct * 100)}%`;
}

function fmtPp(delta: number | null | undefined): string {
  if (delta == null || Number.isNaN(delta)) return "—";
  const pp = delta * 100;
  const sign = pp > 0 ? "+" : "";
  return `${sign}${pp.toFixed(1)}%`;
}

function fmtWins(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return "—";
  return `${n > 0 ? "+" : ""}${n.toFixed(2)} 回合`;
}

function toneClass(delta: number | null | undefined): string {
  if (delta == null || Number.isNaN(delta) || delta === 0) return "";
  return delta > 0 ? "pos" : "neg";
}

function clutchCaseToRow(c: ClutchCase): EvidenceRow {
  const anchorS = c.action_s ?? 0;
  const clip = buildClipRef({
    mapId: c.map_id,
    mapName: c.map_name,
    roundNum: c.round_num,
    tMs: anchorS * 1000,
    kind: "kill",
    label: `1v${c.vs} 残局（期望 ${Math.round(c.p_team * 100)}%）`,
    opponent: c.opponent,
    side: c.side,
    won: c.won,
  });
  return {
    clip,
    mapId: c.map_id,
    mapName: c.map_name,
    roundNum: c.round_num,
    title: `${mapName(c.map_name)} vs ${c.opponent} · 1v${c.vs}${c.planted ? "（已下包）" : ""}`,
    subtitle: `${c.start_date || "—"} · ${c.side === "atk" ? "进攻" : "防守"} · 起始期望 ${fmtPct(c.p_team)} · 超额 ${fmtWins(c.overperform)}`,
    clockMs: anchorS * 1000,
    won: c.won,
    hit: c.won,
  };
}

function reviewRoundToRow(r: ReviewRound): EvidenceRow {
  const clip = buildClipRef({
    mapId: r.map_id,
    mapName: r.map_name,
    roundNum: r.round_num,
    tMs: 15_000,
    kind: "manual",
    label: `峰值胜率 ${fmtPct(r.peak_p_team)} 后失利`,
    opponent: r.opponent,
    side: r.side,
    won: r.won,
  });
  return {
    clip,
    mapId: r.map_id,
    mapName: r.map_name,
    roundNum: r.round_num,
    title: `${mapName(r.map_name)} vs ${r.opponent} · ${r.match_name || r.map_id}`,
    subtitle: `${r.start_date || "—"} · ${r.side === "atk" ? "进攻" : "防守"} · 峰值胜率 ${fmtPct(r.peak_p_team)} · 选手 WPA ${fmtPp(r.wpa)}`,
    clockMs: 0,
    won: r.won,
    hit: !r.won,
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
  group: "hit" | "other" | "all";
  picks: FilmClipRef[];
  scrollTop: number;
};

const EMPTY_DRAWER: DrawerState = {
  open: false,
  key: "",
  title: "",
  desc: "",
  hitLabel: "胜局",
  otherLabel: "负局",
  single: false,
  rows: [],
  hitCount: 0,
  denCount: 0,
  group: "hit",
  picks: [],
  scrollTop: 0,
};

function buildRibRadarAxes(d: PlayerDetailPayload): RadarAxis[] {
  const rds = Math.max(1, d.sample.rounds);
  return [
    { label: "WPA/回合", value: d.wpa.per_round * 100, min: -4, max: 4, display: fmtPp(d.wpa.per_round) },
    { label: "击杀贡献", value: (d.wpa.kill / rds) * 100, min: 0, max: 14, display: fmtPp(d.wpa.kill / rds) },
    { label: "生存控制", value: (d.wpa.death / rds) * 100, min: -14, max: 0, display: fmtPp(d.wpa.death / rds) },
    { label: "目标贡献", value: ((d.wpa.plant + d.wpa.defuse) / rds) * 100, min: -1, max: 2.5, display: fmtPp((d.wpa.plant + d.wpa.defuse) / rds) },
    { label: "残局超额", value: d.clutch.overperform, min: -3, max: 4, display: fmtWins(d.clutch.overperform) },
  ];
}

export function PlayerWpa({
  initial,
  onQueryChange,
  onOpenReplay,
  onLaunchFilm,
  restoreEvidence,
  onRestoreEvidenceConsumed,
  onJumpToVlr,
}: {
  initial: PlayerViewQuery;
  onQueryChange: QueryChangeHandler;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
  onLaunchFilm?: (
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
  onJumpToVlr?: (vlrPlayerId: string | number) => void;
}) {
  const [tier, setTier] = useState(initial.tier || "VCT");
  const [region, setRegion] = useState(initial.region || "");
  const [stageClass, setStageClass] = useState(initial.stage_class || "");
  const [dateFrom, setDateFrom] = useState(initial.date_from || "");
  const [dateTo, setDateTo] = useState(initial.date_to || "");
  const [team, setTeam] = useState(initial.team || "");
  const [q, setQ] = useState(initial.q || "");
  const [qDebounced, setQDebounced] = useState(initial.q || "");
  const [playerId, setPlayerId] = useState(initial.player || "");
  const [compareId, setCompareId] = useState(initial.compare || "");
  const [filters, setFilters] = useState<PlayerFilterPayload | null>(null);
  const [list, setList] = useState<PlayerListPayload | null>(null);
  const [detail, setDetail] = useState<PlayerDetailPayload | null>(null);
  const [compareDetail, setCompareDetail] = useState<PlayerDetailPayload | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [retry, setRetry] = useState(0);
  const [drawer, setDrawer] = useState<DrawerState>(EMPTY_DRAWER);
  const [crosswalkLink, setCrosswalkLink] = useState<CrosswalkPlayerLink | null>(null);

  useEffect(() => {
    setCrosswalkLink(null);
    if (!playerId) return;
    const ctrl = new AbortController();
    api
      .crosswalkPlayer("rib", playerId, ctrl.signal)
      .then(res => {
        if (!ctrl.signal.aborted) setCrosswalkLink(res);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setCrosswalkLink(null);
      });
    return () => ctrl.abort();
  }, [playerId]);

  const emittedQuery = useRef("");
  const notify = useRef(onQueryChange);
  notify.current = onQueryChange;
  const selectedName = useRef(initial.player || "");
  const validDates = !(dateFrom && dateTo && dateFrom > dateTo);

  const query: PlayerQuery = useMemo(
    () => ({
      tier: tier || "all",
      region: region || undefined,
      stage_class: stageClass || undefined,
      date_from: dateFrom || undefined,
      date_to: dateTo || undefined,
      team: team || undefined,
      q: qDebounced || undefined,
    }),
    [tier, region, stageClass, dateFrom, dateTo, team, qDebounced],
  );

  useEffect(() => {
    const timer = window.setTimeout(() => setQDebounced(q.trim()), 250);
    return () => window.clearTimeout(timer);
  }, [q]);

  const viewQuery = useMemo(() => {
    const rec: ResearchQuery = { view: "player", source: "rib" };
    if (tier) rec.tier = tier;
    if (region) rec.region = region;
    if (stageClass) rec.stage_class = stageClass;
    if (dateFrom) rec.date_from = dateFrom;
    if (dateTo) rec.date_to = dateTo;
    if (team) rec.team = team;
    if (qDebounced) rec.q = qDebounced;
    if (playerId) rec.player = playerId;
    if (compareId && compareId !== playerId) rec.compare = compareId;
    return rec;
  }, [tier, region, stageClass, dateFrom, dateTo, team, qDebounced, playerId, compareId]);

  const emitQuery = (
    nextQ: ResearchQuery,
    options: QueryChangeOptions = { history: "replace", scroll: "preserve" },
  ) => {
    const canonical = Object.fromEntries(
      Object.entries(nextQ)
        .filter(([, value]) => value !== "")
        .sort(([a], [b]) => a.localeCompare(b)),
    );
    const key = JSON.stringify(canonical);
    if (key === emittedQuery.current) return;
    emittedQuery.current = key;
    notify.current(canonical, options);
  };
  useEffect(() => {
    emitQuery(viewQuery);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewQuery]);

  // Load filter metadata
  useEffect(() => {
    if (!validDates) return;
    const ctrl = new AbortController();
    api
      .playerFilters(
        { tier: query.tier, date_from: query.date_from, date_to: query.date_to },
        ctrl.signal,
      )
      .then(payload => {
        if (!ctrl.signal.aborted) setFilters(payload);
      })
      .catch((err: Error) => {
        if (!ctrl.signal.aborted) setError(err.message);
      });
    return () => ctrl.abort();
  }, [query.tier, query.date_from, query.date_to, validDates, retry]);

  // Load ranked player list
  useEffect(() => {
    if (!validDates) {
      setList(null);
      setLoading(false);
      return;
    }
    let cancelled = false;
    const ctrl = new AbortController();
    setLoading(true);
    setError("");
    api
      .players(query, ctrl.signal)
      .then(payload => {
        if (cancelled) return;
        setList(payload);
        // Auto-select top player if none picked yet
        setPlayerId(cur => cur || payload.players[0]?.player_id || "");
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setError(err.message);
          setList(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [query, validDates, retry]);

  // Load selected player detail
  useEffect(() => {
    if (!playerId || !validDates) {
      setDetail(null);
      setDetailLoading(false);
      return;
    }
    let cancelled = false;
    const ctrl = new AbortController();
    setDetailLoading(true);
    api
      .player(playerId, query, ctrl.signal)
      .then(payload => {
        if (!cancelled) {
          setDetail(payload);
          selectedName.current = payload.player.name || playerId;
        }
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setDetail(null);
          setError(err.message);
        }
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [playerId, query, validDates, retry]);

  // Load compared player detail
  useEffect(() => {
    if (!compareId || compareId === playerId || !validDates) {
      setCompareDetail(null);
      return;
    }
    let cancelled = false;
    const ctrl = new AbortController();
    api
      .player(compareId, query, ctrl.signal)
      .then(payload => {
        if (!cancelled) setCompareDetail(payload);
      })
      .catch(() => {
        if (!cancelled) setCompareDetail(null);
      });
    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [compareId, playerId, query, validDates, retry]);

  const scopeLabel = useMemo(() => {
    if (!detail) return "回合影响";
    return `${detail.player.name} (${detail.player.team || "—"}) · ${detail.sample.maps} 图 · ${detail.sample.rounds} 回合`;
  }, [detail]);

  const openClutchEvidence = useCallback(
    (vsFilter: number | null, restore?: EvidenceDrawerReturn) => {
      if (!detail) return;
      const allCases = detail.clutch.cases || [];
      const filtered = vsFilter == null ? allCases : allCases.filter(c => c.vs === vsFilter);
      const rows = filtered.map(clutchCaseToRow);
      const wins = filtered.filter(c => c.won).length;
      setDrawer({
        open: true,
        key: vsFilter == null ? "clutch:all" : `clutch:${vsFilter}`,
        title:
          vsFilter == null
            ? `${detail.player.name} · 全部 1vX 残局`
            : `${detail.player.name} · 1v${vsFilter} 残局`,
        desc: "点击任意残局直接进入该回合残局起点，可跨胜负回合勾选组成复盘队列。",
        hitLabel: "残局胜",
        otherLabel: "残局负",
        single: false,
        rows,
        hitCount: wins,
        denCount: filtered.length,
        group: restore?.group || (wins > 0 ? "hit" : "all"),
        picks: restore?.picks || [],
        scrollTop: restore?.scrollTop || 0,
      });
    },
    [detail],
  );

  const openReviewEvidence = useCallback(
    (restore?: EvidenceDrawerReturn) => {
      if (!detail) return;
      const rows = detail.review.map(reviewRoundToRow);
      setDrawer({
        open: true,
        key: "review",
        title: `${detail.player.name} · 待复盘回合（高胜率后失利）`,
        desc: "按队伍峰值胜率排序；选手 WPA 为模型差分线索，请结合回放核验上下文。",
        hitLabel: "高胜率失利",
        otherLabel: "其他",
        single: true,
        rows,
        hitCount: rows.length,
        denCount: rows.length,
        group: restore?.group || "all",
        picks: restore?.picks || [],
        scrollTop: restore?.scrollTop || 0,
      });
    },
    [detail],
  );

  // Restore drawer state when returning from Film Room
  useEffect(() => {
    if (!restoreEvidence || !detail) return;
    if (restoreEvidence.key === "review") {
      openReviewEvidence(restoreEvidence);
    } else if (restoreEvidence.key.startsWith("clutch:")) {
      const part = restoreEvidence.key.split(":")[1];
      openClutchEvidence(part === "all" ? null : Number(part), restoreEvidence);
    }
    onRestoreEvidenceConsumed?.();
  }, [restoreEvidence, detail, openClutchEvidence, openReviewEvidence, onRestoreEvidenceConsumed]);

  const launchClips = (clips: FilmClipRef[], index: number, keepDrawer: boolean) => {
    if (!clips.length) return;
    const snap: ObservationSnapshot = {
      title: drawer.open ? drawer.title : `${detail?.player.name || "选手"} 复盘回合`,
      hit: drawer.open ? drawer.hitCount : null,
      den: drawer.open ? drawer.denCount : detail?.sample.rounds || 1,
      unit: "回合",
      scopeLabel,
      query: viewQuery,
    };
    const evidenceReturn: EvidenceDrawerReturn | null =
      keepDrawer && drawer.open
        ? {
            key: drawer.key,
            title: drawer.title,
            group: drawer.group,
            picks: drawer.picks,
            scrollTop: drawer.scrollTop,
          }
        : null;
    if (onLaunchFilm) {
      onLaunchFilm(clips, index, snap, {
        ms: clips[index].startMs,
        clipMode: clips.length > 1,
        sourceLabel: keepDrawer ? "选手证据" : "选手档案",
        evidenceReturn,
      });
    } else {
      const target = clips[index];
      onOpenReplay(target.mapId, target.roundNum, target.tMs / 1000);
    }
  };

  const regionOpts = useMemo(() => {
    const seen = new Set<string>();
    const rows: { id: string; label: string }[] = [];
    for (const row of filters?.regions || []) {
      if (seen.has(row.id)) continue;
      seen.add(row.id);
      rows.push({ id: row.id, label: row.label });
    }
    rows.sort((a, b) => a.label.localeCompare(b.label));
    return rows;
  }, [filters]);

  const onSelectPlayer = (id: string) => {
    if (id === playerId) return;
    selectedName.current = list?.players.find(p => p.player_id === id)?.name || id;
    if (id === compareId) setCompareId("");
    emitQuery({ ...viewQuery, player: id }, { history: "push", scroll: "preserve" });
    setPlayerId(id);
  };

  const kd = detail
    ? detail.wpa.deaths > 0
      ? (detail.wpa.kills / detail.wpa.deaths).toFixed(2)
      : `${detail.wpa.kills}.00`
    : "—";

  return (
    <div
      data-research-title={
        playerId ? `${detail?.player.name || selectedName.current} · 回合影响` : "选手回合影响"
      }
      data-research-summary={
        list ? `${list.sample.maps} 张地图 · ${list.sample.rounds} 回合` : "二维回放"
      }
    >
      {/* Compact Scope Filter Bar */}
      <section className="ts-filter-bar" aria-label="筛选条件">
        <div
          className="ts-filter-grid"
          style={{ gridTemplateColumns: "repeat(auto-fit, minmax(132px, 1fr))" }}
        >
          <div className="ts-field">
            <span>赛区</span>
            <Select value={region || "__all__"} onValueChange={v => setRegion(v === "__all__" ? "" : v)}>
              <SelectTrigger aria-label="赛区">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="__all__">全部赛区</SelectItem>
                {regionOpts.map(row => (
                  <SelectItem key={row.id} value={row.id}>
                    {row.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="ts-field">
            <span>赛事级别</span>
            <Select value={tier} onValueChange={setTier}>
              <SelectTrigger aria-label="比赛类型">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="VCT">仅 VCT</SelectItem>
                <SelectItem value="VCL">仅 VCL</SelectItem>
                <SelectItem value="all">全部级别</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="ts-field">
            <span>阶段</span>
            <Select
              value={stageClass || "__all__"}
              onValueChange={v => setStageClass(v === "__all__" ? "" : v)}
            >
              <SelectTrigger aria-label="阶段">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="__all__">全部阶段</SelectItem>
                {(filters?.stage_classes || []).map(row => (
                  <SelectItem key={row.id} value={row.id}>
                    {row.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="ts-field">
            <span>开始日期</span>
            <DateInput
              ariaLabel="开始日期"
              value={dateFrom}
              max={dateTo || undefined}
              onChange={setDateFrom}
            />
          </div>
          <div className="ts-field">
            <span>结束日期</span>
            <DateInput
              ariaLabel="结束日期"
              value={dateTo}
              min={dateFrom || undefined}
              onChange={setDateTo}
            />
          </div>
          <div className="ts-field">
            <span>战队</span>
            <Select value={team || "__all__"} onValueChange={v => setTeam(v === "__all__" ? "" : v)}>
              <SelectTrigger aria-label="战队">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="__all__">全部战队</SelectItem>
                {(filters?.teams || []).map(name => (
                  <SelectItem key={name} value={name}>
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <label className="ts-field">
            <span>搜索选手</span>
            <input
              type="search"
              aria-label="搜索选手名称"
              value={q}
              placeholder="输入选手名…"
              onChange={e => setQ(e.target.value)}
            />
          </label>
        </div>

        {!validDates && (
          <p role="alert" style={{ marginTop: 8, fontSize: 12, color: "var(--atk)" }}>
            开始日期不能晚于结束日期。
          </p>
        )}
        {list && (
          <div className="ts-group" style={{ marginTop: 10, fontSize: 12, color: "var(--ink-3)" }}>
            <span>
              <Users size={13} style={{ marginRight: 4, verticalAlign: "-2px" }} />
              {list.sample.players} 名选手 · {list.sample.maps} 张图 · {list.sample.rounds} 回合
            </span>
            <span>
              <CalendarRange size={13} style={{ marginRight: 4, verticalAlign: "-2px" }} />
              {list.sample.date_from || "—"} 至 {list.sample.date_to || "—"}
            </span>
            <span className="ts-tiny">RIB 与 VLR 的选手编号独立，分别统计</span>
            {loading && <span className="ts-mono">加载中…</span>}
          </div>
        )}
      </section>

      {error && (
        <div className="ts-alert" role="alert">
          <AlertTriangle size={15} />
          <span className="ts-grow">{error}</span>
          <button type="button" className="ts-ghost" onClick={() => setRetry(v => v + 1)}>
            重新加载
          </button>
        </div>
      )}

      {/* Tactical Studio 2-Column Scouting Dossier */}
      <div className="ts-player-layout">
        {/* Left Ranked Player Rail */}
        <aside className="ts-player-rail" aria-label="选手榜单">
          <div className="ts-section-bar" style={{ position: "sticky", top: 0, zIndex: 2 }}>
            <h2>WPA / 回合榜</h2>
            <span className="ts-tiny ts-mono">{list?.players.length ?? 0} 人</span>
          </div>
          {!list || list.players.length === 0 ? (
            loading ? (
              <div style={{ padding: 12, display: "grid", gap: 6 }}>
                {Array.from({ length: 8 }, (_, i) => (
                  <Skeleton key={i} className="h-[42px]" />
                ))}
              </div>
            ) : (
              <EmptyState
                icon={<Inbox aria-hidden="true" />}
                title="没有足够样本的选手"
                hint="放宽赛区、战队或日期筛选后再试。"
              />
            )
          ) : (
            <div>
              {list.players.map((row, i) => (
                <button
                  key={row.player_id}
                  type="button"
                  data-player-key={row.player_id}
                  className={`ts-item-row ${playerId === row.player_id ? "active" : ""}`}
                  onClick={() => onSelectPlayer(row.player_id)}
                >
                  <span className="ts-mono ts-tiny" style={{ minWidth: 22 }}>
                    {String(i + 1).padStart(2, "0")}
                  </span>
                  <span className="ts-grow" style={{ minWidth: 0 }}>
                    <b className="ts-mainline" style={{ display: "block" }}>
                      {row.name || row.player_id}
                    </b>
                    <span className="ts-subline">
                      {row.team || "—"} · {row.rounds} 回合
                    </span>
                  </span>
                  <span
                    className={`ts-mono ${row.wpa_per_round > 0 ? "" : ""}`}
                    style={{
                      fontSize: 12,
                      fontWeight: 650,
                      color:
                        row.wpa_per_round > 0
                          ? "var(--def)"
                          : row.wpa_per_round < 0
                            ? "var(--atk)"
                            : "var(--ink-2)",
                    }}
                  >
                    {fmtPp(row.wpa_per_round)}
                  </span>
                </button>
              ))}
            </div>
          )}
        </aside>

        {/* Right Dossier Stage */}
        <div className="ts-player-main">
          {!playerId ? (
            <div className="ts-pane-pad">
              <EmptyState
                icon={<Users aria-hidden="true" />}
                title="选择一名选手"
                hint="从榜单查看胜率贡献、残局和待复盘回合。"
              />
            </div>
          ) : detailLoading && !detail ? (
            <div className="ts-pane-pad">
              <Skeleton className="mb-3 h-[110px]" />
              <Skeleton className="h-[220px]" />
            </div>
          ) : detail && detail.sample.rounds > 0 ? (
            <>
              {/* Hero + Player Comparison Selector */}
              <div className="ts-player-hero">
                <div className="ts-agent-badge lg" aria-hidden="true">
                  {(detail.player.name || "?").slice(0, 2).toUpperCase()}
                </div>
                <div className="ts-grow" style={{ minWidth: 200 }}>
                  <div className="ts-sheet-kicker">{detail.player.region_label}</div>
                  <h2>{detail.player.name || detail.player.player_id}</h2>
                  <p className="ts-subline">
                    {detail.player.team || "—"} · {detail.sample.maps} 张图 · {detail.sample.rounds} 回合 ·{" "}
                    {detail.sample.date_from || "—"} 至 {detail.sample.date_to || "—"}
                  </p>
                  <div className="ts-group" style={{ marginTop: 8, gap: 6 }}>
                    {crosswalkLink &&
                      onJumpToVlr &&
                      detail.player.player_id === playerId &&
                      crosswalkLink.rib_player_id === playerId && (
                        <button
                        type="button"
                        className="ts-ghost ts-btn-xs"
                        title="基于已验证 Crosswalk 映射跳转到该选手的 VLR 比赛表现页"
                        onClick={() => onJumpToVlr(crosswalkLink.vlr_player_id)}
                      >
                        <Link2 size={12} />
                        已验证关联 · 查看 VLR 比赛表现 →
                      </button>
                    )}
                    {detail.clutch.cases && detail.clutch.cases.length > 0 && (
                      <button
                        type="button"
                        className="ts-ghost ts-btn-xs"
                        onClick={() => {
                          const clips = (detail.clutch.cases || []).map(c => clutchCaseToRow(c).clip);
                          launchClips(clips, 0, true);
                        }}
                      >
                        <Play size={11} />
                        连播 1vX 残局 ({detail.clutch.cases.length})
                      </button>
                    )}
                    {detail.review.length > 0 && (
                      <button
                        type="button"
                        className="ts-ghost ts-btn-xs"
                        onClick={() => {
                          const clips = detail.review.map(r => reviewRoundToRow(r).clip);
                          launchClips(clips, 0, true);
                        }}
                      >
                        <ListVideo size={11} />
                        连播待复盘 ({detail.review.length})
                      </button>
                    )}
                  </div>
                </div>

                <div className="ts-field" style={{ minWidth: 210, maxWidth: 280 }}>
                  <span>对比选手</span>
                  <Select
                    value={compareId || "__none__"}
                    onValueChange={v => setCompareId(v === "__none__" ? "" : v)}
                  >
                    <SelectTrigger aria-label="对比选手">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="__none__">不对比</SelectItem>
                      {(list?.players || [])
                        .filter(p => p.player_id !== detail.player.player_id)
                        .slice(0, 80)
                        .map(p => (
                          <SelectItem key={p.player_id} value={p.player_id}>
                            {p.name} ({p.team || "—"}) · {fmtPp(p.wpa_per_round)}
                          </SelectItem>
                        ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>

              {/* Dual-Bar Player Comparison Band */}
              {compareDetail && compareDetail.sample.rounds > 0 && (
                <section className="ts-compare-band" aria-label="选手横向对比">
                  <div className="ts-group" style={{ justifyContent: "space-between", marginBottom: 8 }}>
                    <span className="ts-mono" style={{ fontSize: 12 }}>
                      <strong>{detail.player.name}</strong> vs{" "}
                      <strong style={{ color: "var(--pos)" }}>{compareDetail.player.name}</strong>
                    </span>
                    <div className="ts-group">
                      {detail.review.length > 0 && (
                        <button
                          type="button"
                          className="ts-text-btn"
                          onClick={() => openReviewEvidence()}
                        >
                          待复盘 ({detail.review.length})
                        </button>
                      )}
                      {detail.clutch.n > 0 && (
                        <button
                          type="button"
                          className="ts-text-btn"
                          onClick={() => openClutchEvidence(null)}
                        >
                          残局 ({detail.clutch.n})
                        </button>
                      )}
                    </div>
                  </div>
                  {(
                    [
                      {
                        label: "WPA/回合",
                        a: detail.wpa.per_round * 100,
                        b: compareDetail.wpa.per_round * 100,
                        fmtA: fmtPp(detail.wpa.per_round),
                        fmtB: fmtPp(compareDetail.wpa.per_round),
                      },
                      {
                        label: "击杀",
                        a: detail.wpa.kills,
                        b: compareDetail.wpa.kills,
                        fmtA: String(detail.wpa.kills),
                        fmtB: String(compareDetail.wpa.kills),
                      },
                      {
                        label: "高杠杆击杀",
                        a: detail.wpa.high_leverage_kills,
                        b: compareDetail.wpa.high_leverage_kills,
                        fmtA: String(detail.wpa.high_leverage_kills),
                        fmtB: String(compareDetail.wpa.high_leverage_kills),
                      },
                      {
                        label: "残局胜场",
                        a: detail.clutch.wins,
                        b: compareDetail.clutch.wins,
                        fmtA: `${detail.clutch.wins}/${detail.clutch.n}`,
                        fmtB: `${compareDetail.clutch.wins}/${compareDetail.clutch.n}`,
                      },
                    ] as const
                  ).map(row => {
                    const max = Math.max(Math.abs(row.a), Math.abs(row.b), 0.01);
                    const wA = Math.min(100, (Math.abs(row.a) / max) * 100);
                    const wB = Math.min(100, (Math.abs(row.b) / max) * 100);
                    return (
                      <div className="ts-compare-line" key={row.label}>
                        <div className="ts-compare-side">
                          <span className="ts-mono" style={{ textAlign: "right" }}>
                            {row.fmtA}
                          </span>
                          <span className="bar left">
                            <i style={{ width: `${wA}%` }} />
                          </span>
                        </div>
                        <span>{row.label}</span>
                        <div className="ts-compare-side right-side">
                          <span className="bar right">
                            <i style={{ width: `${wB}%` }} />
                          </span>
                          <span className="ts-mono" style={{ textAlign: "left" }}>
                            {row.fmtB}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </section>
              )}

              {/* 5-Axis Impact Radar + 5-Stat Strip */}
              <div className="ts-player-visual-row">
                <RadarChart
                  axes={buildRibRadarAxes(detail)}
                  compareAxes={
                    compareDetail && compareDetail.sample.rounds > 0
                      ? buildRibRadarAxes(compareDetail)
                      : undefined
                  }
                  primaryLabel={detail.player.name || detail.player.player_id}
                  compareLabel={compareDetail?.player.name}
                  size={224}
                  ariaLabel={`${detail.player.name} 五维回合影响雷达图`}
                />
                <section className="ts-stat-grid" aria-label="核心回合影响指标">
                <div>
                  <b className={toneClass(detail.wpa.per_round)}>{fmtPp(detail.wpa.per_round)}</b>
                  <span>WPA / 回合（合计 {fmtPp(detail.wpa.total)}）</span>
                </div>
                <div>
                  <b className={toneClass(detail.wpa.kill)}>{fmtPp(detail.wpa.kill)}</b>
                  <span>
                    击杀贡献 · {detail.wpa.kills} 杀（高杠杆 {detail.wpa.high_leverage_kills}）
                  </span>
                </div>
                <div>
                  <b className={toneClass(detail.wpa.death)}>{fmtPp(detail.wpa.death)}</b>
                  <span>
                    阵亡贡献 · {detail.wpa.deaths} 死（K/D {kd}）
                  </span>
                </div>
                <div>
                  <b className={toneClass(detail.wpa.plant + detail.wpa.defuse)}>
                    {fmtPp(detail.wpa.plant + detail.wpa.defuse)}
                  </b>
                  <span>
                    下包 {fmtPp(detail.wpa.plant)} · 拆包 {fmtPp(detail.wpa.defuse)}
                  </span>
                </div>
                <div>
                  <b className={toneClass(detail.clutch.overperform)}>
                    {fmtWins(detail.clutch.overperform)}
                  </b>
                  <span>
                    残局超额 · {detail.clutch.wins} / {detail.clutch.n} 胜
                  </span>
                </div>
              </section>
              </div>

              {/* Split: Clutch Calibration (Left) + Review Queue (Right) */}
              <div className="ts-player-split">
                <section>
                  <div className="ts-section-bar">
                    <h2>残局胜率（1vX）</h2>
                    {detail.clutch.n > 0 && (
                      <button
                        type="button"
                        className="ts-text-btn"
                        onClick={() => openClutchEvidence(null)}
                      >
                        全部 ({detail.clutch.n})
                      </button>
                    )}
                  </div>
                  {!detail.clutch.n ? (
                    <p className="ts-empty">暂无残局记录</p>
                  ) : (
                    <>
                      <p className="ts-subline" style={{ padding: "8px 0 6px" }}>
                        {detail.clutch.wins} / {detail.clutch.n} 胜（{fmtPct(detail.clutch.win_pct)}） · 期望{" "}
                        {fmtPct(detail.clutch.expected / detail.clutch.n)} · 超额{" "}
                        <b style={{ color: detail.clutch.overperform >= 0 ? "var(--pos)" : "var(--neg)" }}>
                          {fmtWins(detail.clutch.overperform)}
                        </b>
                      </p>
                      <div className="ts-table-scroll">
                        <table className="ts-table">
                          <thead>
                            <tr>
                              <th>残局</th>
                              <th>胜 / 总</th>
                              <th>胜率</th>
                              <th>期望</th>
                              <th>超额</th>
                              <th className="right">证据</th>
                            </tr>
                          </thead>
                          <tbody>
                            {detail.clutch.by_vs.map(row => (
                              <tr key={row.vs} className={row.n < 3 ? "low-sample" : ""}>
                                <td className="ts-mono">1v{row.vs}</td>
                                <td className="ts-mono">
                                  {row.wins} / {row.n}
                                </td>
                                <td className="ts-mono">{fmtPct(row.win_pct)}</td>
                                <td className="ts-mono">{fmtPct(row.n ? row.expected / row.n : null)}</td>
                                <td
                                  className="ts-mono"
                                  style={{ color: row.overperform >= 0 ? "var(--def)" : "var(--atk)" }}
                                >
                                  {fmtWins(row.overperform)}
                                </td>
                                <td className="right">
                                  <button
                                    type="button"
                                    className="ts-text-btn"
                                    onClick={() => openClutchEvidence(row.vs)}
                                  >
                                    看残局 <ChevronRight size={12} style={{ verticalAlign: "-2px" }} />
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  )}
                </section>

                <section>
                  <div className="ts-section-bar">
                    <h2>高胜率后失利</h2>
                    {detail.review.length > 0 && (
                      <button
                        type="button"
                        className="ts-text-btn"
                        onClick={() => openReviewEvidence()}
                      >
                        <ListVideo size={13} style={{ marginRight: 4, verticalAlign: "-2px" }} />
                        勾选对比片段 ({detail.review.length})
                      </button>
                    )}
                  </div>
                  {detail.review.length === 0 ? (
                    <EmptyState
                      icon={<Crosshair aria-hidden="true" />}
                      title="没有高胜率失利回合"
                      hint="当前范围内暂无峰值胜率高的失利复盘条目。"
                    />
                  ) : (
                    <div>
                      {detail.review.map(row => (
                        <button
                          key={`${row.map_id}-${row.round_num}`}
                          type="button"
                          data-round-key={`${row.map_id}:${row.round_num}`}
                          className="ts-round-row"
                          onClick={() => {
                            const clip = reviewRoundToRow(row).clip;
                            launchClips([clip], 0, false);
                          }}
                        >
                          <span className="ts-rnum">{formatRoundNum(row.round_num)}</span>
                          <span className="ts-grow">
                            <b className="ts-mainline">
                              {mapName(row.map_name)} · {row.match_name || row.map_id}
                            </b>
                            <span className="ts-subline">
                              vs {row.opponent} · {row.side === "atk" ? "进攻" : "防守"} · 峰值{" "}
                              {fmtPct(row.peak_p_team)} · WPA {fmtPp(row.wpa)}
                            </span>
                          </span>
                          <Play size={14} style={{ color: "var(--amber)" }} />
                        </button>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            </>
          ) : (
            <div className="ts-pane-pad">
              <EmptyState
                icon={<Users aria-hidden="true" />}
                title="当前范围没有这位选手的回放样本"
                hint={`已保留 ${selectedName.current || playerId}，请调整日期、赛区或改选其他选手。`}
              />
              <button
                type="button"
                className="ts-ghost"
                style={{ marginTop: 12 }}
                onClick={() => {
                  const next = { ...viewQuery };
                  delete next.player;
                  emitQuery(next, { history: "push", scroll: "preserve" });
                  setPlayerId("");
                }}
              >
                清除选手选择
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Evidence Drawer for Clutches & Review Rounds */}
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
        loading={false}
        error=""
        group={drawer.group}
        picks={drawer.picks}
        initialScrollTop={drawer.scrollTop}
        onGroupChange={group => setDrawer(d => ({ ...d, group }))}
        onTogglePick={clip => {
          const id = clipRefId(clip);
          setDrawer(d => {
            const exists = d.picks.some(p => clipRefId(p) === id);
            return {
              ...d,
              picks: exists ? d.picks.filter(p => clipRefId(p) !== id) : [...d.picks, clip],
            };
          });
        }}
        onClearPicks={() => setDrawer(d => ({ ...d, picks: [] }))}
        onScrollTopChange={scrollTop => setDrawer(d => ({ ...d, scrollTop }))}
        onLaunchQueue={clips => launchClips(clips, 0, true)}
        onClose={() => setDrawer(EMPTY_DRAWER)}
      />
    </div>
  );
}
