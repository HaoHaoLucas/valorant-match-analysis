import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, CalendarRange, Crosshair, Inbox, Users } from "lucide-react";

import { EmptyState } from "@/components/EmptyState";
import { Field } from "@/components/Field";
import { Panel, PanelHead } from "@/components/Panel";
import { Stat } from "@/components/Stat";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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
import { mapName } from "../lib/display";
import type { QueryChangeHandler, QueryChangeOptions, ResearchQuery } from "../lib/workspace";
import {
  api,
  type ClutchSummary,
  type PlayerDetailPayload,
  type PlayerFilterPayload,
  type PlayerListPayload,
  type PlayerQuery,
  type ReviewRound,
  type WpaBreakdown,
} from "../api";

export type PlayerViewQuery = {
  player?: string;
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
  return `${sign}${pp.toFixed(1)}pp`;
}

function fmtWins(n: number | null | undefined) { return n == null ? "—" : `${n > 0 ? "+" : ""}${n.toFixed(2)} 局`; }

function wpaClass(delta: number | null | undefined): string {
  if (delta == null || Number.isNaN(delta) || delta === 0) return "";
  return delta > 0 ? "text-good" : "text-bad";
}

export function PlayerWpa({
  initial,
  onQueryChange,
  onOpenReplay,
}: {
  initial: PlayerViewQuery;
  onQueryChange: QueryChangeHandler;
  onOpenReplay: (mapId: string, roundNum: number) => void;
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
  const [filters, setFilters] = useState<PlayerFilterPayload | null>(null);
  const [list, setList] = useState<PlayerListPayload | null>(null);
  const [detail, setDetail] = useState<PlayerDetailPayload | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [retry, setRetry] = useState(0);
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
    if (tier && tier !== "all") rec.tier = tier;
    if (tier === "all") rec.tier = "all";
    if (region) rec.region = region;
    if (stageClass) rec.stage_class = stageClass;
    if (dateFrom) rec.date_from = dateFrom;
    if (dateTo) rec.date_to = dateTo;
    if (team) rec.team = team;
    if (qDebounced) rec.q = qDebounced;
    if (playerId) rec.player = playerId;
    return rec;
  }, [tier, region, stageClass, dateFrom, dateTo, team, qDebounced, playerId]);
  const emitQuery = (query: ResearchQuery, options: QueryChangeOptions = { history: "replace", scroll: "preserve" }) => {
    const canonical = Object.fromEntries(Object.entries(query).filter(([, value]) => value !== "").sort(([a], [b]) => a.localeCompare(b)));
    const key = JSON.stringify(canonical);
    if (key === emittedQuery.current) return;
    emittedQuery.current = key;
    notify.current(canonical, options);
  };
  useEffect(() => { emitQuery(viewQuery); }, [viewQuery]);

  useEffect(() => {
    if (!validDates) return;
    const controller = new AbortController();
    api
      .playerFilters({
        tier: query.tier,
        date_from: query.date_from,
        date_to: query.date_to,
      }, controller.signal)
      .then((payload) => {
        if (controller.signal.aborted) return;
        setFilters(payload);
      })
      .catch((err: Error) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [query.tier, query.date_from, query.date_to, validDates, retry]);

  useEffect(() => {
    if (!validDates) { setList(null); setLoading(false); return; }
    let cancelled = false;
    const controller = new AbortController();
    setLoading(true);
    setError("");
    api
      .players(query, controller.signal)
      .then((payload) => {
        if (cancelled) return;
        setList(payload);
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
      controller.abort();
    };
  }, [query, validDates, retry]);

  useEffect(() => {
    if (!playerId || !validDates) {
      setDetail(null);
      setDetailLoading(false);
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    setDetailLoading(true); setDetail(null);
    api
      .player(playerId, query, controller.signal)
      .then((payload) => {
        if (!cancelled) { setDetail(payload); selectedName.current = payload.player.name || playerId; }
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
      controller.abort();
    };
  }, [playerId, query, validDates, retry]);

  const regions = filters?.regions || [];
  const regionOpts = useMemo(() => {
    const seen = new Set<string>();
    const rows: { id: string; label: string }[] = [];
    for (const row of regions) {
      if (seen.has(row.id)) continue;
      seen.add(row.id);
      rows.push({ id: row.id, label: row.label });
    }
    rows.sort((a, b) => a.label.localeCompare(b.label));
    return rows;
  }, [regions]);

  const onSelectPlayer = (id: string) => {
    if (id === playerId) return;
    selectedName.current = list?.players.find(player => player.player_id === id)?.name || id;
    emitQuery({ ...viewQuery, player: id }, { history: "push", scroll: "preserve" });
    setPlayerId(id);
  };

  return (
    <main data-research-title={playerId ? `${detail?.player.name || selectedName.current} · 回合影响` : "选手回合影响"} data-research-summary={list ? `${list.sample.maps} 张地图 · ${list.sample.rounds} 回合` : "rib.gg 回放"}>
      <header className="mb-5">
        <span className="eyebrow">来源：rib.gg 二维回放</span>
        <h1 className="mt-2 text-[27px] font-semibold tracking-[-0.01em]">选手回合影响</h1>
        <p className="mt-1.5 max-w-[640px] text-[14px] leading-relaxed text-text-1">
          查看击杀、下包和拆包前后的胜率变化，寻找值得复盘的回合。默认查看 VCT；挑战者赛事可单独选择。两个来源的选手 ID 独立，请在此重新选择选手。
        </p>
      </header>

      <section aria-label="筛选条件" className="mb-4 rounded-lg border border-line bg-bg-1 px-4 py-3.5">
        <div className="grid grid-cols-7 gap-3 max-xl:grid-cols-4 max-md:grid-cols-2">
          <Field label="赛区">
            <Select value={region || "all"} onValueChange={(v) => setRegion(v === "all" ? "" : v)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部</SelectItem>
                {regionOpts.map((row) => (
                  <SelectItem key={row.id} value={row.id}>
                    {row.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="比赛类型">
            <Select value={tier} onValueChange={setTier}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="VCT">仅 VCT</SelectItem>
                <SelectItem value="VCL">仅 VCL</SelectItem>
                <SelectItem value="all">全部</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <Field label="阶段">
            <Select value={stageClass || "all"} onValueChange={(v) => setStageClass(v === "all" ? "" : v)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部阶段</SelectItem>
                {(filters?.stage_classes || []).map((row) => (
                  <SelectItem key={row.id} value={row.id}>
                    {row.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="开始日期">
            <Input aria-label="开始日期" type="date" value={dateFrom} onChange={event => setDateFrom(event.target.value)} />
          </Field>
          <Field label="结束日期">
            <Input aria-label="结束日期" type="date" value={dateTo} min={dateFrom || undefined} onChange={event => setDateTo(event.target.value)} />
          </Field>
          <Field label="战队">
            <Select value={team || "all"} onValueChange={(v) => setTeam(v === "all" ? "" : v)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">全部战队</SelectItem>
                {(filters?.teams || []).map((name) => (
                  <SelectItem key={name} value={name}>
                    {name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label="搜索">
            <Input
              type="search"
              value={q}
              placeholder="搜索选手名称"
              onChange={(e) => setQ(e.target.value)}
            />
          </Field>
        </div>
        {!validDates && <p role="alert" className="mt-3 text-[12px] text-bad">开始日期不能晚于结束日期。</p>}
        {list && (
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-dashed border-line pt-3 text-[12px] text-text-2">
            <span>
              <Users className="mr-1.5 inline size-[13px] align-[-2px]" aria-hidden="true" />
              {list.sample.players} 名选手 · {list.sample.maps} 张图 · {list.sample.rounds} 回合
            </span>
            <span>
              <CalendarRange className="mr-1.5 inline size-[13px] align-[-2px]" aria-hidden="true" />
              {list.sample.date_from || "—"} 至 {list.sample.date_to || "—"}
            </span>
            {loading ? <span>加载中…</span> : null}
          </div>
        )}
      </section>

      {error && (
        <div role="alert" className="mb-3.5 flex items-center gap-2.5 rounded-md border border-atk/40 border-l-[3px] bg-atk/7 px-3.5 py-2.5 text-[14px] text-bad">
          <AlertTriangle className="size-[15px] shrink-0" aria-hidden="true" />
          <span>{error}</span><Button variant="secondary" onClick={() => setRetry(value => value + 1)}>重新加载</Button>
        </div>
      )}

      <div className="grid grid-cols-[minmax(340px,420px)_minmax(0,1fr)] items-start gap-3.5 max-lg:grid-cols-1">
        <Panel className="sticky top-[calc(var(--shell-h)+16px)] max-h-[calc(100vh-var(--shell-h)-32px)] overflow-auto p-0 max-lg:static max-lg:max-h-[480px]">
          <div className="sticky top-0 z-10 border-b border-line bg-bg-1 px-4 pt-4 pb-2.5">
            <h2 className="text-[15px] font-semibold">WPA / 回合</h2>
            <p className="mt-1 text-[12px] leading-relaxed text-text-2">
              未搜索时至少 20 回合才上榜。点选手看复盘队列与残局校准。
            </p>
          </div>
          <div className="px-2.5 pt-1.5 pb-3">
            {!list || list.players.length === 0 ? (
              loading ? (
                <div aria-label="加载榜单" className="grid gap-1.5 p-1.5">
                  {Array.from({ length: 8 }, (_, i) => (
                    <Skeleton key={i} className="h-[38px]" />
                  ))}
                </div>
              ) : (
                <EmptyState
                  icon={<Inbox aria-hidden="true" />}
                  title="没有足够样本的选手"
                  hint="这个筛选下没有满足条件的选手，试着放宽筛选。"
                />
              )
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="sticky top-0 bg-bg-1">#</TableHead>
                    <TableHead className="sticky top-0 bg-bg-1">选手</TableHead>
                    <TableHead className="sticky top-0 bg-bg-1">战队</TableHead>
                    <TableHead className="sticky top-0 bg-bg-1">WPA/回合</TableHead>
                    <TableHead className="sticky top-0 bg-bg-1">回合</TableHead>
                    <TableHead className="sticky top-0 bg-bg-1">残局超额</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {list.players.map((row, i) => (
                    <TableRow
                      key={row.player_id}
                      clickable
                      selected={playerId === row.player_id}
                      data-player-key={row.player_id}
                      onClick={() => onSelectPlayer(row.player_id)}
                    >
                      <TableCell>
                        <span className="inline-block min-w-[26px] font-display text-[12px] font-bold text-text-2 group-hover:text-brand-2">
                          {String(i + 1).padStart(2, "0")}
                        </span>
                      </TableCell>
                      <TableCell>
                        <span className="font-semibold">{row.name || row.player_id}</span>
                        <div className="text-[12px] text-text-2">{row.region_label}</div>
                      </TableCell>
                      <TableCell className="text-text-1">{row.team || "—"}</TableCell>
                      <TableCell className={cn("font-semibold", wpaClass(row.wpa_per_round))}>
                        {fmtPp(row.wpa_per_round)}
                      </TableCell>
                      <TableCell className="text-text-1">{row.rounds}</TableCell>
                      <TableCell className={wpaClass(row.clutch_oe)}>{fmtWins(row.clutch_oe)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </div>
        </Panel>

        <div className="grid gap-3.5">
          {!playerId ? (
            <Panel>
              <EmptyState
                icon={<Users aria-hidden="true" />}
                title="选择一名回放选手"
                hint="从名单中选择选手，查看胜率变化、待复盘回合和残局表现。"
              />
            </Panel>
          ) : detailLoading && !detail ? (
            <Panel aria-label="加载选手详情">
              <Skeleton className="mb-2.5 h-[120px]" />
              <Skeleton className="h-[200px]" />
            </Panel>
          ) : detail && detail.sample.rounds > 0 ? (
            <PlayerDetail
              detail={detail}
              onOpenReplay={onOpenReplay}
            />
          ) : (
            <Panel>
              <EmptyState icon={<Users aria-hidden="true" />} title="当前范围没有这位选手的回放样本" hint={`已保留 ${selectedName.current || playerId} 的选择，请调整比赛范围，或从名单选择其他选手。`}/>
              <Button className="mt-4" onClick={() => { const next = { ...viewQuery }; delete next.player; emitQuery(next, { history: "push", scroll: "preserve" }); setPlayerId(""); }}>清除选手选择</Button>
            </Panel>
          )}
        </div>
      </div>
    </main>
  );
}

function PlayerDetail({
  detail,
  onOpenReplay,
}: {
  detail: PlayerDetailPayload;
  onOpenReplay: (mapId: string, roundNum: number) => void;
}) {
  const { player, sample, wpa, clutch, review } = detail;
  return (
    <>
      <Panel>
        <span className="eyebrow">{player.region_label}</span>
        <h2 className="mt-1.5 text-[22px] font-semibold">{player.name || player.player_id}</h2>
        <p className="mt-1.5 text-[12px] leading-relaxed text-text-2">
          {player.team || "—"} · {sample.maps} 张图 · {sample.rounds} 回合 · {sample.date_from || "—"} 至{" "}
          {sample.date_to || "—"}
        </p>
        <WpaStrip wpa={wpa} />
        <details className="mt-3 text-[12px] text-text-2"><summary>胜率变化口径</summary><p className="mt-2 leading-relaxed">击杀事件前后的胜率变化绝对值达到 8 个百分点记为较大变化，低于 3 个百分点记为较小变化。这是模型事件窗口的变化，不代表击杀的战术价值或个人责任。</p></details>
      </Panel>

      <Panel>
        <PanelHead
          title="待复盘回合 · 高胜率阶段后失利"
          sub="按队伍峰值胜率排序。选手 WPA 为模型事件差分，需结合回合上下文核验，不能用于直接归责。"
        />
        {review.length === 0 ? (
          <EmptyState
            icon={<Crosshair aria-hidden="true" />}
            title="没有符合条件的复盘回合"
            hint="这个样本里没有符合条件的回合。"
          />
        ) : (
          <ul>
            {review.map((row) => (
              <ReviewItem key={`${row.map_id}-${row.round_num}`} row={row} onOpenReplay={onOpenReplay} />
            ))}
          </ul>
        )}
      </Panel>

      <Panel>
        <PanelHead title="残局校准" sub="1vX 开始时的期望胜率对比实际结果" />
        <ClutchBlock clutch={clutch} />
      </Panel>
    </>
  );
}

function WpaStrip({ wpa }: { wpa: WpaBreakdown }) {
  const cells: { label: string; value: string; cls?: string; sub?: string }[] = [
    {
      label: "WPA / 回合",
      value: fmtPp(wpa.per_round),
      cls: wpaClass(wpa.per_round),
      sub: `合计 ${fmtPp(wpa.total)} · ${wpa.rounds} 回合`,
    },
    {
      label: "击杀",
      value: fmtPp(wpa.kill),
      cls: wpaClass(wpa.kill),
      sub: `${wpa.kills} 个 · 较大胜率变化 ${wpa.high_leverage_kills} · 较小胜率变化 ${wpa.low_value_kills}`,
    },
    {
      label: "死亡",
      value: fmtPp(wpa.death),
      cls: wpaClass(wpa.death),
      sub: `${wpa.deaths} 次`,
    },
    {
      label: "下包 / 拆包",
      value: fmtPp(wpa.plant + wpa.defuse),
      cls: wpaClass(wpa.plant + wpa.defuse),
      sub: `下包 ${fmtPp(wpa.plant)} · 拆包 ${fmtPp(wpa.defuse)}`,
    },
    {
      label: "技能事件窗口（估计）",
      value: fmtPp(wpa.ability),
      cls: wpaClass(wpa.ability),
      sub: "1 秒网格窗口，含站位噪声",
    },
  ];
  return (
    <div className="mt-4 grid grid-cols-5 gap-2.5 max-xl:grid-cols-3 max-md:grid-cols-2">
      {cells.map((cell) => (
        <Stat
          key={cell.label}
          label={cell.label}
          value={cell.value}
          valueClassName={cell.cls}
          foot={cell.sub}
        />
      ))}
    </div>
  );
}

function ReviewItem({
  row,
  onOpenReplay,
}: {
  row: ReviewRound;
  onOpenReplay: (mapId: string, roundNum: number) => void;
}) {
  return (
    <li className="flex items-center justify-between gap-3 border-b border-line px-0.5 py-2.5 last:border-b-0">
      <div className="min-w-0">
        <strong className="block text-[14px] font-semibold">
          <span className="mr-2 inline-grid h-5 min-w-[34px] place-items-center rounded-sm border border-line-2 bg-bg-3 px-1.5 align-[2px] font-display text-[12px] font-bold tracking-[0.06em]">
            R{row.round_num}
          </span>
          {row.match_name || row.map_id} · {mapName(row.map_name)}
        </strong>
        <div className="mt-1 text-[12px] leading-relaxed text-text-2">
          vs {row.opponent} · {row.side === "atk" ? "进攻" : "防守"} · 峰值胜率 {fmtPct(row.peak_p_team)} ·
          选手 WPA <span className={wpaClass(row.wpa)}>{fmtPp(row.wpa)}</span>
        </div>
      </div>
      <Button variant="ghost" size="sm" data-round-key={`${row.map_id}:${row.round_num}`} onClick={() => onOpenReplay(row.map_id, row.round_num)}>
        回放
      </Button>
    </li>
  );
}

function ClutchBlock({ clutch }: { clutch: ClutchSummary }) {
  if (!clutch.n) {
    return (
      <EmptyState
        icon={<Inbox aria-hidden="true" />}
        title="没有 1vX 残局"
        hint="这个样本里没有出现 1vX 残局。"
      />
    );
  }
  return (
    <>
      <p className="mb-3 text-[12px] leading-relaxed text-text-2">
        {clutch.wins} / {clutch.n} 赢（{fmtPct(clutch.win_pct)}），期望 {fmtPct(clutch.expected / clutch.n)}，超额{" "}
        <span className={wpaClass(clutch.overperform)}>{fmtWins(clutch.overperform)}</span>
        。超额 = 实际胜场 − 各残局开始时模型胜率之和。
      </p>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>残局</TableHead>
            <TableHead>样本</TableHead>
            <TableHead>胜率</TableHead>
            <TableHead>期望</TableHead>
            <TableHead>超额</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {clutch.by_vs.map((row) => (
            <TableRow key={row.vs}>
              <TableCell>1v{row.vs}</TableCell>
              <TableCell>
                {row.wins} / {row.n}
              </TableCell>
              <TableCell>{fmtPct(row.win_pct)}</TableCell>
              <TableCell className="text-text-2">{fmtPct(row.n ? row.expected / row.n : null)}</TableCell>
              <TableCell className={wpaClass(row.overperform)}>{fmtWins(row.overperform)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </>
  );
}
