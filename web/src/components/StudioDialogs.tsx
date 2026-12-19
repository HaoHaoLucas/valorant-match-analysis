import { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  Clapperboard,
  Clock,
  Copy,
  Download,
  Image as ImageIcon,
  Keyboard,
  MapPin,
  Moon,
  Play,
  Search,
  Sun,
  Swords,
  Trash2,
  Users,
  X,
} from "lucide-react";
import { api, type TeamRow } from "../api";
import { formatClock, formatRoundNum, mapName } from "../lib/display";
import { isTopModal, popModal, pushModal, trapFocusKeyDown } from "../lib/modalStack";
import { exportBriefCardPng, formatAllNotesMarkdown, formatNoteMarkdown } from "../lib/playbookExport";
import { loadSnapshot } from "../lib/snapshotStore";
import { playerStatsApi } from "../playerStatsApi";
import {
  clampClipWindow,
  clipRefId,
  expandWindowForMoment,
  type FilmClipRef,
  type ObservationNote,
  type ObservationSnapshot,
} from "../lib/studioStore";
import type { TelestratorStroke } from "../lib/telestrator";
import { readRecent, type ResearchQuery } from "../lib/workspace";

export function ModalFrame({
  title,
  titleNode,
  ariaLabel,
  wide = false,
  backdropClassName = "",
  dialogClassName = "",
  bodyClassName = "",
  onClose,
  children,
  footer,
}: {
  title?: string;
  titleNode?: React.ReactNode;
  ariaLabel?: string;
  wide?: boolean;
  backdropClassName?: string;
  dialogClassName?: string;
  bodyClassName?: string;
  onClose: () => void;
  children: React.ReactNode;
  footer?: React.ReactNode;
}) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const modalId = useId();
  const titleId = useId();
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    pushModal(modalId);
    const onKey = (ev: KeyboardEvent) => {
      if (ev.defaultPrevented || ev.isComposing) return;
      if (!isTopModal(modalId)) return;
      if (ev.key === "Escape") {
        ev.preventDefault();
        onCloseRef.current();
        return;
      }
      trapFocusKeyDown(ev, dialogRef.current);
    };
    window.addEventListener("keydown", onKey);
    requestAnimationFrame(() => {
      if (dialogRef.current && !dialogRef.current.contains(document.activeElement)) {
        dialogRef.current.querySelector<HTMLElement>("input, textarea, button, [tabindex]:not([tabindex='-1'])")?.focus();
      }
    });
    return () => {
      window.removeEventListener("keydown", onKey);
      popModal(modalId);
      prevFocus?.focus?.();
    };
  }, [modalId]);

  return (
    <div
      className={`ts-backdrop ${backdropClassName}`.trim()}
      role="presentation"
      onMouseDown={e => {
        if (e.target === e.currentTarget) onCloseRef.current();
      }}
    >
      <div
        ref={dialogRef}
        className={`ts-dialog ${wide ? "wide" : ""} ${dialogClassName}`.trim()}
        role="dialog"
        aria-modal="true"
        aria-labelledby={title || titleNode ? titleId : undefined}
        aria-label={!title && !titleNode ? ariaLabel : undefined}
      >
        <div className="ts-dialog-head">
          <h2 id={titleId}>{titleNode ?? title}</h2>
          <button type="button" className="ts-iconbtn" aria-label="关闭" onClick={() => onCloseRef.current()}>
            <X />
          </button>
        </div>
        <div className={`ts-dialog-body ${bodyClassName}`.trim()}>{children}</div>
        {footer && <div className="ts-dialog-foot">{footer}</div>}
      </div>
    </div>
  );
}

export function ObservationsModal({
  notes,
  onOpenBrief,
  onDelete,
  onExportAll,
  onClose,
}: {
  notes: ObservationNote[];
  onOpenBrief: (id: string) => void;
  onDelete: (id: string) => void;
  onExportAll?: () => void;
  onClose: () => void;
}) {
  return (
    <ModalFrame
      title="复盘笔记"
      onClose={onClose}
      footer={
        <>
          <span className="ts-tiny ts-mono">{notes.length} 条</span>
          <div className="ts-group">
            {notes.length > 0 && onExportAll && (
              <button type="button" className="ts-ghost" onClick={onExportAll}>
                <Download size={13} />
                导出全部 Markdown
              </button>
            )}
            <button type="button" className="ts-ghost" onClick={onClose}>
              关闭
            </button>
          </div>
        </>
      }
    >
      {notes.length === 0 ? (
        <p className="ts-empty">
          暂无笔记。回放室按 <kbd>M</kbd> 保存。
        </p>
      ) : (
        <div>
          {notes.map(n => (
            <div key={n.id} className="ts-obs-row">
              <button
                type="button"
                className="ts-group ts-grow"
                style={{ textAlign: "left", background: "none", border: 0 }}
                onClick={() => onOpenBrief(n.id)}
              >
                <Bookmark size={14} style={{ color: "var(--ink-2)" }} />
                <span className="ts-grow">
                  <b className="ts-mainline">{n.title}</b>
                  <span className="ts-subline">{n.snapshot.scopeLabel}</span>
                </span>
                <span className="ts-tiny ts-mono">{n.clips.length} 段</span>
              </button>
              <button
                type="button"
                className="ts-iconbtn"
                aria-label={`删除 ${n.title}`}
                onClick={() => onDelete(n.id)}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>
      )}
    </ModalFrame>
  );
}

export function BriefModal({
  note,
  theme = "dark",
  onOpenList,
  onPlayClip,
  onToast,
  onClose,
}: {
  note: ObservationNote;
  theme?: "dark" | "light";
  onOpenList: () => void;
  onPlayClip: (note: ObservationNote, clipIndex: number) => void;
  onToast?: (msg: string) => void;
  onClose: () => void;
}) {
  const [resolvedSnap, setResolvedSnap] = useState<string | undefined>(note.snapshotDataUrl);
  const [snapLoading, setSnapLoading] = useState<boolean>(Boolean(!note.snapshotDataUrl && note.snapshotKey));
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    let active = true;
    if (note.snapshotDataUrl) {
      setResolvedSnap(note.snapshotDataUrl);
      setSnapLoading(false);
      return;
    }
    if (!note.snapshotKey) {
      setResolvedSnap(undefined);
      setSnapLoading(false);
      return;
    }
    setSnapLoading(true);
    void loadSnapshot(note.snapshotKey)
      .then(url => {
        if (active) setResolvedSnap(url);
      })
      .finally(() => {
        if (active) setSnapLoading(false);
      });
    return () => {
      active = false;
    };
  }, [note.id, note.snapshotDataUrl, note.snapshotKey]);

  const copyMd = () => {
    const md = formatNoteMarkdown(note);
    if (navigator.clipboard?.writeText) {
      navigator.clipboard
        .writeText(md)
        .then(() => onToast?.("已复制 Markdown 复盘简报"))
        .catch(() => onToast?.("复制失败，请检查剪贴板权限"));
    } else {
      onToast?.("当前浏览器不支持剪贴板 API");
    }
  };
  return (
    <ModalFrame
      title="复盘简报"
      wide={Boolean(resolvedSnap)}
      onClose={onClose}
      footer={
        <>
          <div className="ts-group">
            <button type="button" className="ts-ghost" onClick={onOpenList}>
              <Bookmark />
              全部笔记
            </button>
            <button type="button" className="ts-ghost" onClick={copyMd}>
              <Copy size={13} />
              复制 MD
            </button>
            <button
              type="button"
              className="ts-ghost"
              disabled={exporting}
              onClick={async () => {
                setExporting(true);
                try {
                  const snap =
                    resolvedSnap ?? (note.snapshotKey ? await loadSnapshot(note.snapshotKey) : undefined);
                  if (snap && !resolvedSnap) setResolvedSnap(snap);
                  await exportBriefCardPng(snap ? { ...note, snapshotDataUrl: snap } : note, theme);
                  onToast?.("已导出简报卡片 PNG");
                } finally {
                  setExporting(false);
                }
              }}
            >
              <ImageIcon size={13} />
              {snapLoading ? "读取截图中…" : exporting ? "导出中…" : "导出卡片"}
            </button>
          </div>
          <button type="button" className="ts-btn" onClick={() => onPlayClip(note, 0)}>
            <Play />
            播放
          </button>
        </>
      }
    >
      <article className="ts-brief-box">
        <span className="ts-tiny ts-mono">{note.snapshot.scopeLabel}</span>
        <h3>{note.title}</h3>
        {note.note && <p>{note.note}</p>}
        {resolvedSnap && (
          <div className="ts-brief-snap">
            <img src={resolvedSnap} alt="保存的战术帧截图" />
          </div>
        )}
        <div
          style={{
            margin: "12px 0",
            padding: "8px 10px",
            borderLeft: "2px solid var(--ink)",
            background: "var(--bg)",
          }}
        >
          <b>
            {note.snapshot.title} ·{" "}
            {note.snapshot.hit != null
              ? `${note.snapshot.hit} / ${note.snapshot.den}`
              : `${note.snapshot.den} ${note.snapshot.unit || "回合"}`}
          </b>
        </div>
        <div>
          {note.clips.map((c, idx) => (
            <button
              key={`${c.mapId}-${c.roundNum}-${idx}`}
              type="button"
              className="ts-round-row"
              onClick={() => onPlayClip(note, idx)}
            >
              <span className="ts-rnum">{formatRoundNum(c.roundNum)}</span>
              <span className="ts-grow">
                <b>{mapName(c.mapName || c.mapId)}</b>
                <span className="ts-subline">
                  {formatClock(c.startMs)}–{formatClock(c.endMs)}
                  {c.label ? ` · ${c.label}` : ""}
                </span>
              </span>
              <Play size={14} />
            </button>
          ))}
        </div>
        {note.at && (
          <p className="ts-tiny ts-mono" style={{ marginTop: 10 }}>
            {mapName(note.at.mapName || note.at.mapId)} · {formatRoundNum(note.at.roundNum)} ·{" "}
            {formatClock(note.at.ms, 3)}
          </p>
        )}
      </article>
    </ModalFrame>
  );
}

export function SaveNoteModal({
  snapshot,
  clips,
  activeIndex,
  currentMs,
  durationMs,
  drawings,
  snapshotDataUrl,
  onSave,
  onClose,
}: {
  snapshot: ObservationSnapshot;
  clips: FilmClipRef[];
  activeIndex: number;
  currentMs: number;
  durationMs: number;
  drawings?: TelestratorStroke[];
  snapshotDataUrl?: string;
  onSave: (
    note: ObservationNote,
    snapshotDataUrl?: string,
  ) => Promise<{ ok: boolean; error?: string }> | { ok: boolean; error?: string };
  onClose: () => void;
}) {
  const activeClip = clips[activeIndex] || clips[0];
  const safeDurationMs = Math.max(100, Math.round(durationMs));
  const safeCurrentMs = Math.min(safeDurationMs, Math.max(0, Math.round(currentMs)));
  const maxSec = Number((safeDurationMs / 1000).toFixed(3));
  const initialWindow = useMemo(() => {
    if (!activeClip) return clampClipWindow(0, 15_000, safeDurationMs);
    return expandWindowForMoment(activeClip.startMs, activeClip.endMs, safeCurrentMs, safeDurationMs);
  }, [activeClip, safeCurrentMs, safeDurationMs]);
  const [title, setTitle] = useState("");
  const [noteText, setNoteText] = useState("");
  const [selected, setSelected] = useState<number[]>(() =>
    clips.length <= 3 ? clips.map((_, i) => i) : [activeIndex],
  );
  const [startSec, setStartSec] = useState(() => (initialWindow.startMs / 1000).toFixed(3));
  const [endSec, setEndSec] = useState(() => (initialWindow.endMs / 1000).toFixed(3));
  const [err, setErr] = useState("");
  const [saving, setSaving] = useState(false);

  const toggleIdx = (idx: number) => {
    setSelected(cur => (cur.includes(idx) ? cur.filter(x => x !== idx) : [...cur, idx].sort((a, b) => a - b)));
  };

  const submitWithOptions = async (includeSnapshot: boolean) => {
    const clean = title.trim();
    if (!clean || selected.length === 0) {
      setErr("请填写标题并至少选择一段回放");
      return;
    }
    const includesActive = selected.includes(activeIndex);
    const rawBegin = Math.round(Number(startSec) * 1000);
    const rawEnd = Math.round(Number(endSec) * 1000);
    if (
      includesActive &&
      (!Number.isFinite(rawBegin) || !Number.isFinite(rawEnd) || rawBegin < 0 || rawEnd <= rawBegin)
    ) {
      setErr("终点必须晚于起点");
      return;
    }
    if (includesActive && rawEnd > safeDurationMs + 1) {
      setErr(`终点不能超过本回合长度（${maxSec.toFixed(1)}s）`);
      return;
    }
    const begin = Math.max(0, rawBegin);
    const end = Math.min(safeDurationMs, Math.max(begin + 1, rawEnd));
    if (includesActive && (safeCurrentMs < begin || safeCurrentMs > end)) {
      setErr(`当前观察时刻（${formatClock(safeCurrentMs)}）不在片段窗口内，请调整起点或终点包含当前时刻`);
      return;
    }
    let savedActiveClip: FilmClipRef | undefined;
    const savedClips = selected.map(i => {
      if (i === activeIndex) {
        const updated: FilmClipRef = {
          ...clips[i],
          startMs: begin,
          endMs: end,
          tMs: Math.min(end, Math.max(begin, clips[i].tMs)),
        };
        savedActiveClip = updated;
        return updated;
      }
      return clips[i];
    });
    const id =
      globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    setSaving(true);
    setErr("");
    try {
      const res = await onSave(
        {
          id,
          title: clean,
          note: noteText.trim(),
          created: new Date().toISOString(),
          snapshot,
          clips: savedClips,
          ...(includesActive && savedActiveClip
            ? {
                at: {
                  mapId: savedActiveClip.mapId,
                  mapName: savedActiveClip.mapName,
                  roundNum: savedActiveClip.roundNum,
                  ms: Math.min(safeDurationMs, Math.max(0, Math.round(currentMs))),
                  clipId: clipRefId(savedActiveClip),
                },
                ...(drawings && drawings.length > 0 ? { drawings } : {}),
              }
            : {}),
        },
        includeSnapshot && includesActive ? snapshotDataUrl : undefined,
      );
      if (!res.ok) {
        setErr(res.error || "保存失败，请重试");
      }
    } finally {
      setSaving(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void submitWithOptions(true);
  };

  return (
    <ModalFrame
      title="保存笔记"
      onClose={onClose}
      footer={
        <>
          <span className="ts-tiny ts-mono">{formatClock(currentMs, 1)}</span>
          <div className="ts-group">
            {err && snapshotDataUrl && (
              <button
                type="button"
                className="ts-ghost"
                disabled={saving}
                onClick={() => void submitWithOptions(false)}
              >
                不附带截图重试
              </button>
            )}
            <button type="submit" form="ts-note-form" className="ts-btn" disabled={saving}>
              {saving ? "保存中…" : "保存"}
            </button>
          </div>
        </>
      }
    >
      <form id="ts-note-form" className="ts-form" onSubmit={handleSubmit}>
        <label>
          标题
          <input
            className="ts-input"
            required
            maxLength={150}
            autoFocus
            value={title}
            onChange={e => {
              setTitle(e.target.value);
              setErr("");
            }}
            placeholder="简述复盘要点"
          />
        </label>
        <label>
          备注
          <textarea
            className="ts-textarea"
            rows={2}
            maxLength={2400}
            value={noteText}
            onChange={e => setNoteText(e.target.value)}
          />
        </label>
        <div className="ts-frozen" style={{ marginBottom: 0 }}>
          <b>
            {snapshot.title} ·{" "}
            {snapshot.hit != null
              ? `${snapshot.hit} / ${snapshot.den}`
              : `${snapshot.den} ${snapshot.unit || "回合"}`}
          </b>
          <p>{snapshot.scopeLabel}</p>
        </div>
        <div>
          {clips.map((c, idx) => (
            <label key={`${c.mapId}-${c.roundNum}-${idx}`} className="ts-pick-row">
              <input
                type="checkbox"
                checked={selected.includes(idx)}
                onChange={() => toggleIdx(idx)}
              />
              <span className="ts-grow">
                {mapName(c.mapName || c.mapId)} · {formatRoundNum(c.roundNum)}
              </span>
              <span className="ts-mono ts-tiny">
                {formatClock(c.startMs)}–{formatClock(c.endMs)}
              </span>
            </label>
          ))}
        </div>
        {activeClip && (
          <div className="pair">
            <label>
              起点（秒）
              <input
                className="ts-input"
                type="number"
                min={0}
                max={maxSec}
                step="0.001"
                value={startSec}
                onChange={e => setStartSec(e.target.value)}
              />
            </label>
            <label>
              终点（秒）
              <input
                className="ts-input"
                type="number"
                min={0}
                max={maxSec}
                step="0.001"
                value={endSec}
                onChange={e => setEndSec(e.target.value)}
              />
            </label>
          </div>
        )}
        {err && (
          <p role="alert" style={{ color: "var(--neg)", fontSize: 12.5 }}>
            {err}
          </p>
        )}
      </form>
    </ModalFrame>
  );
}

export function GlobalSearchModal({
  onSelectTeam,
  onSelectPlayer,
  onSelectVlrPlayer,
  onOpenReplay,
  onOpenMatchup,
  onToggleTheme,
  onExportAllNotes,
  onOpenHelp,
  resolvedTheme = "dark",
  onNavigate,
  onClose,
}: {
  onSelectTeam: (team: string, map?: string) => void;
  onSelectPlayer: (playerId: string) => void;
  onSelectVlrPlayer?: (playerId: string) => void;
  onOpenReplay: (mapId: string, roundNum: number) => void;
  onOpenMatchup?: () => void;
  onToggleTheme?: () => void;
  onExportAllNotes?: () => void;
  onOpenHelp?: () => void;
  resolvedTheme?: "dark" | "light";
  onNavigate?: (q: ResearchQuery) => void;
  onClose: () => void;
}) {
  const [q, setQ] = useState("");
  const [teams, setTeams] = useState<TeamRow[]>([]);
  const [loadingTeams, setLoadingTeams] = useState(true);
  const [players, setPlayers] = useState<{ player_id: string; name: string; team: string }[]>([]);
  const [vlrPlayers, setVlrPlayers] = useState<{ player_id: number; player_name: string; team: string | null }[]>([]);
  const [loadingPlayers, setLoadingPlayers] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);
  const recent = useMemo(() => readRecent(), []);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoadingTeams(true);
    api
      .teams(ctrl.signal)
      .then(rows => {
        if (!ctrl.signal.aborted) setTeams(rows);
      })
      .catch(() => {})
      .finally(() => {
        if (!ctrl.signal.aborted) setLoadingTeams(false);
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    const needle = q.trim();
    if (needle.length < 2) {
      setPlayers([]);
      setVlrPlayers([]);
      setLoadingPlayers(false);
      return;
    }
    const ctrl = new AbortController();
    setLoadingPlayers(true);
    const timer = window.setTimeout(() => {
      Promise.allSettled([
        api.players({ tier: "all", q: needle }, ctrl.signal),
        playerStatsApi.directory({ q: needle, page_size: 6 }, ctrl.signal),
      ])
        .then(([ribRes, vlrRes]) => {
          if (ctrl.signal.aborted) return;
          if (ribRes.status === "fulfilled") setPlayers(ribRes.value.players.slice(0, 6));
          else setPlayers([]);
          if (vlrRes.status === "fulfilled") setVlrPlayers(vlrRes.value.players.slice(0, 6));
          else setVlrPlayers([]);
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setLoadingPlayers(false);
        });
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [q]);

  const items = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const matchedTeams = teams
      .filter(t => !needle || t.name.toLowerCase().includes(needle))
      .slice(0, needle ? 8 : 5);
    const directMatch = q.trim().match(/^(\d+-m\d+)(?:\s+[rR]?(\d+))?$/);
    const list: {
      key: string;
      kind: "recent" | "replay" | "team" | "player" | "vlr" | "action";
      title: string;
      subtitle?: string;
      badge: string;
      icon?: "theme" | "matchup" | "export" | "help";
      action: () => void;
    }[] = [];

    // Command Actions
    const actions: { key: string; title: string; subtitle: string; keywords: string; icon: "theme" | "matchup" | "export" | "help"; run?: () => void }[] = [
      {
        key: "act-matchup",
        title: "打开赛前对位室",
        subtitle: "双队 BP 博弈与攻防不对称对比",
        keywords: "matchup 对位 bp veto h2h",
        icon: "matchup",
        run: onOpenMatchup,
      },
      {
        key: "act-theme",
        title: resolvedTheme === "dark" ? "切换至浅色模式" : "切换至深色模式",
        subtitle: "外观主题",
        keywords: "theme dark light 主题 深色 浅色",
        icon: "theme",
        run: onToggleTheme,
      },
      {
        key: "act-export",
        title: "导出全部复盘笔记 (Markdown)",
        subtitle: "下载结构化战报文档",
        keywords: "export markdown md 导出 笔记",
        icon: "export",
        run: onExportAllNotes,
      },
      {
        key: "act-help",
        title: "查看快捷键说明",
        subtitle: "回放、画板与检索快捷键",
        keywords: "help shortcut key 快捷键",
        icon: "help",
        run: onOpenHelp,
      },
    ];
    for (const act of actions) {
      if (!act.run) continue;
      if (!needle || act.title.toLowerCase().includes(needle) || act.keywords.includes(needle)) {
        list.push({
          key: act.key,
          kind: "action",
          title: act.title,
          subtitle: act.subtitle,
          badge: "动作",
          icon: act.icon,
          action: () => {
            act.run!();
            onClose();
          },
        });
      }
    }

    if (!needle && onNavigate) {
      for (const r of recent.slice(0, 3)) {
        list.push({
          key: `recent-${r.at}`,
          kind: "recent",
          title: r.title || r.query.team || (r.query.view === "player" ? "选手" : "回放"),
          subtitle: r.summary || "继续上次研究",
          badge: "最近",
          action: () => {
            onNavigate(r.query);
            onClose();
          },
        });
      }
    }
    if (directMatch) {
      const round = Number(directMatch[2] || 1);
      list.push({
        key: `replay-${directMatch[1]}-${round}`,
        kind: "replay",
        title: `${directMatch[1]} · ${formatRoundNum(round)}`,
        badge: "回放",
        action: () => {
          onOpenReplay(directMatch[1], round);
          onClose();
        },
      });
    }
    for (const t of matchedTeams) {
      const topMap = Object.entries(t.map_counts).sort((a, b) => b[1] - a[1])[0]?.[0];
      list.push({
        key: `team-${t.name}`,
        kind: "team",
        title: t.name,
        subtitle: `${t.maps} 图${topMap ? ` · ${mapName(topMap)}` : ""}`,
        badge: "战队",
        action: () => {
          onSelectTeam(t.name, topMap);
          onClose();
        },
      });
    }
    for (const p of players) {
      list.push({
        key: `rib-${p.player_id}`,
        kind: "player",
        title: p.name,
        subtitle: p.team,
        badge: "RIB 选手",
        action: () => {
          onSelectPlayer(p.player_id);
          onClose();
        },
      });
    }
    if (onSelectVlrPlayer) {
      for (const vp of vlrPlayers) {
        list.push({
          key: `vlr-${vp.player_id}`,
          kind: "vlr",
          title: vp.player_name,
          subtitle: vp.team || "—",
          badge: "VLR 选手",
          action: () => {
            onSelectVlrPlayer(String(vp.player_id));
            onClose();
          },
        });
      }
    }
    return list;
  }, [
    q,
    teams,
    players,
    vlrPlayers,
    recent,
    resolvedTheme,
    onNavigate,
    onOpenReplay,
    onOpenMatchup,
    onToggleTheme,
    onExportAllNotes,
    onOpenHelp,
    onSelectTeam,
    onSelectPlayer,
    onSelectVlrPlayer,
    onClose,
  ]);

  useEffect(() => {
    setActiveIdx(0);
  }, [q, items.length]);

  const clampedIdx = items.length ? Math.min(activeIdx, items.length - 1) : -1;
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const activeEl = listRef.current?.querySelector<HTMLElement>(".ts-obs-row.active");
    activeEl?.scrollIntoView({ block: "nearest" });
  }, [clampedIdx]);

  return (
    <ModalFrame
      title="全局搜索"
      onClose={onClose}
      footer={
        <div className="ts-search-hints" aria-hidden="true">
          <span>
            <kbd>↑</kbd> <kbd>↓</kbd> 选择
          </span>
          <span>
            <kbd>Enter</kbd> 打开
          </span>
          <span>
            <kbd>Esc</kbd> 关闭
          </span>
        </div>
      }
    >
      <label className="ts-sr" htmlFor="ts-global-search">
        搜索战队、选手或地图回合
      </label>
      <div className="ts-search-input-wrap">
        <Search size={15} className="ts-search-icon" aria-hidden="true" />
        <input
          id="ts-global-search"
          className="ts-input ts-search-input"
          type="search"
          autoFocus
          placeholder="战队 / 选手 / 360-m1 R11"
          value={q}
          onChange={e => setQ(e.target.value)}
          onKeyDown={e => {
            if (!items.length || e.nativeEvent.isComposing) return;
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActiveIdx(i => (i + 1) % items.length);
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActiveIdx(i => (i - 1 + items.length) % items.length);
            } else if (e.key === "Enter" && clampedIdx >= 0) {
              e.preventDefault();
              items[clampedIdx].action();
            }
          }}
        />
      </div>
      <div ref={listRef} style={{ marginTop: 10 }} role="listbox" aria-label="搜索结果">
        {items.map((item, idx) => (
          <button
            key={item.key}
            type="button"
            role="option"
            aria-selected={idx === clampedIdx}
            className={`ts-obs-row ${idx === clampedIdx ? "active" : ""}`}
            onMouseEnter={() => setActiveIdx(idx)}
            onClick={item.action}
          >
            {item.kind === "action" ? (
              item.icon === "theme" ? (
                resolvedTheme === "dark" ? <Sun size={15} style={{ color: "var(--obj)" }} /> : <Moon size={15} style={{ color: "var(--ink-2)" }} />
              ) : item.icon === "matchup" ? (
                <Swords size={15} style={{ color: "var(--signal)" }} />
              ) : item.icon === "export" ? (
                <Download size={15} style={{ color: "var(--pos)" }} />
              ) : (
                <Keyboard size={15} style={{ color: "var(--ink-2)" }} />
              )
            ) : item.kind === "recent" ? (
              <Clock size={15} style={{ color: "var(--ink-3)" }} />
            ) : item.kind === "replay" ? (
              <Clapperboard size={15} />
            ) : item.kind === "team" ? (
              <MapPin size={15} style={{ color: "var(--ink-3)" }} />
            ) : (
              <Users size={15} style={{ color: "var(--ink-3)" }} />
            )}
            <span className="ts-grow">
              <b className="ts-mainline">{item.title}</b>
              {item.subtitle && <span className="ts-subline">{item.subtitle}</span>}
            </span>
            <span className="ts-tiny ts-mono">{item.badge}</span>
          </button>
        ))}
        {items.length === 0 && (
          <p className="ts-empty" role={loadingTeams || loadingPlayers ? "status" : undefined}>
            {loadingTeams || loadingPlayers
              ? "正在加载战队与选手索引…"
              : q.trim()
                ? "无匹配结果，可尝试战队名、选手名或 360-m1 R11"
                : "输入战队名、选手名，或直接输入地图回合如 360-m1 R11"}
          </p>
        )}
      </div>
    </ModalFrame>
  );
}

export function HelpModal({ onClose }: { onClose: () => void }) {
  const rows: [string, string][] = [
    ["Ctrl / ⌘ + K", "全局搜索与命令面板"],
    ["Space", "播放 / 暂停"],
    ["D", "开启 / 关闭战术画板"],
    ["Ctrl / ⌘ + Z", "战术画板撤销上一笔"],
    ["J / K", "队列下一段 / 上一段"],
    ["[ / ]", "上一 / 下一关键事件"],
    ["← / →", "后退 / 前进 1s（Shift 为 5s）"],
    ["V", "切换纯地图 / 并排录像"],
    ["M", "保存复盘笔记（含画板快照）"],
    ["Esc", "退出画板 / 关闭弹窗"],
  ];
  return (
    <ModalFrame title="快捷键" onClose={onClose}>
      <div className="ts-keys">
        {rows.map(([k, desc]) => (
          <div key={k} style={{ display: "contents" }}>
            <span>
              <kbd>{k}</kbd>
            </span>
            <span>{desc}</span>
          </div>
        ))}
      </div>
    </ModalFrame>
  );
}

export function SourcesModal({ onClose }: { onClose: () => void }) {
  return (
    <ModalFrame title="数据口径" wide onClose={onClose}>
      <div style={{ display: "grid", gap: 14, fontSize: 13 }}>
        <div>
          <b>二维回放</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            VCT / VCL 2026 二维回放（~1 Hz 位置、朝向、生命、武器、经济、击杀、安拆包、施放点）。不含 3D 高度、伤害量与爆头标记。
          </p>
        </div>
        <div>
          <b>经济分层与补枪口径</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            优先采用 VLR 经济分级并在缺失时回退至 RIB 开局装备价值估算；补枪定义为同生命期内 4 秒内队友完成反杀。
          </p>
        </div>
        <div>
          <b>选手比赛表现 &amp; VLR-RIB Crosswalk</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            VLR 记分板与 RIB 二维回放各自维护独立编号；跨源关联仅展示经 Crosswalk 校验匹配的映射，不按昵称猜测合并。
          </p>
        </div>
        <div>
          <b>胜率曲线与 WPA（LightGBM）</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            每秒模型快照，缺口留白不插值；终局点取真实回合结果。
          </p>
        </div>
        <div>
          <b>阵型聚类（k-medoids）</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            按地图、五人阵容与攻守分组，仅纳入观察时刻五人全活回合；代表阵型取真实回合（medoid）。
          </p>
        </div>
      </div>
    </ModalFrame>
  );
}

export { formatAllNotesMarkdown };
