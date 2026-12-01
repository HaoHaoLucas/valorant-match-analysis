import { useEffect, useMemo, useRef, useState } from "react";
import { Bookmark, Clapperboard, Clock, MapPin, Play, Search, Trash2, Users, X } from "lucide-react";
import { api, type TeamRow } from "../api";
import { formatClock, formatRoundNum, mapName } from "../lib/display";
import type { FilmClipRef, ObservationNote, ObservationSnapshot } from "../lib/studioStore";
import { readRecent, type ResearchQuery } from "../lib/workspace";

function ModalFrame({
  title,
  wide = false,
  onClose,
  children,
  footer,
}: {
  title: string;
  wide?: boolean;
  onClose: () => void;
  children: React.ReactNode;
  footer?: React.ReactNode;
}) {
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="ts-backdrop"
      role="presentation"
      onMouseDown={e => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className={`ts-dialog ${wide ? "wide" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="ts-modal-title"
      >
        <div className="ts-dialog-head">
          <h2 id="ts-modal-title">{title}</h2>
          <button type="button" className="ts-iconbtn" aria-label="关闭" onClick={onClose}>
            <X />
          </button>
        </div>
        <div className="ts-dialog-body">{children}</div>
        {footer && <div className="ts-dialog-foot">{footer}</div>}
      </div>
    </div>
  );
}

export function ObservationsModal({
  notes,
  onOpenBrief,
  onDelete,
  onClose,
}: {
  notes: ObservationNote[];
  onOpenBrief: (id: string) => void;
  onDelete: (id: string) => void;
  onClose: () => void;
}) {
  return (
    <ModalFrame
      title="复盘笔记"
      onClose={onClose}
      footer={
        <>
          <span className="ts-tiny ts-mono">{notes.length} 条</span>
          <button type="button" className="ts-ghost" onClick={onClose}>
            关闭
          </button>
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
  onOpenList,
  onPlayClip,
  onClose,
}: {
  note: ObservationNote;
  onOpenList: () => void;
  onPlayClip: (note: ObservationNote, clipIndex: number) => void;
  onClose: () => void;
}) {
  return (
    <ModalFrame
      title="复盘简报"
      onClose={onClose}
      footer={
        <>
          <button type="button" className="ts-ghost" onClick={onOpenList}>
            <Bookmark />
            全部笔记
          </button>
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
  onSave,
  onClose,
}: {
  snapshot: ObservationSnapshot;
  clips: FilmClipRef[];
  activeIndex: number;
  currentMs: number;
  durationMs: number;
  onSave: (note: ObservationNote) => void;
  onClose: () => void;
}) {
  const activeClip = clips[activeIndex] || clips[0];
  const [title, setTitle] = useState("");
  const [noteText, setNoteText] = useState("");
  const [selected, setSelected] = useState<number[]>(() =>
    clips.length <= 3 ? clips.map((_, i) => i) : [activeIndex],
  );
  const [startSec, setStartSec] = useState(() => (activeClip ? (activeClip.startMs / 1000).toFixed(3) : "0"));
  const [endSec, setEndSec] = useState(() => (activeClip ? (activeClip.endMs / 1000).toFixed(3) : "15"));
  const [err, setErr] = useState("");

  const toggleIdx = (idx: number) => {
    setSelected(cur => (cur.includes(idx) ? cur.filter(x => x !== idx) : [...cur, idx].sort((a, b) => a - b)));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = title.trim();
    if (!clean || selected.length === 0) {
      setErr("请填写标题并至少选择一段回放");
      return;
    }
    const begin = Math.max(0, Math.round(Number(startSec) * 1000));
    const end = Math.max(0, Math.round(Number(endSec) * 1000));
    if (selected.includes(activeIndex) && (!Number.isFinite(begin) || !Number.isFinite(end) || end <= begin)) {
      setErr("终点必须晚于起点");
      return;
    }
    const savedClips = selected.map(i =>
      i === activeIndex
        ? { ...clips[i], startMs: begin, endMs: end, tMs: Math.min(end, Math.max(begin, clips[i].tMs)) }
        : clips[i],
    );
    const id =
      globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    onSave({
      id,
      title: clean,
      note: noteText.trim(),
      created: new Date().toISOString(),
      snapshot,
      clips: savedClips,
      at: activeClip
        ? {
            mapId: activeClip.mapId,
            mapName: activeClip.mapName,
            roundNum: activeClip.roundNum,
            ms: Math.round(currentMs),
          }
        : undefined,
    });
  };

  return (
    <ModalFrame
      title="保存笔记"
      onClose={onClose}
      footer={
        <>
          <span className="ts-tiny ts-mono">{formatClock(currentMs, 1)}</span>
          <button type="submit" form="ts-note-form" className="ts-btn">
            保存
          </button>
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
                max={Math.max(1, durationMs / 1000)}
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
                max={Math.max(1, durationMs / 1000)}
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
  onOpenReplay,
  onNavigate,
  onClose,
}: {
  onSelectTeam: (team: string, map?: string) => void;
  onSelectPlayer: (playerId: string) => void;
  onOpenReplay: (mapId: string, roundNum: number) => void;
  onNavigate?: (q: ResearchQuery) => void;
  onClose: () => void;
}) {
  const [q, setQ] = useState("");
  const [teams, setTeams] = useState<TeamRow[]>([]);
  const [loadingTeams, setLoadingTeams] = useState(true);
  const [players, setPlayers] = useState<{ player_id: string; name: string; team: string }[]>([]);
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
      setLoadingPlayers(false);
      return;
    }
    const ctrl = new AbortController();
    setLoadingPlayers(true);
    const timer = window.setTimeout(() => {
      api
        .players({ tier: "all", q: needle }, ctrl.signal)
        .then(res => {
          if (!ctrl.signal.aborted) setPlayers(res.players.slice(0, 8));
        })
        .catch(() => {})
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
      .slice(0, needle ? 10 : 6);
    const directMatch = q.trim().match(/^(\d+-m\d+)(?:\s+[rR]?(\d+))?$/);
    const list: {
      key: string;
      kind: "recent" | "replay" | "team" | "player";
      title: string;
      subtitle?: string;
      badge: string;
      action: () => void;
    }[] = [];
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
        key: `player-${p.player_id}`,
        kind: "player",
        title: p.name,
        subtitle: p.team,
        badge: "选手",
        action: () => {
          onSelectPlayer(p.player_id);
          onClose();
        },
      });
    }
    return list;
  }, [q, teams, players, recent, onNavigate, onOpenReplay, onSelectTeam, onSelectPlayer, onClose]);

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
            {item.kind === "recent" ? (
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
    ["Ctrl / ⌘ + K", "全局搜索"],
    ["Space", "播放 / 暂停"],
    ["J / K", "队列下一段 / 上一段"],
    ["[ / ]", "上一 / 下一关键事件"],
    ["← / →", "后退 / 前进 1s（Shift 为 5s）"],
    ["V", "切换纯地图 / 并排录像"],
    ["M", "保存复盘笔记"],
    ["Esc", "关闭弹窗或抽屉"],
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
          <b>二维回放（rib.gg）</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            VCT / VCL 2026 二维回放（~1 Hz 位置、生命、武器、击杀、安拆包、施放点）。不含 3D 高度、伤害量与爆头标记。
          </p>
        </div>
        <div>
          <b>选手比赛表现（VLR.gg）</b>
          <p className="ts-subline" style={{ whiteSpace: "normal" }}>
            独立记分板统计（ACS、ADR、KAST、K/D、首杀/首死）。VLR 与 RIB 选手 ID 独立保存。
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
