import { useEffect, useState } from "react";
import { Bookmark, Clapperboard, MapPin, Play, Trash2, Users, X } from "lucide-react";
import { api, type TeamRow } from "../api";
import { formatClock, formatRoundNum, mapName } from "../lib/display";
import type { FilmClipRef, ObservationNote, ObservationSnapshot } from "../lib/studioStore";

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
      <div className={`ts-dialog ${wide ? "wide" : ""}`} role="dialog" aria-modal="true" aria-labelledby="ts-modal-title">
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
      title="备战观察"
      onClose={onClose}
      footer={
        <>
          <span className="ts-tiny ts-mono">{notes.length} 条本地观察</span>
          <button type="button" className="ts-ghost" onClick={onClose}>
            完成
          </button>
        </>
      }
    >
      {notes.length === 0 ? (
        <p className="ts-empty">
          还没有保存的备战观察。进入回放室按 <kbd>M</kbd> 或点「记观察」，可把结论、样本分母与片段留在工作台。
        </p>
      ) : (
        <div>
          {notes.map(n => (
            <div key={n.id} className="ts-obs-row" style={{ paddingInline: 4 }}>
              <button
                type="button"
                className="ts-group ts-grow"
                style={{ textAlign: "left", background: "none", border: 0 }}
                onClick={() => onOpenBrief(n.id)}
              >
                <Bookmark size={16} style={{ color: "var(--amber)" }} />
                <span className="ts-grow">
                  <b className="ts-mainline">{n.title}</b>
                  <span className="ts-subline">{n.snapshot.scopeLabel}</span>
                </span>
                <span className="ts-tiny ts-mono">{n.clips.length} 段</span>
              </button>
              <button
                type="button"
                className="ts-iconbtn"
                aria-label={`删除观察 ${n.title}`}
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
      title="备战简报"
      onClose={onClose}
      footer={
        <>
          <button type="button" className="ts-ghost" onClick={onOpenList}>
            <Bookmark />
            所有观察
          </button>
          <button type="button" className="ts-btn" onClick={() => onPlayClip(note, 0)}>
            <Play />
            播放片段
          </button>
        </>
      }
    >
      <article className="ts-brief-box">
        <span className="ts-tiny ts-mono">本地观察 · {note.snapshot.scopeLabel}</span>
        <h3>{note.title}</h3>
        {note.note && <p>{note.note}</p>}
        <div
          style={{
            margin: "12px 0",
            padding: "8px 10px",
            borderLeft: "3px solid #15181c",
            background: "#e8e4d8",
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
                <b>{mapName(c.mapName || c.mapId).toUpperCase()}</b>
                <span className="ts-subline">
                  {formatClock(c.startMs)} – {formatClock(c.endMs)}
                  {c.label ? ` · ${c.label}` : ""}
                </span>
              </span>
              <Play size={14} />
            </button>
          ))}
        </div>
        {note.at && (
          <p className="ts-tiny ts-mono" style={{ marginTop: 10 }}>
            批注位置 {mapName(note.at.mapName || note.at.mapId).toUpperCase()} ·{" "}
            {formatRoundNum(note.at.roundNum)} · {formatClock(note.at.ms, 3)}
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
      setErr("请填写一句观察并至少选择一段回放。");
      return;
    }
    const begin = Math.max(0, Math.round(Number(startSec) * 1000));
    const end = Math.max(0, Math.round(Number(endSec) * 1000));
    if (selected.includes(activeIndex) && (!Number.isFinite(begin) || !Number.isFinite(end) || end <= begin)) {
      setErr("本段终点必须晚于起点。");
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
      title="保存备战观察"
      onClose={onClose}
      footer={
        <>
          <span className="ts-tiny">保存于本浏览器</span>
          <button type="submit" form="ts-note-form" className="ts-btn">
            保存观察
          </button>
        </>
      }
    >
      <form id="ts-note-form" className="ts-form" onSubmit={handleSubmit}>
        <label>
          一句观察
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
            placeholder="例如：同一首杀对位之后，比较两局的第二接触与队友间距"
          />
        </label>
        <label>
          补充说明（可选）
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
            {snapshot.title}　
            {snapshot.hit != null
              ? `${snapshot.hit} / ${snapshot.den}`
              : `${snapshot.den} ${snapshot.unit || "回合"}`}
          </b>
          <p>{snapshot.scopeLabel}</p>
        </div>
        <div>
          <b className="ts-tiny" style={{ display: "block", marginBottom: 4 }}>
            收入片段
          </b>
          {clips.map((c, idx) => (
            <label key={`${c.mapId}-${c.roundNum}-${idx}`} className="ts-pick-row">
              <input
                type="checkbox"
                checked={selected.includes(idx)}
                onChange={() => toggleIdx(idx)}
              />
              <span className="ts-grow">
                {mapName(c.mapName || c.mapId).toUpperCase()} · {formatRoundNum(c.roundNum)}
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
              本段起点（秒）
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
              本段终点（秒）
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
        <small className="ts-tiny">
          当前批注位置 {formatClock(currentMs, 3)}。仅在本浏览器中保存样本快照和片段。
        </small>
        {err && (
          <p role="alert" style={{ color: "var(--atk)", fontSize: 12.5 }}>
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
  onClose,
}: {
  onSelectTeam: (team: string, map?: string) => void;
  onSelectPlayer: (playerId: string) => void;
  onOpenReplay: (mapId: string, roundNum: number) => void;
  onClose: () => void;
}) {
  const [q, setQ] = useState("");
  const [teams, setTeams] = useState<TeamRow[]>([]);
  const [players, setPlayers] = useState<{ player_id: string; name: string; team: string }[]>([]);

  useEffect(() => {
    const ctrl = new AbortController();
    api
      .teams(ctrl.signal)
      .then(setTeams)
      .catch(() => {});
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    const needle = q.trim();
    if (needle.length < 2) {
      setPlayers([]);
      return;
    }
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      api
        .players({ tier: "all", q: needle }, ctrl.signal)
        .then(res => setPlayers(res.players.slice(0, 8)))
        .catch(() => {});
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [q]);

  const needle = q.trim().toLowerCase();
  const matchedTeams = teams
    .filter(t => !needle || t.name.toLowerCase().includes(needle))
    .slice(0, needle ? 10 : 6);

  // Quick direct mapId + round shortcut e.g. "360-m1 r11"
  const directMatch = q.trim().match(/^(\d+-m\d+)(?:\s+[rR]?(\d+))?$/);

  return (
    <ModalFrame title="全局搜索" onClose={onClose}>
      <label className="ts-sr" htmlFor="ts-global-search">
        搜索战队、选手或地图回合
      </label>
      <input
        id="ts-global-search"
        className="ts-input"
        type="search"
        autoFocus
        placeholder="输入战队名、选手名，或 360-m1 R11…"
        value={q}
        onChange={e => setQ(e.target.value)}
      />
      <div style={{ marginTop: 10 }}>
        {directMatch && (
          <button
            type="button"
            className="ts-obs-row"
            style={{ paddingInline: 6 }}
            onClick={() => {
              onOpenReplay(directMatch[1], Number(directMatch[2] || 1));
              onClose();
            }}
          >
            <Clapperboard size={15} style={{ color: "var(--amber)" }} />
            <span className="ts-grow ts-mainline">
              直接打开回放 · {directMatch[1]} {formatRoundNum(Number(directMatch[2] || 1))}
            </span>
          </button>
        )}
        {matchedTeams.map(t => {
          const topMap = Object.entries(t.map_counts).sort((a, b) => b[1] - a[1])[0]?.[0];
          return (
            <button
              key={t.name}
              type="button"
              className="ts-obs-row"
              style={{ paddingInline: 6 }}
              onClick={() => {
                onSelectTeam(t.name, topMap);
                onClose();
              }}
            >
              <MapPin size={15} style={{ color: "var(--ink-3)" }} />
              <span className="ts-grow">
                <b className="ts-mainline">{t.name}</b>
                <span className="ts-subline">
                  战队研究 · {t.maps} 张图{topMap ? ` · 常用 ${mapName(topMap)}` : ""}
                </span>
              </span>
            </button>
          );
        })}
        {players.map(p => (
          <button
            key={p.player_id}
            type="button"
            className="ts-obs-row"
            style={{ paddingInline: 6 }}
            onClick={() => {
              onSelectPlayer(p.player_id);
              onClose();
            }}
          >
            <Users size={15} style={{ color: "var(--def)" }} />
            <span className="ts-grow">
              <b className="ts-mainline">{p.name}</b>
              <span className="ts-subline">RIB 选手档案 · {p.team}</span>
            </span>
          </button>
        ))}
        {!directMatch && matchedTeams.length === 0 && players.length === 0 && (
          <p className="ts-empty">没有匹配结果。</p>
        )}
      </div>
    </ModalFrame>
  );
}

export function HelpModal({ onClose }: { onClose: () => void }) {
  const rows: [string, string][] = [
    ["Ctrl / ⌘ + K", "搜索战队、选手或地图回合（如 360-m1 R11）"],
    ["空格", "回放室：播放或暂停"],
    ["J / K", "回放室：队列下一段 / 上一段"],
    ["[ / ]", "回放室：上一个 / 下一个关键事件"],
    ["← / →", "回放室：后退 / 前进 1 秒（Shift 为 5 秒）"],
    ["V", "回放室：切换纯地图 / 并排看片"],
    ["M", "回放室：保存当前备战观察"],
    ["Esc", "关闭当前抽屉或弹窗"],
  ];
  return (
    <ModalFrame title="键盘快捷键" onClose={onClose}>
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
    <ModalFrame title="数据来源与统计口径" wide onClose={onClose}>
      <div style={{ display: "grid", gap: 14, fontSize: 13 }}>
        <div>
          <b>比赛与二维回放（rib.gg）</b>
          <p className="ts-subline">
            战队表现、站位热图、阵型聚类与二维回放基于本地归档的 rib.gg VCT / VCL 2026 二维回放 JSON（约 1 Hz 位置采样、生命状态、武器、击杀、安拆包与技能施放位置）。不含真实 3D 高度、逐次伤害量、爆头标记或完整弹道几何。
          </p>
        </div>
        <div>
          <b>选手比赛统计（VLR.gg）</b>
          <p className="ts-subline">
            选手档案的「比赛表现」来自独立 VLR 比赛记分板 SQLite（ACS、ADR、KAST、K/D、首杀/首死与逐图记录）。VLR 与 RIB 选手 ID 独立保存，不按昵称猜测跨源身份。
          </p>
        </div>
        <div>
          <b>胜率曲线、WPA 与残局校准（LightGBM 模型估计）</b>
          <p className="ts-subline">
            回放底部展示服务端 LightGBM 模型每秒快照（默认 Enhanced），空段留白不伪造插值，终局点采用真实回合结果。ΔWP 与 WPA 表示事件前后估计差值，仅作为复盘线索而非个人因果判责。残局超额胜局 = 实际胜场 − 各残局起始期望胜率之和（单位：局）。
          </p>
        </div>
        <div>
          <b>阵型聚类（k-medoids）</b>
          <p className="ts-subline">
            按地图、战队、可比较五人阵容及攻守分别分组。合格回合要求观察时刻本方五人全部存活且具备最近 2 秒内当前生命的位置采样。距离为五位选手按身份对齐的归一化二维欧氏距离均值；代表阵型始终取自真实回合（medoid）。
          </p>
        </div>
        <div>
          <b>真实赛事录像与联动边界</b>
          <p className="ts-subline">
            项目仅保存公开转播来源链接、地图分 P 映射与人工核实的时间锚点，不存储赛事录像本体。已核实回合支持按行动时钟定位并「回到当前地图时刻」；仅有地图级映射的回合打开对应地图分 P。外部转播播放器与二维行动时钟独立运行。
          </p>
        </div>
      </div>
    </ModalFrame>
  );
}
