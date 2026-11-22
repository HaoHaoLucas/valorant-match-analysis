import { useEffect, useRef } from "react";
import { ListVideo, Table2, X } from "lucide-react";
import { formatClock, formatRoundNum, mapName } from "../lib/display";
import { clipRefId, type FilmClipRef } from "../lib/studioStore";

export type EvidenceRow = {
  clip: FilmClipRef;
  mapId: string;
  mapName: string;
  roundNum: number;
  title: string;
  subtitle: string;
  clockMs: number;
  won: boolean;
  hit: boolean;
};

export type EvidenceDrawerProps = {
  open: boolean;
  title: string;
  desc?: string;
  scopeLabel: string;
  hitCount: number;
  denCount: number;
  hitLabel?: string;
  otherLabel?: string;
  single?: boolean;
  rows: EvidenceRow[];
  loading?: boolean;
  error?: string;
  group: "hit" | "other" | "all";
  onGroupChange: (g: "hit" | "other" | "all") => void;
  picks: FilmClipRef[];
  onTogglePick: (clip: FilmClipRef) => void;
  onClearPicks?: () => void;
  initialScrollTop?: number;
  onScrollTopChange?: (top: number) => void;
  onLaunchQueue: (clips: FilmClipRef[]) => void;
  onOpenSamples?: () => void;
  onClose: () => void;
};

export function EvidenceDrawer({
  open,
  title,
  desc,
  scopeLabel,
  hitCount,
  denCount,
  hitLabel = "命中",
  otherLabel = "其他",
  single = false,
  rows,
  loading = false,
  error,
  group,
  onGroupChange,
  picks,
  onTogglePick,
  onClearPicks,
  initialScrollTop = 0,
  onScrollTopChange,
  onLaunchQueue,
  onOpenSamples,
  onClose,
}: EvidenceDrawerProps) {
  const bodyRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    const body = bodyRef.current;
    if (body && initialScrollTop > 0) {
      requestAnimationFrame(() => {
        if (bodyRef.current) bodyRef.current.scrollTop = initialScrollTop;
      });
    }
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose, initialScrollTop]);

  if (!open) return null;

  const visibleRows =
    single || group === "all" ? rows : rows.filter(r => (group === "hit" ? r.hit : !r.hit));
  const pickedIds = new Set(picks.map(clipRefId));
  const pct = denCount > 0 ? `${Math.round((100 * hitCount) / denCount)}%` : "—";
  const otherCount = Math.max(0, denCount - hitCount);
  const launchClips = picks.length > 0 ? picks : visibleRows.map(r => r.clip);

  return (
    <div
      className="ts-backdrop drawer-backdrop"
      role="presentation"
      onMouseDown={e => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="ts-dialog drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="ts-evidence-title"
      >
        <div className="ts-dialog-head">
          <h2 id="ts-evidence-title">{title}</h2>
          <button
            ref={closeRef}
            type="button"
            className="ts-iconbtn"
            aria-label="关闭来源回合抽屉"
            onClick={onClose}
          >
            <X />
          </button>
        </div>

        <div
          className="ts-dialog-body"
          ref={bodyRef}
          onScroll={e => onScrollTopChange?.(e.currentTarget.scrollTop)}
        >
          <div className="ts-frozen">
            <strong>{pct}</strong>
            <span className="ts-mono">
              {hitCount} / {denCount} 回合
            </span>
            <p>{scopeLabel}</p>
          </div>
          {desc && <p className="ts-tiny">{desc}</p>}

          {!single && (
            <div className="ts-filters" role="tablist" aria-label="来源回合分组">
              <button
                type="button"
                role="tab"
                aria-selected={group === "hit"}
                className={group === "hit" ? "active" : ""}
                onClick={() => onGroupChange("hit")}
              >
                {hitLabel} {hitCount}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={group === "other"}
                className={group === "other" ? "active" : ""}
                onClick={() => onGroupChange("other")}
              >
                {otherLabel} {otherCount}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={group === "all"}
                className={group === "all" ? "active" : ""}
                onClick={() => onGroupChange("all")}
              >
                全部 {denCount}
              </button>
            </div>
          )}

          {picks.length > 0 && (
            <div
              className="ts-scope-strip"
              style={{
                padding: "7px 10px",
                marginBottom: 8,
                border: "1px solid var(--amber-line)",
                borderRadius: "var(--r-xs)",
              }}
            >
              <span className="ts-tiny" style={{ color: "var(--amber)" }}>
                已跨组勾选 {picks.length} 段（
                {picks.map(c => formatRoundNum(c.roundNum)).join("、")}）
              </span>
              {onClearPicks && (
                <button type="button" className="ts-text-btn" onClick={onClearPicks}>
                  清空
                </button>
              )}
            </div>
          )}

          {error ? (
            <div className="ts-alert" style={{ margin: "12px 0" }} role="alert">
              {error}
            </div>
          ) : loading ? (
            <p className="ts-empty" role="status">
              正在查找来源回合…
            </p>
          ) : visibleRows.length === 0 ? (
            <p className="ts-empty">本组没有符合条件的回合。</p>
          ) : (
            <div>
              {visibleRows.map(row => {
                const id = clipRefId(row.clip);
                const checked = pickedIds.has(id);
                return (
                  <label key={`${row.mapId}:${row.roundNum}:${id}`} className="ts-pick-row">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => onTogglePick(row.clip)}
                      aria-label={`选择 ${mapName(row.mapName)} ${formatRoundNum(row.roundNum)}`}
                    />
                    <span className="ts-rnum">{formatRoundNum(row.roundNum)}</span>
                    <span className="ts-grow">
                      <b className="ts-mainline">{row.title}</b>
                      <span className="ts-subline">
                        {formatClock(row.clockMs)} · {row.subtitle}
                      </span>
                    </span>
                    <span className={`ts-result ${row.won ? "win" : "loss"}`}>
                      {row.won ? "赢局" : "丢局"}
                    </span>
                  </label>
                );
              })}
            </div>
          )}
        </div>

        <div className="ts-dialog-foot">
          <div className="ts-group">
            <span className="ts-tiny ts-mono">已选 {picks.length} 段</span>
            {onOpenSamples && (
              <button type="button" className="ts-text-btn" onClick={onOpenSamples}>
                <Table2 />
                完整样本表
              </button>
            )}
          </div>
          <button
            type="button"
            className="ts-btn"
            disabled={loading || launchClips.length === 0}
            onClick={() => onLaunchQueue(launchClips)}
          >
            <ListVideo />
            {picks.length > 0
              ? `带 ${picks.length} 段进回放`
              : `播放当前 ${visibleRows.length} 段`}
          </button>
        </div>
      </div>
    </div>
  );
}
