import { useEffect, useId, useRef } from "react";
import { ListVideo, Table2, X } from "lucide-react";
import { SegmentedControl } from "./ui/segmented";
import { formatClock, formatRoundNum, mapName } from "../lib/display";
import { isTopModal, popModal, pushModal, trapFocusKeyDown } from "../lib/modalStack";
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
  onSelectGroup?: (clips: FilmClipRef[]) => void;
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
  scopeLabel,
  hitCount,
  denCount,
  hitLabel = "胜",
  otherLabel = "负",
  single = false,
  rows,
  loading = false,
  error,
  group,
  onGroupChange,
  picks,
  onTogglePick,
  onSelectGroup,
  onClearPicks,
  initialScrollTop = 0,
  onScrollTopChange,
  onLaunchQueue,
  onOpenSamples,
  onClose,
}: EvidenceDrawerProps) {
  const bodyRef = useRef<HTMLDivElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const modalId = useId();
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const initialScrollTopRef = useRef(initialScrollTop);
  initialScrollTopRef.current = initialScrollTop;

  useEffect(() => {
    if (!open) return;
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
        dialogRef.current.querySelector<HTMLElement>("button, input, [tabindex]:not([tabindex='-1'])")?.focus();
      }
      if (bodyRef.current && initialScrollTopRef.current > 0) {
        bodyRef.current.scrollTop = initialScrollTopRef.current;
      }
    });
    return () => {
      window.removeEventListener("keydown", onKey);
      popModal(modalId);
      prevFocus?.focus?.();
    };
  }, [open, modalId]);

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
        ref={dialogRef}
        className="ts-dialog drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="ts-evidence-title"
      >
        <div className="ts-dialog-head">
          <div className="ts-group" style={{ gap: 10 }}>
            <h2 id="ts-evidence-title">{title}</h2>
            <span className="ts-mono ts-tiny">
              {pct} ({hitCount}/{denCount})
            </span>
          </div>
          <button
            type="button"
            className="ts-iconbtn"
            aria-label="关闭"
            onClick={onClose}
          >
            <X />
          </button>
        </div>

        <div
          style={{
            padding: "8px 20px",
            borderBottom: "1px solid var(--line)",
            background: "var(--surface)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          {!single ? (
            <SegmentedControl
              ariaLabel="回合分组"
              value={group}
              options={[
                { value: "hit", label: `${hitLabel} ${hitCount}` },
                { value: "other", label: `${otherLabel} ${otherCount}` },
                { value: "all", label: `全部 ${denCount}` },
              ]}
              onValueChange={onGroupChange}
            />
          ) : (
            <span className="ts-mono ts-tiny">{scopeLabel}</span>
          )}
          <div className="ts-group" style={{ gap: 10 }}>
            {onSelectGroup && visibleRows.length > 0 && (
              <button
                type="button"
                className="ts-text-btn"
                onClick={() => onSelectGroup(visibleRows.map(r => r.clip))}
              >
                全选当前组
              </button>
            )}
            {picks.length > 0 && onClearPicks && (
              <button type="button" className="ts-text-btn" onClick={onClearPicks}>
                清空 ({picks.length})
              </button>
            )}
          </div>
        </div>

        <div
          className="ts-dialog-body"
          ref={bodyRef}
          onScroll={e => onScrollTopChange?.(e.currentTarget.scrollTop)}
        >
          {!single && (
            <div className="ts-mono ts-tiny" style={{ marginBottom: 8 }}>
              {scopeLabel}
            </div>
          )}

          {error ? (
            <div className="ts-alert" role="alert">
              {error}
            </div>
          ) : loading ? (
            <p className="ts-empty" role="status">
              加载中…
            </p>
          ) : visibleRows.length === 0 ? (
            <p className="ts-empty">暂无回合</p>
          ) : (
            <div>
              {visibleRows.map((row, idx) => {
                const id = clipRefId(row.clip);
                const checked = pickedIds.has(id);
                return (
                  <label
                    key={`${row.mapId}:${row.roundNum}:${id}`}
                    className="ts-pick-row ts-stagger-row"
                    style={{ "--i": Math.min(idx, 7) } as React.CSSProperties}
                  >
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
                      {row.won ? "胜" : "负"}
                    </span>
                  </label>
                );
              })}
            </div>
          )}
        </div>

        <div className="ts-dialog-foot">
          <div className="ts-group">
            <span className="ts-tiny ts-mono">已选 {picks.length}</span>
            {onOpenSamples && (
              <button type="button" className="ts-text-btn" onClick={onOpenSamples}>
                <Table2 />
                样本表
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
            {picks.length > 0 ? `进入回放 (${picks.length})` : `回放全部 (${visibleRows.length})`}
          </button>
        </div>
      </div>
    </div>
  );
}
