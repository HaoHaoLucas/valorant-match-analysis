import { useEffect, useMemo, useRef, useState } from "react";
import { Calendar, ChevronLeft, ChevronRight, X } from "lucide-react";

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const WEEKDAYS = ["一", "二", "三", "四", "五", "六", "日"];

function parseIsoDate(raw: string): { year: number; month: number; day: number } | null {
  if (!ISO_DATE_RE.test(raw)) return null;
  const [y, m, d] = raw.split("-").map(Number);
  if (m < 1 || m > 12 || d < 1 || d > 31) return null;
  const check = new Date(Date.UTC(y, m - 1, d));
  if (check.getUTCFullYear() !== y || check.getUTCMonth() !== m - 1 || check.getUTCDate() !== d) {
    return null;
  }
  return { year: y, month: m - 1, day: d };
}

function toIsoDate(year: number, month: number, day: number): string {
  return `${String(year).padStart(4, "0")}-${String(month + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function buildMonthGrid(year: number, month: number): { iso: string; day: number; inMonth: boolean }[] {
  const firstDow = (new Date(Date.UTC(year, month, 1)).getUTCDay() + 6) % 7; // Monday = 0
  const daysInMonth = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  const daysInPrev = new Date(Date.UTC(year, month, 0)).getUTCDate();
  const prevYear = month === 0 ? year - 1 : year;
  const prevMonth = month === 0 ? 11 : month - 1;
  const nextYear = month === 11 ? year + 1 : year;
  const nextMonth = month === 11 ? 0 : month + 1;

  const cells: { iso: string; day: number; inMonth: boolean }[] = [];
  for (let i = firstDow - 1; i >= 0; i--) {
    const d = daysInPrev - i;
    cells.push({ iso: toIsoDate(prevYear, prevMonth, d), day: d, inMonth: false });
  }
  for (let d = 1; d <= daysInMonth; d++) {
    cells.push({ iso: toIsoDate(year, month, d), day: d, inMonth: true });
  }
  while (cells.length < 42) {
    const d = cells.length - (firstDow + daysInMonth) + 1;
    cells.push({ iso: toIsoDate(nextYear, nextMonth, d), day: d, inMonth: false });
  }
  return cells;
}

export function DateInput({
  ariaLabel,
  value,
  min,
  max,
  placeholder = "YYYY-MM-DD",
  onChange,
  className = "",
}: {
  ariaLabel: string;
  value: string;
  min?: string;
  max?: string;
  placeholder?: string;
  onChange: (next: string) => void;
  className?: string;
}) {
  const [draft, setDraft] = useState(value);
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  const initialAnchor = useMemo(() => {
    const parsed = parseIsoDate(value) || parseIsoDate(max || "") || parseIsoDate(min || "");
    if (parsed) return { year: parsed.year, month: parsed.month };
    const now = new Date();
    return { year: now.getFullYear(), month: now.getMonth() };
  }, [value, min, max]);

  const [viewYear, setViewYear] = useState(initialAnchor.year);
  const [viewMonth, setViewMonth] = useState(initialAnchor.month);

  useEffect(() => {
    setDraft(value);
  }, [value]);

  useEffect(() => {
    if (!open) return;
    const parsed = parseIsoDate(value);
    if (parsed) {
      setViewYear(parsed.year);
      setViewMonth(parsed.month);
    } else {
      setViewYear(initialAnchor.year);
      setViewMonth(initialAnchor.month);
    }
    const onPointerDown = (ev: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, value, initialAnchor]);

  const cells = useMemo(() => buildMonthGrid(viewYear, viewMonth), [viewYear, viewMonth]);
  const todayIso = useMemo(() => {
    const now = new Date();
    return toIsoDate(now.getFullYear(), now.getMonth(), now.getDate());
  }, []);
  const todayDisabled = Boolean((min && todayIso < min) || (max && todayIso > max));

  const shiftMonth = (delta: number) => {
    let m = viewMonth + delta;
    let y = viewYear;
    while (m < 0) {
      m += 12;
      y -= 1;
    }
    while (m > 11) {
      m -= 12;
      y += 1;
    }
    setViewYear(y);
    setViewMonth(m);
  };

  return (
    <div ref={wrapRef} className={`ts-date-wrap ${className}`.trim()}>
      <input
        type="text"
        inputMode="numeric"
        aria-label={ariaLabel}
        placeholder={placeholder}
        value={draft}
        className="ts-date-field ts-mono"
        onChange={ev => {
          const next = ev.target.value.trim();
          setDraft(ev.target.value);
          if (next === "" || parseIsoDate(next)) {
            onChange(next);
          }
        }}
        onBlur={() => {
          const trimmed = draft.trim();
          if (trimmed === "") {
            if (value !== "") onChange("");
            setDraft("");
          } else if (parseIsoDate(trimmed)) {
            if (trimmed !== value) onChange(trimmed);
            // Revert to committed `value` in case parent rejected an out-of-range bound
            setDraft(value);
          } else {
            setDraft(value);
          }
        }}
      />
      {value && (
        <button
          type="button"
          className="ts-date-clear"
          aria-label={`清空${ariaLabel}`}
          title={`清空${ariaLabel}`}
          onClick={() => {
            setDraft("");
            onChange("");
          }}
        >
          <X size={12} />
        </button>
      )}
      <button
        type="button"
        className="ts-date-trigger"
        aria-label={`选择${ariaLabel}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen(v => !v)}
      >
        <Calendar size={13} />
      </button>

      {open && (
        <div className="ts-date-popover" role="dialog" aria-label={`${ariaLabel}日历`}>
          <div className="ts-date-pop-head">
            <button type="button" className="ts-date-nav" aria-label="上个月" onClick={() => shiftMonth(-1)}>
              <ChevronLeft size={14} />
            </button>
            <span className="ts-date-ym ts-mono">
              {viewYear} 年 {String(viewMonth + 1).padStart(2, "0")} 月
            </span>
            <button type="button" className="ts-date-nav" aria-label="下个月" onClick={() => shiftMonth(1)}>
              <ChevronRight size={14} />
            </button>
          </div>
          <div className="ts-date-weekdays" aria-hidden="true">
            {WEEKDAYS.map(w => (
              <span key={w}>{w}</span>
            ))}
          </div>
          <div className="ts-date-grid">
            {cells.map(cell => {
              const disabled = Boolean((min && cell.iso < min) || (max && cell.iso > max));
              const selected = cell.iso === value;
              const isToday = cell.iso === todayIso;
              return (
                <button
                  key={cell.iso}
                  type="button"
                  disabled={disabled}
                  className={[
                    "ts-date-cell",
                    cell.inMonth ? "" : "outside",
                    selected ? "selected" : "",
                    isToday ? "today" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  aria-pressed={selected}
                  onClick={() => {
                    setDraft(cell.iso);
                    onChange(cell.iso);
                    setOpen(false);
                  }}
                >
                  {cell.day}
                </button>
              );
            })}
          </div>
          <div className="ts-date-pop-foot">
            <button
              type="button"
              className="ts-text-btn"
              onClick={() => {
                setDraft("");
                onChange("");
                setOpen(false);
              }}
            >
              清空
            </button>
            <button
              type="button"
              className="ts-text-btn"
              disabled={todayDisabled}
              onClick={() => {
                if (todayDisabled) return;
                setDraft(todayIso);
                onChange(todayIso);
                setOpen(false);
              }}
            >
              今天
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
