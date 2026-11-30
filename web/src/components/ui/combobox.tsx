import { useEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

import { cn } from "@/lib/utils";

export type ComboboxOption = {
  value: string;
  label: string;
  meta?: string;
  keywords?: string;
};

export function Combobox({
  value,
  options,
  onValueChange,
  placeholder = "选择",
  searchPlaceholder = "筛选",
  emptyText = "无匹配项",
  disabled = false,
  searchable = true,
  ariaLabel,
  className,
  menuClassName,
}: {
  value: string;
  options: ComboboxOption[];
  onValueChange: (value: string) => void;
  placeholder?: string;
  searchPlaceholder?: string;
  emptyText?: string;
  disabled?: boolean;
  searchable?: boolean;
  ariaLabel?: string;
  className?: string;
  menuClassName?: string;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const rootRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const selected = useMemo(() => options.find(o => o.value === value), [options, value]);

  const filtered = useMemo(() => {
    const k = query.trim().toLowerCase();
    if (!k) return options;
    return options.filter(
      o =>
        o.label.toLowerCase().includes(k) ||
        o.value.toLowerCase().includes(k) ||
        (o.keywords && o.keywords.toLowerCase().includes(k)),
    );
  }, [options, query]);

  useEffect(() => {
    if (!open) return;
    const onPointer = (ev: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointer);
    window.addEventListener("keydown", onKey);
    if (searchable) {
      requestAnimationFrame(() => inputRef.current?.focus());
    }
    return () => {
      document.removeEventListener("mousedown", onPointer);
      window.removeEventListener("keydown", onKey);
    };
  }, [open, searchable]);

  return (
    <div ref={rootRef} className={cn("relative inline-block", className)}>
      <button
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => {
          setOpen(v => {
            if (!v) setQuery("");
            return !v;
          });
        }}
        className="ts-ctrl w-full justify-between"
      >
        <span className="truncate font-medium">{selected?.label || placeholder}</span>
        <ChevronDown className="size-3.5 shrink-0 opacity-55" />
      </button>

      {open && (
        <div
          role="listbox"
          aria-label={ariaLabel}
          className={cn(
            "ts-popover absolute left-0 z-50 mt-1.5 min-w-[200px] w-full max-w-[300px] p-1.5",
            menuClassName,
          )}
        >
          {searchable && options.length > 6 && (
            <input
              ref={inputRef}
              type="search"
              value={query}
              onChange={e => setQuery(e.target.value)}
              placeholder={searchPlaceholder}
              className="mb-1.5 h-8 w-full rounded-[3px] border border-[var(--line)] bg-[var(--surface)] px-2.5 text-[12.5px] text-[var(--ink)] outline-none focus:border-[var(--line-strong)]"
            />
          )}
          <div className="max-h-60 overflow-y-auto space-y-0.5">
            {filtered.length === 0 ? (
              <div className="py-4 text-center text-[12px] text-[var(--ink-3)]">{emptyText}</div>
            ) : (
              filtered.map(opt => {
                const isSelected = opt.value === value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    onClick={() => {
                      onValueChange(opt.value);
                      setOpen(false);
                    }}
                    className={cn(
                      "flex w-full cursor-pointer items-center justify-between gap-2 rounded-[3px] px-2.5 py-1.5 text-left text-[12.5px] transition-colors",
                      isSelected
                        ? "bg-[var(--surface)] font-semibold text-[var(--ink)]"
                        : "text-[var(--ink)] hover:bg-[var(--hover)]",
                    )}
                  >
                    <span className="truncate">{opt.label}</span>
                    <span className="flex shrink-0 items-center gap-1.5">
                      {opt.meta && (
                        <span className="ts-mono text-[11px] text-[var(--ink-3)]">{opt.meta}</span>
                      )}
                      {isSelected && <Check className="size-3.5 text-[var(--ink)]" />}
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}
