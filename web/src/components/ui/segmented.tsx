import { useLayoutEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";

export type SegmentedOption<T extends string = string> = {
  value: T;
  label: string;
};

export function SegmentedControl<T extends string>({
  value,
  options,
  onValueChange,
  ariaLabel,
  className,
}: {
  value: T;
  options: readonly SegmentedOption<T>[];
  onValueChange: (value: T) => void;
  ariaLabel?: string;
  className?: string;
}) {
  const groupRef = useRef<HTMLDivElement>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const mountedRef = useRef(false);
  const [thumb, setThumb] = useState<{ left: number; width: number; ready: boolean; animate: boolean }>({
    left: 0,
    width: 0,
    ready: false,
    animate: false,
  });

  useLayoutEffect(() => {
    const measure = (animate: boolean) => {
      const btn = btnRefs.current[value];
      if (!btn || btn.offsetWidth <= 0) {
        setThumb(prev => (prev.ready ? { ...prev, ready: false } : prev));
        return;
      }
      const nextLeft = btn.offsetLeft;
      const nextWidth = btn.offsetWidth;
      setThumb(prev => {
        if (prev.ready && prev.left === nextLeft && prev.width === nextWidth) return prev;
        return { left: nextLeft, width: nextWidth, ready: true, animate };
      });
    };

    const shouldAnimate = mountedRef.current;
    mountedRef.current = true;
    measure(shouldAnimate);

    const group = groupRef.current;
    if (!group || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measure(false));
    ro.observe(group);
    return () => ro.disconnect();
  }, [value, options.length]);

  return (
    <div ref={groupRef} role="radiogroup" aria-label={ariaLabel} className={cn("ts-seg", className)}>
      {thumb.ready && (
        <span
          aria-hidden="true"
          className={cn("ts-seg-thumb", thumb.animate && "is-animated")}
          style={{ transform: `translateX(${thumb.left - 2}px)`, width: thumb.width }}
        />
      )}
      {options.map(opt => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            ref={el => {
              btnRefs.current[opt.value] = el;
            }}
            type="button"
            role="radio"
            aria-checked={active}
            data-active={active ? "true" : "false"}
            onClick={() => onValueChange(opt.value)}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
