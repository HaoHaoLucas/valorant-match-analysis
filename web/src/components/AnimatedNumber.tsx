import { useEffect, useRef, useState } from "react";

/**
 * Lightweight rAF numeric telemetry counter with cubic-out easing.
 * Skips animation on initial mount and obeys `prefers-reduced-motion: reduce`.
 */
export function AnimatedNumber({
  value,
  format,
  durationMs = 240,
}: {
  value: number | null | undefined;
  format: (n: number) => string;
  durationMs?: number;
}) {
  const [display, setDisplay] = useState<number | null>(
    value != null && Number.isFinite(value) ? value : null,
  );
  const prevRef = useRef<number | null>(
    value != null && Number.isFinite(value) ? value : null,
  );
  const initializedRef = useRef(false);

  useEffect(() => {
    if (value == null || !Number.isFinite(value)) {
      prevRef.current = null;
      setDisplay(null);
      return;
    }

    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    if (!initializedRef.current || reduced || prevRef.current == null || prevRef.current === value) {
      initializedRef.current = true;
      prevRef.current = value;
      setDisplay(value);
      return;
    }

    const from = prevRef.current;
    const to = value;
    prevRef.current = to;
    const start = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(from + (to - from) * eased);
      if (t < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        setDisplay(to);
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, durationMs]);

  if (display == null || !Number.isFinite(display)) return <>—</>;
  return <>{format(display)}</>;
}
