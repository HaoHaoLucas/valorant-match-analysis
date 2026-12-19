import { useState } from "react";

export type SparkPoint = {
  id: string;
  label: string;
  sublabel: string;
  value: number;
  formatted: string;
};

/**
 * Compact editorial SVG sparkline for recent match form (ACS / K-D trend).
 * Clicking a point focuses/opens the corresponding match card.
 */
export function FormSparkline({
  points,
  title = "近期状态曲线",
  unit = "ACS",
  average,
  onSelect,
}: {
  points: SparkPoint[];
  title?: string;
  unit?: string;
  average?: number | null;
  onSelect?: (id: string) => void;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (points.length < 2) return null;

  const w = 560;
  const h = 88;
  const padL = 34;
  const padR = 14;
  const padT = 12;
  const padB = 20;

  const values = points.map(p => p.value);
  if (average != null && Number.isFinite(average)) values.push(average);
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const span = Math.max(10, rawMax - rawMin);
  const lo = Math.max(0, Math.floor((rawMin - span * 0.16) / 10) * 10);
  const hi = Math.ceil((rawMax + span * 0.16) / 10) * 10;

  const xAt = (i: number) =>
    padL + (points.length > 1 ? (i / (points.length - 1)) * (w - padL - padR) : (w - padL - padR) / 2);
  const yAt = (v: number) =>
    padT + (1 - (v - lo) / (hi - lo || 1)) * (h - padT - padB);

  const linePath = points
    .map((p, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(p.value).toFixed(1)}`)
    .join(" ");
  const areaPath = `${linePath} L${xAt(points.length - 1).toFixed(1)},${(h - padB).toFixed(1)} L${xAt(0).toFixed(1)},${(h - padB).toFixed(1)} Z`;

  const avgY = average != null && Number.isFinite(average) ? yAt(average) : null;
  const active = hoverIdx != null ? points[hoverIdx] : null;

  return (
    <div className="ts-spark-card">
      <div className="ts-spark-head">
        <h3>{title}</h3>
        <span className="ts-mono ts-tiny">
          {active ? (
            <>
              <b style={{ color: "var(--ink)" }}>{active.formatted}</b> {unit} · {active.label} ({active.sublabel})
            </>
          ) : average != null && Number.isFinite(average) ? (
            <>均值 {average.toFixed(1)} {unit} · 最近 {points.length} 场</>
          ) : (
            <>最近 {points.length} 场</>
          )}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="ts-spark-svg"
        role="img"
        aria-label={`${title}，共 ${points.length} 场`}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Top & bottom guides */}
        <line x1={padL} y1={padT} x2={w - padR} y2={padT} className="ts-spark-grid" />
        <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} className="ts-spark-grid base" />
        <text x={padL - 6} y={padT + 3} textAnchor="end" className="ts-spark-axis">
          {hi}
        </text>
        <text x={padL - 6} y={h - padB + 3} textAnchor="end" className="ts-spark-axis">
          {lo}
        </text>

        {/* Scope average line */}
        {avgY != null && (
          <line x1={padL} y1={avgY} x2={w - padR} y2={avgY} className="ts-spark-avg" />
        )}

        {/* Area & trend line */}
        <path d={areaPath} className="ts-spark-area" />
        <path d={linePath} className="ts-spark-line" />

        {/* Hover hairline */}
        {hoverIdx != null && (
          <line
            x1={xAt(hoverIdx)}
            y1={padT}
            x2={xAt(hoverIdx)}
            y2={h - padB}
            className="ts-spark-cursor"
          />
        )}

        {/* Interactive nodes */}
        {points.map((p, i) => {
          const x = xAt(i);
          const y = yAt(p.value);
          const isHot = hoverIdx === i;
          return (
            <g
              key={p.id}
              className="ts-spark-hit"
              role={onSelect ? "button" : undefined}
              tabIndex={onSelect ? 0 : undefined}
              aria-label={`${p.label} ${p.sublabel} ACS ${p.formatted}`}
              onMouseEnter={() => setHoverIdx(i)}
              onFocus={() => setHoverIdx(i)}
              onClick={() => onSelect?.(p.id)}
              onKeyDown={ev => {
                if (onSelect && (ev.key === "Enter" || ev.key === " ")) {
                  ev.preventDefault();
                  onSelect(p.id);
                }
              }}
            >
              <rect x={x - 16} y={0} width={32} height={h} fill="transparent" />
              <circle
                cx={x}
                cy={y}
                r={isHot ? 4.2 : 2.8}
                className={isHot ? "ts-spark-dot active" : "ts-spark-dot"}
              />
              {(i === 0 || i === points.length - 1 || isHot) && (
                <text x={x} y={h - 5} textAnchor="middle" className="ts-spark-axis">
                  {p.sublabel}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
