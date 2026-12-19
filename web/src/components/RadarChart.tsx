import { useState } from "react";

export type RadarAxis = {
  label: string;
  value: number | null;
  max: number;
  min?: number;
  display: string;
};

/**
 * Crisp, zero-glow SVG polygon radar chart for player capability comparison.
 * Supports single profile or dual-player overlay with interactive axis readout.
 */
export function RadarChart({
  axes,
  compareAxes,
  primaryLabel,
  compareLabel,
  size = 228,
  ariaLabel = "能力雷达图",
}: {
  axes: RadarAxis[];
  compareAxes?: RadarAxis[];
  primaryLabel: string;
  compareLabel?: string;
  size?: number;
  ariaLabel?: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (axes.length < 3) return null;

  const padX = 28;
  const cx = size / 2 + padX;
  const cy = size / 2;
  const radius = size * 0.31;
  const viewW = size + padX * 2;
  const levels = [0.25, 0.5, 0.75, 1];
  const n = axes.length;

  const angleAt = (i: number) => -Math.PI / 2 + (Math.PI * 2 * i) / n;
  const isPresent = (ax: RadarAxis): ax is RadarAxis & { value: number } =>
    ax.value != null && Number.isFinite(ax.value);
  const norm = (ax: RadarAxis) => {
    if (!isPresent(ax)) return 0;
    const lo = ax.min ?? 0;
    const span = ax.max - lo || 1;
    return Math.max(0.06, Math.min(1, (ax.value - lo) / span));
  };
  const vertex = (i: number, rNorm: number): [number, number] => {
    const a = angleAt(i);
    return [cx + Math.cos(a) * radius * rNorm, cy + Math.sin(a) * radius * rNorm];
  };
  const canDrawPoly = (list: RadarAxis[]) => list.every(isPresent);
  const poly = (list: RadarAxis[]) =>
    list.map((ax, i) => vertex(i, norm(ax)).map(v => v.toFixed(1)).join(",")).join(" ");

  const activeAxis = hoverIdx != null ? axes[hoverIdx] : null;
  const activeCmp = hoverIdx != null && compareAxes ? compareAxes[hoverIdx] : null;

  return (
    <div className="ts-radar-wrap">
      <svg
        width={viewW}
        height={size}
        viewBox={`0 0 ${viewW} ${size}`}
        className="ts-radar-svg"
        style={{ maxWidth: "100%", height: "auto", overflow: "visible" }}
        role="img"
        aria-label={ariaLabel}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Concentric grid polygons */}
        {levels.map(lvl => (
          <polygon
            key={lvl}
            className={lvl === 1 ? "ts-radar-grid outer" : "ts-radar-grid"}
            points={axes.map((_, i) => vertex(i, lvl).map(v => v.toFixed(1)).join(",")).join(" ")}
          />
        ))}

        {/* Radial spokes */}
        {axes.map((_, i) => {
          const [x, y] = vertex(i, 1);
          return (
            <line
              key={i}
              x1={cx}
              y1={cy}
              x2={x}
              y2={y}
              className={hoverIdx === i ? "ts-radar-spoke active" : "ts-radar-spoke"}
            />
          );
        })}

        {/* Comparison player polygon */}
        {compareAxes && compareAxes.length === n && canDrawPoly(compareAxes) && (
          <polygon className="ts-radar-poly compare" points={poly(compareAxes)} />
        )}

        {/* Primary player polygon */}
        {canDrawPoly(axes) && (
          <polygon className="ts-radar-poly primary" points={poly(axes)} />
        )}

        {/* Vertices */}
        {compareAxes &&
          compareAxes.length === n &&
          compareAxes.map((ax, i) => {
            if (!isPresent(ax)) return null;
            const [x, y] = vertex(i, norm(ax));
            return (
              <circle
                key={`c-${i}`}
                cx={x}
                cy={y}
                r={hoverIdx === i ? 4 : 2.8}
                className="ts-radar-dot compare"
              />
            );
          })}

        {axes.map((ax, i) => {
          if (!isPresent(ax)) return null;
          const [x, y] = vertex(i, norm(ax));
          return (
            <circle
              key={`p-${i}`}
              cx={x}
              cy={y}
              r={hoverIdx === i ? 4.2 : 3}
              className="ts-radar-dot primary"
            />
          );
        })}

        {/* Axis labels + hit targets */}
        {axes.map((ax, i) => {
          const a = angleAt(i);
          const lx = cx + Math.cos(a) * (radius + 20);
          const ly = cy + Math.sin(a) * (radius + 17);
          const anchor =
            Math.abs(Math.cos(a)) < 0.25 ? "middle" : Math.cos(a) > 0 ? "start" : "end";
          return (
            <g
              key={`l-${ax.label}`}
              className="ts-radar-axis-hit"
              onMouseEnter={() => setHoverIdx(i)}
            >
              <circle cx={lx} cy={ly} r={18} fill="transparent" />
              <text
                x={lx}
                y={ly + 4}
                textAnchor={anchor}
                className={hoverIdx === i ? "ts-radar-label active" : "ts-radar-label"}
              >
                {ax.label}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="ts-radar-meta">
        <div className="ts-radar-legend">
          <span>
            <i className="sw primary" />
            {primaryLabel}
          </span>
          {compareAxes && compareLabel && (
            <span>
              <i className="sw compare" />
              {compareLabel}
            </span>
          )}
        </div>
        <div className="ts-radar-readout ts-mono">
          {activeAxis ? (
            <>
              <strong>{activeAxis.label}</strong>：{activeAxis.display}
              {activeCmp && (
                <>
                  {" "}
                  <span style={{ color: "var(--pos)" }}>vs {activeCmp.display}</span>
                </>
              )}
            </>
          ) : (
            <span className="ts-tiny">
              {canDrawPoly(axes) ? "悬停维度查看数值" : "部分维度缺失，悬停查看"}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
