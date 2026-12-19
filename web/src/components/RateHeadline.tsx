import type { RateStat } from "../api";
import { AnimatedNumber } from "./AnimatedNumber";

export function pointDifference(pct: number, benchmark: number) {
  const points = Number(((pct - benchmark) * 100).toFixed(1));
  return `${points > 0 ? "+" : ""}${points.toFixed(1)}`;
}

export function RateHeadline({
  label, stat, loading, onClick,
}: {
  label: string;
  stat?: RateStat;
  loading: boolean;
  onClick: () => void;
}) {
  const sample = loading ? undefined : stat;
  const small = sample && sample.d > 0 && sample.d < 5;
  const pct = sample?.d && !small ? sample.pct : null;
  const bench = sample?.bench_pct;
  const diff = pct != null && bench != null ? pointDifference(pct, bench) : null;
  const ratio = sample ? `${sample.n}/${sample.d}` : "—";

  return (
    <button
      className="ts-headline-cell ts-rate"
      type="button"
      disabled={!sample?.d}
      onClick={onClick}
    >
      <span className="ts-headline-top">
        {label}
        {!small && <span className="ts-mono">{ratio}</span>}
      </span>
      <strong className="ts-headline-val">
        {small ? (
          ratio
        ) : pct == null ? (
          "—"
        ) : (
          <AnimatedNumber value={pct * 100} format={n => `${Math.round(n)}%`} />
        )}
      </strong>
      <span className="ts-rate-comparison">
        {diff != null ? (
          <>
            较同图均值
            <span className={Number(diff) > 0 ? "above" : Number(diff) < 0 ? "below" : ""}>
              {diff} 个百分点
            </span>
          </>
        ) : small ? "样本不足 5" : loading ? "加载中…" : "暂无对比"}
      </span>
    </button>
  );
}
