import { DateInput } from "./DateInput";

/** Controlled inclusive date bounds. Empty strings remove the respective limit. */
export function DateRange({ from, to, onChange }: {
  from: string;
  to: string;
  onChange: (range: { from: string; to: string }) => void;
}) {
  return <>
    <div className="ts-field"><span>开始日期</span><DateInput ariaLabel="开始日期" value={from} max={to || undefined} onChange={next => onChange({ from: next, to })}/></div>
    <div className="ts-field"><span>结束日期</span><DateInput ariaLabel="结束日期" value={to} min={from || undefined} onChange={next => onChange({ from, to: next })}/></div>
  </>;
}
