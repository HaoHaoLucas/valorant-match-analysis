import { DateInput } from "./DateInput";
import { Field } from "./Field";

/** Controlled inclusive date bounds. Empty strings remove the respective limit. */
export function DateRange({ from, to, onChange }: {
  from: string;
  to: string;
  onChange: (range: { from: string; to: string }) => void;
}) {
  return <>
    <Field label="开始日期"><DateInput ariaLabel="开始日期" value={from} max={to || undefined} onChange={next => onChange({ from: next, to })}/></Field>
    <Field label="结束日期"><DateInput ariaLabel="结束日期" value={to} min={from || undefined} onChange={next => onChange({ from, to: next })}/></Field>
  </>;
}
