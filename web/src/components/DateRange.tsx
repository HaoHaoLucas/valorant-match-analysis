import { Field } from "./Field";
import { Input } from "./ui/input";

/** Controlled inclusive date bounds. Empty strings remove the respective limit. */
export function DateRange({ from, to, onChange }: {
  from: string;
  to: string;
  onChange: (range: { from: string; to: string }) => void;
}) {
  return <>
    <Field label="开始日期"><Input aria-label="开始日期" type="date" value={from} max={to || undefined} onChange={event => onChange({ from: event.target.value, to })}/></Field>
    <Field label="结束日期"><Input aria-label="结束日期" type="date" value={to} min={from || undefined} onChange={event => onChange({ from, to: event.target.value })}/></Field>
  </>;
}
