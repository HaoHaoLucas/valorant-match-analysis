import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

/** 统计卡：大数字 + 标签 + 脚注。可作按钮（带 active 红缘态）。 */
export function Stat({
  label,
  value,
  foot,
  active,
  onClick,
  className,
  valueClassName,
}: {
  label: ReactNode;
  value: ReactNode;
  foot?: ReactNode;
  active?: boolean;
  onClick?: () => void;
  className?: string;
  valueClassName?: string;
}) {
  const body = (
    <>
      <span className="text-[12px] text-text-2">{label}</span>
      <span
        className={cn(
          "tnum font-display text-[30px] leading-[1.1] font-semibold tracking-[0.01em]",
          valueClassName,
        )}
      >
        {value}
      </span>
      {foot ? (
        <span className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[12px] leading-normal text-text-2">
          {foot}
        </span>
      ) : null}
    </>
  );

  const classes = cn(
    "relative flex flex-col gap-1 rounded-md border border-line bg-bg-1 px-4 pt-3.5 pb-3 text-left text-text-0 transition-all duration-150 ease-[cubic-bezier(0.2,0.7,0.3,1)]",
    onClick && "cursor-pointer hover:border-line-2 hover:bg-bg-2",
    active &&
      "border-brand-line bg-[linear-gradient(180deg,var(--brand-soft),var(--bg-1)_70%)] before:absolute before:top-2.5 before:bottom-2.5 before:left-0 before:w-0.5 before:rounded-sm before:bg-brand",
    className,
  );

  if (onClick) {
    return (
      <button type="button" className={classes} onClick={onClick}>
        {body}
      </button>
    );
  }
  return <div className={classes}>{body}</div>;
}
