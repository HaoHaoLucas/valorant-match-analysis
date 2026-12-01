import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

/** 空状态：图标 + 标题 + 引导语 */
export function EmptyState({
  icon,
  title,
  hint,
  className,
}: {
  icon?: ReactNode;
  title: string;
  hint?: string;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-col items-center gap-1.5 px-5 py-9 text-center text-[var(--ink-3)]",
        className,
      )}
    >
      {icon ? (
        <span className="mb-1 text-[var(--ink-3)] opacity-70 [&_svg]:size-[26px]">{icon}</span>
      ) : null}
      <strong className="text-[14px] font-semibold text-[var(--ink-2)]">{title}</strong>
      {hint ? <p className="max-w-[420px] text-[12px] leading-relaxed">{hint}</p> : null}
    </div>
  );
}
