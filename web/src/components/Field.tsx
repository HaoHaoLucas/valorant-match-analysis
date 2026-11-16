import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

/** 筛选字段：大写小标签 + 控件 */
export function Field({
  label,
  children,
  className,
}: {
  label: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <label className={cn("flex min-w-0 flex-col gap-1.5", className)}>
      <span className="text-[12px] font-semibold text-text-2">
        {label}
      </span>
      {children}
    </label>
  );
}
