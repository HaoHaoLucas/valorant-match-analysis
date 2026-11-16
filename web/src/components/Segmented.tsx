import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

/** 分段开关容器 */
export function Segmented({
  children,
  label,
  className,
}: {
  children: ReactNode;
  label?: string;
  className?: string;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn(
        "inline-flex shrink-0 gap-0.5 rounded-md border border-line bg-bg-0 p-0.5",
        className,
      )}
    >
      {children}
    </div>
  );
}

/** 分段项；tone 用于进攻/防守语义着色 */
export function SegItem({
  active,
  tone,
  className,
  children,
  ...props
}: React.ComponentProps<"button"> & {
  active?: boolean;
  tone?: "atk" | "def";
}) {
  return (
    <button
      type="button"
      data-slot="segmented-item"
      aria-pressed={active}
      className={cn(
        "inline-flex min-h-[var(--control-height)] cursor-pointer items-center gap-1.5 rounded-sm px-3 py-1.5 text-[12px] font-medium text-text-1 transition-colors duration-150 hover:text-text-0",
        active && "bg-bg-3 text-text-0 shadow-[inset_0_0_0_1px_var(--line-2)]",
        active && tone === "atk" && "text-atk shadow-[inset_0_0_0_1px_var(--atk)]",
        active && tone === "def" && "text-def shadow-[inset_0_0_0_1px_var(--def)]",
        className,
      )}
      {...props}
    >
      {children}
    </button>
  );
}
