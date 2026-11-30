import * as React from "react";

import { cn } from "@/lib/utils";

function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "flex h-[var(--control-height)] w-full min-w-0 rounded-[4px] border border-[var(--line-strong)] bg-[var(--bg)] px-2.5 text-[13px] text-[var(--ink)] transition-colors",
        "placeholder:text-[var(--ink-3)] hover:border-[var(--line-bright)]",
        "focus:border-[var(--ink)] focus:outline-none",
        "disabled:cursor-not-allowed disabled:opacity-45",
        type === "date" && "[color-scheme:inherit]",
        className,
      )}
      {...props}
    />
  );
}

export { Input };
