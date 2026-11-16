import * as React from "react";

import { cn } from "@/lib/utils";

function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "flex h-[var(--control-height)] w-full min-w-0 rounded-[var(--r-sm)] border border-line bg-bg-1 px-3 text-[14px] text-text-0 transition-colors",
        "placeholder:text-text-2 hover:border-line-2",
        "focus:border-brand-line focus:ring-[3px] focus:ring-brand/14 focus:outline-none",
        "disabled:cursor-not-allowed disabled:opacity-45",
        type === "date" && "[color-scheme:inherit]",
        className,
      )}
      {...props}
    />
  );
}

export { Input };
