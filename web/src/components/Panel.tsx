import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

export function Panel({
  className,
  children,
  variant = "surface",
  ...props
}: React.ComponentProps<"section"> & { variant?: "surface" | "plain" | "filter" }) {
  return (
    <section
      className={cn("fw-panel", `fw-panel--${variant}`, {
        surface: "rounded-lg border border-line bg-bg-1 p-5",
        plain: "border-0 bg-transparent p-0",
        filter: "rounded-lg border border-line bg-bg-1 p-4",
      }[variant], className)}
      {...props}
    >
      {children}
    </section>
  );
}

export function PanelHead({
  title,
  sub,
  icon,
  className,
}: {
  title: ReactNode;
  sub?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("mb-3.5 flex items-start justify-between gap-3.5", className)}>
      <div>
        <h2 className="text-[15px] font-semibold tracking-[0.01em]">{title}</h2>
        {sub ? (
          <p className="mt-1 text-[12px] leading-relaxed text-text-2">{sub}</p>
        ) : null}
      </div>
      {icon ? <span className="text-text-2 [&_svg]:size-[15px]">{icon}</span> : null}
    </div>
  );
}
