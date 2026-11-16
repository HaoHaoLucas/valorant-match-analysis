import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[12px] font-semibold tracking-[0.03em] whitespace-nowrap w-fit",
  {
    variants: {
      variant: {
        default: "border-line bg-bg-3 text-text-1",
        kill: "border-atk/35 bg-atk/8 text-atk",
        plant: "border-good/35 bg-good/8 text-good",
        defuse: "border-def/35 bg-def/8 text-def",
        explode: "border-warn/35 bg-warn/8 text-warn",
        brand: "border-brand-line bg-brand-soft text-brand-2",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

function Badge({
  className,
  variant,
  ...props
}: React.ComponentProps<"span"> & VariantProps<typeof badgeVariants>) {
  return (
    <span
      data-slot="badge"
      className={cn(badgeVariants({ variant }), className)}
      {...props}
    />
  );
}

export { Badge, badgeVariants };
