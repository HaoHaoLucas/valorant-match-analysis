import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-[4px] text-[12.5px] font-medium transition-colors duration-150 disabled:pointer-events-none disabled:opacity-40 [&_svg]:pointer-events-none [&_svg]:shrink-0 outline-none focus-visible:outline-2 focus-visible:outline-[var(--ink)] focus-visible:outline-offset-1 cursor-pointer",
  {
    variants: {
      variant: {
        default:
          "bg-[var(--active-bg)] text-[var(--active-ink)] border border-[var(--active-bg)] hover:opacity-90",
        secondary:
          "border border-[var(--line-strong)] bg-[var(--bg)] text-[var(--ink)] hover:bg-[var(--surface)]",
        ghost:
          "border border-transparent bg-transparent text-[var(--ink-2)] hover:text-[var(--ink)] hover:bg-[var(--surface)]",
      },
      size: {
        default: "h-[var(--control-height)] px-3",
        sm: "h-7 px-2.5 text-[12px]",
        lg: "h-9 px-4",
        icon: "h-[var(--control-height)] w-[var(--control-height)]",
      },
    },
    defaultVariants: {
      variant: "secondary",
      size: "default",
    },
  },
);

function Button({
  className,
  variant,
  size,
  asChild = false,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean;
  }) {
  const Comp = asChild ? Slot : "button";

  return (
    <Comp
      data-slot="button"
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  );
}

export { Button, buttonVariants };
