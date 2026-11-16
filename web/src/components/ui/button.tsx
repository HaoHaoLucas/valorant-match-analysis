import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md text-[12px] font-semibold transition-all duration-150 ease-[cubic-bezier(0.2,0.7,0.3,1)] disabled:pointer-events-none disabled:opacity-45 [&_svg]:pointer-events-none [&_svg]:shrink-0 outline-none focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:ring-offset-0 cursor-pointer",
  {
    variants: {
      variant: {
        default:
          "bg-primary text-primary-foreground hover:bg-brand-2",
        secondary:
          "border border-line-2 bg-bg-2 text-text-0 hover:bg-bg-3 hover:border-line-2 ",
        ghost:
          "border border-line bg-transparent text-text-1 hover:text-text-0 hover:border-line-2 hover:bg-bg-2",
      },
      size: {
        default: "min-h-[var(--control-height)] px-3.5",
        sm: "min-h-[var(--control-height)] px-2.5 text-[12px]",
        lg: "min-h-11 px-4",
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
