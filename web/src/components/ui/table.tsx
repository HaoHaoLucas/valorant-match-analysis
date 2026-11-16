import * as React from "react";

import { cn } from "@/lib/utils";

function Table({ className, ...props }: React.ComponentProps<"table">) {
  return (
    <div className="fw-table-scroll" data-slot="table-container"><table
      data-slot="table"
      className={cn("w-full border-collapse text-[14px]", className)}
      {...props}
    /></div>
  );
}

function TableHeader({ className, ...props }: React.ComponentProps<"thead">) {
  return <thead data-slot="table-header" className={cn(className)} {...props} />;
}

function TableBody({ className, ...props }: React.ComponentProps<"tbody">) {
  return (
    <tbody
      data-slot="table-body"
      className={cn("[&_tr:last-child_td]:border-b-0", className)}
      {...props}
    />
  );
}

function TableRow({
  className,
  clickable,
  selected,
  ...props
}: React.ComponentProps<"tr"> & { clickable?: boolean; selected?: boolean }) {
  return (
    <tr
      data-slot="table-row"
      data-selected={selected || undefined}
      tabIndex={clickable ? 0 : undefined}
      onKeyDown={clickable ? event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.currentTarget.click(); } } : undefined}
      className={cn(
        "transition-colors duration-150",
        clickable && "cursor-pointer hover:bg-bg-2",
        selected &&
          "bg-[linear-gradient(90deg,var(--brand-soft),transparent_65%)] shadow-[inset_2px_0_0_var(--brand)]",
        className,
      )}
      {...props}
    />
  );
}

function TableHead({ className, ...props }: React.ComponentProps<"th">) {
  return (
    <th
      data-slot="table-head"
      className={cn(
        "border-b border-line px-3 py-2 text-left align-middle text-[12px] font-semibold text-text-2 whitespace-nowrap",
        className,
      )}
      {...props}
    />
  );
}

function TableCell({ className, ...props }: React.ComponentProps<"td">) {
  return (
    <td
      data-slot="table-cell"
      className={cn("border-b border-line px-3 py-2.5 text-left align-middle", className)}
      {...props}
    />
  );
}

export { Table, TableHeader, TableBody, TableRow, TableHead, TableCell };
