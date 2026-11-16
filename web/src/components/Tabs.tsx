import { useRef, type ComponentProps, type ReactNode } from "react";
import { cn } from "@/lib/utils";

type TabItem = { value: string; label: ReactNode };
type TabsProps = {
  label: string;
  value: string;
  items: TabItem[];
  onValueChange: (value: string) => void;
  className?: string;
};

// A unique group label gives tabs and panels stable IDs across URL restores.
function tabKey(label: string, value: string) {
  return Array.from(`${label}:${value}`).map(character => character.codePointAt(0)!.toString(16)).join("-");
}

/** Keep one panel wrapper per item mounted; expensive children may load only when active. */
export function tabPanelProps(label: string, value: string, activeValue: string): ComponentProps<"div"> {
  const key = tabKey(label, value);
  return { id: `panel-${key}`, role: "tabpanel", "aria-labelledby": `tab-${key}`, hidden: value !== activeValue, tabIndex: 0 };
}

/** Automatically activate on ArrowLeft/Right, Home and End; Tab enters the active panel. */
export function Tabs({ label, value, items, onValueChange, className }: TabsProps) {
  const buttons = useRef(new Map<string, HTMLButtonElement>());
  return <div role="tablist" aria-label={label} aria-orientation="horizontal" className={cn("fw-tabs", className)}>
    {items.map((item, index) => {
      const key = tabKey(label, item.value);
      return <button key={item.value} ref={element => { if (element) buttons.current.set(item.value, element); else buttons.current.delete(item.value); }}
        type="button" role="tab" id={`tab-${key}`} aria-selected={value === item.value} aria-controls={`panel-${key}`}
        tabIndex={value === item.value ? 0 : -1} onClick={() => onValueChange(item.value)}
        onKeyDown={event => {
          const next = event.key === "ArrowRight" ? (index + 1) % items.length
            : event.key === "ArrowLeft" ? (index + items.length - 1) % items.length
            : event.key === "Home" ? 0 : event.key === "End" ? items.length - 1 : null;
          if (next == null) return;
          event.preventDefault();
          const nextValue = items[next].value;
          onValueChange(nextValue);
          buttons.current.get(nextValue)?.focus();
        }}>{item.label}</button>;
    })}
  </div>;
}
