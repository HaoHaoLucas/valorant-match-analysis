/**
 * Lightweight shared modal stack for top-most Escape handling,
 * shortcut suppression, and keyboard focus restoration.
 */

const stack: string[] = [];

export function pushModal(id: string): void {
  const idx = stack.indexOf(id);
  if (idx >= 0) stack.splice(idx, 1);
  stack.push(id);
}

export function popModal(id: string): void {
  const idx = stack.indexOf(id);
  if (idx >= 0) stack.splice(idx, 1);
}

export function isTopModal(id: string): boolean {
  return stack.length > 0 && stack[stack.length - 1] === id;
}

export function hasOpenModal(): boolean {
  return stack.length > 0;
}

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled]):not([type='hidden'])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  "[tabindex]:not([tabindex='-1'])",
].join(",");

export function trapFocusKeyDown(ev: KeyboardEvent, container: HTMLElement | null): void {
  if (ev.key !== "Tab" || !container) return;
  const focusables = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    el => el.offsetParent !== null || el === document.activeElement,
  );
  if (focusables.length === 0) return;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  const active = document.activeElement as HTMLElement | null;
  if (ev.shiftKey) {
    if (!active || active === first || !container.contains(active)) {
      ev.preventDefault();
      last.focus();
    }
  } else if (!active || active === last || !container.contains(active)) {
    ev.preventDefault();
    first.focus();
  }
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.isContentEditable) return true;
  return Boolean(target.closest("[contenteditable='true'], [role='textbox'], [role='combobox']"));
}
