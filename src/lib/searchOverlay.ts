// Tiny external store for the global library search overlay so any header
// button, keyboard shortcut, or route change can open and close it without
// threading props through every book and course shell.

import { useSyncExternalStore } from "react";

let open = false;
let returnFocus: HTMLElement | null = null;
const listeners = new Set<() => void>();

function emit() {
  for (const listener of listeners) listener();
}

export function openSearch(): void {
  if (open) return;
  open = true;
  const active = typeof document !== "undefined" ? document.activeElement : null;
  returnFocus = active instanceof HTMLElement ? active : null;
  emit();
}

/**
 * Close the overlay. By default focus returns to the control that opened it;
 * pass false when navigating to a new chapter so the route's own heading focus
 * can take over.
 */
export function closeSearch(restoreFocus = true): void {
  if (!open) return;
  open = false;
  emit();
  const target = returnFocus;
  returnFocus = null;
  if (restoreFocus && target && target.isConnected) {
    window.requestAnimationFrame(() => {
      if (target.isConnected) target.focus({ preventScroll: true });
    });
  }
}

export function toggleSearch(): void {
  if (open) closeSearch();
  else openSearch();
}

export function isSearchOpen(): boolean {
  return open;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useSearchOpen(): boolean {
  return useSyncExternalStore(subscribe, isSearchOpen, () => false);
}
