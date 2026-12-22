// Reading history for every Field Notes and Building LLM chapter.
//
// Progress is a tiny JSON record in localStorage:
//   { visited: { "#gpt2/1/0": 1760000000000, ... }, last: "#gpt2/1/0", updatedAt: ... }
//
// The pure helpers and the store factory are storage-agnostic so they can be
// unit-tested without a browser. `progressStore` is the singleton used by the
// app; it survives private-mode / disabled-storage failures by falling back to
// memory.

import { useSyncExternalStore } from "react";

export const PROGRESS_KEY = "fieldnotes.progress.v1";

export interface ProgressState {
  /** Canonical route hash -> epoch ms when the chapter was first visited. */
  visited: Record<string, number>;
  /** Canonical route hash of the most recently read chapter, or null. */
  last: string | null;
  /** Epoch ms of the latest change. */
  updatedAt: number;
}

export interface ProgressStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export const EMPTY_PROGRESS: ProgressState = {
  visited: {},
  last: null,
  updatedAt: 0,
};

/** A chapter hash we are willing to remember: `#series/...`, never `#home`. */
export function isTrackableHash(hash: string): boolean {
  const h = hash.trim();
  if (!h.startsWith("#")) return false;
  if (h === "#" || h === "#home" || h === "#library") return false;
  return h.length > 1;
}

export function normalizeProgress(raw: unknown): ProgressState {
  if (!raw || typeof raw !== "object") return EMPTY_PROGRESS;
  const value = raw as Partial<ProgressState>;
  const visited: Record<string, number> = {};
  if (value.visited && typeof value.visited === "object") {
    for (const [hash, at] of Object.entries(value.visited)) {
      if (!isTrackableHash(hash)) continue;
      visited[hash] = typeof at === "number" && Number.isFinite(at) ? at : 0;
    }
  }
  const last =
    typeof value.last === "string" && isTrackableHash(value.last) ? value.last : null;
  const updatedAt =
    typeof value.updatedAt === "number" && Number.isFinite(value.updatedAt)
      ? value.updatedAt
      : 0;
  return { visited, last, updatedAt };
}

export function readProgress(storage: ProgressStorage | null): ProgressState {
  if (!storage) return EMPTY_PROGRESS;
  try {
    const raw = storage.getItem(PROGRESS_KEY);
    if (!raw) return EMPTY_PROGRESS;
    return normalizeProgress(JSON.parse(raw) as unknown);
  } catch {
    return EMPTY_PROGRESS;
  }
}

export function writeProgress(
  storage: ProgressStorage | null,
  state: ProgressState
): void {
  if (!storage) return;
  try {
    if (Object.keys(state.visited).length === 0 && state.last === null) {
      storage.removeItem(PROGRESS_KEY);
    } else {
      storage.setItem(PROGRESS_KEY, JSON.stringify(state));
    }
  } catch {
    // Storage can be full or blocked (private mode); the in-memory state still works.
  }
}

/**
 * Record a chapter visit. Returns the same object when nothing changed,
 * so callers can skip notifying subscribers.
 */
export function visitChapter(
  state: ProgressState,
  hash: string,
  now: number = Date.now()
): ProgressState {
  if (!isTrackableHash(hash)) return state;
  const alreadyLast = state.last === hash;
  const alreadySeen = Object.prototype.hasOwnProperty.call(state.visited, hash);
  if (alreadyLast && alreadySeen) return state;
  return {
    visited: alreadySeen ? state.visited : { ...state.visited, [hash]: now },
    last: hash,
    updatedAt: now,
  };
}

export function hasVisited(state: ProgressState, hash: string): boolean {
  return Object.prototype.hasOwnProperty.call(state.visited, hash);
}

export function countVisited(state: ProgressState, hashes: readonly string[]): number {
  let n = 0;
  for (const hash of hashes) if (hasVisited(state, hash)) n += 1;
  return n;
}

export interface LessonProgress {
  num: number;
  /** How many chapters in this lesson have been opened. */
  visited: number;
  total: number;
  /** True once every chapter in the lesson has been opened. */
  done: boolean;
}

export function lessonProgress(
  state: ProgressState,
  lessonNum: number,
  chapterHashes: readonly string[]
): LessonProgress {
  const visited = countVisited(state, chapterHashes);
  return {
    num: lessonNum,
    visited,
    total: chapterHashes.length,
    done: chapterHashes.length > 0 && visited === chapterHashes.length,
  };
}

/** All chapter hashes for a six-lesson, four-chapter course. */
export function courseHashes(
  hashOf: (lesson: number, chapter: number) => string,
  lessons = 6,
  chapters = 4
): string[] {
  const out: string[] = [];
  for (let l = 1; l <= lessons; l += 1) {
    for (let c = 0; c < chapters; c += 1) out.push(hashOf(l, c));
  }
  return out;
}

export interface ProgressStore {
  get(): ProgressState;
  subscribe(listener: () => void): () => void;
  mark(hash: string, now?: number): void;
  clear(): void;
  /** Re-read localStorage (e.g. after another tab changed it). */
  reload(): void;
}

export function createProgressStore(storage: ProgressStorage | null): ProgressStore {
  let state = readProgress(storage);
  const listeners = new Set<() => void>();
  const emit = () => {
    for (const listener of listeners) listener();
  };
  const commit = (next: ProgressState) => {
    if (next === state) return;
    state = next;
    writeProgress(storage, state);
    emit();
  };
  return {
    get: () => state,
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    mark(hash, now = Date.now()) {
      commit(visitChapter(state, hash, now));
    },
    clear() {
      commit(EMPTY_PROGRESS);
    },
    reload() {
      const next = readProgress(storage);
      if (next.updatedAt === state.updatedAt && next.last === state.last) return;
      state = next;
      emit();
    },
  };
}

function browserStorage(): ProgressStorage | null {
  try {
    if (typeof window === "undefined") return null;
    return window.localStorage;
  } catch {
    return null;
  }
}

export const progressStore = createProgressStore(browserStorage());

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === PROGRESS_KEY || event.key === null) progressStore.reload();
  });
}

/** Subscribe a component to reading progress. */
export function useProgress(): ProgressState {
  return useSyncExternalStore(progressStore.subscribe, progressStore.get, progressStore.get);
}
