import { describe, expect, it } from "vitest";
import {
  PROGRESS_KEY,
  countVisited,
  courseHashes,
  createProgressStore,
  EMPTY_PROGRESS,
  hasVisited,
  lessonProgress,
  normalizeProgress,
  readProgress,
  visitChapter,
  writeProgress,
  type ProgressStorage,
} from "./progress";

function memoryStorage(initial: Record<string, string> = {}): ProgressStorage & {
  data: Record<string, string>;
} {
  const data = { ...initial };
  return {
    data,
    getItem: (key) => (key in data ? data[key] : null),
    setItem: (key, value) => {
      data[key] = value;
    },
    removeItem: (key) => {
      delete data[key];
    },
  };
}

describe("progress helpers", () => {
  it("records the first visit and ignores home hashes", () => {
    const first = visitChapter(EMPTY_PROGRESS, "#llama3/1/0", 100);
    expect(first.last).toBe("#llama3/1/0");
    expect(first.visited["#llama3/1/0"]).toBe(100);
    expect(visitChapter(first, "#home", 200)).toBe(first);
    expect(visitChapter(first, "#library", 200)).toBe(first);
    expect(visitChapter(first, "", 200)).toBe(first);
  });

  it("keeps the first-visit timestamp, moves last, and returns the same state on repeats", () => {
    const first = visitChapter(EMPTY_PROGRESS, "#gpt2/1/0", 100);
    const second = visitChapter(first, "#gpt2/1/1", 200);
    expect(second.visited["#gpt2/1/0"]).toBe(100);
    expect(second.visited["#gpt2/1/1"]).toBe(200);
    expect(second.last).toBe("#gpt2/1/1");
    const back = visitChapter(second, "#gpt2/1/0", 300);
    expect(back.last).toBe("#gpt2/1/0");
    expect(back.visited["#gpt2/1/0"]).toBe(100);
    expect(visitChapter(back, "#gpt2/1/0", 400)).toBe(back);
  });

  it("sanitises malformed stored data", () => {
    expect(normalizeProgress(null)).toEqual(EMPTY_PROGRESS);
    expect(normalizeProgress({ visited: "nope", last: "#home" })).toEqual({
      visited: {},
      last: null,
      updatedAt: 0,
    });
    expect(
      normalizeProgress({
        visited: { "#bert/1/0": 42, "#home": 99, "bad": 3 },
        last: "#bert/1/0",
        updatedAt: 50,
      })
    ).toEqual({
      visited: { "#bert/1/0": 42 },
      last: "#bert/1/0",
      updatedAt: 50,
    });
  });

  it("round-trips through storage and tolerates broken JSON", () => {
    const storage = memoryStorage();
    const state = visitChapter(EMPTY_PROGRESS, "#mixtral/2/3", 1234);
    writeProgress(storage, state);
    expect(readProgress(storage)).toEqual(state);
    expect(JSON.parse(storage.data[PROGRESS_KEY]).last).toBe("#mixtral/2/3");
    writeProgress(storage, EMPTY_PROGRESS);
    expect(storage.data[PROGRESS_KEY]).toBeUndefined();

    const broken = memoryStorage({ [PROGRESS_KEY]: "{not json" });
    expect(readProgress(broken)).toEqual(EMPTY_PROGRESS);
    expect(readProgress(null)).toEqual(EMPTY_PROGRESS);
  });

  it("counts visited chapters and completed lessons", () => {
    const hashOf = (l: number, c: number) => `#llama3/${l}/${c}`;
    const all = courseHashes(hashOf);
    expect(all).toHaveLength(24);
    let state = EMPTY_PROGRESS;
    for (let c = 0; c < 4; c += 1) state = visitChapter(state, hashOf(2, c), c + 1);
    state = visitChapter(state, hashOf(3, 0), 10);
    expect(countVisited(state, all)).toBe(5);
    expect(hasVisited(state, hashOf(2, 0))).toBe(true);
    expect(lessonProgress(state, 1, [0, 1, 2, 3].map((c) => hashOf(1, c))).done).toBe(false);
    const done = lessonProgress(state, 2, [0, 1, 2, 3].map((c) => hashOf(2, c)));
    expect(done).toEqual({ num: 2, visited: 4, total: 4, done: true });
    expect(lessonProgress(state, 3, [0, 1, 2, 3].map((c) => hashOf(3, c))).done).toBe(false);
  });

  it("store notifies subscribers, clears, and reloads across tabs", () => {
    const storage = memoryStorage();
    const store = createProgressStore(storage);
    let calls = 0;
    const unsubscribe = store.subscribe(() => {
      calls += 1;
    });
    store.mark("#bert/1/0", 10);
    store.mark("#bert/1/0", 20); // repeat: no notification
    expect(calls).toBe(1);
    expect(store.get().last).toBe("#bert/1/0");
    storage.setItem(
      PROGRESS_KEY,
      JSON.stringify({ visited: { "#bert/2/0": 99 }, last: "#bert/2/0", updatedAt: 99 })
    );
    store.reload();
    expect(calls).toBe(2);
    expect(store.get().last).toBe("#bert/2/0");
    store.clear();
    expect(store.get()).toEqual(EMPTY_PROGRESS);
    expect(storage.data[PROGRESS_KEY]).toBeUndefined();
    unsubscribe();
  });
});
