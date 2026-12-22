import { describe, expect, it } from "vitest";
import {
  SEARCH_INDEX,
  featuredEntries,
  findEntry,
  foldText,
  searchEntries,
} from "./searchIndex";

describe("search index", () => {
  it("indexes every chapter in the library with unique ids and hashes", () => {
    expect(SEARCH_INDEX).toHaveLength(8 + 6 * 8 + 6 * 24);
    expect(new Set(SEARCH_INDEX.map((e) => e.id)).size).toBe(SEARCH_INDEX.length);
    expect(new Set(SEARCH_INDEX.map((e) => e.hash)).size).toBe(SEARCH_INDEX.length);
    for (const entry of SEARCH_INDEX) {
      expect(entry.tab.length).toBeGreaterThan(0);
      expect(entry.title.length).toBeGreaterThan(0);
      expect(entry.haystack.length).toBeGreaterThan(0);
    }
  });

  it("folds case, accents and punctuation", () => {
    expect(foldText("  Re-building Llama 3 — RoPE! ")).toBe("re building llama 3 rope");
  });

  it("finds a course chapter by lesson concept, model and tab", () => {
    expect(searchEntries("rope")[0]?.hash).toMatch(/^#llama3\/2\/2$/);
    expect(searchEntries("mixtral").every((e) => e.hash.startsWith("#mixtral/"))).toBe(true);
    expect(searchEntries("mixtral").length).toBe(12);
    expect(searchEntries("bert")).toHaveLength(12);
    expect(searchEntries("fill blank")[0]?.hash).toBe("#bert/1/0");
    expect(searchEntries("wordpiece")[0]?.hash).toBe("#bert/1/1");
    expect(searchEntries("padding mask").some((e) => e.hash.startsWith("#bert/2/"))).toBe(true);
    expect(searchEntries("query zzzzz")).toEqual([]);
    expect(searchEntries("query key").length).toBeGreaterThan(0);
  });

  it("requires every query token and ranks title/tab matches higher", () => {
    const qwen = searchEntries("tie back");
    expect(qwen[0]?.hash).toBe("#bert/5/1");
    const results = searchEntries("mask");
    expect(results.some((e) => e.hash.startsWith("#bert/2/"))).toBe(true);
    expect(searchEntries("zzzzz")).toEqual([]);
  });

  it("returns featured starting points for an empty query and respects limit", () => {
    expect(featuredEntries(20).map((e) => e.hash)).toEqual([
      "#attention/0",
      "#embeddings/0",
      "#block/0",
      "#training/0",
      "#sampling/0",
      "#alignment/0",
      "#capstone/0",
      "#gpt2/1/0",
      "#llama3/1/0",
      "#bert/1/0",
      "#mixtral/1/0",
      "#qwen/1/0",
      "#gemma/1/0",
    ]);
    expect(featuredEntries()).toHaveLength(10);
    expect(featuredEntries(20)).toHaveLength(13);
    expect(searchEntries("")).toHaveLength(12);
    expect(searchEntries("", { limit: 20 })).toHaveLength(13);
    expect(searchEntries("", { limit: 3 })).toHaveLength(3);
    expect(searchEntries("rope", { limit: 2 })).toHaveLength(2);
  });

  it("looks up entries by hash", () => {
    expect(findEntry("#llama3/6/3")?.tab).toBe("One page");
    expect(findEntry("#mixtral/1/0")?.series).toBe("Building LLM");
    expect(findEntry("#gpt2/1/0")?.group).toBe("Course 01 · Re-building GPT-2 from scratch");
    expect(findEntry("#qwen/1/0")?.series).toBe("Building LLM");
    expect(findEntry("#gemma/1/0")?.group).toBe("Course 06 · Re-building Gemma 2");
    expect(findEntry("#nope")).toBeUndefined();
  });
});
