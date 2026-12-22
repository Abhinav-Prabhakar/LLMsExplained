import { describe, expect, it } from "vitest";
import { bookHash, buildCourseHash, gpt2Hash, lessonHash, parseRoute } from "./route";

describe("parseRoute", () => {
  it("opens the library on an empty, root, or home hash", () => {
    expect(parseRoute("")).toEqual({ kind: "home" });
    expect(parseRoute("#")).toEqual({ kind: "home" });
    expect(parseRoute("#/")).toEqual({ kind: "home" });
    expect(parseRoute("#home")).toEqual({ kind: "home" });
    expect(parseRoute("#library")).toEqual({ kind: "home" });
  });

  it("opens the attention lesson at chapter 0 by default", () => {
    expect(parseRoute("#attention")).toEqual({ kind: "lesson", chapter: 0 });
    expect(parseRoute("#/attention")).toEqual({ kind: "lesson", chapter: 0 });
    expect(parseRoute("#attention/4")).toEqual({ kind: "lesson", chapter: 4 });
    expect(parseRoute("#/attention/7")).toEqual({ kind: "lesson", chapter: 7 });
  });

  it("keeps legacy numeric chapter hashes working", () => {
    expect(parseRoute("#0")).toEqual({ kind: "lesson", chapter: 0 });
    expect(parseRoute("#5")).toEqual({ kind: "lesson", chapter: 5 });
    expect(parseRoute("#9")).toEqual({ kind: "home" });
  });

  it("falls back to the library for unknown hashes or out-of-range chapters", () => {
    expect(parseRoute("#nope")).toEqual({ kind: "home" });
    expect(parseRoute("#attention/12")).toEqual({ kind: "lesson", chapter: 0 });
    expect(parseRoute("#attention/-1")).toEqual({ kind: "home" });
  });

  it("opens the GPT-2 course at lesson 1 chapter 0 by default", () => {
    expect(parseRoute("#gpt2")).toEqual({ kind: "gpt2", lesson: 1, chapter: 0 });
    expect(parseRoute("#/gpt2")).toEqual({ kind: "gpt2", lesson: 1, chapter: 0 });
    expect(parseRoute("#gpt2/3")).toEqual({ kind: "gpt2", lesson: 3, chapter: 0 });
    expect(parseRoute("#gpt2/6/3")).toEqual({ kind: "gpt2", lesson: 6, chapter: 3 });
    expect(parseRoute("#GPT2/2/1")).toEqual({ kind: "gpt2", lesson: 2, chapter: 1 });
  });

  it("recovers politely from out-of-range GPT-2 lesson or chapter numbers", () => {
    expect(parseRoute("#gpt2/0")).toEqual({ kind: "gpt2", lesson: 1, chapter: 0 });
    expect(parseRoute("#gpt2/9/2")).toEqual({ kind: "gpt2", lesson: 1, chapter: 0 });
    expect(parseRoute("#gpt2/4/99")).toEqual({ kind: "gpt2", lesson: 4, chapter: 0 });
    expect(parseRoute("#gpt2/2/-1")).toEqual({ kind: "home" });
  });
});

describe("lessonHash", () => {
  it("builds canonical chapter hashes and clamps out-of-range numbers", () => {
    expect(lessonHash(0)).toBe("#attention/0");
    expect(lessonHash(7)).toBe("#attention/7");
    expect(lessonHash(-3)).toBe("#attention/0");
    expect(lessonHash(99)).toBe("#attention/7");
  });
});

describe("gpt2Hash", () => {
  it("builds canonical GPT-2 hashes and clamps both numbers", () => {
    expect(gpt2Hash(1, 0)).toBe("#gpt2/1/0");
    expect(gpt2Hash(6, 3)).toBe("#gpt2/6/3");
    expect(gpt2Hash(0, -2)).toBe("#gpt2/1/0");
    expect(gpt2Hash(99, 99)).toBe("#gpt2/6/3");
  });
});

describe("Building LLM Courses 02–06", () => {
  it("parses llama3, bert, mixtral, qwen and gemma routes with the same defaults as GPT-2", () => {
    for (const kind of ["llama3", "bert", "mixtral", "qwen", "gemma"] as const) {
      expect(parseRoute(`#${kind}`)).toEqual({ kind, lesson: 1, chapter: 0 });
      expect(parseRoute(`#/${kind}`)).toEqual({ kind, lesson: 1, chapter: 0 });
      expect(parseRoute(`#${kind}/4`)).toEqual({ kind, lesson: 4, chapter: 0 });
      expect(parseRoute(`#${kind}/6/3`)).toEqual({ kind, lesson: 6, chapter: 3 });
      expect(parseRoute(`#${kind.toUpperCase()}/2/1`)).toEqual({ kind, lesson: 2, chapter: 1 });
    }
  });

  it("recovers politely from out-of-range lesson or chapter numbers", () => {
    for (const kind of ["llama3", "bert", "mixtral", "qwen", "gemma"] as const) {
      expect(parseRoute(`#${kind}/0`)).toEqual({ kind, lesson: 1, chapter: 0 });
      expect(parseRoute(`#${kind}/9/2`)).toEqual({ kind, lesson: 1, chapter: 0 });
      expect(parseRoute(`#${kind}/4/99`)).toEqual({ kind, lesson: 4, chapter: 0 });
      expect(parseRoute(`#${kind}/2/-1`)).toEqual({ kind: "home" });
    }
  });

  it("builds canonical hashes for every course and clamps both numbers", () => {
    expect(buildCourseHash("gpt2", 1, 0)).toBe("#gpt2/1/0");
    expect(buildCourseHash("llama3", 6, 3)).toBe("#llama3/6/3");
    expect(buildCourseHash("bert", 0, -2)).toBe("#bert/1/0");
    expect(buildCourseHash("mixtral", 99, 99)).toBe("#mixtral/6/3");
    expect(buildCourseHash("qwen", 1, 0)).toBe("#qwen/1/0");
    expect(buildCourseHash("gemma", 6, 3)).toBe("#gemma/6/3");
    expect(buildCourseHash("qwen", 0, -2)).toBe("#qwen/1/0");
    expect(gpt2Hash(2, 1)).toBe("#gpt2/2/1");
  });
});

describe("Field Notes books 02–07", () => {
  it("opens each book at chapter 0 by default and parses chapters 0–7", () => {
    for (const id of ["embeddings", "block", "training", "sampling", "alignment", "capstone"] as const) {
      expect(parseRoute(`#${id}`)).toEqual({ kind: "book", book: id, chapter: 0 });
      expect(parseRoute(`#/${id}`)).toEqual({ kind: "book", book: id, chapter: 0 });
      expect(parseRoute(`#${id}/0`)).toEqual({ kind: "book", book: id, chapter: 0 });
      expect(parseRoute(`#${id}/7`)).toEqual({ kind: "book", book: id, chapter: 7 });
      expect(parseRoute(`#${id}/99`)).toEqual({ kind: "book", book: id, chapter: 0 });
    }
  });

  it("keeps Book 01 and unknown legacy hashes untouched", () => {
    expect(parseRoute("#attention/5")).toEqual({ kind: "lesson", chapter: 5 });
    expect(parseRoute("#0")).toEqual({ kind: "lesson", chapter: 0 });
    expect(parseRoute("#nope/2")).toEqual({ kind: "home" });
    expect(parseRoute("#embeddings/x")).toEqual({ kind: "home" });
  });

  it("builds and clamps book hashes", () => {
    expect(bookHash("embeddings", 3)).toBe("#embeddings/3");
    expect(bookHash("capstone", 7)).toBe("#capstone/7");
    expect(bookHash("capstone", -4)).toBe("#capstone/0");
    expect(bookHash("block", 42)).toBe("#block/7");
  });
});
