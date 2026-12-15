import { describe, expect, it } from "vitest";
import { lessonHash, parseRoute } from "./route";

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
});

describe("lessonHash", () => {
  it("builds canonical chapter hashes and clamps out-of-range numbers", () => {
    expect(lessonHash(0)).toBe("#attention/0");
    expect(lessonHash(7)).toBe("#attention/7");
    expect(lessonHash(-3)).toBe("#attention/0");
    expect(lessonHash(99)).toBe("#attention/7");
  });
});
