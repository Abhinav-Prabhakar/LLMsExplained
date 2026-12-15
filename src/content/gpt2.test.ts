import { describe, expect, it } from "vitest";
import { GPT2_COURSE, GPT2_LESSONS, getGpt2Chapter, getGpt2Lesson } from "./gpt2";
import { gpt2Hash, parseRoute } from "../lib/route";

describe("GPT-2 course catalogue", () => {
  it("has 6 lessons × 4 chapters with contiguous numbering", () => {
    expect(GPT2_COURSE.lessons).toBe(6);
    expect(GPT2_COURSE.chaptersPerLesson).toBe(4);
    expect(GPT2_COURSE.chapters).toBe(24);
    expect(GPT2_LESSONS.map((l) => l.num)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const lesson of GPT2_LESSONS) {
      expect(lesson.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3]);
      for (const ch of lesson.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(11);
        expect(ch.title.length).toBeGreaterThan(4);
        expect(ch.intro.length).toBeGreaterThan(10);
      }
      // Every chapter tab can round-trip through the router.
      for (const ch of lesson.chapters) {
        expect(parseRoute(gpt2Hash(lesson.num, ch.num))).toEqual({
          kind: "gpt2",
          lesson: lesson.num,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first lesson/chapter for out-of-range lookups", () => {
    expect(getGpt2Lesson(99).num).toBe(1);
    expect(getGpt2Chapter(3, 99).num).toBe(0);
    expect(getGpt2Chapter(6, 3).tab).toBe("One page");
  });
});
