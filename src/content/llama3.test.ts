import { describe, expect, it } from "vitest";
import { LLAMA3_COURSE, LLAMA3_LESSONS, getLlama3Chapter, getLlama3Lesson } from "./llama3";
import { buildCourseHash, parseRoute } from "../lib/route";

describe("Llama 3 course catalogue", () => {
  it("has 6 lessons × 4 chapters with contiguous numbering", () => {
    expect(LLAMA3_COURSE.lessons).toBe(6);
    expect(LLAMA3_COURSE.chaptersPerLesson).toBe(4);
    expect(LLAMA3_COURSE.chapters).toBe(24);
    expect(LLAMA3_LESSONS.map((l) => l.num)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const lesson of LLAMA3_LESSONS) {
      expect(lesson.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3]);
      for (const ch of lesson.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(11);
        expect(ch.title.length).toBeGreaterThan(4);
        expect(ch.intro.length).toBeGreaterThan(10);
        expect(parseRoute(buildCourseHash("llama3", lesson.num, ch.num))).toEqual({
          kind: "llama3",
          lesson: lesson.num,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first lesson/chapter for out-of-range lookups", () => {
    expect(getLlama3Lesson(99).num).toBe(1);
    expect(getLlama3Chapter(3, 99).num).toBe(0);
    expect(getLlama3Chapter(6, 3).tab).toBe("One page");
  });
});
