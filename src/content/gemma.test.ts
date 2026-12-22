import { describe, expect, it } from "vitest";
import { GEMMA_COURSE, GEMMA_LESSONS, getGemmaChapter, getGemmaLesson } from "./gemma";
import { buildCourseHash, parseRoute } from "../lib/route";

describe("Gemma course catalogue", () => {
  it("has 6 lessons × 4 chapters with contiguous numbering", () => {
    expect(GEMMA_COURSE.lessons).toBe(6);
    expect(GEMMA_COURSE.chaptersPerLesson).toBe(4);
    expect(GEMMA_COURSE.chapters).toBe(24);
    expect(GEMMA_LESSONS.map((l) => l.num)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const lesson of GEMMA_LESSONS) {
      expect(lesson.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3]);
      for (const ch of lesson.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(10);
        expect(ch.intro.length).toBeLessThanOrEqual(115);
        expect(ch.title.length).toBeGreaterThan(4);
        expect(ch.intro.length).toBeGreaterThan(10);
        expect(parseRoute(buildCourseHash("gemma", lesson.num, ch.num))).toEqual({
          kind: "gemma",
          lesson: lesson.num,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first lesson/chapter for out-of-range lookups", () => {
    expect(getGemmaLesson(99).num).toBe(1);
    expect(getGemmaChapter(3, 99).num).toBe(0);
    expect(getGemmaChapter(6, 3).tab).toBe("One page");
  });
});
