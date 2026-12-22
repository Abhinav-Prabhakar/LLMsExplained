import { describe, expect, it } from "vitest";
import { MIXTRAL_COURSE, MIXTRAL_LESSONS, getMixtralChapter, getMixtralLesson } from "./mixtral";
import { buildCourseHash, parseRoute } from "../lib/route";

describe("Mixtral course catalogue", () => {
  it("has 6 lessons × 4 chapters with contiguous numbering", () => {
    expect(MIXTRAL_COURSE.lessons).toBe(6);
    expect(MIXTRAL_COURSE.chaptersPerLesson).toBe(4);
    expect(MIXTRAL_COURSE.chapters).toBe(24);
    expect(MIXTRAL_LESSONS.map((l) => l.num)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const lesson of MIXTRAL_LESSONS) {
      expect(lesson.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3]);
      for (const ch of lesson.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(11);
        expect(ch.title.length).toBeGreaterThan(4);
        expect(ch.intro.length).toBeGreaterThan(10);
        expect(parseRoute(buildCourseHash("mixtral", lesson.num, ch.num))).toEqual({
          kind: "mixtral",
          lesson: lesson.num,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first lesson/chapter for out-of-range lookups", () => {
    expect(getMixtralLesson(99).num).toBe(1);
    expect(getMixtralChapter(3, 99).num).toBe(0);
    expect(getMixtralChapter(6, 3).tab).toBe("One page");
  });
});
