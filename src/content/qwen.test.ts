import { describe, expect, it } from "vitest";
import { QWEN_COURSE, QWEN_LESSONS, getQwenChapter, getQwenLesson } from "./qwen";
import { buildCourseHash, parseRoute } from "../lib/route";

describe("Qwen course catalogue", () => {
  it("has 6 lessons × 4 chapters with contiguous numbering", () => {
    expect(QWEN_COURSE.lessons).toBe(6);
    expect(QWEN_COURSE.chaptersPerLesson).toBe(4);
    expect(QWEN_COURSE.chapters).toBe(24);
    expect(QWEN_LESSONS.map((l) => l.num)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const lesson of QWEN_LESSONS) {
      expect(lesson.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3]);
      for (const ch of lesson.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(10);
        expect(ch.intro.length).toBeLessThanOrEqual(115);
        expect(ch.title.length).toBeGreaterThan(4);
        expect(ch.intro.length).toBeGreaterThan(10);
        expect(parseRoute(buildCourseHash("qwen", lesson.num, ch.num))).toEqual({
          kind: "qwen",
          lesson: lesson.num,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first lesson/chapter for out-of-range lookups", () => {
    expect(getQwenLesson(99).num).toBe(1);
    expect(getQwenChapter(3, 99).num).toBe(0);
    expect(getQwenChapter(6, 3).tab).toBe("One page");
  });
});
