import { describe, expect, it } from "vitest";
import { BERT_COURSE, BERT_LESSONS, getBertChapter, getBertLesson } from "./bert";
import { buildCourseHash, parseRoute } from "../lib/route";

describe("BERT course catalogue", () => {
  it("has 6 lessons × 4 chapters with contiguous numbering", () => {
    expect(BERT_COURSE.lessons).toBe(6);
    expect(BERT_COURSE.chaptersPerLesson).toBe(4);
    expect(BERT_COURSE.chapters).toBe(24);
    expect(BERT_LESSONS.map((l) => l.num)).toEqual([1, 2, 3, 4, 5, 6]);
    for (const lesson of BERT_LESSONS) {
      expect(lesson.chapters.map((c) => c.num)).toEqual([0, 1, 2, 3]);
      for (const ch of lesson.chapters) {
        expect(ch.tab.length).toBeGreaterThan(0);
        expect(ch.tab.length).toBeLessThanOrEqual(11);
        expect(ch.title.length).toBeGreaterThan(4);
        expect(ch.intro.length).toBeGreaterThan(10);
        expect(parseRoute(buildCourseHash("bert", lesson.num, ch.num))).toEqual({
          kind: "bert",
          lesson: lesson.num,
          chapter: ch.num,
        });
      }
    }
  });

  it("falls back to the first lesson/chapter for out-of-range lookups", () => {
    expect(getBertLesson(99).num).toBe(1);
    expect(getBertChapter(3, 99).num).toBe(0);
    expect(getBertChapter(6, 3).tab).toBe("One page");
  });
});
