import { describe, expect, it } from "vitest";
import { buildCourseHash, parseRoute } from "../lib/route";
import { BERT_COURSE, BERT_LESSONS } from "./bert";
import { BUILD_COURSES, BUILD_SERIES } from "./buildCourses";
import { GPT2_COURSE, GPT2_LESSONS } from "./gpt2";
import { LLAMA3_COURSE, LLAMA3_LESSONS } from "./llama3";
import { MIXTRAL_COURSE, MIXTRAL_LESSONS } from "./mixtral";
import { QWEN_COURSE, QWEN_LESSONS } from "./qwen";
import { GEMMA_COURSE, GEMMA_LESSONS } from "./gemma";

const SOURCES = [
  { meta: GPT2_COURSE, lessons: GPT2_LESSONS },
  { meta: LLAMA3_COURSE, lessons: LLAMA3_LESSONS },
  { meta: BERT_COURSE, lessons: BERT_LESSONS },
  { meta: MIXTRAL_COURSE, lessons: MIXTRAL_LESSONS },
  { meta: QWEN_COURSE, lessons: QWEN_LESSONS },
  { meta: GEMMA_COURSE, lessons: GEMMA_LESSONS },
];

describe("Building LLM boxed set catalogue", () => {
  it("has six volumes in series order, each visually distinct", () => {
    expect(BUILD_COURSES.map((course) => course.id)).toEqual([
      "gpt2", "llama3", "bert", "mixtral", "qwen", "gemma",
    ]);
    expect(BUILD_COURSES.map((course) => course.no)).toEqual(["01", "02", "03", "04", "05", "06"]);
    expect(BUILD_COURSES.map((course) => course.status)).toEqual([
      "live", "live", "live", "live", "live", "live",
    ]);
    expect(BUILD_COURSES.every((course) => course.stamp.length > 0)).toBe(true);
    expect(new Set(BUILD_COURSES.map((course) => course.title)).size).toBe(6);
    expect(new Set(BUILD_COURSES.map((course) => course.vignette)).size).toBe(6);
    expect(new Set(BUILD_COURSES.map((course) => course.cloth)).size).toBe(6);
    expect(new Set(BUILD_COURSES.map((course) => course.clothDark)).size).toBe(6);
    expect(new Set(BUILD_COURSES.map((course) => course.ribbon)).size).toBe(6);
  });

  it("keeps titles, blurbs, hrefs, counts and lesson links in sync with each course", () => {
    BUILD_COURSES.forEach((course, i) => {
      const { meta, lessons } = SOURCES[i];
      expect(course.title).toBe(meta.title);
      expect(course.no).toBe(meta.seriesNo);
      expect(course.blurb).toBe(meta.blurb);
      expect(course.href).toBe(meta.href);
      expect(course.href).toBe(`#${course.id}/1/0`);
      expect(parseRoute(course.href)).toEqual({ kind: course.id, lesson: 1, chapter: 0 });
      expect(course.meta).toBe(`${meta.lessons} lessons · ${meta.chapters} chapters · Python + NumPy`);
      expect(course.cover.model.length).toBeGreaterThan(0);
      expect(course.lessons).toHaveLength(6);
      expect(course.lessons.map((lesson) => lesson.num)).toEqual([1, 2, 3, 4, 5, 6]);

      course.lessons.forEach((lesson, index) => {
        expect(lesson.tab).toBe(lessons[index].tab);
        expect(lesson.title).toBe(lessons[index].title);
        const hash = `#${course.id}/${lesson.num}/0`;
        expect(hash).toBe(buildCourseHash(course.id, lesson.num, 0));
        expect(parseRoute(hash)).toEqual({ kind: course.id, lesson: lesson.num, chapter: 0 });
      });
    });
  });

  it("keeps the series tagline current", () => {
    expect(BUILD_SERIES.tagline).not.toMatch(/first build/i);
    expect(BUILD_SERIES.tagline).toMatch(/six/i);
  });
});
