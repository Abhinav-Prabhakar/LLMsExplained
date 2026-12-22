// The Building LLM series catalogue: six boxed-set volumes that replicate
// popular models from scratch. Each entry pulls its title, blurb, counts, href
// and lesson index from the course metadata so the workshop shelf can never
// drift from the courses themselves.

import { GPT2_COURSE, GPT2_LESSONS } from "./gpt2";
import { LLAMA3_COURSE, LLAMA3_LESSONS } from "./llama3";
import { BERT_COURSE, BERT_LESSONS } from "./bert";
import { MIXTRAL_COURSE, MIXTRAL_LESSONS } from "./mixtral";
import { QWEN_COURSE, QWEN_LESSONS } from "./qwen";
import { GEMMA_COURSE, GEMMA_LESSONS } from "./gemma";

export type BuildVignetteKind = "gpt2" | "llama3" | "bert" | "mixture" | "qwen" | "gemma";

export type BuildCourseStatus = "live" | "upcoming";

export type BuildCourseId = "gpt2" | "llama3" | "bert" | "mixtral" | "qwen" | "gemma";

export interface BuildLesson {
  /** 1-based, matching the route. */
  num: number;
  /** Short lesson label for the ruled index. */
  tab: string;
  /** Full lesson title for the accessible label. */
  title: string;
}

export interface BuildCourse {
  id: BuildCourseId;
  /** Two-digit course number inside the Building LLM series, e.g. "01". */
  no: string;
  title: string;
  /** Cover lockup: "Re-building" / model name / tail ("from scratch"). */
  cover: { lead: string; model: string; tail?: string };
  /** One short line: accurate, concrete, hand-written length. */
  blurb: string;
  status: BuildCourseStatus;
  /** Stamp copy; the stage is always readable text, never colour-only. */
  stamp: string;
  /** Book cloth: base and shade. */
  cloth: string;
  clothDark: string;
  /** Bookmark ribbon colour. */
  ribbon: string;
  vignette: BuildVignetteKind;
  /** Course facts: lessons, chapters, stack. */
  meta: string;
  /** Hash target for the course's first lesson, first chapter. */
  href: string;
  /** Six lessons in order; each links to #<id>/<lesson>/0. */
  lessons: BuildLesson[];
}

type CourseSource = {
  lessons: number;
  chapters: number;
};

function metaOf(course: CourseSource): string {
  return `${course.lessons} lessons · ${course.chapters} chapters · Python + NumPy`;
}

function lessonsOf(lessons: readonly BuildLesson[]): BuildLesson[] {
  return lessons.map(({ num, tab, title }) => ({ num, tab, title }));
}

export const BUILD_SERIES = {
  id: "build",
  title: "Building LLM",
  tagline: "Six models re-built from scratch. Six lessons each, Python + NumPy.",
} as const;

export const BUILD_COURSES: BuildCourse[] = [
  {
    id: GPT2_COURSE.id,
    no: GPT2_COURSE.seriesNo,
    title: GPT2_COURSE.title,
    cover: { lead: "Re-building", model: "GPT-2", tail: "from scratch" },
    blurb: GPT2_COURSE.blurb,
    status: "live",
    stamp: "live",
    cloth: "#2B5F5A",
    clothDark: "#1A4541",
    ribbon: "#F0C53C",
    vignette: "gpt2",
    meta: metaOf(GPT2_COURSE),
    href: GPT2_COURSE.href,
    lessons: lessonsOf(GPT2_LESSONS),
  },
  {
    id: LLAMA3_COURSE.id,
    no: LLAMA3_COURSE.seriesNo,
    title: LLAMA3_COURSE.title,
    cover: { lead: "Re-building", model: "Llama 3", tail: "from scratch" },
    blurb: LLAMA3_COURSE.blurb,
    status: "live",
    stamp: "live",
    cloth: "#3E4B86",
    clothDark: "#2B3564",
    ribbon: "#F2E6C8",
    vignette: "llama3",
    meta: metaOf(LLAMA3_COURSE),
    href: LLAMA3_COURSE.href,
    lessons: lessonsOf(LLAMA3_LESSONS),
  },
  {
    id: BERT_COURSE.id,
    no: BERT_COURSE.seriesNo,
    title: BERT_COURSE.title,
    cover: { lead: "Re-building", model: "BERT", tail: "from scratch" },
    blurb: BERT_COURSE.blurb,
    status: "live",
    stamp: "live",
    cloth: "#7A5236",
    clothDark: "#573922",
    ribbon: "#BFE3C6",
    vignette: "bert",
    meta: metaOf(BERT_COURSE),
    href: BERT_COURSE.href,
    lessons: lessonsOf(BERT_LESSONS),
  },
  {
    id: MIXTRAL_COURSE.id,
    no: MIXTRAL_COURSE.seriesNo,
    title: MIXTRAL_COURSE.title,
    cover: { lead: "Re-building", model: "Mixtral", tail: "from scratch" },
    blurb: MIXTRAL_COURSE.blurb,
    status: "live",
    stamp: "live",
    cloth: "#5F682F",
    clothDark: "#434A1E",
    ribbon: "#E9A57C",
    vignette: "mixture",
    meta: metaOf(MIXTRAL_COURSE),
    href: MIXTRAL_COURSE.href,
    lessons: lessonsOf(MIXTRAL_LESSONS),
  },
  {
    id: QWEN_COURSE.id,
    no: QWEN_COURSE.seriesNo,
    title: QWEN_COURSE.title,
    cover: { lead: "Re-building", model: "Qwen 2.5", tail: "from scratch" },
    blurb: QWEN_COURSE.blurb,
    status: "live",
    stamp: "live",
    cloth: "#6B2D4E",
    clothDark: "#4A1D35",
    ribbon: "#E05A4F",
    vignette: "qwen",
    meta: metaOf(QWEN_COURSE),
    href: QWEN_COURSE.href,
    lessons: lessonsOf(QWEN_LESSONS),
  },
  {
    id: GEMMA_COURSE.id,
    no: GEMMA_COURSE.seriesNo,
    title: GEMMA_COURSE.title,
    cover: { lead: "Re-building", model: "Gemma 2", tail: "from scratch" },
    blurb: GEMMA_COURSE.blurb,
    status: "live",
    stamp: "live",
    cloth: "#2A6E8A",
    clothDark: "#1C4E63",
    ribbon: "#F2C14E",
    vignette: "gemma",
    meta: metaOf(GEMMA_COURSE),
    href: GEMMA_COURSE.href,
    lessons: lessonsOf(GEMMA_LESSONS),
  },
];
