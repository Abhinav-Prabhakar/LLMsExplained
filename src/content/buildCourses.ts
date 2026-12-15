// The Building LLM series catalogue: replicate popular models from scratch.
// Course 01 (GPT-2) pulls its title, blurb, counts and link from the course
// metadata so the landing page can never drift from the course itself.

import { GPT2_COURSE } from "./gpt2";

export type BuildVignetteKind = "gpt2" | "llama3" | "bert" | "mixture";

export type BuildCourseStatus = "live" | "upcoming";

export interface BuildCourse {
  id: string;
  /** Two-digit course number inside the Building LLM series, e.g. "01". */
  no: string;
  title: string;
  /** Cover lockup: "Re-building" / model name / optional tail ("from scratch"). */
  cover: { lead: string; model: string; tail?: string };
  /** One short line: accurate, concrete, hand-written length. */
  blurb: string;
  status: BuildCourseStatus;
  /** Stamp copy; the stage is always readable text, never colour-only. */
  stamp: string;
  /** Book cloth: base and shade. */
  cloth: string;
  clothDark: string;
  vignette: BuildVignetteKind;
  /** Hash target for live courses. */
  href?: string;
}

export const BUILD_SERIES = {
  id: "build",
  title: "Building LLM",
  tagline: "Replicate popular models from scratch. First build: GPT-2.",
} as const;

export const BUILD_COURSES: BuildCourse[] = [
  {
    id: GPT2_COURSE.id,
    no: GPT2_COURSE.seriesNo,
    title: GPT2_COURSE.title,
    cover: { lead: "Re-building", model: "GPT-2", tail: "from scratch" },
    blurb: GPT2_COURSE.blurb,
    status: "live",
    stamp: "new build",
    cloth: "#2B5F5A",
    clothDark: "#1A4541",
    vignette: "gpt2",
    href: GPT2_COURSE.href,
  },
  {
    id: "llama3",
    no: "02",
    title: "Re-building Llama 3",
    cover: { lead: "Re-building", model: "Llama 3" },
    blurb: "RoPE, RMSNorm, SwiGLU and grouped-query attention, 32 layers deep.",
    status: "upcoming",
    stamp: "up next",
    cloth: "#3E4B86",
    clothDark: "#2B3564",
    vignette: "llama3",
  },
  {
    id: "bert",
    no: "03",
    title: "Re-building BERT",
    cover: { lead: "Re-building", model: "BERT" },
    blurb: "A two-way encoder that fills in the blanks.",
    status: "upcoming",
    stamp: "in the bindery",
    cloth: "#7A5236",
    clothDark: "#573922",
    vignette: "bert",
  },
  {
    id: "mixtral",
    no: "04",
    title: "Re-building Mixtral",
    cover: { lead: "Re-building", model: "Mixtral" },
    blurb: "Eight experts per layer, and each token picks two.",
    status: "upcoming",
    stamp: "in the bindery",
    cloth: "#5F682F",
    clothDark: "#434A1E",
    vignette: "mixture",
  },
];

export const BUILD_LIVE = BUILD_COURSES[0];
export const BUILD_UPCOMING = BUILD_COURSES.slice(1);
export const BUILD_LIVE_META = `${GPT2_COURSE.lessons} lessons · ${GPT2_COURSE.chapters} chapters · Python + NumPy`;
