// One searchable index over every Field Notes and Building LLM chapter.
// Built at module load from the same metadata the routes and shells use, so
// titles, tabs, lesson names and hashes can never drift from the site.

import { CHAPTERS } from "../content/chapters";
import { FIELD_BOOKS } from "../content/fieldnotes";
import { GPT2_COURSE, GPT2_LESSONS } from "../content/gpt2";
import { LLAMA3_COURSE, LLAMA3_LESSONS } from "../content/llama3";
import { BERT_COURSE, BERT_LESSONS } from "../content/bert";
import { MIXTRAL_COURSE, MIXTRAL_LESSONS } from "../content/mixtral";
import { QWEN_COURSE, QWEN_LESSONS } from "../content/qwen";
import { GEMMA_COURSE, GEMMA_LESSONS } from "../content/gemma";
import { bookHash, buildCourseHash, lessonHash, type BuildCourseId } from "./route";

export type SearchSeries = "How Attention Works" | "Field Notes" | "Building LLM";

export interface SearchEntry {
  id: string;
  hash: string;
  series: SearchSeries;
  /** Course / book label shown as the result's eyebrow. */
  group: string;
  /** Chapter tab, e.g. "RoPE". */
  tab: string;
  title: string;
  intro: string;
  /** Lesson label for courses, chapter label for books; omitted for Book 01. */
  context: string;
  lessonNum: number | null;
  chapterNum: number;
  /** True for a small set of obvious starting points shown before typing. */
  featured: boolean;
  /** Lower-cased, punctuation-folded searchable text. */
  haystack: string;
}

interface CourseSource {
  meta: {
    id: BuildCourseId;
    seriesNo: string;
    title: string;
  };
  lessons: ReadonlyArray<{
    num: number;
    tab: string;
    title: string;
    chapters: ReadonlyArray<{ num: number; tab: string; title: string; intro: string }>;
  }>;
}

/** Lowercase, fold accents, and turn punctuation into spaces for tolerant matching. */
export function foldText(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function makeEntry(
  base: Omit<SearchEntry, "haystack">
): SearchEntry {
  const lessonBits =
    base.lessonNum === null ? "" : `lesson ${base.lessonNum} ${base.context}`;
  const haystack = foldText(
    [
      base.series,
      base.group,
      base.tab,
      base.title,
      base.intro,
      base.context,
      lessonBits,
      base.lessonNum === null ? "" : `lesson ${base.lessonNum}`,
      `chapter ${base.chapterNum}`,
    ].join(" ")
  );
  return { ...base, haystack };
}

const attentionEntries: SearchEntry[] = CHAPTERS.map((chapter) =>
  makeEntry({
    id: `attention-${chapter.num}`,
    hash: lessonHash(chapter.num),
    series: "How Attention Works",
    group: "Book 01 · How Attention Works",
    tab: chapter.tab,
    title: chapter.title,
    intro: chapter.intro,
    context: `Chapter ${chapter.num}`,
    lessonNum: null,
    chapterNum: chapter.num,
    featured: chapter.num === 0,
  })
);

const bookEntries: SearchEntry[] = FIELD_BOOKS.flatMap((book) =>
  book.chapters.map((chapter) =>
    makeEntry({
      id: `book-${book.id}-${chapter.num}`,
      hash: bookHash(book.id, chapter.num),
      series: "Field Notes",
      group: `Book ${book.book} · ${book.title}`,
      tab: chapter.tab,
      title: chapter.title,
      intro: chapter.intro,
      context: `Chapter ${chapter.num}`,
      lessonNum: null,
      chapterNum: chapter.num,
      featured: chapter.num === 0,
    })
  )
);

function courseEntries(source: CourseSource): SearchEntry[] {
  return source.lessons.flatMap((lesson) =>
    lesson.chapters.map((chapter) =>
      makeEntry({
        id: `course-${source.meta.id}-${lesson.num}-${chapter.num}`,
        hash: buildCourseHash(source.meta.id, lesson.num, chapter.num),
        series: "Building LLM",
        group: `Course ${source.meta.seriesNo} · ${source.meta.title}`,
        tab: chapter.tab,
        title: chapter.title,
        intro: chapter.intro,
        context: `Lesson ${lesson.num} · ${lesson.title} (${lesson.tab})`,
        lessonNum: lesson.num,
        chapterNum: chapter.num,
        featured: lesson.num === 1 && chapter.num === 0,
      })
    )
  );
}

const courseSources: CourseSource[] = [
  { meta: GPT2_COURSE, lessons: GPT2_LESSONS },
  { meta: LLAMA3_COURSE, lessons: LLAMA3_LESSONS },
  { meta: BERT_COURSE, lessons: BERT_LESSONS },
  { meta: MIXTRAL_COURSE, lessons: MIXTRAL_LESSONS },
  { meta: QWEN_COURSE, lessons: QWEN_LESSONS },
  { meta: GEMMA_COURSE, lessons: GEMMA_LESSONS },
];

export const SEARCH_INDEX: SearchEntry[] = [
  ...attentionEntries,
  ...bookEntries,
  ...courseSources.flatMap(courseEntries),
];

const BY_HASH = new Map(SEARCH_INDEX.map((entry) => [entry.hash, entry]));

export const SEARCH_COUNT = SEARCH_INDEX.length;

export function findEntry(hash: string): SearchEntry | undefined {
  return BY_HASH.get(hash);
}

export function featuredEntries(limit = 10): SearchEntry[] {
  return SEARCH_INDEX.filter((entry) => entry.featured).slice(0, limit);
}

export interface SearchOptions {
  limit?: number;
  entries?: readonly SearchEntry[];
}

function scoreEntry(entry: SearchEntry, tokens: string[], phrase: string): number {
  const tab = foldText(entry.tab);
  const title = foldText(entry.title);
  const context = foldText(entry.context);
  const group = foldText(entry.group);
  const intro = foldText(entry.intro);
  let score = 0;
  for (const token of tokens) {
    if (!entry.haystack.includes(token)) return -1;
    if (tab === token) score += 22;
    else if (tab.startsWith(token)) score += 14;
    else if (tab.includes(token)) score += 9;

    if (title === token) score += 20;
    else if (title.startsWith(token)) score += 12;
    else if (title.includes(token)) score += 7;

    if (context.startsWith(token)) score += 5;
    else if (context.includes(token)) score += 4;

    if (group.includes(token)) score += 3;
    if (intro.includes(token)) score += 1.5;
  }
  if (phrase.length > 1) {
    if (title.includes(phrase)) score += 18;
    if (tab.includes(phrase)) score += 14;
    if (context.includes(phrase)) score += 8;
    if (intro.includes(phrase)) score += 3;
  }
  return score;
}

/**
 * Rank chapters for a query. Every whitespace-separated token must match;
 * title/tab/lesson matches float above group and intro mentions. An empty
 * query returns the featured starting points.
 */
export function searchEntries(query: string, options: SearchOptions = {}): SearchEntry[] {
  const limit = Math.max(1, options.limit ?? 12);
  const entries = options.entries ?? SEARCH_INDEX;
  const folded = foldText(query);
  if (!folded) return entries.filter((entry) => entry.featured).slice(0, limit);
  const tokens = folded.split(" ").filter(Boolean);
  const scored: Array<{ entry: SearchEntry; score: number; order: number }> = [];
  entries.forEach((entry, order) => {
    const score = scoreEntry(entry, tokens, folded);
    if (score >= 0) scored.push({ entry, score, order });
  });
  scored.sort((a, b) => b.score - a.score || a.order - b.order);
  return scored.slice(0, limit).map((item) => item.entry);
}
