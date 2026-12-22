// Tiny hash router.
//
//   "" / "#home" / "#library"          → homepage
//   "#attention" / "#attention/<0-7>"  → How Attention Works (Book 01)
//   "#gpt2" / "#gpt2/<lesson>/<chap>"  → Re-building GPT-2 from scratch
//   "#llama3" / "#bert" / "#mixtral"   → Building LLM Courses 02–04
//   "#qwen" / "#gemma"                 → Building LLM Courses 05–06
//   "#<book>" / "#<book>/<0-7>"        → Field Notes Books 02–07
//   legacy "#0"…"#7"                   → How Attention Works chapter
//
// Lessons in the Building LLM courses are 1-based (1…6); chapters inside a
// lesson are 0-based (0…3). Field Notes books all have 8 chapters (0…7).
// Unknown hashes fall back to the homepage.

export const LESSON_CHAPTERS = 8;
export const GPT2_LESSONS = 6;
export const GPT2_CHAPTERS = 4;
export const BUILD_CHAPTERS = 4;
export const BOOK_CHAPTERS = 8;

export const BUILD_COURSE_IDS = ["gpt2", "llama3", "bert", "mixtral", "qwen", "gemma"] as const;
export type BuildCourseId = (typeof BUILD_COURSE_IDS)[number];
export type AdditionalBuildCourseId = Exclude<BuildCourseId, "gpt2">;

export const BOOK_IDS = [
  "embeddings",
  "block",
  "training",
  "sampling",
  "alignment",
  "capstone",
] as const;

export type BookId = (typeof BOOK_IDS)[number];

export type Route =
  | { kind: "home" }
  | { kind: "lesson"; chapter: number }
  | { kind: "gpt2"; lesson: number; chapter: number }
  | { kind: AdditionalBuildCourseId; lesson: number; chapter: number }
  | { kind: "book"; book: BookId; chapter: number };

function intInRange(raw: string, min: number, max: number, fallback: number): number {
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n >= min && n <= max ? n : fallback;
}

export function parseRoute(hash: string): Route {
  const raw = hash.replace(/^#\/?/, "").trim().toLowerCase();
  if (!raw || raw === "home" || raw === "library") return { kind: "home" };

  if (/^\d+$/.test(raw)) {
    const n = Number.parseInt(raw, 10);
    if (n >= 0 && n < LESSON_CHAPTERS) return { kind: "lesson", chapter: n };
    return { kind: "home" };
  }

  const attention = raw.match(/^attention(?:\/(\d+))?$/);
  if (attention) {
    const n = attention[1] === undefined ? 0 : intInRange(attention[1], 0, LESSON_CHAPTERS - 1, 0);
    return { kind: "lesson", chapter: n };
  }

  const build = raw.match(/^(gpt2|llama3|bert|mixtral|qwen|gemma)(?:\/(\d+))?(?:\/(\d+))?$/);
  if (build) {
    const kind = build[1] as BuildCourseId;
    const lesson = build[2] === undefined ? 1 : Number.parseInt(build[2], 10);
    const safeLesson = lesson >= 1 && lesson <= GPT2_LESSONS ? lesson : 1;
    const chapter = build[3] === undefined ? 0 : intInRange(build[3], 0, BUILD_CHAPTERS - 1, 0);
    const safeChapter = build[2] !== undefined && !(lesson >= 1 && lesson <= GPT2_LESSONS) ? 0 : chapter;
    return { kind, lesson: safeLesson, chapter: safeChapter } as Route;
  }

  const book = raw.match(/^([a-z]+)(?:\/(\d+))?$/);
  if (book && (BOOK_IDS as readonly string[]).includes(book[1])) {
    const chapter = book[2] === undefined ? 0 : intInRange(book[2], 0, BOOK_CHAPTERS - 1, 0);
    return { kind: "book", book: book[1] as BookId, chapter };
  }

  return { kind: "home" };
}

export function lessonHash(chapter: number): string {
  const n = Math.max(0, Math.min(LESSON_CHAPTERS - 1, chapter));
  return `#attention/${n}`;
}

export function gpt2Hash(lesson: number, chapter: number): string {
  return buildCourseHash("gpt2", lesson, chapter);
}

/** Canonical hash for any Building LLM course, clamping both numbers. */
export function buildCourseHash(course: BuildCourseId, lesson: number, chapter: number): string {
  const l = Math.max(1, Math.min(GPT2_LESSONS, Math.trunc(lesson)));
  const c = Math.max(0, Math.min(BUILD_CHAPTERS - 1, Math.trunc(chapter)));
  return `#${course}/${l}/${c}`;
}

export function bookHash(book: BookId, chapter: number): string {
  const c = Math.max(0, Math.min(BOOK_CHAPTERS - 1, Math.trunc(chapter)));
  return `#${book}/${c}`;
}
