// Tiny hash router.
//
//   "" / "#home" / "#library"          → homepage
//   "#attention" / "#attention/<0-7>"  → How Attention Works (Book 01)
//   "#gpt2" / "#gpt2/<lesson>/<chap>"  → Re-building GPT-2 from scratch
//   "#<book>" / "#<book>/<0-7>"        → Field Notes Books 02–07
//   legacy "#0"…"#7"                   → How Attention Works chapter
//
// Lessons in the GPT-2 course are 1-based (1…6); chapters inside a lesson are
// 0-based (0…3). Field Notes books all have 8 chapters (0…7). Unknown hashes
// fall back to the homepage.

export const LESSON_CHAPTERS = 8;
export const GPT2_LESSONS = 6;
export const GPT2_CHAPTERS = 4;
export const BOOK_CHAPTERS = 8;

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

  const gpt2 = raw.match(/^gpt2(?:\/(\d+))?(?:\/(\d+))?$/);
  if (gpt2) {
    if (gpt2[1] === undefined) return { kind: "gpt2", lesson: 1, chapter: 0 };
    const lesson = Number.parseInt(gpt2[1], 10);
    if (lesson < 1 || lesson > GPT2_LESSONS) return { kind: "gpt2", lesson: 1, chapter: 0 };
    const chapter = gpt2[2] === undefined ? 0 : intInRange(gpt2[2], 0, GPT2_CHAPTERS - 1, 0);
    return { kind: "gpt2", lesson, chapter };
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
  const l = Math.max(1, Math.min(GPT2_LESSONS, Math.trunc(lesson)));
  const c = Math.max(0, Math.min(GPT2_CHAPTERS - 1, Math.trunc(chapter)));
  return `#gpt2/${l}/${c}`;
}

export function bookHash(book: BookId, chapter: number): string {
  const c = Math.max(0, Math.min(BOOK_CHAPTERS - 1, Math.trunc(chapter)));
  return `#${book}/${c}`;
}
