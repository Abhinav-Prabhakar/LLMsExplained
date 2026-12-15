// Tiny hash router. The homepage lives at "#" / "#home"; the attention lesson
// lives at "#attention" and "#attention/<chapter>". Legacy numeric hashes
// ("#3") still open the matching chapter.

export const LESSON_CHAPTERS = 8;

export type Route = { kind: "home" } | { kind: "lesson"; chapter: number };

export function parseRoute(hash: string): Route {
  const raw = hash.replace(/^#\/?/, "").trim().toLowerCase();
  if (!raw || raw === "home" || raw === "library") return { kind: "home" };

  if (/^\d+$/.test(raw)) {
    const n = Number.parseInt(raw, 10);
    if (n >= 0 && n < LESSON_CHAPTERS) return { kind: "lesson", chapter: n };
    return { kind: "home" };
  }

  const match = raw.match(/^attention(?:\/(\d+))?$/);
  if (match) {
    const n = match[1] === undefined ? 0 : Number.parseInt(match[1], 10);
    return { kind: "lesson", chapter: n >= 0 && n < LESSON_CHAPTERS ? n : 0 };
  }

  return { kind: "home" };
}

export function lessonHash(chapter: number): string {
  const n = Math.max(0, Math.min(LESSON_CHAPTERS - 1, chapter));
  return `#attention/${n}`;
}
