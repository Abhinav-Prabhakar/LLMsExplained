// The library catalogue. One entry per notebook in the "build an LLM from the ground up" series.

export type CourseStatus = "live" | "upcoming";

export type VignetteKind =
  | "attention"
  | "embeddings"
  | "block"
  | "training"
  | "sampling"
  | "alignment"
  | "capstone";

export interface Course {
  id: string;
  /** Two-digit book number, e.g. "01". */
  book: string;
  title: string;
  /** One short line for the cover card. */
  blurb: string;
  status: CourseStatus;
  /** Book cloth colours: base and shade. */
  cloth: string;
  clothDark: string;
  vignette: VignetteKind;
  /** Number of interactive chapters (live books only). */
  chapters?: number;
  /** Hash target once a book is live. */
  href?: string;
}

export const COURSES: Course[] = [
  {
    id: "attention",
    book: "01",
    title: "How Attention Works",
    blurb: "One sentence, eight short chapters, every weight on the page.",
    status: "live",
    cloth: "#2F5D8C",
    clothDark: "#224569",
    vignette: "attention",
    chapters: 8,
    href: "#attention",
  },
  {
    id: "embeddings",
    book: "02",
    title: "Tokens & Embeddings",
    blurb: "Words become pieces, then points on a map.",
    status: "live",
    cloth: "#4E735F",
    clothDark: "#385646",
    vignette: "embeddings",
    chapters: 8,
    href: "#embeddings/0",
  },
  {
    id: "block",
    book: "03",
    title: "The Transformer Block",
    blurb: "Attention, a small brain, and a shortcut around both.",
    status: "live",
    cloth: "#A94835",
    clothDark: "#843426",
    vignette: "block",
    chapters: 8,
    href: "#block/0",
  },
  {
    id: "training",
    book: "04",
    title: "Training & Gradients",
    blurb: "Guess, measure the miss, nudge the weights.",
    status: "live",
    cloth: "#B4842C",
    clothDark: "#8D6520",
    vignette: "training",
    chapters: 8,
    href: "#training/0",
  },
  {
    id: "sampling",
    book: "05",
    title: "Sampling & Generation",
    blurb: "One word at a time, with a little luck.",
    status: "live",
    cloth: "#3F6E72",
    clothDark: "#2D5054",
    vignette: "sampling",
    chapters: 8,
    href: "#sampling/0",
  },
  {
    id: "alignment",
    book: "06",
    title: "Alignment & Chat",
    blurb: "A raw completion learns to become a helpful reply.",
    status: "live",
    cloth: "#8A536F",
    clothDark: "#674052",
    vignette: "alignment",
    chapters: 8,
    href: "#alignment/0",
  },
  {
    id: "capstone",
    book: "07",
    title: "Capstone: Build a Tiny GPT",
    blurb: "Assemble every piece into a small machine that writes.",
    status: "live",
    cloth: "#35322D",
    clothDark: "#23201C",
    vignette: "capstone",
    chapters: 8,
    href: "#capstone/0",
  },
];

export const LIVE_COURSE = COURSES[0];

export const CHAPTER_TEASERS: { num: number; tab: string; icon: string; line: string }[] = [
  { num: 0, tab: "Hook", icon: "hook", line: "You already do this." },
  { num: 1, tab: "Tokens", icon: "tokens", line: "The model sees pieces." },
  { num: 2, tab: "Meaning", icon: "meaning", line: "Words become points." },
  { num: 3, tab: "Query & key", icon: "qk", line: "Who asks? Who answers?" },
  { num: 4, tab: "Spotlight", icon: "spotlight", line: "How much to look." },
  { num: 5, tab: "Mixing", icon: "mixing", line: "Paints blend into a new word." },
  { num: 6, tab: "Many heads", icon: "heads", line: "Four ways of reading at once." },
  { num: 7, tab: "Build it", icon: "build", line: "Put the whole pipeline in order." },
];
