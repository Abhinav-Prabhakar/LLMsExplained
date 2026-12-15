// Book 05 canon: the Maybe Fan and its helpers. Every number the chapters
// print comes from these functions, so the tables and the live readouts agree.
// (Book 05: Sampling & Generation.)

export const WORDS = ["drifted", "rocked", "turned", "sank", "sped", "sang"] as const;
export type Word = (typeof WORDS)[number];

export const LOGITS = [2.0, 1.6, 1.3, 0.9, 0.3, -0.5] as const;

/** Displayed T = 1 shares, in the fan's logit order. */
export const SHARES = [36.2, 24.2, 18.0, 12.0, 6.6, 3.0] as const;

/** 3-decimal cumulative cut points, matching the printed shares. */
export const BANDS = [0.000, 0.362, 0.604, 0.784, 0.904, 0.970, 1.000] as const;

export const TICKETS = [362, 242, 180, 120, 66, 30] as const;

export interface Candidate {
  word: Word;
  logit: number;
  share: number;
  band: readonly [number, number];
  tickets: number;
}

export const CANDIDATES: Candidate[] = WORDS.map((word, i) => ({
  word,
  logit: LOGITS[i],
  share: SHARES[i],
  band: [BANDS[i], BANDS[i + 1]] as const,
  tickets: TICKETS[i],
}));

export const PROMPT = "The little paper boat";
export const PROMPT_TOKENS = ["The", "little", "paper", "boat"];

/** p_i = exp(z_i / T) / sum exp(z_j / T). Min T is 0.2, so this never divides by zero. */
export function softmaxAt(logits: readonly number[], T: number): number[] {
  const exps = logits.map((z) => Math.exp(z / T));
  const total = exps.reduce((sum, v) => sum + v, 0);
  return exps.map((v) => v / total);
}

/**
 * Percentages to one decimal by largest remainder, so every displayed fan sums
 * to exactly 100.0 rather than 99.9 or 100.1.
 */
export function roundTenths(probs: readonly number[]): number[] {
  const scaled = probs.map((p) => p * 1000);
  const floors = scaled.map((v) => Math.floor(v));
  const used = floors.reduce((sum, v) => sum + v, 0);
  const left = Math.max(0, 1000 - used);
  const order = scaled
    .map((_, i) => i)
    .sort((a, b) => scaled[b] - floors[b] - (scaled[a] - floors[a]) || a - b);
  const tenths = floors.slice();
  for (let i = 0; i < left; i++) tenths[order[i % order.length]] += 1;
  return tenths.map((v) => v / 10);
}

/** Displayed shares at a temperature, in the canon's card order. */
export function sharesAt(T: number): number[] {
  return roundTenths(softmaxAt(LOGITS, T));
}

/** Cumulative displayed shares, also one-decimal clean (36.2, 60.4, …). */
export function cumulativeShares(T: number): number[] {
  const tenths = sharesAt(T).map((v) => Math.round(v * 10));
  let running = 0;
  return tenths.map((t) => {
    running += t;
    return running / 10;
  });
}

export interface TrimResult {
  /** Indices into the ranked list, in descending-probability order. */
  kept: number[];
  /** Raw kept mass before renormalisation. */
  mass: number;
  /** Renormalised probabilities, aligned with kept. */
  rescaled: number[];
}

/** Keep the k highest-probability cards, then renormalise. */
export function trimTopK(probs: readonly number[], k: number): TrimResult {
  const ranked = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
  const kept = ranked.slice(0, Math.max(1, Math.min(probs.length, Math.round(k))));
  const mass = kept.reduce((sum, i) => sum + probs[i], 0);
  return { kept, mass, rescaled: kept.map((i) => probs[i] / mass) };
}

/**
 * Walk ranked cards and add whole cards until the running total reaches p.
 * The card that crosses the line is kept whole, so the kept mass may overshoot.
 */
export function trimTopP(probs: readonly number[], p: number): TrimResult {
  const ranked = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
  const kept: number[] = [];
  let mass = 0;
  for (const i of ranked) {
    kept.push(i);
    mass += probs[i];
    if (mass >= p - 1e-12) break;
  }
  return { kept, mass, rescaled: kept.map((i) => probs[i] / mass) };
}

/** First interval whose upper bound is greater than u, with u in [0, 1). */
export function bandFor(u: number): number {
  for (let i = 0; i < WORDS.length; i++) {
    if (u < BANDS[i + 1]) return i;
  }
  return WORDS.length - 1;
}

export function wordFor(u: number): Word {
  return WORDS[bandFor(u)];
}

/** Deterministic uniform stream used in 5.6 and 5.7. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Roll {
  u: number;
  uStr: string;
  word: Word;
}

export function formatU(u: number): string {
  return u.toFixed(3);
}

export function rolls(seed: number, n = 4): Roll[] {
  const rng = mulberry32(seed);
  return Array.from({ length: n }, () => {
    const u = rng();
    return { u, uStr: formatU(u), word: wordFor(u) };
  });
}

export function picks(seed: number, n = 4): Word[] {
  return rolls(seed, n).map((r) => r.word);
}

/** A fresh 0–1 ticket at 3-decimal resolution. */
export function randomTicket(): number {
  if (typeof crypto !== "undefined" && "getRandomValues" in crypto) {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    return Math.floor((buf[0] / 2 ** 32) * 1000) / 1000;
  }
  return Math.floor(Math.random() * 1000) / 1000;
}

export function clampSeed(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(99, Math.round(v)));
}

/** One-decimal display, e.g. 78.4. */
export function oneDecimal(v: number): string {
  return (Math.floor(v * 10 + 0.5) / 10).toFixed(1);
}

// ---------- 5.7 generator: a tiny hand-built next-word table ----------

export const STOP = "■stop";
const VERBS: ReadonlyArray<readonly [string, number]> = [
  ["drifted", 2.4],
  ["rocked", 2.0],
  ["turned", 1.5],
  ["sank", 1.0],
  ["sang", 0.3],
];
const DOT_ONLY: ReadonlyArray<readonly [string, number]> = [["." , 0]];

export const GEN_TABLE: Record<string, ReadonlyArray<readonly [string, number]>> = {
  "^": VERBS,
  It: VERBS,
  boat: VERBS,
  leaf: VERBS,
  The: [
    ["little", 2.0],
    ["small", 1.5],
    ["brave", 1.1],
  ],
  little: [
    ["boat", 2.4],
    ["leaf", 1.6],
  ],
  small: [
    ["boat", 2.4],
    ["leaf", 1.6],
  ],
  brave: [
    ["boat", 2.4],
    ["leaf", 1.6],
  ],
  drifted: [
    ["past", 2.0],
    ["silently", 1.8],
    ["on", 1.4],
    [".", 1.0],
  ],
  rocked: [
    ["gently", 2.0],
    ["softly", 1.8],
    ["once", 1.4],
    [".", 1.0],
  ],
  turned: [
    ["once", 2.0],
    ["slowly", 1.8],
    ["away", 1.4],
    [".", 0.9],
  ],
  sank: [
    ["slowly", 2.2],
    ["quietly", 1.8],
    [".", 1.3],
  ],
  sang: [
    ["softly", 2.2],
    ["once", 1.8],
    [".", 1.2],
  ],
  ".": [
    ["It", 2.2],
    ["The", 1.8],
    [STOP, 1.0],
  ],
  past: DOT_ONLY,
  silently: DOT_ONLY,
  on: DOT_ONLY,
  gently: DOT_ONLY,
  softly: DOT_ONLY,
  once: DOT_ONLY,
  slowly: DOT_ONLY,
  away: DOT_ONLY,
  quietly: DOT_ONLY,
};

export interface GenToken {
  word: string;
  u: number;
  /** State the token was picked from. */
  from: string;
}

export interface GenResult {
  text: string;
  tokens: GenToken[];
  finalRoll: GenToken | null;
}

/**
 * The exact 5.7 recipe: truncate to top-k, soften with T, draw a seeded ticket,
 * append, and feed the longer state back. Stops at the stop card or after three
 * sentences (with a hard 40-token safety bound).
 *
 * A picked stop card is recorded as the final token (so the last-roll strip can
 * show `stop card`), but it is never appended to the printed text.
 */
export function generateParagraph(seed: number, T: number, k: number, maxSentences = 3): GenResult {
  const rng = mulberry32(seed);
  const tokens: GenToken[] = [];
  let state = "^";
  let sentences = 0;
  const out: string[] = [];

  for (let guard = 0; guard < 40; guard++) {
    if (state === "." && sentences >= maxSentences) break;
    const row = GEN_TABLE[state] ?? DOT_ONLY;
    const kept = row.slice(0, Math.max(1, Math.min(row.length, k)));
    const probs = softmaxAt(
      kept.map(([, logit]) => logit),
      T
    );
    const u = rng();
    let running = 0;
    let picked = kept[kept.length - 1][0];
    for (let i = 0; i < kept.length; i++) {
      running += probs[i];
      if (u < running) {
        picked = kept[i][0];
        break;
      }
    }
    tokens.push({ word: picked, u, from: state });
    if (picked === STOP) break;
    if (picked === ".") {
      out.push(".");
      sentences += 1;
      if (sentences >= maxSentences) break;
      state = ".";
    } else {
      out.push(picked);
      state = picked;
    }
  }

  const text = `${PROMPT} ${out.join(" ")}`.replace(/ \./g, ".");
  return { text, tokens, finalRoll: tokens.length ? tokens[tokens.length - 1] : null };
}

export const RECIPES = [
  { id: "cold", label: "Cold loop", T: 0.3, k: 2, seed: 3 },
  { id: "room", label: "Room", T: 1.0, k: 5, seed: 2 },
  { id: "warm", label: "Warm tail", T: 1.8, k: 5, seed: 15 },
] as const;

/** 5.7 sampler card — labels render in the hand face, rule bodies in body face. */
export const SAMPLER_RULES = [
  { label: "Fan", body: "logits soften into shares that add to 100%." },
  { label: "Dial", body: "colder = peakier; warmer = flatter." },
  { label: "Trim", body: "top-k counts cards; top-p buys whole cards to p." },
  { label: "Loop", body: "write, feed back, keep old keys/values, seed the rolls." },
] as const;

/** 5.7 spot-the-bug recipe slip (line 3 is the one false statement). */
export const SPOT_BUG_LINES = [
  { n: 1, text: "T = 1.8 — flattens the fan; rare cards get a turn." },
  { n: 2, text: "top-k 3 — keeps only the three likeliest cards." },
  { n: 3, text: "Seed 7 — changes the prompt." },
] as const;

export const SPOT_BUG = {
  prompt: "Recipe slip — one line is wrong. Tap it.",
  answer: 3 as const,
  right: "Right. A seed only sets the dice rolls. It never changes the prompt or the odds.",
  reveal: "Seed sets the rolls; temperature and top-k shape the odds.",
  correction: "Seed 7 — sets the rolls, not the prompt.",
  wrong1: {
    before: "True. A warm dial flattens the fan, giving ",
    code: "sang",
    after: " a bigger share.",
    nudge: "Look for a line about what a seed does.",
  },
  wrong2: {
    text: "True. Top-k counts cards from the top.",
    nudge: "Check the seed line.",
  },
} as const;
