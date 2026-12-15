// Shared cast and copy for Book 03 — The Transformer Block (The Bookbinder's Press).

export interface TokenCard {
  id: "the" | "binder" | "glued" | "the2" | "spine";
  word: string;
  pos: number;
}

export const CARDS: TokenCard[] = [
  { id: "the", word: "The", pos: 1 },
  { id: "binder", word: "binder", pos: 2 },
  { id: "glued", word: "glued", pos: 3 },
  { id: "the2", word: "the", pos: 4 },
  { id: "spine", word: "spine", pos: 5 },
];

export const CARD_WORDS = ["The", "binder", "glued", "the", "spine"] as const;

/** spine 5's starting row of 8 numbers (shared across the book). */
export const X0 = [1, 2, 3, 5, 6, 8, 9, 14] as const;

/** Crank steps for 3.0: detent 1 = Read, 2 = Think, 3 = Add back. */
export const CRANK_STEPS = [
  {
    id: "read",
    label: "Read",
    chip: "reads: The, binder, glued, the, itself",
    live: "Read: spine gathers from earlier cards and itself. No card to its right is touched.",
  },
  {
    id: "think",
    label: "Think",
    chip: "8 numbers → wide → 8 numbers, this card alone",
    live: "Think: spine runs through the wide bed alone. Same shape comes out.",
  },
  {
    id: "add",
    label: "Add back",
    chip: "new row = old row + edit",
    live: "Add back: the original row is added to the edit at the plus. Nothing is replaced.",
  },
] as const;

export const CRANK_CHIP_START = "Crank to read.";
export const CRANK_LIVE_START = "spine is ready at the feed slot. Turn the crank.";

/** The press delivery card in 3.0: original ticks as pencil ghosts, edited ticks in ink. */
export const DELIVERY_ROW = [2, 1, 4, 5, 6, 9, 9, 14] as const;

/** The 8-tick strip on the feed cards (spine uses X0; the rest are illustrative shapes). */
export const FEED_TICKS: Record<TokenCard["id"], number[]> = {
  the: [2, 3, 2, 4, 3, 2, 3, 2],
  binder: [3, 2, 4, 3, 3, 4, 2, 3],
  glued: [2, 4, 3, 2, 4, 3, 3, 2],
  the2: [3, 3, 2, 4, 2, 3, 4, 3],
  spine: [...X0],
};

const MINUS = "\u2212";

/** Integer with a true minus sign. */
export function fmtInt(n: number): string {
  const r = Math.round(n);
  return r < 0 ? `${MINUS}${Math.abs(r)}` : String(r);
}

/** Fixed decimal places with a true minus sign, never "-0.00". */
export function fmtFixed(n: number, dp = 2): string {
  const v = Math.abs(n) < 0.5 * Math.pow(10, -dp) ? 0 : n;
  return v < 0 ? `${MINUS}${Math.abs(v).toFixed(dp)}` : v.toFixed(dp);
}

/** Trim trailing zeros (up to 2 dp), true minus sign, no "-0". */
export function fmtTrim(n: number, dp = 2): string {
  const f = fmtFixed(n, dp);
  if (!f.includes(".")) return f;
  return f.replace(/\.?0+$/, "");
}

/** Signed value for edits: +1, 0, −1 */
export function fmtSigned(n: number): string {
  if (n > 0) return `+${n}`;
  if (n < 0) return `${MINUS}${Math.abs(n)}`;
  return "0";
}
