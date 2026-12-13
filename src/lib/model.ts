// Hardcoded illustrative model for the single toy sentence.
// Illustrative numbers, real behaviour: every weight on the site is computed from these tables.

import { attentionWeights, hexToRgb, keyAngleFromScore } from "./attention";

export const TOKENS: string[] = ["The", "cat", "sat", "on", "the", "mat", "because", "it", "was", "tired."];
export const N = TOKENS.length;
export const CAT = TOKENS.indexOf("cat");
export const IT = TOKENS.indexOf("it");
export const TIRED = TOKENS.indexOf("tired.");
export const SCORE_SCALE = 3;

/**
 * Raw attention scores (head B: "what it refers to", also the base of the spotlight).
 * Row = the query (the token doing the looking). Column = the key (the token being looked at).
 */
export const SCORES: number[][] = [
  [0.2, 1.6, 0.1, -0.2, 0.0, 0.5, 0.0, 0.0, -0.3, 0.1], // The
  [0.4, 0.3, 1.5, 0.0, 0.2, 0.2, 0.0, 0.5, 0.2, 0.3], // cat
  [0.0, 2.3, 0.4, 0.5, 0.0, 0.3, 0.2, 0.0, 0.0, 0.1], // sat
  [0.0, 0.2, 0.3, 0.2, 0.2, 1.4, 0.0, 0.0, 0.0, 0.0], // on
  [0.3, 0.2, 0.0, 0.2, 0.2, 1.6, 0.0, 0.0, 0.0, 0.0], // the
  [0.3, 0.2, 0.1, 0.9, 1.1, 0.4, 0.0, 0.0, 0.0, 0.0], // mat
  [0.0, 0.2, 0.2, 0.0, 0.0, 0.2, 0.3, 0.6, 0.4, 2.0], // because
  [0.1, 2.8, 0.3, -0.5, -0.1, 0.2, 0.4, 0.0, 0.3, 1.2], // it
  [0.0, 0.3, 0.6, 0.0, 0.0, 0.0, 0.2, 1.8, 0.0, 1.2], // was
  [0.0, 1.0, 0.3, 0.0, 0.0, 0.1, 0.8, 0.9, 0.9, 0.2], // tired.
];

export type HeadId = "A" | "B" | "C" | "D";

function emptyMatrix(): number[][] {
  return TOKENS.map(() => TOKENS.map(() => 0));
}

function withPairs(pairs: [string, string, number][]): number[][] {
  const m = emptyMatrix();
  for (const [from, to, v] of pairs) m[TOKENS.indexOf(from)][TOKENS.indexOf(to)] = v;
  return m;
}

function nearbyMatrix(): number[][] {
  return TOKENS.map((_, i) => TOKENS.map((_, j) => (i === j ? 0.5 : Math.abs(i - j) === 1 ? 2 : 0)));
}

export const HEAD_MATRICES: Record<HeadId, number[][]> = {
  A: withPairs([
    ["sat", "cat", 2.6],
    ["cat", "sat", 1.6],
    ["was", "it", 2.4],
    ["it", "was", 1.2],
  ]),
  B: SCORES,
  C: nearbyMatrix(),
  D: withPairs([
    ["because", "tired.", 2.4],
    ["tired.", "because", 1.5],
    ["was", "tired.", 1.2],
    ["it", "tired.", 0.8],
  ]),
};

export const HEADS: { id: HeadId; color: string }[] = [
  { id: "A", color: "#F6D64A" },
  { id: "B", color: "#F4A3B8" },
  { id: "C", color: "#8EC5E8" },
  { id: "D", color: "#C2B0E6" },
];

/** Attention weights for one query row of one head. Sums to 1. */
export function attentionRow(query: number, sharpness = 1, head: HeadId = "B"): number[] {
  return attentionWeights(HEAD_MATRICES[head][query], sharpness);
}

/** Angle (radians) of each key arrow relative to the query arrow at 0°, chosen so the scores for "it" match SCORES. */
export const KEY_ANGLES: number[] = SCORES[IT].map(
  (s, j) => (j % 2 === 0 ? 1 : -1) * keyAngleFromScore(s, SCORE_SCALE)
);

/** Colour of each token's value (V) paint. */
export const VALUE_COLORS: string[] = [
  "#E3B23C", // The
  "#1F5AA6", // cat
  "#6BAA75", // sat
  "#A0522D", // on
  "#D9A57B", // the
  "#8E6BB5", // mat
  "#E07A5F", // because
  "#B0B8C1", // it
  "#4FB0C6", // was
  "#5C5450", // tired.
];
export const VALUE_RGB: number[][] = VALUE_COLORS.map(hexToRgb);

/** Toy meaning map for chapter 2 (SVG pixel coordinates). */
export const WORD_MAP = [
  { word: "cat", x: 150, y: 120 },
  { word: "kitten", x: 190, y: 92 },
  { word: "dog", x: 240, y: 165 },
  { word: "mat", x: 70, y: 200 },
  { word: "tired", x: 80, y: 70 },
];
export const MAP_ORIGIN = { x: 40, y: 230 };
export const MAP_SIZE = { w: 320, h: 260 };
