// 3.2 Causal attention helpers — illustrative scores, real behaviour.
import { fmtTrim } from "./data";

/** Causal raw scores: rows are readers 1..5, columns are open sources (left to itself). */
export const RAW_ROWS: number[][] = [
  [2],
  [4, 6],
  [2, 8, 6],
  [1, 5, 7, 3],
  [2, 4, 10, 6, 8],
];

export const TOY_HEAD_DIM = 4;
export const TOY_SCALE = Math.sqrt(TOY_HEAD_DIM); // 2

export function softmax(xs: number[]): number[] {
  const m = Math.max(...xs);
  const exps = xs.map((x) => Math.exp(x - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function scaleRow(raw: number[], headDim = TOY_HEAD_DIM): number[] {
  const d = Math.sqrt(headDim);
  return raw.map((x) => x / d);
}

export function rowWeights(raw: number[], headDim = TOY_HEAD_DIM): number[] {
  return softmax(scaleRow(raw, headDim));
}

/** Largest-remainder rounding to thousandths so every printed row sums to exactly 1.000. */
export function roundThousandths(ps: number[]): number[] {
  const scaled = ps.map((p) => p * 1000);
  const floors = scaled.map((v) => Math.floor(v));
  let remaining = 1000 - floors.reduce((a, b) => a + b, 0);
  const order = scaled
    .map((v, i) => ({ i, frac: v - Math.floor(v) }))
    .sort((a, b) => b.frac - a.frac || a.i - b.i);
  let k = 0;
  while (remaining > 0) {
    floors[order[k % order.length].i] += 1;
    remaining -= 1;
    k += 1;
  }
  return floors; // thousandths
}

export const DISPLAY_WEIGHT_THOUSANDTHS: number[][] = RAW_ROWS.map((row) =>
  roundThousandths(rowWeights(row))
);

export const DISPLAY_WEIGHTS: string[][] = DISPLAY_WEIGHT_THOUSANDTHS.map((row) =>
  row.map((t) => (t / 1000).toFixed(3))
);

export type Notch = "raw" | "half" | "weights";

export const NOTCHES: { id: Notch; label: string; short: string }[] = [
  { id: "raw", label: "raw", short: "raw" },
  { id: "half", label: "÷ 2", short: "half" },
  { id: "weights", label: "weights", short: "weights" },
];

/** Display strings for an open row at a given notch. */
export function rowDisplay(rowIndex: number, notch: Notch): string[] {
  const raw = RAW_ROWS[rowIndex];
  if (notch === "raw") return raw.map((x) => String(x));
  if (notch === "half") return scaleRow(raw).map((x) => fmtTrim(x));
  return DISPLAY_WEIGHTS[rowIndex];
}

/** Open cells per row: 1, 2, 3, 4, 5 → 15 open, 10 shuttered, 25 total. */
export const OPEN_CELL_COUNT = RAW_ROWS.reduce((a, r) => a + r.length, 0);
export const SHUTTERED_CELL_COUNT = 25 - OPEN_CELL_COUNT;

/** Arc thickness in px at the weights notch: 1 + 4 × weight. */
export function arcStroke(weight: number): number {
  return 1 + 4 * weight;
}

/** Weight bar width in px: 3 + 30 × weight. */
export function barWidth(weight: number): number {
  return 3 + 30 * weight;
}

export const CHECK_TARGET = { row: 3, cols: [4, 5] as const };
