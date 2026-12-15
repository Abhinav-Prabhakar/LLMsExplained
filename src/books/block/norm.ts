// 3.1 LayerNorm helpers — pure, verified values.
import { fmtFixed, fmtTrim } from "./data";

export const LN_RAW = [1, 2, 3, 5, 6, 8, 9, 14];
export const LN_SUBTRACT_RANGE = { min: 0, max: 14, step: 0.25 } as const;
export const LN_DIVIDE_RANGE = { min: 0.5, max: 8, step: 0.25 } as const;
export const LN_TOLERANCE = 0.05;

export function mean(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

/** Population standard deviation (÷ n). */
export function std(xs: number[]): number {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) * (x - m), 0) / xs.length);
}

export interface RowState {
  bars: number[];
  mean: number;
  spread: number;
  std: number;
  centred: number[];
  scaled: number[];
  meanHit: boolean;
  spreadHit: boolean;
  hit: boolean;
}

export function normaliseRow(raw: number[], subtract: number, divide: number): RowState {
  const centred = raw.map((x) => x - subtract);
  const m = mean(centred);
  const s = std(centred);
  const scaled = centred.map((x) => x / divide);
  const spread = s / divide;
  const meanHit = Math.abs(m) <= LN_TOLERANCE;
  const spreadHit = Math.abs(spread - 1) <= LN_TOLERANCE;
  return { bars: scaled, mean: m, std: s, spread, centred, scaled, meanHit, spreadHit, hit: meanHit && spreadHit };
}

export function formatRow(xs: number[]): string[] {
  return xs.map((x) => fmtTrim(x));
}

export const CHECK_ROWS = [
  { id: "A", label: "A", values: [2, 2, 2, 2, 2, 2, 2, 2] },
  { id: "B", label: "B", values: [-1, -1, -1, -1, 1, 1, 1, 1] },
  { id: "C", label: "C", values: [0, 0, 0, 0, 1, 1, 1, 1] },
] as const;

export function ledgerRow(xs: number[]): string {
  return xs.map((x) => fmtTrim(x)).join(" ");
}

export function readout(n: number): string {
  return fmtFixed(n, 2);
}
