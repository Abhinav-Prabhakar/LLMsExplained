// Pure attention math. No React, no DOM. Covered by attention.test.ts.

export type Vec = number[];

export function dot(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm(a: Vec): number {
  return Math.sqrt(dot(a, a));
}

/** 1 = same direction, 0 = perpendicular, -1 = opposite. */
export function cosine(a: Vec, b: Vec): number {
  const d = norm(a) * norm(b);
  return d === 0 ? 0 : dot(a, b) / d;
}

export function distance(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

export function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

/** Numerically stable softmax: positive values that sum to 1. */
export function softmax(xs: number[]): number[] {
  if (xs.length === 0) return [];
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const total = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / total);
}

/** Sharpness scales the raw scores. >1 pointier, <1 softer, 0 = all equal. */
export function sharpen(scores: number[], sharpness: number): number[] {
  return scores.map((s) => s * sharpness);
}

export function attentionWeights(scores: number[], sharpness = 1): number[] {
  return softmax(sharpen(scores, sharpness));
}

/** Blend vectors by weights: sum_i w_i * v_i. */
export function weightedSum(weights: number[], vectors: Vec[]): Vec {
  if (vectors.length === 0) return [];
  const dim = vectors[0].length;
  const out: number[] = new Array(dim).fill(0);
  weights.forEach((w, i) => {
    for (let d = 0; d < dim; d++) out[d] += w * vectors[i][d];
  });
  return out;
}

/** Indices of the k closest points to points[from], excluding itself, nearest first. */
export function nearestIndices(points: Vec[], from: number, k: number): number[] {
  return points
    .map((p, i) => ({ i, d: distance(points[from], p) }))
    .filter((x) => x.i !== from)
    .sort((a, b) => a.d - b.d)
    .slice(0, k)
    .map((x) => x.i);
}

/**
 * Score between a query arrow and a key arrow, both given as angles (radians).
 * scale * cos(difference): the closer the arrows point the same way, the higher.
 */
export function angleScore(thetaQuery: number, thetaKey: number, scale: number): number {
  return scale * Math.cos(thetaQuery - thetaKey);
}

/** Inverse of angleScore for a given score: the angle whose cosine gives that score. */
export function keyAngleFromScore(score: number, scale: number): number {
  return Math.acos(clamp(score / scale, -1, 1));
}

export function sum(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0);
}

export function formatWeight(w: number): string {
  return w.toFixed(2);
}

export function rgbToHex(rgb: Vec): string {
  return (
    "#" +
    rgb.map((c) => Math.round(clamp(c, 0, 255)).toString(16).padStart(2, "0")).join("")
  );
}

export function hexToRgb(hex: string): Vec {
  const h = hex.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}

/** rgba() string from a hex colour, used for highlighter overlays. */
export function rgba(hex: string, alpha: number): string {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r}, ${g}, ${b}, ${clamp(alpha, 0, 1).toFixed(3)})`;
}
