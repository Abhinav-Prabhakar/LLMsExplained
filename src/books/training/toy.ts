// Fixed toy A for Book 04 (4.0–4.3, 4.7): one dial w = log-odds for "mat".
// p(mat) = sigmoid(w), loss = ln(1 + e^(−w)), slope = p − 1.

export const W_MIN = -2;
export const W_MAX = 4.5;
export const W_UNTRAINED = -Math.LN2; // −0.6931…
export const W_TRAINED = 2.4608; // same endpoint as 4.7's six loops at lr 2.0

export const STATIONS = [
  { id: "A", w: -0.8 },
  { id: "B", w: 0 },
  { id: "C", w: 2 },
] as const;

export type StationId = (typeof STATIONS)[number]["id"];

export function clamp(x: number, lo: number, hi: number) {
  return Math.min(hi, Math.max(lo, x));
}

export function sigmoid(w: number) {
  return 1 / (1 + Math.exp(-w));
}

export function lossFromW(w: number) {
  return Math.log1p(Math.exp(-w));
}

export function twoWordOdds(w: number) {
  const pMat = sigmoid(w);
  const pMoon = 1 - pMat;
  const loss = lossFromW(w);
  const leader: "mat" | "moon" | null = Math.abs(pMat - 0.5) < 1e-12 ? null : pMat > 0.5 ? "mat" : "moon";
  return { pMat, pMoon, loss, leader };
}

/** Whole percents by the largest-remainder method; [matPct, moonPct] always sums to 100. */
export function roundPercents(p: number): [number, number] {
  const raw = [p * 100, (1 - p) * 100];
  const floors = [Math.floor(raw[0]), Math.floor(raw[1])];
  const rem = 100 - floors[0] - floors[1];
  const order = [0, 1].sort((a, b) => raw[b] - floors[b] - (raw[a] - floors[a]) || a - b);
  const out = [floors[0], floors[1]];
  for (let i = 0; i < rem; i++) out[order[i % 2]] += 1;
  return [out[0], out[1]];
}

/** Plain number with a typographic minus and fixed decimals. */
export function fmtNum(x: number, digits = 2) {
  const abs = Math.abs(x).toFixed(digits);
  const negative = x < 0 && Number(abs) !== 0;
  return `${negative ? "−" : ""}${abs}`;
}

/** Signed number with typographic minus/plus, e.g. "−0.380" or "+0.250". */
export function fmtSigned(x: number, digits = 2) {
  const rounded = Number(x.toFixed(digits));
  if (rounded === 0) return (0).toFixed(digits);
  return `${rounded < 0 ? "−" : "+"}${Math.abs(rounded).toFixed(digits)}`;
}

export function curvePath(
  xOf: (w: number) => number,
  yOf: (loss: number) => number,
  w0: number,
  w1: number,
  fn: (w: number) => number,
  samples = 80
) {
  let d = "";
  for (let i = 0; i <= samples; i++) {
    const w = w0 + ((w1 - w0) * i) / samples;
    d += `${i === 0 ? "M" : "L"}${xOf(w).toFixed(2)} ${yOf(fn(w)).toFixed(2)}`;
  }
  return d;
}
