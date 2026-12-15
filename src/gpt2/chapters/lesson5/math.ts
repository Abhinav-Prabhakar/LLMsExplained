// Pure helpers for Lesson 5 — loss, backprop, AdamW and the training run.
// Kept out of the components so every number can be reproduced in the console.

// ---------------------------------------------------------------- 5.0 Loss
export const L5_TOKENS = [" mat", " rug", " floor", " sofa", " bed", " moon"] as const;
export const L5_LOGITS = [3.0, 2.4, 2.0, 1.5, 1.0, 0.2] as const;
/** Canonical non-target probabilities divided by their sum (0.5719). */
export const OTHER_RATIO = [0.4108, 0.2754, 0.167, 0.1013, 0.0455] as const;
export const LOG_SUM_OTHERS = 3.28966;
export const P_MIN = 0.001;
export const P_MAX = 1;
const TICK_EPS = 0.0006;
const SNAP_EPS = 0.004;

export interface Tick {
  id: "rare" | "split" | "certain";
  value: number;
  long: string;
  short: string;
  note: string;
}

export const TICKS: readonly Tick[] = [
  {
    id: "rare",
    value: 0.026,
    long: 'rare · 0.026 (as likely as " moon")',
    short: "rare 0.026",
    note: 'As likely as " moon" was: loss 3.650.',
  },
  {
    id: "split",
    value: 0.4281,
    long: "split · 0.428 (the real model)",
    short: "split 0.428",
    note: "The real split: loss 0.848, perplexity 2.34.",
  },
  {
    id: "certain",
    value: 1,
    long: "certain · 1.000 (p = 1)",
    short: "certain 1.000",
    note: "p = 1 → -ln 1 = 0. Zero surprise.",
  },
];

export type EyebrowPose = "flat" | "mild" | "high" | "hairline";
export type BandKey = "certain" | "calm" | "mild" | "up" | "rare";

export interface Scoop {
  probs: number[];
  loss: number;
  ppl: number;
  impliedLogit: number;
}

export function clampP(p: number): number {
  return Math.min(P_MAX, Math.max(P_MIN, p));
}

/** Round to the slider's 0.0001 grid so keys, drag and buttons agree. */
export function roundP(p: number): number {
  return Math.round(clampP(p) * 10000) / 10000;
}

export function scoop(pMatRaw: number): Scoop {
  const pMat = clampP(pMatRaw);
  const probs = [pMat, ...OTHER_RATIO.map((r) => (1 - pMat) * r)];
  const loss = Math.max(0, -Math.log(pMat));
  const ppl = 1 / pMat;
  const impliedLogit = pMat >= 1 - 1e-12 ? Infinity : Math.log(pMat / (1 - pMat)) + LOG_SUM_OTHERS;
  return { probs, loss, ppl, impliedLogit };
}

export function bandOf(pMat: number): { key: BandKey; pose: EyebrowPose; caption: string } {
  if (pMat >= 1 - 1e-9) {
    return { key: "certain", pose: "flat", caption: "No surprise: certain, and right." };
  }
  if (pMat >= 0.8) {
    return { key: "calm", pose: "flat", caption: 'Calm: " mat" was nearly certain.' };
  }
  if (pMat >= 0.2) {
    return { key: "mild", pose: "mild", caption: 'Mild surprise: " mat" got a real share.' };
  }
  if (pMat >= 0.03) {
    return { key: "up", pose: "high", caption: 'Eyebrows up: the model barely expected " mat".' };
  }
  return { key: "rare", pose: "hairline", caption: "Rare and right: the eyebrow hits the ceiling." };
}

export function activeTick(pMat: number): Tick | null {
  for (const t of TICKS) if (Math.abs(pMat - t.value) < TICK_EPS) return t;
  return null;
}

export function snapTick(pMat: number): number {
  let best: Tick | null = null;
  let bestDist = SNAP_EPS;
  for (const t of TICKS) {
    const d = Math.abs(pMat - t.value);
    if (d <= bestDist) {
      best = t;
      bestDist = d;
    }
  }
  return best ? best.value : pMat;
}

export function needleAngle(loss: number): number {
  return -70 + (loss / 7) * 140;
}

export function impliedLogitText(v: number): string {
  return Number.isFinite(v) ? v.toFixed(2) : "+∞";
}

export function fmtPct(p: number): string {
  return `${(p * 100).toFixed(1)}%`;
}

// ------------------------------------------------------------ 5.1 Backprop
export const BP_LOGITS = [3.0, 2.4, 2.0, 1.5, 1.0, 0.2] as const;
export const BP_TOKEN_LABELS = ['" mat"', '" rug"', '" floor"', '" sofa"', '" bed"', '" moon"'] as const;
export const BP_H = [1.5, 1.0] as const;
export const BP_W: readonly (readonly [number, number])[] = [
  [1.0, 1.5],
  [1.2, 0.6],
  [0.8, 0.8],
  [1.0, 0.0],
  [0.4, 0.4],
  [0.2, -0.1],
];

export function softmax(logits: readonly number[]): number[] {
  const m = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - m));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / s);
}

export function ceGrad(probs: readonly number[], target: number): number[] {
  return probs.map((p, i) => p - (i === target ? 1 : 0));
}

export const BP_PROBS = softmax(BP_LOGITS);
export const BP_DLOGITS = ceGrad(BP_PROBS, 0);

export function toyChain() {
  const h = [...BP_H];
  const W = BP_W.map((r) => [...r]);
  const dlogits = BP_DLOGITS;
  const dh = [0, 1].map((k) => dlogits.reduce((acc, d, i) => acc + d * W[i][k], 0));
  const dW = dlogits.map((d) => [d * h[0], d * h[1]]);
  return { h, W, dlogits, dh, dW };
}

export const BP_SIGNED = [
  "-0.572",
  "+0.235",
  "+0.157",
  "+0.096",
  "+0.058",
  "+0.026",
] as const;

// -------------------------------------------------------------- 5.2 AdamW
export const BETA1 = 0.9;
export const BETA2 = 0.999;
export const ADAM_EPS = 1e-8;
export const CLOCK_WARMUP = 8;
export const CLOCK_TOTAL = 40;

export interface AdamState {
  w: number;
  m: number;
  v: number;
}
export interface SgdState {
  w: number;
}

export function lossOf(w: number): number {
  return 0.1 * (w - 3) * (w - 3);
}

export function slopeOf(w: number): number {
  return 0.2 * (w - 3);
}

/** LR clock multiplier (peak = 1): linear warmup then cosine to 10%. */
export function lrMult(step: number, warmup = CLOCK_WARMUP, total = CLOCK_TOTAL): number {
  if (step < warmup) return (step + 1) / warmup;
  const x = (step - warmup) / (total - 1 - warmup);
  return 0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * x));
}

export function lrAt(step: number, peak: number, warmup = CLOCK_WARMUP, total = CLOCK_TOTAL): number {
  if (step < warmup) return (peak * (step + 1)) / warmup;
  const x = (step - warmup) / (total - 1 - warmup);
  return peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * x)));
}

export function adamwStep(st: AdamState, g: number, k: number, lr: number, wd: number): AdamState {
  const m = BETA1 * st.m + (1 - BETA1) * g;
  const v = BETA2 * st.v + (1 - BETA2) * g * g;
  const mHat = m / (1 - Math.pow(BETA1, k));
  const vHat = v / (1 - Math.pow(BETA2, k));
  const decayed = st.w * (1 - lr * wd);
  const w = decayed - (lr * mHat) / (Math.sqrt(vHat) + ADAM_EPS);
  return { w, m, v };
}

export function sgdStep(st: SgdState, lr: number): SgdState {
  return { w: st.w - lr * slopeOf(st.w) };
}

export interface SimState {
  adam: AdamState;
  sgd: SgdState;
  t: number;
  n: number;
  adamTrail: number[];
  sgdTrail: number[];
}

export function initialSim(): SimState {
  return {
    adam: { w: 0, m: 0, v: 0 },
    sgd: { w: 0 },
    t: 0,
    n: 0,
    adamTrail: [],
    sgdTrail: [],
  };
}

/** Advance the two walkers by up to `steps` (stops early when the clock runs out). */
export function advanceSim(sim: SimState, lr: number, wd: number, clockOn: boolean, steps: number): SimState[] {
  const out: SimState[] = [];
  let cur = sim;
  for (let i = 0; i < steps; i++) {
    if (clockOn && cur.t >= CLOCK_TOTAL) break;
    const lrEff = clockOn ? lrAt(cur.t, lr, CLOCK_WARMUP, CLOCK_TOTAL) : lr;
    const k = cur.n + 1;
    const adam = adamwStep(cur.adam, slopeOf(cur.adam.w), k, lrEff, wd);
    const sgd = sgdStep(cur.sgd, lrEff);
    cur = {
      adam,
      sgd,
      t: clockOn ? Math.min(CLOCK_TOTAL, cur.t + 1) : cur.t,
      n: k,
      adamTrail: [...cur.adamTrail, adam.w],
      sgdTrail: [...cur.sgdTrail, sgd.w],
    };
    out.push(cur);
  }
  return out;
}

/** Steady AdamW (no clock) from w = 0 — used by the two-lever check. */
export function steadyRun(lr: number, wd: number, steps: number): number[] {
  const sim = advanceSim(initialSim(), lr, wd, false, steps);
  return [0, ...sim.map((s) => s.adam.w)];
}

// --------------------------------------------------------------- 5.3 Train
export type ByteWindow = { x: number[]; y: number[]; pos: number };

/** Printable ASCII kept, space → ␣, newline → ↵, anything else → ·. */
export function byteGlyph(b: number): string {
  if (b === 32) return "␣";
  if (b === 10) return "↵";
  if (b >= 33 && b <= 126) return String.fromCharCode(b);
  return "·";
}

/** Keep newlines, turn tabs into two spaces, other C0 controls into ·. */
export function cleanSample(s: string): string {
  let out = "";
  for (const ch of s) {
    const code = ch.codePointAt(0) ?? 32;
    if (ch === "\n") out += "\n";
    else if (ch === "\t") out += "  ";
    else if (code < 32 || code === 127) out += "·";
    else out += ch;
  }
  return out;
}

export function repeatBytes(bytes: Uint8Array): Uint8Array {
  if (bytes.length >= 30) return bytes;
  const copies = Math.max(2, Math.ceil(60 / Math.max(1, bytes.length)));
  const out = new Uint8Array(bytes.length * copies);
  for (let i = 0; i < copies; i++) out.set(bytes, i * bytes.length);
  return out;
}

export const BATCH_WIN = 24;

export function batchWindow(bytes: Uint8Array, playIdx: number, n: number): ByteWindow {
  const maxPos = Math.max(0, bytes.length - BATCH_WIN - 1);
  const pos = Math.min(maxPos, Math.floor((playIdx / Math.max(1, n - 1)) * maxPos));
  const x = Array.from(bytes.slice(pos, pos + BATCH_WIN));
  const y = Array.from(bytes.slice(pos + 1, pos + 1 + BATCH_WIN));
  return { x, y, pos };
}

/** The 8-cell spot-the-bug excerpt (`the cat `). */
export const EXCERPT_X = ["t", "h", "e", "␣", "c", "a", "t", "␣"] as const;
export const EXCERPT_Y_BUG = ["t", "h", "e", "␣", "c", "a", "t", "␣"] as const;
export const EXCERPT_Y_FIXED = ["h", "e", "␣", "c", "a", "t", "␣", "s"] as const;
