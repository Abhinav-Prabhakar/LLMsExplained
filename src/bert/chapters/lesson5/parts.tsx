import { softmaxAt } from "../../data";

/* ============================================================
   5.0 — MLM loss
   ============================================================ */

export const TOKENS = [
  "[CLS]",
  "the",
  "cat",
  "sat",
  "on",
  "the",
  "[MASK]",
  "because",
  "it",
  "was",
  "tired",
  "[SEP]",
];

export const TARGET_P = [
  0.31, 0.74, 0.61, 0.52, 0.58, 0.66, 0.44356851, 0.29, 0.47, 0.56, 0.35, 0.24,
];

export const LOSS = TARGET_P.map((p) => -Math.log(p));

export const PRIORITY = [6, 2, 10, 3];

export function slotCount(rate: number): number {
  if (rate === 0) return 0;
  return Math.min(PRIORITY.length, Math.max(1, Math.round((12 * rate) / 100)));
}

export function punched(rate: number): number[] {
  return PRIORITY.slice(0, slotCount(rate));
}

export function meanLoss(rate: number): string {
  const slots = punched(rate);
  if (slots.length === 0) return "—";
  const total = slots.reduce((sum, i) => sum + LOSS[i], 0);
  return (total / slots.length).toFixed(3);
}

export const canonicalProbs = softmaxAt(1);

/* ============================================================
   5.1 — Tie back
   ============================================================ */

export interface Slip {
  pos: number;
  v: number[];
}

export const SLIPS: Record<number, Slip[]> = {
  1: [
    { pos: 0, v: [1, 2, 0, -1] },
    { pos: 2, v: [0, 1, 3, 2] },
  ],
  4: [{ pos: 1, v: [0.5, 0.5, 0.5, 0.5] }],
};

export function slipsFor(h: number, inputOn: boolean): Slip[] {
  return inputOn ? SLIPS[h] ?? [] : [];
}

export function showDec(h: number, inputOn: boolean, decoderOn: boolean): boolean {
  return decoderOn && inputOn && (h === 1 || h === 4);
}

export function sumFor(h: number, inputOn: boolean): string[] {
  const sums = [0, 0, 0, 0];
  for (const slip of slipsFor(h, inputOn)) {
    slip.v.forEach((value, i) => {
      sums[i] += value;
    });
  }
  return sums.map((value) => value.toFixed(1));
}

export function nonzero(inputOn: boolean): string {
  return inputOn ? "1, 4" : "—";
}

/* ============================================================
   5.2 — Optimizer
   ============================================================ */

export const TOTAL = 1_000_000;

export function fmtLr(v: number): string {
  return v <= 0 ? "0" : v.toExponential(2);
}

export function lrAt(
  step: number,
  peak: number,
  warmup: number,
  decayOn: boolean,
  warmupOn: boolean,
  total = TOTAL
): number {
  if (warmupOn && warmup > 0 && step < warmup) return (peak * step) / warmup;
  if (decayOn) {
    const w = warmupOn ? warmup : 0;
    return peak * Math.max(0, (total - step) / (total - w));
  }
  return peak;
}

export type Phase = "Warm-up" | "Peak" | "Decay" | "End";

export function phaseAt(
  step: number,
  warmup: number,
  decayOn: boolean,
  warmupOn: boolean,
  total = TOTAL
): Phase {
  if (warmupOn && warmup > 0 && step < warmup) return "Warm-up";
  if (step >= total) return "End";
  if (warmupOn && warmup > 0 && step === warmup) return "Peak";
  if (!decayOn) return "Peak";
  if (!(warmupOn && warmup > 0) && step === 0) return "Peak";
  return "Decay";
}

export function toyW(wd: number): number {
  let w = 1.0;
  let m = 0.0;
  let v = 0.0;
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const t = 1;
  const g = 0.5;
  const lr = 0.05;
  w -= lr * wd * w;
  m = b1 * m + (1 - b1) * g;
  v = b2 * v + (1 - b2) * g * g;
  const mHat = m / (1 - Math.pow(b1, t));
  const vHat = v / (1 - Math.pow(b2, t));
  w -= (lr * mHat) / (Math.sqrt(vHat) + eps);
  return w;
}

export interface SchedulePoint {
  x: number;
  y: number;
}

export function schedulePoints(
  peak: number,
  warmup: number,
  decayOn: boolean,
  warmupOn: boolean,
  total: number,
  xMax: number
): SchedulePoint[] {
  const xs = new Set<number>([0, xMax]);
  if (warmupOn && warmup > 0 && warmup < xMax) xs.add(warmup);
  return [...xs]
    .sort((a, b) => a - b)
    .map((x) => ({ x, y: lrAt(x, peak, warmup, decayOn, warmupOn, total) }));
}

export function kLabel(warmup: number): string {
  if (warmup === 0) return "0";
  if (warmup % 1000 === 0) return `${warmup / 1000}k`;
  return `${(warmup / 1000).toFixed(1)}k`;
}

/* ============================================================
   5.3 — Train
   ============================================================ */

export interface TinyRunCheckpoint {
  step: number;
  loss: number;
  sample: string;
  fill: {
    masked: string;
    prediction: string;
    target: string;
  };
}

export interface TinyRun {
  config: {
    vocab_size: number;
    hidden_size: number;
    n_layers: number;
    n_heads: number;
    intermediate_size: number;
    max_position_embeddings: number;
    params: number;
  };
  corpus: string;
  loss_steps: number[][];
  checkpoints: TinyRunCheckpoint[];
  final_loss: number;
  fill_test: {
    masked: string;
    target: string;
    prediction: string;
    candidates: string[];
    probs: number[];
  };
}

export const fmtLoss = (v: number): string => v.toFixed(3);
export const fmtProb = (v: number): string => v.toFixed(3);

export function nearestLoss(lossSteps: number[][], step: number): [number, number] {
  let best: [number, number] = [lossSteps[0][0], lossSteps[0][1]];
  let bestDist = Math.abs(best[0] - step);
  for (const entry of lossSteps) {
    const candidate: [number, number] = [entry[0], entry[1]];
    const dist = Math.abs(candidate[0] - step);
    if (dist < bestDist) {
      best = candidate;
      bestDist = dist;
    }
  }
  return best;
}

export function checkpointFor(
  checkpoints: TinyRunCheckpoint[],
  step: number
): TinyRunCheckpoint {
  let active = checkpoints[0];
  for (const cp of checkpoints) {
    if (cp.step <= step) active = cp;
  }
  return active;
}

export function lossAt(lossSteps: number[][], step: number): number {
  return nearestLoss(lossSteps, step)[1];
}

/** Map the real run's loss points into an SVG polyline `points` string. */
export function buildCurve(
  lossSteps: number[][],
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  yMax: number
): string {
  const firstStep = lossSteps[0][0];
  const lastStep = lossSteps[lossSteps.length - 1][0];
  const span = Math.max(1, lastStep - firstStep);
  return lossSteps
    .map(([s, l]) => {
      const x = x0 + ((s - firstStep) / span) * (x1 - x0);
      const y = y0 + ((yMax - l) / yMax) * (y1 - y0);
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}
