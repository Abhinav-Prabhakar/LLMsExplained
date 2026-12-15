// 4.6: three beads race twelve moves down the same toy valley.
// Hand-tuned settings for this 1-D toy, not a universal ranking.

import { valleyLoss } from "./valley";

export const RACE_STEPS = 12;
export const GOVERNED_PEAK = 0.7;
export const WARMUP_STEPS = 3;

export interface RaceLane {
  w: number[];
  loss: number[];
}

export function clockLr(t: number, peak = GOVERNED_PEAK, warm = WARMUP_STEPS, steps = RACE_STEPS) {
  if (t <= 0) return 0;
  if (t <= warm) return (peak * t) / warm;
  if (t > steps) return 0.1 * peak;
  const k = t - warm;
  const n = steps - warm;
  const floor = 0.1 * peak;
  return floor + ((peak - floor) / 2) * (1 + Math.cos((Math.PI * k) / n));
}

export function simulatePlain(steps = RACE_STEPS, lr = 0.08): number[] {
  const ws = [0];
  let w = 0;
  for (let i = 0; i < steps; i++) {
    w = w - lr * (w - 4);
    ws.push(w);
  }
  return ws;
}

export function simulateBallast(steps = RACE_STEPS, lr = 0.05, ring = 0.9): number[] {
  const ws = [0];
  let w = 0;
  let v = 0;
  for (let i = 0; i < steps; i++) {
    v = ring * v + (w - 4);
    w = w - lr * v;
    ws.push(w);
  }
  return ws;
}

export function simulateGoverned(
  steps = RACE_STEPS,
  peak = GOVERNED_PEAK,
  warm = WARMUP_STEPS
): { w: number[]; lr: number[] } {
  const ws = [0];
  const lrs: number[] = [];
  let w = 0;
  let m = 0;
  let v = 0;
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  for (let t = 1; t <= steps; t++) {
    const g = w - 4;
    m = b1 * m + (1 - b1) * g;
    v = b2 * v + (1 - b2) * g * g;
    const mHat = m / (1 - Math.pow(b1, t));
    const vHat = v / (1 - Math.pow(b2, t));
    const lr = clockLr(t, peak, warm, steps);
    w = w - (lr * mHat) / (Math.sqrt(vHat) + eps);
    lrs.push(lr);
    ws.push(w);
  }
  return { w: ws, lr: lrs };
}

function lane(ws: number[]): RaceLane {
  return { w: ws, loss: ws.map(valleyLoss) };
}

const governed = simulateGoverned();

export const RACE: {
  plain: RaceLane;
  ballast: RaceLane;
  governed: RaceLane;
  clockLr: number[];
} = {
  plain: lane(simulatePlain()),
  ballast: lane(simulateBallast()),
  governed: lane(governed.w),
  clockLr: governed.lr,
};

/** Governed losses keep three decimals only once they drop under 0.01. */
export function fmtGovernedLoss(loss: number) {
  return loss >= 0.01 ? loss.toFixed(2) : loss.toFixed(3);
}

export function fmtPlainLoss(loss: number) {
  return loss.toFixed(2);
}

export function clockAngle(step: number, steps = RACE_STEPS, warm = WARMUP_STEPS) {
  if (step <= 0) return 0;
  if (step <= warm) return (90 * step) / warm;
  const k = Math.min(step, steps) - warm;
  return 90 + (60 * k) / (steps - warm);
}
