// 4.7: six training loops with lr = 2.0 on the fixed toy A (mat vs moon).
// Built once at module load; the UI just indexes rows.

import { fmtNum, lossFromW, roundPercents, sigmoid } from "./toy";

export const N_LOOPS = 6;
export const LR = 2.0;

export interface TrajectoryRow {
  step: number;
  w: number;
  p: number;
  loss: number;
  slope: number;
  pctMat: number;
  pctMoon: number;
  wText: string;
  lossText: string;
}

export function buildTrajectory(loops = N_LOOPS, lr = LR): TrajectoryRow[] {
  let w = -Math.LN2;
  const rows: TrajectoryRow[] = [];
  for (let t = 0; t <= loops; t++) {
    const p = sigmoid(w);
    const loss = lossFromW(w);
    const [pctMat, pctMoon] = roundPercents(p);
    rows.push({
      step: t,
      w,
      p,
      loss,
      slope: p - 1,
      pctMat,
      pctMoon,
      wText: fmtNum(w, 2),
      lossText: loss.toFixed(2),
    });
    w = w - lr * (p - 1);
  }
  return rows;
}

export const TRAJECTORY = buildTrajectory();
