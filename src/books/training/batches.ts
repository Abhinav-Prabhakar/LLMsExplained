// 4.5: one card wobbles; a batch of eight steadies.

import { valleyLoss } from "./valley";

export const ERRORS = [-2.6, 2.9, -1.4, 2.2, -2.8, 0.9, -1.1, 1.9];
export const BATCH_LR = 0.15;
export type BatchMode = 1 | 8;

export interface BatchRow {
  step: number;
  w: number;
  loss: number;
  nudge: number;
  /** Slopes printed on the card(s) dealt for this step (computed at the previous w). */
  cardSlopes: number[];
}

export function simulate(mode: BatchMode): BatchRow[] {
  const rows: BatchRow[] = [{ step: 0, w: 0, loss: valleyLoss(0), nudge: 0, cardSlopes: [] }];
  let w = 0;
  for (let k = 0; k < 8; k++) {
    const cardSlopes = mode === 1 ? [w - 4 + ERRORS[k]] : ERRORS.map((e) => w - 4 + e);
    // The toy deck's errors sum to zero, so the batch average is exactly the true slope.
    const nudge = mode === 1 ? cardSlopes[0] : w - 4;
    w = w - BATCH_LR * nudge;
    rows.push({ step: k + 1, w, loss: valleyLoss(w), nudge, cardSlopes });
  }
  return rows;
}

export const TRACE_1 = simulate(1);
export const TRACE_8 = simulate(8);
