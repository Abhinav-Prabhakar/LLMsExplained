// Cross-entropy toy for 4.1: loss = −ln p, one full slip = ln 2 ≈ 0.69.

export const LN2 = Math.LN2;
export const P_MIN = 0.01;
export const P_MAX = 0.99;

export function lossFromP(p: number) {
  return -Math.log(p);
}

export function slipsFromLoss(loss: number) {
  return loss / LN2;
}

/** Percent with up to two decimals, trailing zeros trimmed: 50%, 12.5%, 3.13%. */
export function fmtPct(p: number) {
  const pct = p * 100;
  const rounded = Math.round(pct * 100) / 100;
  return `${Number(rounded.toFixed(2))}%`;
}

export type LastMove = "init" | "halve" | "double" | "scrub";

export interface MoveOutcome {
  next: number;
  /** True when the toy's 1% / 99% bound stopped the move short of halving/doubling. */
  capped: boolean;
  /** Actual loss change: rise for halve, fall for double. */
  deltaLoss: number;
}

export function halveOutcome(p: number): MoveOutcome {
  const raw = p / 2;
  const next = Math.max(P_MIN, raw);
  return {
    next,
    capped: raw < P_MIN && raw !== P_MIN,
    deltaLoss: lossFromP(next) - lossFromP(p),
  };
}

export function doubleOutcome(p: number): MoveOutcome {
  const raw = p * 2;
  const next = Math.min(P_MAX, raw);
  return {
    next,
    capped: raw > P_MAX,
    deltaLoss: lossFromP(p) - lossFromP(next),
  };
}

export function moveCaption(kind: "halve" | "double", deltaLoss: number) {
  const d = Math.max(0, deltaLoss).toFixed(2);
  return kind === "halve" ? `Halved: loss rose by ${d}.` : `Doubled: loss fell by ${d}.`;
}

export function captionFor(p: number, last: LastMove, deltaLoss?: number | null) {
  if (p <= 0.01) return "Nearly seven slips (6.64). A 1-in-100 miss stings.";
  if (p >= 0.9) return "Barely a corner of a slip. A 95% guess costs about 0.05.";
  if (Math.abs(p - 0.5) < 1e-9) return "One slip: ln 2 ≈ 0.69 — a coin flip's price.";
  if (last === "halve") return moveCaption("halve", deltaLoss ?? LN2);
  if (last === "double") return moveCaption("double", deltaLoss ?? LN2);
  return "The stack is the loss.";
}
