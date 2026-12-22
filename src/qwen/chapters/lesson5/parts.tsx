/** Shared pure helpers, constants and small drawn pieces for Lesson 5. */

/* ---------- 5.0 Loss ---------- */

/** Cross-entropy of a single target probability: -ln(p). */
export function lossAt(p: number): number {
  return -Math.log(p);
}

export const TAG_CHECK = ["0.223", "1.609", "2.996"] as const;
export const TAG_CORRECT = 1;
export const TAG_NUDGES: readonly string[] = [
  "0.223 is −ln(0.80): a 0.20 share is rarer, so its price is higher.",
  "Right: −ln(0.20) = 1.609. A one-in-five bid costs more than the pinned 0.448392.",
  "2.996 is −ln(0.05): the share is 0.20, one fifth, not one twentieth.",
];
export const TAG_REVEAL =
  "−ln(0.20) = 1.609; the other tear-offs are −ln(0.80) = 0.223 and −ln(0.05) = 2.996.";

/* ---------- 5.1 Backprop ---------- */

export const X_ROWS = [
  [1, 2],
  [0.5, -1],
  [2, 0.5],
  [1, 2],
] as const;

export const DQ = [0.5, -0.25] as const;

export interface Trays {
  bias: [number, number];
  weight: [[number, number], [number, number]];
}

/** Bias and weight trays after n identical dq rows [0.5, -0.25] on the first n x rows. */
export function traysAt(n: number): Trays {
  const count = Math.min(4, Math.max(1, Math.round(n)));
  const rows = X_ROWS.slice(0, count);
  const bias: [number, number] = [DQ[0] * count, DQ[1] * count];
  const s0 = rows.reduce((acc, row) => acc + row[0], 0);
  const s1 = rows.reduce((acc, row) => acc + row[1], 0);
  return {
    bias,
    weight: [
      [s0 * DQ[0], s0 * DQ[1]],
      [s1 * DQ[0], s1 * DQ[1]],
    ],
  };
}

/** Three decimals with a true minus sign, no leading plus: 0.5 -> "0.500", -0.25 -> "−0.250". */
export function f3(v: number): string {
  const abs = Math.abs(v);
  const body = abs < 0.0005 ? "0.000" : abs.toFixed(3);
  return v < -0.0005 ? `−${body}` : body;
}

export type LidId = "one" | "three" | "two";

export interface LidOption {
  id: LidId;
  label: string;
  nudge: string;
}

export const LIDS: readonly LidOption[] = [
  {
    id: "one",
    label: "[0.5, −0.25]",
    nudge: "That is one token's row; three identical dq rows sum to three times as much.",
  },
  {
    id: "three",
    label: "[1.5, −0.75]",
    nudge: "Right: three rows of [0.5, −0.25] sum to [1.5, −0.75]; the bias tray ignores x.",
  },
  {
    id: "two",
    label: "[1.0, −0.5]",
    nudge: "That is the sum for two rows; the check has three.",
  },
];

export const LID_CORRECT: LidId = "three";
export const LID_REVEAL = "dL/dbq = [0.5, −0.25] + [0.5, −0.25] + [0.5, −0.25] = [1.5, −0.75].";

/* ---------- 5.2 AdamW ---------- */

export const LAB_RECIPE = {
  steps: 700,
  warmup: 40,
  peak: 3e-3,
  floorPct: 10,
  wd: 0.01,
  b1: 0.9,
  b2: 0.999,
  eps: 1e-8,
} as const;

export interface AdamwStepOut {
  m: number;
  v: number;
  mHat: number;
  vHat: number;
  ratio: number;
  nextW: number;
}

/** One fresh-ledger AdamW step at step 1 (bias correction applied, decoupled decay). */
export function adamwStep(w: number, grad: number, lr: number, wd: number): AdamwStepOut {
  const b1 = LAB_RECIPE.b1;
  const b2 = LAB_RECIPE.b2;
  const eps = LAB_RECIPE.eps;
  const m = (1 - b1) * grad;
  const v = (1 - b2) * grad ** 2;
  const mHat = m / (1 - b1);
  const vHat = v / (1 - b2);
  const ratio = mHat / (Math.sqrt(vHat) + eps);
  const nextW = w - lr * (ratio + wd * w);
  return { m, v, mHat, vHat, ratio, nextW };
}

export const ADAMW_CHECK = ["0.4995", "0.3995", "0.3915"] as const;
export const ADAMW_CORRECT = 1;
export const ADAMW_NUDGES: readonly string[] = [
  "That keeps only the decay; the adaptive step also takes lr.",
  "Right: fresh ledgers make m̂/(√v̂ + eps) = 1, so 0.50 − 0.10 × (1 + 0.01 × 0.50) = 0.3995.",
  "That takes too much: the adaptive step is 0.10 and the decay is only 0.0005.",
];
export const ADAMW_REVEAL =
  "w ← w − lr × (m̂ / (√v̂ + eps) + wd × w) = 0.50 − 0.10 × (1 + 0.005) = 0.3995.";

/* ---------- 5.3 Playback toy ticket (fixed, independent of the run JSON) ---------- */

export const TOY_INPUT = "the lantern";
export const TOY_BYTES: readonly string[] = [...TOY_INPUT].map((ch) => (ch === " " ? "␣" : ch));
export const TOY_TARGETS = ["e", "␣", "l"] as const;
export type ToyTarget = (typeof TOY_TARGETS)[number];
export const TOY_CORRECT: ToyTarget = "␣";
export const TOY_NUDGES: Record<ToyTarget, string> = {
  e: "e is the current input byte; the target is the byte that comes next.",
  "␣": "Right: slot 2 holds e, so the target is the next byte, the space ␣.",
  l: "l sits at slot 4; the byte right after slot 2 is the space.",
};
export const TOY_REVEAL = "Next-byte targets pair slot k with slot k + 1: slot 2 (e) → slot 3 (␣).";

/* ---------- Drawn mint tick + word ---------- */

export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`qw5-tick ${className}`.trim()}
      viewBox="0 0 20 18"
      aria-hidden="true"
      focusable="false"
    >
      <path className="qw5-tick-halo" d="M3 10 L8 15 L17 3" />
      <path className="qw5-tick-line" d="M3 10 L8 15 L17 3" />
    </svg>
  );
}

/** Mint drawn tick paired with the visible word "right" (never colour alone). */
export function RightStamp({ className = "" }: { className?: string }) {
  return (
    <span className={`qw5-stamp ${className}`.trim()}>
      <Tick />
      <span className="qw5-stamp-word">right</span>
    </span>
  );
}
