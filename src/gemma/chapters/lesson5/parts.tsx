import type { PathSpec } from "../../../lib/rough";
import { CANONICAL } from "../../data";

/** Shared pure helpers and small doodles for the Lesson 5 chapters. */

export function lossOf(p: number): number {
  return -Math.log(p);
}

export function pplOf(loss: number): number {
  return Math.exp(loss);
}

export function fmt2(v: number): string {
  return v.toFixed(2);
}

export function fmt3(v: number): string {
  return v.toFixed(3);
}

/** Slope of c * tanh(x / c) with c = 50: 1 - tanh^2(x / 50). */
export function probeSlope(z: number): number {
  return 1 - Math.tanh(z / 50) ** 2;
}

export const SLOPE_DOTS = [
  { z: 50, s: "0.420" },
  { z: 100, s: "0.071" },
] as const;

export const CAP30_NOTE = "cap 30 at 45 → 0.181";

export interface BackpropTab {
  id: string;
  label: string;
  headline: string;
  monoLines: string[];
  note: string;
  announce: string;
}

const GRAD_STR = `[${CANONICAL.grad.map((v) => v.toFixed(3)).join(", ")}]`;

/** DOM order = travel order, loss back to input. */
export const BACKPROP_TABS: BackpropTab[] = [
  {
    id: "softmax",
    label: "softmax",
    headline: "p - onehot",
    monoLines: [`dlogits ${GRAD_STR}`, `target " lens" at index 0`],
    note: "loss 0.823",
    announce: `softmax: cross-entropy gradient on the six logits, ${GRAD_STR}.`,
  },
  {
    id: "final-cap",
    label: "final cap 30",
    headline: "cap slope at the target",
    monoLines: [
      "logits = 30·tanh(raw/30)",
      "slope 1 - tanh²(raw/30)",
      "-0.561 × (1 - tanh²(3.1/30)) = -0.555",
    ],
    note: "at raw 45, cap 30: 0.181",
    announce:
      "Final cap 30: slope 1 minus tanh squared of raw over 30. At logit 3.1 the target blame becomes -0.555.",
  },
  {
    id: "tied-emb",
    label: "tied emb",
    headline: "raw catalog rows, no lm_head",
    monoLines: ["logits = x_norm @ emb.T", "emb (256, 64) shared"],
    note: "same table as the entry catalog",
    announce:
      "Tied embedding: raw catalog rows, no separate lm_head. Blame lands in the same table the lookup used.",
  },
  {
    id: "post-norm",
    label: "post-norm",
    headline: "gain (1 + w), no mean",
    monoLines: ["rmsnorm: x / sqrt(mean(x²) + eps) × (1 + w)", "eps 1e-6"],
    note: "residual path + norm path",
    announce:
      "Post-norm: unit-offset gain (1 + w), no mean subtraction. Blame returns through the norm and the residual path.",
  },
  {
    id: "geglu",
    label: "GeGLU",
    headline: "gate times up, then down",
    monoLines: ["gelu_tanh(z @ w_gate) × (z @ w_up), then @ w_down"],
    note: "no bias vectors",
    announce: "GeGLU: tanh-GELU gate times the up path, then down. No bias vectors.",
  },
  {
    id: "attn-cap",
    label: "attention softcap 50",
    headline: "s = 50·tanh(s/50)",
    monoLines: ["slope 1 - tanh²(s/50)", "s = 50: 0.420", "s = 100: 0.071"],
    note: "mask comes after the cap",
    announce:
      "Attention softcap 50: slope 1 minus tanh squared of s over 50. 0.420 at s 50, 0.071 at s 100. The mask comes after the cap.",
  },
];

/* ---------- Lesson 5.2: the lab's own recipe (not a Gemma 2 setting) ---------- */

export const LAB_RECIPE = {
  warm: 50,
  total: 800,
  peak: 3e-3,
  floor: 0.1,
  b1: 0.9,
  b2: 0.999,
  eps: 1e-8,
} as const;

export const STOPS = [
  0.01, 0.02, 0.03, 0.04, 0.049, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
] as const;

export const LR_STEPS = [0, 25, 50, 400, 800] as const;
export const LR_READINGS = [0.0, 0.0015, 0.003, 0.00179, 0.0003] as const;

export function adamwStep(
  w: number,
  g: number,
  lr: number,
  wd: number,
  m = 0,
  v = 0,
  b1: number = LAB_RECIPE.b1,
  b2: number = LAB_RECIPE.b2,
  eps: number = LAB_RECIPE.eps,
  t = 1
): number {
  const m1 = b1 * m + (1 - b1) * g;
  const v1 = b2 * v + (1 - b2) * g * g;
  const mhat = m1 / (1 - b1 ** t);
  const vhat = v1 / (1 - b2 ** t);
  return w - lr * wd * w - (lr * mhat) / (Math.sqrt(vhat) + eps);
}

/** Trim trailing zeros from six decimals: 0.489950 -> "0.48995". */
export function fmtW(v: number): string {
  return v
    .toFixed(6)
    .replace(/0+$/, "")
    .replace(/\.$/, "");
}

export function goalPass(lr: number, wd: number): boolean {
  return Math.abs(wd - 0.01) < 1e-9 && adamwStep(0.5, 0.8, lr, wd) < 0.45;
}

/* ---------- Lesson 5.3: fixed toy batch slip (never reads the run file) ---------- */

export const SLIP_X = "the glassblower shaped th";
export const SLIP_Y = "he glassblower shaped the";

export const SLIP_ROWS = [
  { label: "x", value: SLIP_X },
  { label: "y", value: SLIP_Y },
  { label: "step", value: "training-step counter" },
  { label: "loss", value: "one surprise number" },
] as const;

export function fmtLoss(l: number): string {
  return l.toFixed(2);
}

export function fmtProb(p: number): string {
  return p.toFixed(3);
}

export function currentCpIndex(checkpoints: readonly { step: number }[], step: number): number {
  let best = 0;
  for (let i = 0; i < checkpoints.length; i++) {
    if (checkpoints[i].step <= step) best = i;
  }
  return best;
}

export function topIndex(probs: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
}

/** Y-axis tick labels, already formatted to two decimals: [max, half, 0] or [max, 0]. */
export function lossTickLabels(
  lossSteps: readonly [number, number][],
  compact = false
): string[] {
  const max = Math.max(...lossSteps.map(([, l]) => l));
  return compact
    ? [max.toFixed(2), "0.00"]
    : [max.toFixed(2), (max / 2).toFixed(2), "0.00"];
}

/* ---------- Shared drawing helpers ---------- */

export function RoughPaths({
  paths,
  className,
  viewBox,
  preserveAspectRatio = "none",
}: {
  paths: PathSpec[];
  className?: string;
  viewBox: string;
  preserveAspectRatio?: string;
}) {
  return (
    <svg
      className={className}
      viewBox={viewBox}
      preserveAspectRatio={preserveAspectRatio}
      aria-hidden="true"
      focusable="false"
    >
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill={p.fill}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

/** Mint hand-drawn tick used by every Lesson 5 check. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg className={`gm5-tick ${className}`.trim()} viewBox="0 0 20 18" aria-hidden="true" focusable="false">
      <path className="gm5-tick-halo" d="M3 10 L8 15 L17 3" />
      <path className="gm5-tick-line" d="M3 10 L8 15 L17 3" />
    </svg>
  );
}
