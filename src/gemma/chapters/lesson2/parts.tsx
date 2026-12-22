import type { PathSpec } from "../../../lib/rough";
import { TINY } from "../../data";

/* ---------- Numbers (locale-free; negative zero normalised) ---------- */

export function fixed(v: number, dp: number): string {
  const s = v.toFixed(dp);
  return /^-0\.0+$/.test(s) ? s.slice(1) : s;
}

export const f2 = (v: number) => fixed(v, 2);
export const f3 = (v: number) => fixed(v, 3);
export const f4 = (v: number) => fixed(v, 4);
export const f5 = (v: number) => fixed(v, 5);

/** Signed with a leading space on non-negative values, like NumPy's print. */
export function signed(v: number, dp: number): string {
  const s = fixed(v, dp);
  return s.startsWith("-") ? s : ` ${s}`;
}

export function numpyVec(vals: readonly number[], dp: number): string {
  return `[${vals.map((v) => signed(v, dp)).join(" ")}]`;
}

/* ---------- Shared drawing bits ---------- */

export function RoughPaths({
  paths,
  className,
  viewBox,
  preserveAspectRatio,
}: {
  paths: PathSpec[];
  className?: string;
  viewBox: string;
  preserveAspectRatio?: string;
}) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      className={className}
      viewBox={viewBox}
      preserveAspectRatio={preserveAspectRatio}
    >
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

/** Mint hand-drawn tick used on solved checks. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 24 24"
      className={`gm2-tick ${className}`.trim()}
    >
      <path
        d="M3.5 13.2 9.2 18.6 20.5 5.4"
        fill="none"
        stroke="#2f6b45"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M5.4 14.9 9.3 17.4"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="3.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

/* ======================================================================
   2.0 — Embedding drawer rows (verified from the blueprint's seeded run)
   ====================================================================== */

export interface Drawer {
  id: 116 | 103 | 32;
  name: string;
  plate: string;
  raw: readonly string[];
  scaled: readonly string[];
}

export const DRAWERS: readonly Drawer[] = [
  {
    id: 116,
    name: "t",
    plate: "t \u00b7 116",
    raw: ["-0.891", "-0.945", "0.161", "-1.044", "0.431", "0.610", "-0.060", "0.117"],
    scaled: ["-7.131", "-7.559", "1.286", "-8.349", "3.452", "4.878", "-0.477", "0.938"],
  },
  {
    id: 103,
    name: "g",
    plate: "g \u00b7 103",
    raw: ["1.168", "0.595", "-1.860", "1.072", "-1.375", "-0.352", "-0.587", "-0.276"],
    scaled: ["9.343", "4.760", "-14.878", "8.573", "-10.997", "-2.820", "-4.696", "-2.205"],
  },
  {
    id: 32,
    name: "space",
    plate: '" " \u00b7 32',
    raw: ["0.802", "0.125", "0.319", "1.328", "-0.902", "0.070", "0.478", "1.035"],
    scaled: ["6.413", "1.000", "2.550", "10.625", "-7.216", "0.561", "3.827", "8.283"],
  },
];

export const DRAWER_BY_ID: Record<number, Drawer> = Object.fromEntries(
  DRAWERS.map((d) => [d.id, d])
);

export function first3(vals: readonly string[]): string {
  return `[${vals.slice(0, 3).join(", ")}]`;
}

export const CHECK_PANES = [
  {
    text: "[0.5, -1.0, 0.25, 0.75]",
    nudge: "That's the catalog row untouched, \u00d71. The block input is scaled by \u221a64 = 8.",
  },
  { text: "[4.0, -8.0, 2.0, 6.0]", nudge: "" },
  {
    text: "[0.06, -0.13, 0.03, 0.09]",
    nudge: "That's the row divided by 8. The block input multiplies by 8 instead.",
  },
] as const;

export const CHECK_PANE_CORRECT = 1;

/* ======================================================================
   2.1 — RMSNorm canon row and check strips
   ====================================================================== */

export const X_ROW = [1.2, -0.8, 2.4, -2.8] as const;
export const DEFAULT_W = [0.1, -0.05, 0.2, 0.05] as const;

export function rmsOf(z: readonly number[]): number {
  return Math.sqrt(z.reduce((a, v) => a + v * v, 0) / z.length + TINY.eps);
}

export function xhatOf(z: readonly number[]): number[] {
  const r = rmsOf(z);
  return z.map((v) => v / r);
}

export function gainOf(w: readonly number[], unit: boolean): number[] {
  return w.map((v) => (unit ? 1 + v : v));
}

export function outOf(xhat: readonly number[], gain: readonly number[]): number[] {
  return xhat.map((v, i) => v * gain[i]);
}

export const STRIPS = [
  {
    input: [3, 4],
    inputText: "in [3, 4]",
    out: "[0.849, 1.131]",
    nudge: "Its RMS is about 3.54, so the strip shrinks to [0.849, 1.131].",
  },
  {
    input: [1, -1],
    inputText: "in [1, -1]",
    out: "[1.000, -1.000]",
    nudge: "",
  },
  {
    input: [2, 0],
    inputText: "in [2, 0]",
    out: "[1.414, 0.000]",
    nudge: "Its RMS is 1.414, so the strip becomes [1.414, 0.000].",
  },
] as const;

export const STRIP_CORRECT = 1;

/* ======================================================================
   2.2 — RoPE pair 1 and the seat test rail
   ====================================================================== */

export const ROPE_D = TINY.headDim;
export const ROPE_THETA = TINY.ropeTheta;
export const PAIR0: readonly [number, number] = [1, 0];
export const PAIRK: readonly [number, number] = [0.8, 0.6];

/** Radians per seat for one pair: theta^(-2*pair/D). */
export function stepFor(pair: number): number {
  return ROPE_THETA ** ((-2 * pair) / ROPE_D);
}

export function rotate2(
  v: readonly [number, number],
  pos: number,
  pair: number
): [number, number] {
  const ang = pos * stepFor(pair);
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  return [c * v[0] - s * v[1], s * v[0] + c * v[1]];
}

export function dot2(a: readonly [number, number], b: readonly [number, number]): number {
  return a[0] * b[0] + a[1] * b[1];
}

export function pointerDeg(seat: number, pair: number): number {
  return ((seat * stepFor(pair) * 180) / Math.PI) % 360;
}

export function ropeAnnouncement(pair: number, qSeat: number, kSeat: number): string {
  const step = stepFor(pair);
  const qv = rotate2(PAIR0, qSeat, pair);
  const kv = rotate2(PAIRK, kSeat, pair);
  const dot = dot2(qv, kv);
  return (
    `Pair ${pair}, step ${f5(step)} radians per seat. ` +
    `Query seat ${qSeat} rotated ${f4(qv[0])}, ${f4(qv[1])} (angle ${f5(qSeat * step)} radians). ` +
    `Key seat ${kSeat} rotated ${f4(kv[0])}, ${f4(kv[1])} (angle ${f5(kSeat * step)} radians). ` +
    `Dot product ${f4(dot)}.`
  );
}

export const CHECK_K = 12;
export const SEAT_DOTS = [
  -0.2707, -0.5567, -0.7874, -0.9401, -0.9995, -0.9598, -0.8249, -0.6082,
  -0.3312, -0.0214, 0.2906, 0.5737, 0.8000, 0.9469, 0.9999, 0.9538,
] as const;
export const CHECK_SEAT = 9;

/* ======================================================================
   2.3 — Sandwich trajectory, frames and ghost slots
   ====================================================================== */

export type WrapMode = "sandwich" | "pre";
export type Stage = 0 | 1 | 2;
export type GhostLetter = "A" | "B" | "C";

export const TRAJ = {
  sandwich: [
    [1.0, -2.0, 0.5, 3.0],
    [1.73, -3.182, 0.89, 4.385],
    [2.47, -4.018, 1.36, 5.976],
  ],
  pre: [
    [1.0, -2.0, 0.5, 3.0],
    [1.485, -2.786, 0.759, 3.92],
    [1.877, -3.233, 1.008, 4.79],
  ],
} as const;

export const TRAJ_RMS = {
  sandwich: ["1.887", "2.878", "3.867"],
  pre: ["1.887", "2.545", "3.080"],
} as const;

export interface Frame {
  station: string;
  pre: string;
  post: string;
  trayLabel: string;
  preEq: string;
  postEq: string;
  preNote: string;
  postNote: string;
}

export const FRAMES: readonly Frame[] = [
  {
    station: "attention",
    pre: "input_layernorm",
    post: "post_attention_layernorm",
    trayLabel: "x in",
    preEq: "h = rmsnorm(x, n_in)",
    postEq: "x = x + rmsnorm(attn(h), n_post_a)",
    preNote: "pre-norm \u00b7 attention reads h",
    postNote: "post-norm \u00b7 before the first add",
  },
  {
    station: "GeGLU",
    pre: "pre_feedforward_layernorm",
    post: "post_feedforward_layernorm",
    trayLabel: "after attention",
    preEq: "z = rmsnorm(x, n_pre_f)",
    postEq: "x = x + rmsnorm(mlp(z), n_post_f)",
    preNote: "pre-norm \u00b7 GeGLU reads z",
    postNote: "post-norm \u00b7 before the second add",
  },
  {
    station: "GeGLU",
    pre: "pre_feedforward_layernorm",
    post: "post_feedforward_layernorm",
    trayLabel: "after GeGLU",
    preEq: "z = rmsnorm(x, n_pre_f)",
    postEq: "x = x + rmsnorm(mlp(z), n_post_f)",
    preNote: "pre-norm \u00b7 GeGLU reads z",
    postNote: "post-norm \u00b7 before the second add",
  },
];

export function stageAnnouncement(mode: WrapMode, stage: Stage): string {
  const frame = FRAMES[stage];
  const row = TRAJ[mode][stage];
  const modeText = mode === "sandwich" ? "Sandwich mode" : "Pre-norm only";
  const xs = `${fixed(row[0], 3)}, ${fixed(row[1], 3)}, ${fixed(row[2], 3)}, ${fixed(row[3], 3)}`;
  let collars =
    mode === "sandwich"
      ? `Station shows ${frame.station}; collars ${frame.pre} and ${frame.post}.`
      : `Station shows ${frame.station}; one collar, ${frame.pre}.`;
  if (stage === 2) collars += " Layer complete.";
  return `${modeText}, stage ${stage}, ${frame.trayLabel}: x ${xs}, RMS ${TRAJ_RMS[mode][stage]}. ${collars}`;
}

export const GHOST_SLOTS = [
  {
    letter: "A" as const,
    correct: false,
    aria: "Ghost slot A, on the bypass tube",
    nudge: "The bypass carries x untouched; no norm goes on the residual line.",
  },
  {
    letter: "B" as const,
    correct: true,
    aria: "Ghost slot B, between the station and the add",
    nudge: "",
  },
  {
    letter: "C" as const,
    correct: false,
    aria: "Ghost slot C, after the add, above the tray",
    nudge: "Nothing sits after the add inside one sublayer; the final norm comes after both layers.",
  },
] as const;
