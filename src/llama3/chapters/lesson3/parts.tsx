import type { ReactNode } from "react";
import { TINY } from "../../data";

/* ------------------------------------------------------------------ */
/* Shared little pieces for Lesson 3                                   */
/* ------------------------------------------------------------------ */

/** Hand-drawn mint tick used by every solved state. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className={`ll3-tick ${className}`.trim()}>
      <path
        d="M3.6 13.2 9.3 18.6 20.4 5.4"
        fill="none"
        stroke="#2f6b45"
        strokeWidth="2.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path d="M5.4 14.8 9.4 17.4" fill="none" stroke="#bfe3c6" strokeWidth="3.3" strokeLinecap="round" />
    </svg>
  );
}

/** 3-decimal display with a true minus glyph and no "-0.000". */
export function fmt3(n: number): string {
  const r = Math.round(n * 1000) / 1000;
  const v = Object.is(r, -0) ? 0 : r;
  const s = v.toFixed(3);
  return s === "-0.000" ? "0.000" : s.replace("-", "\u2212");
}

/** Hand-written nudge face: a short pencil squiggle, never a cross. */
export function NudgeFace({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 26 18" className={`ll3-nudge-face ${className}`.trim()}>
      <path
        d="M2 13 C 5.5 4, 9 3.5, 10.5 9 S 15.5 17, 18 9.5 S 22 5, 24 8"
        fill="none"
        stroke="#6e675e"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Small torn-tape label. */
export function TapeNote({
  children,
  className = "",
  tone = "pencil",
}: {
  children: ReactNode;
  className?: string;
  tone?: "pencil" | "red" | "blue";
}) {
  return <span className={`ll3-tape ll3-tape-${tone} ${className}`.trim()}>{children}</span>;
}

/* ------------------------------------------------------------------ */
/* 3.1 — verified raw score matrix and masked softmax                  */
/* ------------------------------------------------------------------ */

/** raw = q @ k.T from default_rng(0), q then k drawn as (4, 16) normals. */
export const RAW: readonly (readonly number[])[] = [
  [-0.5012799682100245, 1.3857925791567876, 5.216193254472947, 2.370868539586079],
  [-0.20398571230229676, -2.2934141333418157, 1.409367158294197, 3.45469465294334],
  [4.299493682046816, 9.154472136956118, -8.180835395475036, -0.7098752364570913],
  [-5.018203790265634, 1.9947796308611756, 0.5505475263902606, 1.2743504582125698],
];

export const ROOT_D = Math.sqrt(TINY.headDim);
export const BASE_SCALE = 1 / ROOT_D;

/** Stable causal softmax: mask c > r to -Infinity, subtract the row max, normalise. */
export function maskedSoftmax(raw: readonly (readonly number[])[], mult: number): number[][] {
  return raw.map((row, r) => {
    const z = row.map((v, c) => (c > r ? -Infinity : v * mult));
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  });
}

/** Softmax with no mask; returns the mass row r would hand to future seats. */
export function unmaskedFutureMass(raw: readonly (readonly number[])[], r: number, mult: number): number {
  const z = raw[r].map((v) => v * mult);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.slice(r + 1).reduce((a, v) => a + v / sum, 0);
}

/* ------------------------------------------------------------------ */
/* 3.3 — the 28-line script, stage map and verified pane data          */
/* ------------------------------------------------------------------ */

export const SRC_3 = `import numpy as np
H, KV, D, THETA = 4, 2, 16, 500000          # Tiny Llama attention
def rope(z):                                # z: (..., T, D)
    ang = np.arange(z.shape[-2])[:, None] * THETA ** (-2 * np.arange(D // 2) / D)
    a, b, c, s = z[..., 0::2], z[..., 1::2], np.cos(ang), np.sin(ang)
    return np.stack([a * c - b * s, a * s + b * c], -1).reshape(z.shape)
def attention(x, wq, wk, wv, wo):
    B, T, C = x.shape                        # (2, 5, 64)
    q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)   # (2, 4, 5, 16)
    k = (x @ wk).reshape(B, T, KV, D).transpose(0, 2, 1, 3)  # (2, 2, 5, 16)
    v = (x @ wv).reshape(B, T, KV, D).transpose(0, 2, 1, 3)  # (2, 2, 5, 16)
    q, k = rope(q), rope(k)                  # rotate Q and K only
    k_rep = np.repeat(k, H // KV, axis=1)    # (2, 4, 5, 16) shared keys
    v_rep = np.repeat(v, H // KV, axis=1)    # (2, 4, 5, 16)
    scores = q @ k_rep.swapaxes(-1, -2) / np.sqrt(D)         # (2, 4, 5, 5)
    future = np.triu(np.ones((T, T), bool), k=1)             # above diagonal
    scores = np.where(future, -np.inf, scores)               # causal lid
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = e / e.sum(axis=-1, keepdims=True)                 # (2, 4, 5, 5)
    out = (attn @ v_rep).transpose(0, 2, 1, 3).reshape(B, T, C)
    return out @ wo, attn                    # (2, 5, 64), weights
rng = np.random.default_rng(0)
x = rng.normal(size=(2, 5, 64))              # (B, T, C)
wq, wk, wv, wo = [rng.normal(scale=0.1, size=s) for s in ((64, 64), (64, 32), (64, 32), (64, 64))]
out, attn = attention(x, wq, wk, wv, wo)
print(out.shape, attn.shape)                 # (2, 5, 64) (2, 4, 5, 5)
print(attn.sum(-1).min().round(6), attn.sum(-1).max().round(6))
print(attn[0, 0, 4].round(3))                # [0.237 0.335 0.196 0.18  0.052]`;

export const OUTPUT_3 = `(2, 5, 64) (2, 4, 5, 5)
1.0 1.0
[0.237 0.335 0.196 0.18  0.052]`;

export type StageId =
  | "Setup"
  | "RoPE"
  | "Input"
  | "Q"
  | "K"
  | "V"
  | "Rotate"
  | "Share"
  | "Scores"
  | "Mask"
  | "Softmax"
  | "Mix"
  | "Out"
  | "Driver"
  | "Printed output";

export function stageOf(line: number): StageId {
  if (line <= 2) return "Setup";
  if (line <= 6) return "RoPE";
  if (line <= 8) return "Input";
  if (line === 9) return "Q";
  if (line === 10) return "K";
  if (line === 11) return "V";
  if (line === 12) return "Rotate";
  if (line <= 14) return "Share";
  if (line === 15) return "Scores";
  if (line <= 17) return "Mask";
  if (line <= 19) return "Softmax";
  if (line === 20) return "Mix";
  if (line === 21) return "Out";
  if (line <= 25) return "Driver";
  return "Printed output";
}

export type Pane = {
  title: string;
  caption: string;
  /** Values that do not change with the head selector. */
  fixed?: readonly string[];
  /** Four head slots; k/v lines repeat the two KV rows. */
  byHead?: readonly (readonly string[])[];
  /** True when the line has no head axis at all. */
  noHead?: boolean;
  /** Extra shape tag shown under the caption (e.g. returned attn weights). */
  extraTag?: string;
};

const H0_Q = ["\u22120.062", "1.298", "1.252", "\u22120.717"];
const H1_Q = ["1.776", "\u22121.103", "\u22120.091", "\u22120.068"];
const H2_Q = ["0.303", "2.083", "1.556", "1.133"];
const H3_Q = ["0.454", "0.154", "\u22120.294", "1.259"];
const Q_ROT = [
  ["1.023", "\u22120.801", "1.396", "0.365"],
  ["\u22121.995", "\u22120.623", "\u22120.017", "\u22120.112"],
  ["1.379", "\u22121.591", "0.318", "1.899"],
  ["\u22120.181", "\u22120.444", "\u22121.092", "0.693"],
];
const KV0_K = ["0.699", "\u22120.356", "\u22121.047", "0.890"];
const KV1_K = ["\u22120.093", "\u22120.278", "\u22120.258", "\u22121.079"];
const KV0_V = ["\u22120.529", "\u22120.957", "\u22120.686", "0.744"];
const KV1_V = ["\u22120.052", "0.902", "0.844", "\u22120.243"];
const KV0_KREP = ["\u22120.726", "\u22120.296", "\u22121.371", "\u22120.098"];
const KV1_KREP = ["\u22120.150", "0.252", "0.571", "\u22120.951"];
const SCORES_ROW4 = [
  ["\u22120.131", "0.213", "\u22120.323", "\u22120.409", "\u22121.646"],
  ["0.743", "\u22120.838", "0.544", "0.036", "\u22120.187"],
  ["0.659", "0.263", "\u22120.944", "1.963", "0.389"],
  ["0.644", "0.918", "\u22120.189", "0.240", "\u22120.941"],
];
const MASK_ROW2 = [
  ["\u22120.708", "\u22120.110", "0.480", "\u2212inf", "\u2212inf"],
  ["0.148", "\u22120.279", "0.420", "\u2212inf", "\u2212inf"],
  ["\u22120.795", "0.793", "0.385", "\u2212inf", "\u2212inf"],
  ["\u22120.743", "0.473", "\u22121.045", "\u2212inf", "\u2212inf"],
];
const E_ROW2 = [
  ["0.305", "0.554", "1.000", "0.000", "0.000"],
  ["0.763", "0.497", "1.000", "0.000", "0.000"],
  ["0.204", "1.000", "0.665", "0.000", "0.000"],
  ["0.296", "1.000", "0.219", "0.000", "0.000"],
];
const ATTN_ROW4 = [
  ["0.237", "0.335", "0.196", "0.180", "0.052"],
  ["0.343", "0.071", "0.281", "0.169", "0.135"],
  ["0.158", "0.106", "0.032", "0.583", "0.121"],
  ["0.276", "0.363", "0.120", "0.184", "0.057"],
];
const PRE_SLICES = [
  ["\u22120.322", "0.120", "\u22120.121", "\u22120.439"],
  ["0.255", "0.422", "0.344", "\u22120.019"],
  ["0.164", "0.707", "\u22120.772", "0.635"],
  ["0.415", "0.588", "\u22120.925", "\u22120.127"],
];
const X_TOKEN4 = ["\u22120.668", "0.163", "\u22120.831", "2.346"];
const OUT_AFTER_WO = ["0.257", "\u22120.297", "\u22120.447", "\u22120.499"];
const WQ_ROW0 = ["\u22120.055", "0.031", "\u22120.061", "\u22120.057"];

export const PANE: Record<number, Pane> = {
  1: { title: "—", caption: "no head axis here", fixed: ["H 4 · KV 2 · D 16 · THETA 500000"], noHead: true },
  2: { title: "—", caption: "no head axis here", fixed: ["H 4 · KV 2 · D 16 · THETA 500000"], noHead: true },
  3: { title: "ang (5, 8)", caption: "seat 4 angles", fixed: ["4.000", "0.776", "0.150", "0.029"], noHead: true },
  4: { title: "ang (5, 8)", caption: "seat 4 angles", fixed: ["4.000", "0.776", "0.150", "0.029"], noHead: true },
  5: { title: "cos / sin", caption: "seat 4, pair 0", fixed: ["cos \u22120.654", "sin \u22120.757"], noHead: true },
  6: { title: "q_rot (2, 4, 5, 16)", caption: "batch 0 · head h · seat 4", byHead: Q_ROT },
  7: { title: "x (2, 5, 64)", caption: "batch 0 · token 4", fixed: X_TOKEN4, noHead: true },
  8: { title: "x (2, 5, 64)", caption: "batch 0 · token 4", fixed: X_TOKEN4, noHead: true },
  9: { title: "q (2, 4, 5, 16)", caption: "batch 0 · head h · seat 4", byHead: [H0_Q, H1_Q, H2_Q, H3_Q] },
  10: { title: "k (2, 2, 5, 16)", caption: "KV head h // 2 · seat 4", byHead: [KV0_K, KV0_K, KV1_K, KV1_K] },
  11: { title: "v (2, 2, 5, 16)", caption: "KV head h // 2 · seat 4", byHead: [KV0_V, KV0_V, KV1_V, KV1_V] },
  12: { title: "q_rot (2, 4, 5, 16)", caption: "batch 0 · head h · seat 4", byHead: Q_ROT },
  13: { title: "k_rep (2, 4, 5, 16)", caption: "Q head h ← KV head h // 2 · copy (h % 2) + 1 of 2", byHead: [KV0_KREP, KV0_KREP, KV1_KREP, KV1_KREP] },
  14: { title: "v_rep (2, 4, 5, 16)", caption: "Q head h ← KV head h // 2 · copy (h % 2) + 1 of 2", byHead: [KV0_V, KV0_V, KV1_V, KV1_V] },
  15: { title: "scores (2, 4, 5, 5)", caption: "batch 0 · head h · row 4 (unmasked)", byHead: SCORES_ROW4 },
  16: { title: "future (5, 5) bool", caption: "row 2: F F F T T", fixed: ["10 True cells above the diagonal"], noHead: true },
  17: { title: "scores (2, 4, 5, 5)", caption: "batch 0 · head h · row 2 (masked)", byHead: MASK_ROW2 },
  18: { title: "e (2, 4, 5, 5)", caption: "batch 0 · head h · row 2 (after exp)", byHead: E_ROW2 },
  19: { title: "attn (2, 4, 5, 5)", caption: "batch 0 · head h · row 4 · sums to 1.0", byHead: ATTN_ROW4 },
  20: { title: "out (2, 5, 64)", caption: "batch 0 · token 4 · head h slice (before wo)", byHead: PRE_SLICES },
  21: {
    title: "out (2, 5, 64)",
    caption: "batch 0 · token 4 · after wo",
    fixed: OUT_AFTER_WO,
    noHead: true,
    extraTag: "attn (2, 4, 5, 5)",
  },
  22: { title: "seed", caption: "driver", fixed: ["default_rng(0)"], noHead: true },
  23: { title: "x (2, 5, 64)", caption: "batch 0 · token 4", fixed: X_TOKEN4, noHead: true },
  24: { title: "wq (64, 64)", caption: "first row of wq", fixed: WQ_ROW0, noHead: true },
  25: {
    title: "out (2, 5, 64)",
    caption: "returned tensors",
    fixed: OUT_AFTER_WO,
    noHead: true,
    extraTag: "attn (2, 4, 5, 5)",
  },
  26: { title: "out · attn", caption: "printed line 1", fixed: ["(2, 5, 64) (2, 4, 5, 5)"], noHead: true },
  27: { title: "row sums", caption: "printed line 2 · 40 rows", fixed: ["min 1.0 · max 1.0"], noHead: true },
  28: { title: "attn[0, h, 4]", caption: "printed line 3 fixes head 0 · sums to 1.0", byHead: ATTN_ROW4 },
};

export const MICROCOPY: Record<number, string> = {
  1: "Setup: NumPy only, plus the four Tiny Llama attention sizes.",
  2: "H = 4 query heads, KV = 2 key/value heads, D = 16, RoPE theta 500,000.",
  3: "rope(z) rotates every 16-number slice by its seat.",
  4: "Angle for seat t and pair i: t × 500,000^(\u22122i/16).",
  5: "Split into even/odd pairs; take cosine and sine of each angle.",
  6: "Stack rotated pairs back into the input shape (2, 4, 5, 16) or (2, 2, 5, 16).",
  7: "attention takes the 64-wide rows and four weights; there are no biases.",
  8: "Unpack the input: batch 2, five tokens, 64 numbers each.",
  9: "wq is 64 by 64: reshape 64 into 4 heads of 16, then transpose heads beside batch.",
  10: "wk is 64 by 32: only 2 KV heads of 16 come out.",
  11: "wv is 64 by 32: 2 KV heads, 16 numbers each, waiting to be blended.",
  12: "The same rope helper turns q and k by seat. v is not rotated.",
  13: "Repeat each KV head twice along axis 1: stored once, copied to 4 query heads.",
  14: "Repeat each value head twice: v_rep has shape (2, 4, 5, 16).",
  15: "Each 16-number q dots its shared 16-number k, divided by \u221a16 = 4.",
  16: "triu(..., k=1) marks every cell right of the diagonal: 10 future seats.",
  17: "Future seats become \u2212inf, so exp sends them to exactly 0.0.",
  18: "Subtract each row's largest score, then exp. No overflow; future stays 0.0.",
  19: "Divide each row by its sum: 40 rows, each adds to 1.0.",
  20: "Blend the shared values, move heads back, fold 4 × 16 into 64.",
  21: "wo mixes the stitched 64 into the final output; attn is returned too.",
  22: "Fixed seed 0: every run prints the same numbers.",
  23: "Test input x: batch 2, five tokens, 64 numbers each.",
  24: "Weights drawn in order: wq (64, 64), wk (64, 32), wv (64, 32), wo (64, 64).",
  25: "Run attention once: out is (2, 5, 64), attn is (2, 4, 5, 5).",
  26: "Printed output 1: output shape (2, 5, 64), weights shape (2, 4, 5, 5).",
  27: "Printed output 2: smallest and largest row sum are both 1.0.",
  28: "Printed output 3: batch 0, head 0, token 4 attends over five seats.",
};

export const TRAIL: readonly { label: string; line: number }[] = [
  { label: "x (2, 5, 64)", line: 8 },
  { label: "q (2, 4, 5, 16)", line: 9 },
  { label: "k, v (2, 2, 5, 16)", line: 10 },
  { label: "k_rep, v_rep (2, 4, 5, 16)", line: 13 },
  { label: "scores (2, 4, 5, 5)", line: 15 },
  { label: "attn (2, 4, 5, 5)", line: 19 },
  { label: "out (2, 5, 64)", line: 21 },
];

/** Index into TRAIL for the shape stage that the active line belongs to. */
export function trailIndexForLine(line: number): number {
  if (line <= 6) return -1;
  if (line <= 8) return 0;
  if (line === 9 || line === 12) return 1;
  if (line === 10 || line === 11) return 2;
  if (line === 13 || line === 14) return 3;
  if (line <= 17) return 4;
  if (line <= 19) return 5;
  if (line <= 21) return 6;
  return -1;
}

/** Mapping tag for lines that touch stored KV or repeat heads. */
export function mappingTag(line: number, head: number): string | null {
  const kv = Math.floor(head / 2);
  if (line === 10 || line === 11) return `KV head ${kv} · serves Q heads ${2 * kv}\u2013${2 * kv + 1}`;
  if (line === 13 || line === 14) return `Q head ${head} ← KV head ${kv} · copy ${(head % 2) + 1} of 2`;
  return null;
}
