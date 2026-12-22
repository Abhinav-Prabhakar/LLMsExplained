import type { PathSpec } from "../../../lib/rough";
import { QWEN25_7B, TINY, fmt } from "../../data";

/* ---------- shared drawing helpers ---------- */

/** Plain rough.js paths (no draw-on animation) for hand-drawn SVG layers. */
export function RoughPaths({ paths, className }: { paths: PathSpec[]; className?: string }) {
  return (
    <g className={className}>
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
    </g>
  );
}

/** Mint pencil tick for correct answers. Never a Unicode glyph. */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg className={`qw3-tick ${className}`.trim()} viewBox="0 0 28 24" aria-hidden="true" focusable="false">
      <path
        d="M3 12.4 C 6.4 14.4, 9 17.6, 10.8 20.6 C 14.6 13.2, 19.6 6.4, 25.4 3.2"
        fill="none"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** A small paper lantern, styled entirely by classes on its wrapper. */
export function LanternIcon({ className = "" }: { className?: string }) {
  return (
    <svg className={`qw3-lantern ${className}`.trim()} viewBox="0 0 30 60" aria-hidden="true" focusable="false">
      <line x1="15" y1="0" x2="15" y2="8.5" className="qw3-lantern-string" />
      <rect x="8.5" y="8" width="13" height="4.6" rx="1.4" className="qw3-lantern-cap" />
      <ellipse cx="15" cy="31" rx="12.5" ry="17.5" className="qw3-lantern-body" />
      <path d="M15 13.5 C 9.6 20, 9.6 42, 15 48.5" className="qw3-lantern-rib" />
      <path d="M15 13.5 C 20.4 20, 20.4 42, 15 48.5" className="qw3-lantern-rib" />
      <line x1="15" y1="13.5" x2="15" y2="48.5" className="qw3-lantern-rib" />
      <rect x="10" y="48.4" width="10" height="3.8" rx="1.2" className="qw3-lantern-cap" />
      <line x1="15" y1="52.2" x2="15" y2="58.5" className="qw3-lantern-tassel" />
    </svg>
  );
}

/* ---------- number formatting (locale-free, true minus) ---------- */

export function minus(s: string): string {
  return s.replace(/-/g, "−");
}

/** Fixed decimals with a true minus sign and −0 normalised. */
export function fmtSigned(v: number, dp: number): string {
  const s = v.toFixed(dp);
  const cleaned = /^-0(\.0+)?$/.test(s) ? s.slice(1) : s;
  return minus(cleaned);
}

/* ---------- 3.0 SwiGLU constants ---------- */

export const UP = 1.5;

export interface CheckOption30 {
  key: string;
  label: string;
  aria: string;
  correct: boolean;
}

export const CHECK_30: CheckOption30[] = [
  { key: "0.467", label: "0.467", aria: "Product bulb 0.467", correct: false },
  { key: "−0.403", label: "−0.403", aria: "Product bulb minus 0.403", correct: true },
  { key: "2.114", label: "2.114", aria: "Product bulb 2.114", correct: false },
];

export const NUDGES_30: Record<string, string> = {
  "0.467": "0.467 is the product at z = 0.5. At z = −1, silu(−1) ≈ −0.269; times 1.5 gives −0.403.",
  "2.114": "That bulb is positive. SiLU keeps a small negative at z = −1: silu(−1) ≈ −0.269, times 1.5 is −0.403.",
};

export const REVEAL_30 =
  "−0.403. silu(−1) ≈ −0.269, and −0.269 × 1.5 = −0.403. SiLU dims a negative but keeps it.";

export const INITIAL_30 = "z = −1.0. SiLU gate −0.269. Up 1.5. Product −0.403.";

/* ---------- 3.1 QKV bias constants ---------- */

export const X_ROWS = ["[1.0, 2.0]", "[3.0, −1.0]", "[0.5, 0.5]"];
export const BQ = "[0.4, −0.1]";
export const Q0_ROWS = ["[1.0, 2.0]", "[3.0, −1.0]", "[0.5, 0.5]"];
export const Q1_ROWS = ["[1.4, 1.9]", "[3.4, −1.1]", "[0.9, 0.4]"];

export type ScaleId = "Q" | "K" | "V" | "O";

export interface CheckOption31 {
  key: "r0" | "r1" | "r2";
  label: string;
  correct: boolean;
}

export const CHECK_31: CheckOption31[] = [
  { key: "r0", label: "[3.0, −1.0]", correct: false },
  { key: "r1", label: "[3.4, −1.1]", correct: true },
  { key: "r2", label: "[1.4, 1.9]", correct: false },
];

export const NUDGES_31 = {
  qOff: "Q's weight is off. Flip the bq weight on and add [0.4, −0.1] to every row.",
  before: "That is row 2 before the weight lands. Add [0.4, −0.1] to each entry.",
  row1: "That is row 1 after the shift. Row 2 starts at [3, −1].",
} as const;

export const REVEAL_31 =
  "[3.4, −1.1]. Q's bias [0.4, −0.1] adds to every row: row 2, [3, −1], becomes [3 + 0.4, −1 − 0.1] = [3.4, −1.1]. The same shift lands on all three rows; 7B carries 4,608 bias numbers per layer.";

export interface ScaleInfo {
  slip: string;
  announce: string;
  afterLabel: string;
  chip: string;
  weightLabel: string;
}

export const SCALE_INFO: Record<ScaleId, ScaleInfo> = {
  Q: {
    slip: `Q bias · bq ${BQ} · Tiny ${TINY.biasQ} · 7B ${fmt(QWEN25_7B.biasQ)}`,
    announce: `Q selected: bias bq, ${TINY.biasQ} numbers on Tiny, ${fmt(QWEN25_7B.biasQ)} on 7B.`,
    afterLabel: "after: x + bias",
    chip: `Tiny ${TINY.biasQ} · 7B ${fmt(QWEN25_7B.biasQ)}`,
    weightLabel: "bq",
  },
  K: {
    slip: `K bias · bk · Tiny ${TINY.biasK} · 7B ${fmt(QWEN25_7B.biasK)}`,
    announce: `K selected: bias bk, ${TINY.biasK} numbers on Tiny, ${fmt(QWEN25_7B.biasK)} on 7B.`,
    afterLabel: "after: x + bk",
    chip: `Tiny ${TINY.biasK} · 7B ${fmt(QWEN25_7B.biasK)}`,
    weightLabel: "bk",
  },
  V: {
    slip: `V bias · bv · Tiny ${TINY.biasV} · 7B ${fmt(QWEN25_7B.biasV)}`,
    announce: `V selected: bias bv, ${TINY.biasV} numbers on Tiny, ${fmt(QWEN25_7B.biasV)} on 7B.`,
    afterLabel: "after: x + bv",
    chip: `Tiny ${TINY.biasV} · 7B ${fmt(QWEN25_7B.biasV)}`,
    weightLabel: "bv",
  },
  O: {
    slip: `O projection · no bias · Tiny ${TINY.dModel} × ${TINY.dModel}`,
    announce: "O selected: output projection, no bias vector.",
    afterLabel: "after: x + 0",
    chip: "",
    weightLabel: "",
  },
};

/* ---------- 3.2 bias tally constants ---------- */

export const NUDGES_32 = {
  empty: "Key in a number first. One 7B layer carries 4,608 bias numbers.",
  oneLayer: "That is one layer. Qwen2.5-7B has 28 layers; multiply by 28.",
  tiny: "That is Tiny's count: 64 + 32 + 32 per layer. The question is 7B across 28 layers.",
  part: "That is only part of one layer. Add all three rods, then multiply by 28.",
  other: "One layer is 3,584 + 512 + 512 = 4,608; 28 layers is 4,608 × 28. Try again.",
} as const;

export const REVEAL_32 =
  "129,024. Each 7B layer adds 3,584 + 512 + 512 = 4,608 bias numbers; over 28 layers that is 129,024, only 0.0017% of 7,615,616,512.";

export const PRESET_7B_ANNOUNCE = `7B preset: rods ${fmt(QWEN25_7B.biasQ)}, ${fmt(
  QWEN25_7B.biasK
)}, ${fmt(QWEN25_7B.biasV)}. ${fmt(QWEN25_7B.biasLayer)} bias numbers per layer, ${fmt(
  QWEN25_7B.biasTotal
)} over ${QWEN25_7B.layers} layers, 0.0017% of ${fmt(QWEN25_7B.params)}.`;

export const PRESET_TINY_ANNOUNCE = `Tiny preset: rods ${TINY.biasQ}, ${TINY.biasK}, ${
  TINY.biasV
}. ${TINY.biasLayer} bias numbers per layer, ${TINY.biasTotal} over ${TINY.layers} layers, ${(
  (TINY.biasTotal / TINY.params) *
  100
).toFixed(4)}% of ${fmt(TINY.params)}.`;

export const TINY_SHARE = `${((TINY.biasTotal / TINY.params) * 100).toFixed(4)}%`;
export const BIAS7B_SHARE = "0.0017%";

/* ---------- 3.3 full Tiny block constants ---------- */

export const S33_CODE = `import numpy as np

def rmsnorm(x, g, eps=1e-6):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * g

def swiglu(x, Wg, Wu, Wd):
    g = x @ Wg
    return (g / (1 + np.exp(-g)) * (x @ Wu)) @ Wd

def block(x, p):
    T = x.shape[0]
    h = rmsnorm(x, p["g1"])
    q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16)
    k = (h @ p["Wk"] + p["bk"]).reshape(T, 2, 16)
    v = (h @ p["Wv"] + p["bv"]).reshape(T, 2, 16)
    k = np.repeat(k, 2, axis=1); v = np.repeat(v, 2, axis=1)
    s = np.einsum("thd,shd->hts", q, k) / 4.0        # 1 / sqrt(16)
    s = s + np.triu(np.full((T, T), -1e9), 1)        # causal mask
    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    x = x + np.einsum("hts,shd->thd", w, v).reshape(T, 64) @ p["Wo"]
    h = rmsnorm(x, p["g2"])
    return x + swiglu(h, p["Wg"], p["Wu"], p["Wd"])

T, d = 5, 64
rng = np.random.default_rng(0)
shapes = {"g1": d, "g2": d, "Wq": (d, 64), "bq": 64, "Wk": (d, 32), "bk": 32,
          "Wv": (d, 32), "bv": 32, "Wo": (d, d), "Wg": (d, 176), "Wu": (d, 176), "Wd": (176, d)}
p = {n: rng.normal(scale=0.1, size=s) for n, s in shapes.items()}
x = rng.normal(size=(T, d)); y = block(x, p)
print(x.shape, "->", y.shape, "| params:", sum(a.size for a in p.values()))`;

export const S33_OUTPUT = "(5, 64) -> (5, 64) | params: 46336";

export const STEP_ORDER = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] as const;
export const CANDIDATES_33 = [13, 14, 20] as const;
export const CORRECT_33 = 13;

export interface LineInfo33 {
  name: string;
  shape: string;
  samples: string[];
  note: string;
}

export const LINE_INFO_33: Record<number, LineInfo33> = {
  12: { name: "h", shape: "(5, 64)", samples: ["0.004", "0.009", "−0.057"], note: "rmsnorm(x, g1)" },
  13: { name: "q", shape: "(5, 4, 16)", samples: ["0.245", "0.195", "0.166"], note: "+ bq · 4 heads × 16" },
  14: { name: "k", shape: "(5, 2, 16)", samples: ["−0.152", "−0.143", "0.229"], note: "+ bk · 2 KV heads × 16" },
  15: { name: "v", shape: "(5, 2, 16)", samples: ["0.066", "0.089", "−0.012"], note: "+ bv · 2 KV heads × 16" },
  16: { name: "k, v", shape: "(5, 4, 16)", samples: ["−0.152", "−0.143", "0.229"], note: "repeat ×2 per KV head" },
  17: { name: "s", shape: "(4, 5, 5)", samples: ["0.002", "0.010", "0.027"], note: "scores ÷ 4.0 (√16 = 4)" },
  18: { name: "s", shape: "(4, 5, 5)", samples: ["0.002", "−1e9", "−1e9"], note: "future seats set to −1e9" },
  19: { name: "w", shape: "(4, 5, 5)", samples: ["1.000", "0.000", "0.000"], note: "softmax over keys" },
  20: { name: "x", shape: "(5, 64)", samples: ["0.281", "−0.567", "−0.909"], note: "attn @ Wo, then add" },
  21: { name: "h", shape: "(5, 64)", samples: ["0.009", "0.015", "−0.146"], note: "rmsnorm(x, g2)" },
  22: { name: "y", shape: "(5, 64)", samples: ["0.279", "−0.566", "−0.904"], note: "x + swiglu(h)" },
};

export const NUDGES_33: Record<number, string> = {
  14: "That line adds bk to the key. Look for Wq and bq on the query line.",
  20: "That line is the output projection Wo, which has no bias. Look for bq.",
};

export const REVEAL_33 =
  'q = (h @ p["Wq"] + p["bq"]).reshape(T, 4, 16). Line 13 adds bq to every query row, then splits the 64 numbers into 4 heads of 16. K and V have their own biases; Wo and SwiGLU have none.';
