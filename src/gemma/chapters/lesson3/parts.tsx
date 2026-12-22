import type { PathSpec } from "../../../lib/rough";
import { GEMMA2_2B, GEMMA2_27B, TINY } from "../../data";

/** Renders seeded rough.js path specs inside an SVG. */
export function Paths({ paths }: { paths: PathSpec[] }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </>
  );
}

/* ==========================================================================
   3.0 — Q · K · V
   ========================================================================== */

export type RingId = "wq" | "wk" | "wv" | "wo";
export type Mode30 = "tiny" | "2b";

export interface RingInfo {
  id: RingId;
  shape: string;
  count: number;
  job: string;
}

const gqaMap = (heads: number, kvHeads: number) =>
  Array.from({ length: heads }, (_, h) => Math.floor(h / (heads / kvHeads)));

export const GQA_TINY = gqaMap(TINY.heads, TINY.kvHeads);
export const GQA_2B = gqaMap(GEMMA2_2B.heads, GEMMA2_2B.kvHeads);

const tinyShapes = {
  q: `(${TINY.dModel}, ${TINY.heads * TINY.headDim})`,
  kv: `(${TINY.dModel}, ${TINY.kvHeads * TINY.headDim})`,
};
const twoBShapes = {
  q: `(${GEMMA2_2B.dModel}, ${GEMMA2_2B.attnWidth})`,
  kv: `(${GEMMA2_2B.dModel}, ${GEMMA2_2B.kvHeads * GEMMA2_2B.headDim})`,
};

export const RINGS_TINY: RingInfo[] = [
  { id: "wq", shape: tinyShapes.q, count: TINY.attnQ, job: `64 in, ${TINY.heads} query heads of ${TINY.headDim}` },
  { id: "wk", shape: tinyShapes.kv, count: TINY.attnK, job: `64 in, ${TINY.kvHeads} key heads of ${TINY.headDim}` },
  { id: "wv", shape: tinyShapes.kv, count: TINY.attnV, job: `64 in, ${TINY.kvHeads} value heads of ${TINY.headDim}` },
  { id: "wo", shape: tinyShapes.q, count: TINY.attnO, job: `${TINY.heads} heads of ${TINY.headDim}, back to 64` },
];

export const RINGS_2B: RingInfo[] = [
  {
    id: "wq",
    shape: twoBShapes.q,
    count: GEMMA2_2B.dModel * GEMMA2_2B.attnWidth,
    job: `2,304 in, ${GEMMA2_2B.heads} query heads of ${GEMMA2_2B.headDim}`,
  },
  {
    id: "wk",
    shape: twoBShapes.kv,
    count: GEMMA2_2B.dModel * GEMMA2_2B.kvHeads * GEMMA2_2B.headDim,
    job: `2,304 in, ${GEMMA2_2B.kvHeads} KV heads of ${GEMMA2_2B.headDim}`,
  },
  {
    id: "wv",
    shape: twoBShapes.kv,
    count: GEMMA2_2B.dModel * GEMMA2_2B.kvHeads * GEMMA2_2B.headDim,
    job: `2,304 in, ${GEMMA2_2B.kvHeads} KV heads of ${GEMMA2_2B.headDim}`,
  },
  {
    id: "wo",
    shape: `(${GEMMA2_2B.attnWidth}, ${GEMMA2_2B.dModel})`,
    count: GEMMA2_2B.attnWidth * GEMMA2_2B.dModel,
    job: `${GEMMA2_2B.heads} heads of ${GEMMA2_2B.headDim}, back to 2,304`,
  },
];

export const RINGS_ORDER: RingId[] = ["wq", "wk", "wv", "wo"];

export function ringsFor(mode: Mode30): RingInfo[] {
  return mode === "tiny" ? RINGS_TINY : RINGS_2B;
}

export function ringSummary(mode: Mode30) {
  const rings = ringsFor(mode);
  const total = rings.reduce((a, r) => a + r.count, 0);
  const gqa = mode === "tiny" ? GQA_TINY : GQA_2B;
  const heads = mode === "tiny" ? TINY.heads : GEMMA2_2B.heads;
  const kvHeads = mode === "tiny" ? TINY.kvHeads : GEMMA2_2B.kvHeads;
  return { rings, total, gqa, heads, kvHeads };
}

export const SCENE_30_INITIAL =
  "Tiny Gemma: wq (64, 64), 4,096 parameters. Four rings, 12,288 attention parameters. Q0 and Q1 read KV0; Q2 and Q3 read KV1.";

export function ringAnnouncement(mode: Mode30, ring: RingInfo): string {
  if (mode === "tiny") {
    const map: Record<RingId, string> = {
      wq: "wq selected: shape (64, 64), 4,096 parameters, 64 in to 4 query heads of 16.",
      wk: "wk selected: shape (64, 32), 2,048 parameters, 64 in to 2 key heads of 16.",
      wv: "wv selected: shape (64, 32), 2,048 parameters, 64 in to 2 value heads of 16.",
      wo: "wo selected: shape (64, 64), 4,096 parameters, 4 heads of 16 back to 64.",
    };
    return map[ring.id];
  }
  const map: Record<RingId, string> = {
    wq: "wq selected: shape (2304, 2048), 4,718,592 parameters, 2,304 in to 8 query heads of 256; attention width 2,048 is not the row width 2,304.",
    wk: "wk selected: shape (2304, 1024), 2,359,296 parameters, 2,304 in to 4 KV heads of 256.",
    wv: "wv selected: shape (2304, 1024), 2,359,296 parameters, 2,304 in to 4 KV heads of 256.",
    wo: "wo selected: shape (2048, 2304), 4,718,592 parameters, 8 heads of 256 back to 2,304; attention width 2,048 is not the row width 2,304.",
  };
  return map[ring.id];
}

export const MODE_30_2B =
  "Gemma 2 2B: 8 query heads share 4 KV heads. wq (2304, 2048), wk (2304, 1024), wv (2304, 1024), wo (2048, 2304). Attention parameters 14,155,776. Queries and output are not square: attention width 2,048, row width 2,304. The bias tray stays empty.";
export const MODE_30_TINY =
  "Tiny Gemma: 4 query heads share 2 KV heads. wq (64, 64), wk (64, 32), wv (64, 32), wo (64, 64). Attention parameters 12,288. The bias tray stays empty.";
export const BIAS_30_OPEN =
  "Bias tray empty: Gemma 2 adds no bias on wq, wk, wv, wo or any norm (attention_bias: false).";
export const BIAS_30_CLOSED = "Bias tray closed; it stays empty.";

export const CHECK30_PROMPT =
  "Tick every query head that reads KV head 1 in Tiny Gemma, then press Confirm.";
export const CHECK30_REVEAL =
  "Q2 and Q3. With 4 query heads sharing 2 KV heads (group 2), head h reads KV head h // 2: Q0 and Q1 read KV0, Q2 and Q3 read KV1.";

export function check30(picked: ReadonlySet<string>): { kind: "solved" | "nudge"; text: string } {
  const hasQ0Q1 = picked.has("Q0") || picked.has("Q1");
  const both = picked.has("Q2") && picked.has("Q3");
  if (picked.size === 0) {
    return { kind: "nudge", text: "Tick two heads before confirming: each KV head serves a pair of query heads." };
  }
  if (hasQ0Q1) {
    return { kind: "nudge", text: "Q0 and Q1 belong to the first pair — they read KV0. Only Q2 and Q3 read KV1." };
  }
  if (!both) {
    return { kind: "nudge", text: "KV1 serves a whole pair, not one head: tick both Q2 and Q3." };
  }
  return { kind: "solved", text: CHECK30_REVEAL };
}

export const QKV_CODE = `import numpy as np

B, T, C, H, KV, D = 1, 5, 64, 4, 2, 16
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, C))
wq = rng.normal(scale=0.1, size=(C, H * D))       # (64, 64) = 4,096
wk = rng.normal(scale=0.1, size=(C, KV * D))      # (64, 32) = 2,048
wv = rng.normal(scale=0.1, size=(C, KV * D))      # (64, 32) = 2,048
wo = rng.normal(scale=0.1, size=(H * D, C))       # (64, 64) = 4,096
q = (x @ wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ wk).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
v = (x @ wv).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
print(wq.shape, wk.shape, wv.shape, wo.shape)
print(q.shape, k.shape, v.shape, wq.size + wk.size + wv.size + wo.size)
print("q head -> kv head:", [h // (H // KV) for h in range(H)])`;

export const QKV_OUT = `(64, 64) (64, 32) (64, 32) (64, 64)
(1, 4, 5, 16) (1, 2, 5, 16) (1, 2, 5, 16) 12288
q head -> kv head: [0, 0, 1, 1]`;

/* ==========================================================================
   3.1 — Windows
   ========================================================================== */

export type Layer31 = 0 | 1;
export const GRID_T = 12;
export const WINDOW_W = TINY.slidingWindow;

export function visibleCols(row: number, layer: Layer31) {
  const L = layer === 0 ? Math.max(0, row - (WINDOW_W - 1)) : 0;
  return { L, R: row, count: row - L + 1 };
}

export function isVisible(row: number, j: number, layer: Layer31): boolean {
  return j <= row && (layer === 1 || row - j < WINDOW_W);
}

function countVisible(layer: Layer31): number {
  let n = 0;
  for (let r = 0; r < GRID_T; r++) {
    for (let j = 0; j < GRID_T; j++) {
      if (isVisible(r, j, layer)) n += 1;
    }
  }
  return n;
}

export const TOTALS: readonly [number, number] = [countVisible(0), countVisible(1)];

export function announce31(row: number, layer: Layer31): string {
  const { L, R, count } = visibleCols(row, layer);
  const cols = count === 1 ? `column ${L}` : `columns ${L} through ${R}`;
  const mode = layer === 0 ? "local window 8" : "global";
  return `Layer ${layer} (${mode}). Row ${row}: ${cols}, ${count} visible of 12. ${TOTALS[layer]} clear cells in all.`;
}

export const CHECK31_PROMPT =
  "In layer 0 (window 8), row 10 is highlighted; tap the earliest key cell row 10 can see.";
export const CHECK31_REVEAL =
  "Cell (10, 3). Row 10 keeps its own seat and the 7 seats before it: columns 10, 9, 8, 7, 6, 5, 4, 3. Column 3 is the earliest it can see in layer 0; in layer 1 it would reach column 0.";

export function check31(row: number, layer: Layer31, j: number): { kind: "solved" | "nudge"; text: string } {
  if (row !== 10) {
    return { kind: "nudge", text: `That is row ${row}. Slide the sash back to row 10 for this question.` };
  }
  if (j === 11) {
    return {
      kind: "nudge",
      text: "Column 11 is later than row 10, so it is masked: row 10 only looks back from its own seat.",
    };
  }
  if (layer === 1) {
    if (j === 0) {
      return {
        kind: "nudge",
        text: "In layer 1, row 10 reaches column 0. The question asks about layer 0, where the 8-seat window starts at column 3.",
      };
    }
    return {
      kind: "nudge",
      text: "Layer 1 is global: row 10 sees all the way back to column 0. Flip to layer 0 and the 8-seat window trims it.",
    };
  }
  if (j === 3) return { kind: "solved", text: CHECK31_REVEAL };
  if (j < 3) {
    return {
      kind: "nudge",
      text: `Column ${j} is under frosted glass in layer 0: the 8-seat window has trimmed it. Look inside the clear slot.`,
    };
  }
  return {
    kind: "nudge",
    text: `Row 10 sees column ${j}, but the clear slot reaches further back. Find the earliest visible column.`,
  };
}

export const WINDOWS_CODE = `import numpy as np

T, W = 12, 8
i = np.arange(T)[:, None]                  # query row
j = np.arange(T)[None, :]                  # key column
local = (j <= i) & (i - j < W)             # layer 0: at most W seats back
far = (j <= i)                             # layer 1: every earlier seat
print("row 10 local ", np.flatnonzero(local[10]).tolist())
print("row 10 global", np.flatnonzero(far[10]).tolist())
print("local row counts", local.sum(1).tolist())
print("sizes", int(local.sum()), int(far.sum()))`;

export const WINDOWS_OUT = `row 10 local  [3, 4, 5, 6, 7, 8, 9, 10]
row 10 global [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
local row counts [1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8]
sizes 68 78`;

/* ==========================================================================
   3.2 — Softcap
   ========================================================================== */

export const CAPS = [10, 30, 50, 100] as const;
export type Stop32 = (typeof CAPS)[number];

export interface ScaleOpt {
  key: "1" | "0.25" | "0.0625" | "0.0833";
  value: number;
  label: string;
  name: string;
  chip: string;
}

export const SCALES: ScaleOpt[] = [
  { key: "1", value: 1, label: "1", name: "score as fed", chip: "×1 · score as fed" },
  { key: "0.25", value: TINY.attnScale, label: "0.25", name: "Tiny", chip: "×0.25 · Tiny" },
  { key: "0.0625", value: GEMMA2_2B.attnScale, label: "0.0625", name: "2B and 9B", chip: "×0.0625 · 2B & 9B" },
  { key: "0.0833", value: GEMMA2_27B.attnScale, label: "0.0833", name: "27B", chip: "×0.0833 · 27B" },
];

export function scaleByKey(key: ScaleOpt["key"]): ScaleOpt {
  return SCALES.find((s) => s.key === key) ?? SCALES[0];
}

export function pressOut(raw: number, scale: number, cap: number): number {
  return cap * Math.tanh((raw * scale) / cap);
}

export function round2Trim(z: number): string {
  return String(Math.round(z * 100) / 100);
}

export const AT100: Record<Stop32, string> = {
  10: pressOut(100, 1, 10).toFixed(2),
  30: pressOut(100, 1, 30).toFixed(2),
  50: pressOut(100, 1, 50).toFixed(2),
  100: pressOut(100, 1, 100).toFixed(2),
};

export const SCALES_32_SLIP = [
  "Tiny: 1/√16 = 0.25",
  "2B, 9B: 1/√256 = 0.0625",
  "27B: 1/√144 = 0.0833 (not 1/128: 0.0884)",
];

export function scene32Initial(raw: number, scale: ScaleOpt, stop: Stop32): string {
  const z = raw * scale.value;
  const out = pressOut(raw, scale.value, stop).toFixed(2);
  return `Raw score ${raw}, scale ×${scale.label}, stop ${stop}: ${raw} × ${scale.label} = ${round2Trim(z)}; ${stop}·tanh(${round2Trim(z)}/${stop}) = ${out}.`;
}

export function sliderMsg32(raw: number, scale: ScaleOpt, stop: Stop32): string {
  const z = raw * scale.value;
  const out = pressOut(raw, scale.value, stop).toFixed(2);
  return `Raw score ${raw}: ${raw} × ${scale.label} = ${round2Trim(z)}; cap ${stop} gives ${out}.`;
}

export function scaleMsg32(raw: number, scale: ScaleOpt, stop: Stop32): string {
  const z = raw * scale.value;
  const out = pressOut(raw, scale.value, stop).toFixed(2);
  return `Scale ×${scale.label} (${scale.name}). Raw ${raw} becomes ${round2Trim(z)}; cap ${stop} gives ${out}.`;
}

export const CHECK32_PROMPT =
  "A raw score of 100 leaves the press as 48.20. Turn the stop knob to the cap that did it.";
export const REVEAL32 =
  "Cap 50. 50·tanh(100/50) = 50·tanh(2) = 48.20. Gemma 2 caps attention scores at 50, after the query scale and before the mask and softmax.";

export function stopFeedback32(cap: Stop32, wasSolved: boolean): { solved: boolean; kind: "solved" | "nudge"; text: string } {
  if (wasSolved) {
    return {
      solved: true,
      kind: "solved",
      text: `Solved: cap 50 gave 48.20. Cap ${cap} on raw 100 gives ${AT100[cap]}.`,
    };
  }
  if (cap === 50) return { solved: true, kind: "solved", text: REVEAL32 };
  const nudges: Record<Exclude<Stop32, 50>, string> = {
    10: "Cap 10: 100 → 10.00. Cap 10 flattens hard: 10·tanh(100/10) = 10.00, far below 48.20.",
    30: "Cap 30: 100 → 29.92. 30·tanh(100/30) = 29.92 — that is the final logit cap at the exit head, not attention.",
    100: "Cap 100: 100 → 76.16. Cap 100 is too loose: 100·tanh(100/100) = 76.16, not 48.20.",
  };
  return { solved: false, kind: "nudge", text: nudges[cap] };
}

export const SOFTCAP_CODE = `import numpy as np

cap = lambda x, c: c * np.tanh(x / c)
for x in [10.0, 50.0, 100.0, 150.0]:
    print(f"score {x:5.1f} -> {cap(x, 50):6.2f}")
print("final 45 ->", f"{cap(45.0, 30):.2f}")
print("scales", [round(float(1 / np.sqrt(q)), 4) for q in [16, 256, 144]])`;

export const SOFTCAP_OUT = `score  10.0 ->   9.87
score  50.0 ->  38.08
score 100.0 ->  48.20
score 150.0 ->  49.75
final 45 -> 27.15
scales [0.25, 0.0625, 0.0833]`;

/* ==========================================================================
   3.3 — In NumPy
   ========================================================================== */

export interface StationDef {
  line: number;
  label: string;
  shape: string;
  caption: string;
}

export const STATIONS: StationDef[] = [
  { line: 12, label: "project q", shape: "q (2, 4, 5, 16)", caption: "x @ wq → reshape 4 heads → transpose" },
  { line: 13, label: "project k", shape: "k (2, 2, 5, 16)", caption: "x @ wk → 2 KV heads, no bias" },
  { line: 14, label: "project v", shape: "v (2, 2, 5, 16)", caption: "x @ wv → 2 KV heads, no bias" },
  { line: 15, label: "rotate with RoPE", shape: "q, k same shapes", caption: "RoPE turns seat 2; seat 0 has angle 0" },
  {
    line: 16,
    label: "share KV heads",
    shape: "k_rep, v_rep (2, 4, 5, 16)",
    caption: "repeat each KV head twice; 4 Q share 2 KV",
  },
  {
    line: 17,
    label: "dot product × 0.25",
    shape: "s (2, 4, 5, 5)",
    caption: "q @ kᵀ × 0.25 (query_pre_attn_scalar 16)",
  },
  { line: 18, label: "softcap 50", shape: "s (2, 4, 5, 5)", caption: "s = 50·tanh(s/50), before the mask" },
  {
    line: 21,
    label: "mask",
    shape: "s (2, 4, 5, 5)",
    caption: "layer 0: (j <= i) & (i - j < 8); layer 1: j <= i",
  },
  {
    line: 22,
    label: "softmax",
    shape: "w (2, 4, 5, 5)",
    caption: "subtract row max, exponentiate, divide by sum",
  },
  { line: 24, label: "mix, merge, wo", shape: "out (2, 5, 64)", caption: "w @ v → merge (2, 5, 64) → @ wo" },
  { line: 30, label: "print", shape: "out (2, 5, 64)", caption: "shape, first three values, all finite" },
];

export const HIGHLIGHT_LINES = [12, 13, 14, 15, 16, 17, 18, 21, 22, 24, 30];

export function stationForLine(line: number): number {
  if (line >= 3 && line <= 8) return 3;
  if (line >= 1 && line <= 2) return 0;
  if (line >= 9 && line <= 11) return 0;
  if (line === 12) return 0;
  if (line === 13) return 1;
  if (line === 14) return 2;
  if (line === 15) return 3;
  if (line === 16) return 4;
  if (line === 17) return 5;
  if (line === 18) return 6;
  if (line >= 19 && line <= 21) return 7;
  if (line >= 22 && line <= 23) return 8;
  if (line === 24) return 9;
  if (line >= 25 && line <= 30) return 10;
  return 0;
}

const PROJ_Q = ["[-0.696 -0.68 0.326]", "[-0.813 -0.277 -0.126]", "[-0.336 0.045 0.589]", "[-0.891 0.228 0.329]"];
const PROJ_K = ["[-0.817 0.165 0.016]", "[1.642 -0.412 -0.223]"];
const PROJ_V = ["[0.592 1.807 1.492]", "[0.076 0.775 -1.991]"];

const ROPE_Q = [
  "[-1.062 0.115 0.271] → [0.338 -1.014 0.188]",
  "[0.226 -0.232 0.624] → [0.117 0.302 0.159]",
  "[-1.312 1.124 -0.485] → [-0.476 -1.661 -0.082]",
  "[2.022 -0.775 -0.929] → [-0.137 2.161 -1.055]",
];
const ROPE_K = ["[-0.692 0.827 0.041] → [-0.464 -0.973 -0.226]", "[-0.373 0.827 -0.726] → [-0.596 -0.683 -1.029]"];

const ROW4 = [
  {
    raw: "[-0.889 0.994 -1.054 -1.729 -6.584]",
    scaled: "[-0.222 0.248 -0.264 -0.432 -1.646]",
    capped: "[-0.222 0.248 -0.264 -0.432 -1.645]",
    weights: "[0.217 0.347 0.208 0.176 0.052]",
  },
  {
    raw: "[2.793 -3.85 2.371 0.075 -0.747]",
    scaled: "[0.698 -0.962 0.593 0.019 -0.187]",
    capped: "[0.698 -0.962 0.593 0.019 -0.187]",
    weights: "[0.332 0.063 0.299 0.168 0.137]",
  },
  {
    raw: "[3.051 1.346 -3.407 7.881 1.556]",
    scaled: "[0.763 0.337 -0.852 1.97 0.389]",
    capped: "[0.763 0.337 -0.852 1.969 0.389]",
    weights: "[0.17 0.111 0.034 0.568 0.117]",
  },
  {
    raw: "[2.19 3.119 -0.6 0.809 -3.764]",
    scaled: "[0.548 0.78 -0.15 0.202 -0.941]",
    capped: "[0.548 0.78 -0.15 0.202 -0.941]",
    weights: "[0.271 0.342 0.135 0.192 0.061]",
  },
];

export function maskFormula(layer: Layer31): string {
  return layer === 0 ? `(j <= i) & (i - j < ${TINY.slidingWindow})` : "(j <= i)";
}

/** Mono probe lines for the current station, head and layer. */
export function probeLines(station: number, head: number, layer: Layer31): string[] {
  const kv = Math.floor(head / 2);
  const row = ROW4[head];
  const preview = layer === 0 ? "columns 3–10 (8 cells)" : "columns 0–10 (11 cells)";
  switch (station) {
    case 0:
      return [`q[0, ${head}, 0, :3] = ${PROJ_Q[head]}`];
    case 1:
      return [`k[0, ${kv}, 0, :3] = ${PROJ_K[kv]}`];
    case 2:
      return [`v[0, ${kv}, 0, :3] = ${PROJ_V[kv]}`];
    case 3:
      return [`q[0, ${head}, 2, :3]: ${ROPE_Q[head]}`, `k[0, ${kv}, 2, :3]: ${ROPE_K[kv]}`];
    case 4:
      return [`head ${head} reads KV ${kv}`, `k_rep[0, ${head}, 0, :3] = ${PROJ_K[kv]}`, "matches k: True"];
    case 5:
      return [`s[0, ${head}, 4, :] raw = ${row.raw}`, `scaled = ${row.scaled}`];
    case 6:
      return [`s[0, ${head}, 4, :] = ${row.capped}`];
    case 7:
      return [
        "row 4 allow: [1 1 1 1 1]",
        "row 2 allow: [1 1 1 0 0]",
        `layer ${layer}: ${maskFormula(layer)}`,
        `mask preview at T = 12, row 10: ${preview}`,
      ];
    case 8:
      return [`w[0, ${head}, 4, :] = ${row.weights}`, "sum 1.000"];
    case 9:
      return ["out[0, 0, :3] = [-0.371 -0.837  0.252]"];
    default:
      return ["(2, 5, 64) [-0.371 -0.837  0.252] True"];
  }
}

export function stationAnnouncement(station: number, head: number, layer: Layer31): string {
  const s = STATIONS[station];
  return `Station ${station + 1} of 11, line ${s.line}: ${s.label}. ${s.shape}. ${probeLines(station, head, layer).join("; ")}.`;
}

export function headAnnouncement(head: number, station: number, layer: Layer31 = 0): string {
  if (station >= 9) return `Head ${head} selected. All four heads are already mixed in out.`;
  return `Head ${head} (reads KV ${Math.floor(head / 2)}): ${probeLines(station, head, layer).join("; ")}.`;
}

export function layerAnnouncement(layer: Layer31): string {
  const w = TINY.slidingWindow;
  const mode = layer === 0 ? `local window ${w}` : "global";
  return `Layer ${layer} (${mode}): mask ${maskFormula(layer)}. T = 5 fits inside window ${w}, so both layers mask the same cells here; at T = 12 row 10 sees columns ${layer === 0 ? "3–10" : "0–10"}.`;
}

export const CHECK33_PROMPT =
  "Pick the missing line from the menu: which line caps the scaled scores before the mask?";
export const CHECK33_LABEL = "Line 18: missing line";
export const CORRECT_LINE_33 = "s = 50 * np.tanh(s / 50)";
export const LINE_OPTIONS = [
  "s = 50 * np.tanh(s / 50)",
  "s = s / 0.25",
  "s = s / 50",
  "s = 30 * np.tanh(s / 30)",
] as const;

const NUDGES_33: Record<string, string> = {
  "s = s / 0.25": "Dividing by 0.25 scales up by 4; that stretches scores. Scaling by 0.25 was line 17's multiply.",
  "s = s / 50": "Dividing by 50 only shrinks linearly; tanh is what bends a score of 100 to 48.20.",
  "s = 30 * np.tanh(s / 30)": "Cap 30 is the final logit cap at the exit head. Attention scores use cap 50.",
};

export const REVEAL_33 =
  "That is line 18: s = 50 * np.tanh(s / 50). It runs after the 0.25 scale (line 17) and before the mask (line 21) and softmax (lines 22–23). Capped at 50, a score of 100 becomes 48.20.";

export function selectFeedback(value: string): { kind: "solved" | "nudge"; text: string } | null {
  if (value === CORRECT_LINE_33) return { kind: "solved", text: REVEAL_33 };
  const nudge = NUDGES_33[value];
  return nudge ? { kind: "nudge", text: nudge } : null;
}

export const ATTENTION_CODE = `import numpy as np

def rope(x, theta=10000):
    T, D = x.shape[-2], x.shape[-1]
    ang = np.arange(T)[:, None] * theta ** (-2 * np.arange(D // 2) / D)
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[..., 0::2], x[..., 1::2]            # even / odd dims
    return np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)

def attend(x, wq, wk, wv, wo, layer=0):
    B, T, C = x.shape
    q = (x @ wq).reshape(B, T, 4, 16).transpose(0, 2, 1, 3)
    k = (x @ wk).reshape(B, T, 2, 16).transpose(0, 2, 1, 3)
    v = (x @ wv).reshape(B, T, 2, 16).transpose(0, 2, 1, 3)
    q, k = rope(q), rope(k)
    k, v = np.repeat(k, 2, axis=1), np.repeat(v, 2, axis=1)   # 4 Q share 2 KV
    s = q @ k.swapaxes(-1, -2) * 0.25              # query_pre_attn_scalar 16
    s = 50 * np.tanh(s / 50)                       # attention logit softcap
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]
    allow = (j <= i) if layer else ((j <= i) & (i - j < 8))
    s = np.where(allow, s, -np.inf)                # layer 0 local, layer 1 global
    w = np.exp(s - s.max(-1, keepdims=True))
    w = w / w.sum(-1, keepdims=True)
    return (w @ v).transpose(0, 2, 1, 3).reshape(B, T, C) @ wo

rng = np.random.default_rng(0)
x = rng.normal(size=(2, 5, 64))
wq, wk, wv, wo = [rng.normal(scale=0.1, size=s) for s in [(64, 64), (64, 32), (64, 32), (64, 64)]]
out = attend(x, wq, wk, wv, wo, 0)
print(out.shape, np.round(out[0, 0, :3], 3), bool(np.isfinite(out).all()))`;

export const ATTENTION_OUT = "(2, 5, 64) [-0.371 -0.837  0.252] True";
