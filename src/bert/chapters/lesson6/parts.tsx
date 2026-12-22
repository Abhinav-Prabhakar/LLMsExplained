import type { PathSpec } from "../../../lib/rough";
import { BERT_BASE, BERT_LARGE, TINY, fmt } from "../../data";

/* ------------------------------------------------------------------ */
/* Shared bits                                                         */
/* ------------------------------------------------------------------ */

/** Plain rough.js paths (no draw-on animation) for hand-drawn SVG overlays. */
export function RoughPaths({ paths }: { paths: PathSpec[] }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill={p.fill}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </>
  );
}

/** Scalloped wax-seal outline in a 100 x 100 viewBox. */
export function scallopPath(cx: number, cy: number, outer: number, inner: number, lobes = 16): string {
  const pts: string[] = [];
  for (let i = 0; i < lobes * 2; i++) {
    const a = (Math.PI * i) / lobes - Math.PI / 2;
    const r = i % 2 === 0 ? outer : inner;
    pts.push(`${i === 0 ? "M" : "L"}${(cx + r * Math.cos(a)).toFixed(2)} ${(cy + r * Math.sin(a)).toFixed(2)}`);
  }
  return `${pts.join(" ")} Z`;
}

/* ------------------------------------------------------------------ */
/* 6.0 — Classify                                                      */
/* ------------------------------------------------------------------ */

export type ClassName60 = "positive" | "negative";
export const CLASS_NAMES_60: readonly ClassName60[] = ["positive", "negative"];
export type Mode60 = "full" | "frozen";
export type Card60 = "A" | "B";
export type Pair60 = readonly [number, number];

/** Pinned verdict probabilities, class order [positive, negative]. Never regenerated. */
export const PROBS_60: Record<Card60, Record<Mode60, readonly [Pair60, Pair60, Pair60]>> = {
  A: {
    full: [
      [0.574, 0.426],
      [0.786, 0.214],
      [0.924, 0.076],
    ],
    frozen: [
      [0.574, 0.426],
      [0.646, 0.354],
      [0.690, 0.31],
    ],
  },
  B: {
    full: [
      [0.426, 0.574],
      [0.214, 0.786],
      [0.076, 0.924],
    ],
    frozen: [
      [0.426, 0.574],
      [0.354, 0.646],
      [0.31, 0.69],
    ],
  },
};

export function leadOf(pair: Pair60): 0 | 1 {
  return pair[0] > pair[1] ? 0 : 1;
}

/** Task head: C * K + K with C = 768, K = 2 → 1,538. */
export function headParams60(): number {
  return BERT_BASE.embd * 2 + 2;
}

/** Full fine-tune = backbone + pooler + head; frozen = head only. */
export function trainable60(full: boolean): number {
  const head = headParams60();
  return full ? BERT_BASE.backbone + BERT_BASE.pooler + head : head;
}

export const CLASSIFY_PY = `import numpy as np

rng = np.random.default_rng(0)
B, T, C, K = 2, 6, 768, 2
x = rng.normal(0, 0.2, (B, T, C))               # encoder output
Wp, bp = rng.normal(0, 0.1, (C, C)), np.zeros(C)
Wc, bc = rng.normal(0, 0.1, (C, K)), np.zeros(K)
cls = x[:, 0]                                   # [CLS] row only
pooled = np.tanh(cls @ Wp + bp)                 # pooler -> (B, C)
logits = pooled @ Wc + bc                       # task head -> (B, K)
print(cls.shape, pooled.shape, logits.shape)
print("logits:", np.round(logits, 2).tolist())
print("head params:", C * K + K, "| tiny 2-class:", 64 * 2 + 2, "| base 3-class:", 768 * 3 + 3)`;

export const CLASSIFY_OUT = `(2, 768) (2, 768) (2, 2)
logits: [[-1.27, 2.48], [2.24, -0.11]]
head params: 1538 | tiny 2-class: 130 | base 3-class: 2307`;

/* ------------------------------------------------------------------ */
/* 6.1 — Pairs                                                         */
/* ------------------------------------------------------------------ */

export const PAIR_A = ["[CLS]", "the", "cat", "sat", "on", "the", "mat", "[SEP]"] as const;

export interface PairCard61 {
  b: string;
  isNext: number;
  notNext: number;
}

export const PAIR_CARDS: readonly PairCard61[] = [
  { b: "it slept in the sun", isNext: 0.86, notNext: 0.14 },
  { b: "the stock market fell hard", isNext: 0.11, notNext: 0.89 },
  { b: "the cat flew to Mars", isNext: 0.24, notNext: 0.76 },
];

export const PAIR_WEIGHTS = [
  0.04, 0.05, 0.18, 0.1, 0.03, 0.04, 0.12, 0.04, 0.2, 0.1, 0.02, 0.03, 0.05, 0.0,
] as const;

/** [CLS] A(8 tokens) + B(5 words) + [SEP] = 14 tokens for every card. */
export function pairTokens(b: string): string[] {
  return [...PAIR_A, ...b.split(" "), "[SEP]"];
}

export function segmentOf(i: number): 0 | 1 {
  return i <= 7 ? 0 : 1;
}

export function positionOf(i: number): number {
  return i;
}

export function maskOf(_i: number): 1 {
  return 1;
}

export function weightSums(): { a: number; b: number } {
  const a = PAIR_WEIGHTS.slice(0, 8).reduce<number>((s, v) => s + v, 0);
  const b = PAIR_WEIGHTS.slice(8).reduce<number>((s, v) => s + v, 0);
  return { a: Number(a.toFixed(2)), b: Number(b.toFixed(2)) };
}

export const PAIRS_PY = `import numpy as np

rng = np.random.default_rng(0)
segs = np.array([0, 0, 0, 0, 1, 1, 1])          # [CLS] the cat [SEP] it slept [SEP]
pos  = np.arange(len(segs))
pooled = np.tanh(rng.normal(0, 0.5, 768))       # pooled [CLS] row, (768,)
Wn, bn = rng.normal(0, 0.05, (768, 2)), np.zeros(2)
logits = pooled @ Wn + bn                       # NSP head -> (2,)
print("segs", segs.tolist(), "| pos", pos.tolist())
print("nsp logits", np.round(logits, 2).tolist(), "| head params:", 768 * 2 + 2)`;

export const PAIRS_OUT = `segs [0, 0, 0, 0, 1, 1, 1] | pos [0, 1, 2, 3, 4, 5, 6]
nsp logits [-0.14, 0.15] | head params: 1538`;

/* ------------------------------------------------------------------ */
/* 6.2 — Scale                                                         */
/* ------------------------------------------------------------------ */

export interface Config62 {
  V: number;
  C: number;
  L: number;
  H: number;
  I: number;
  P: number;
}

export type PresetKey62 = "tiny" | "base" | "large";

export const TINY_CFG_62: Config62 = {
  V: TINY.vocab,
  C: TINY.embd,
  L: TINY.layers,
  H: TINY.heads,
  I: TINY.intermediate,
  P: TINY.maxPos,
};

export const BASE_CFG_62: Config62 = {
  V: BERT_BASE.vocab,
  C: BERT_BASE.embd,
  L: BERT_BASE.layers,
  H: BERT_BASE.heads,
  I: BERT_BASE.intermediate,
  P: BERT_BASE.maxPos,
};

export const LARGE_CFG_62: Config62 = {
  V: BERT_LARGE.vocab,
  C: BERT_LARGE.embd,
  L: BERT_LARGE.layers,
  H: BERT_LARGE.heads,
  I: BERT_LARGE.intermediate,
  P: BERT_LARGE.maxPos,
};

export interface Preset62 {
  key: PresetKey62;
  label: string;
  cfg: Config62;
}

export const PRESETS_62: readonly Preset62[] = [
  { key: "tiny", label: "Tiny", cfg: TINY_CFG_62 },
  { key: "base", label: "BERT-base", cfg: BASE_CFG_62 },
  { key: "large", label: "BERT-large", cfg: LARGE_CFG_62 },
];

export function sameCfg(a: Config62, b: Config62): boolean {
  return a.V === b.V && a.C === b.C && a.L === b.L && a.H === b.H && a.I === b.I && a.P === b.P;
}

/** Integer counts only: full float32 MiB label like "1,282.6 MiB". */
export function formatMib(total: number): string {
  const fixed = ((total * 4) / 1024 ** 2).toFixed(1);
  const [whole, frac] = fixed.split(".");
  return `${fmt(Number(whole))}.${frac} MiB`;
}

export interface Parts62 {
  emb: number;
  layer: number;
  enc: number;
  pooler: number;
  mlm: number;
  nsp: number;
  total: number;
  mib: number;
  mibLabel: string;
  headDim: string;
  whole: boolean;
  exactBase: boolean;
  exactLarge: boolean;
  activePreset: PresetKey62 | null;
}

/** One pure counter mirroring scale.py: every ledger value derives from here. */
export function countParts(cfg: Config62): Parts62 {
  const { V, C, L, H, I, P } = cfg;
  const emb = V * C + P * C + 2 * C + 2 * C;
  const layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C);
  const enc = L * layer;
  const pooler = C * C + C;
  const mlm = C * C + C + 2 * C + V;
  const nsp = 2 * C + 2;
  const total = emb + enc + pooler + mlm + nsp;
  const mib = (total * 4) / 1024 ** 2;
  const whole = C % H === 0;
  const headDim = whole ? fmt(C / H) : (C / H).toFixed(2);
  const exactBase = sameCfg(cfg, BASE_CFG_62);
  const exactLarge = sameCfg(cfg, LARGE_CFG_62);
  const activePreset: PresetKey62 | null = sameCfg(cfg, TINY_CFG_62)
    ? "tiny"
    : exactBase
      ? "base"
      : exactLarge
        ? "large"
        : null;
  return {
    emb,
    layer,
    enc,
    pooler,
    mlm,
    nsp,
    total,
    mib,
    mibLabel: formatMib(total),
    headDim,
    whole,
    exactBase,
    exactLarge,
    activePreset,
  };
}

export interface Scale62 {
  key: keyof Config62;
  label: string;
  min: number;
  max: number;
  step: number;
  endLabels: readonly [string, string];
  valueText: (value: number) => string;
}

const scaleValueText = (label: string) => (value: number) => `${label} ${fmt(value)}`;

/** Six brass dials in fixed case order. */
export const SCALES_62: readonly Scale62[] = [
  { key: "L", label: "layers", min: 2, max: 24, step: 1, endLabels: ["2", "24"], valueText: scaleValueText("layers") },
  {
    key: "C",
    label: "hidden size",
    min: 64,
    max: 1024,
    step: 64,
    endLabels: [fmt(64), fmt(1024)],
    valueText: scaleValueText("hidden size"),
  },
  { key: "H", label: "heads", min: 4, max: 16, step: 4, endLabels: ["4", "16"], valueText: scaleValueText("heads") },
  {
    key: "I",
    label: "FFN size",
    min: 256,
    max: 4096,
    step: 256,
    endLabels: [fmt(256), fmt(4096)],
    valueText: scaleValueText("FFN size"),
  },
  { key: "V", label: "vocab", min: 260, max: 30522, step: 1, endLabels: [fmt(260), fmt(30522)], valueText: scaleValueText("vocab") },
  {
    key: "P",
    label: "max positions",
    min: 64,
    max: 512,
    step: 64,
    endLabels: [fmt(64), fmt(512)],
    valueText: scaleValueText("max positions"),
  },
];

export const SCALE_PY = `def count_bert(V, C, L, I, P=512):
    emb = V * C + P * C + 2 * C + 2 * C          # tokens + positions + segments + LN
    layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
    backbone = emb + L * layer
    pooler = C * C + C
    mlm = C * C + C + 2 * C + V                 # dense + bias + LN + tied-decoder bias
    nsp = C * 2 + 2
    return layer, backbone, pooler, mlm, nsp, backbone + pooler + mlm + nsp

layer, backbone, pooler, mlm, nsp, total = count_bert(30522, 768, 12, 3072)
print("per layer", layer)
print("backbone", backbone)
print("with pooler", backbone + pooler)
print("MLM head extra", mlm)
print("with NSP", total)
print("fp32 MiB", round(total * 4 / 1024**2, 1))
print("tiny", count_bert(260, 64, 2, 256, 64)[-1], "| large", count_bert(30522, 1024, 24, 4096)[-1])`;

export const SCALE_OUT = `per layer 7087872
backbone 108891648
with pooler 109482240
MLM head extra 622650
with NSP 110106428
fp32 MiB 420.0
tiny 129798 | large 336226108`;

/* ------------------------------------------------------------------ */
/* 6.3 — One page                                                      */
/* ------------------------------------------------------------------ */

export const LETTERS_63 = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"] as const;
export type Letter63 = (typeof LETTERS_63)[number];

export interface Tag63 {
  letter: Letter63;
  short: string;
}

export const TAGS_63: readonly Tag63[] = [
  { letter: "A", short: "Pack" },
  { letter: "B", short: "Pieces" },
  { letter: "C", short: "Stamps" },
  { letter: "D", short: "Masks" },
  { letter: "E", short: "Full grid" },
  { letter: "F", short: "Heads" },
  { letter: "G", short: "Block" },
  { letter: "H", short: "Pooler" },
  { letter: "I", short: "Tied decoder" },
  { letter: "J", short: "Recipe" },
  { letter: "K", short: "Task head" },
  { letter: "L", short: "Scale" },
];

export const REMINDERS_63: Record<Letter63, { short: string; line: string }> = {
  A: { short: "Pack", line: "One packed sequence: [CLS] A [SEP] B [SEP], segments 0/1." },
  B: { short: "Pieces", line: "30,522 pieces; rare words split into ## tails (un · ##play · ##able)." },
  C: { short: "Stamps", line: "Input = E(ids) + P(pos) + S(seg), then LayerNorm. Base: 23,837,184." },
  D: { short: "Masks", line: "15% chosen: 80% [MASK], 10% random, 10% same; pads masked to 0." },
  E: { short: "Full grid", line: "Full attention: every token queries every token. No causal curtain." },
  F: { short: "Heads", line: "12 heads × 64 dims; weights (T, 12, 64) → merge (T, 768) → Wo." },
  G: { short: "Block", line: "Attention → add → LN; FFN 768 → 3,072 → GELU → 768 → add → LN." },
  H: { short: "Pooler", line: "tanh([CLS] @ Wp + bp) → 590,592 params at base; feeds sentence tasks." },
  I: { short: "Tied decoder", line: "Dense → GELU → LN → dot with E.T (+ b_dec). Tied, extra 622,650." },
  J: { short: "Recipe", line: "Adam, lr 1e-4, 10,000-step warmup, linear decay, 1M steps, MLM + NSP." },
  K: { short: "Task head", line: "Swap the head: [CLS] → pooler → 1,538 params for 2 classes." },
  L: { short: "Scale", line: "Tiny: 129,798 params, 2 layers. Base: 110,106,428, 12 layers." },
};

export const CHECKLIST_63: readonly string[] = [
  "WordPiece + specials",
  "One packed sequence (segments 0/1)",
  "Three stamps + LayerNorm",
  "15% masking + pad masks",
  "Full bidirectional attention",
  "Multi-head attention + Wo",
  "Post-LN block with GELU FFN",
  "Pooler + tied MLM decoder + task head",
];

export const SIZES_63: readonly string[] = [
  `Tiny ${fmt(TINY.params)} · ${formatMib(TINY.params)}`,
  `BERT-base ${fmt(BERT_BASE.params)} · ${formatMib(BERT_BASE.params)}`,
  `BERT-large ${fmt(BERT_LARGE.params)} · ${formatMib(BERT_LARGE.params)} (paper rounds to 340M)`,
];

export const ONE_PAGE_PY = `def bert_params(V, C, L, H, I, P=512):
    emb = V * C + P * C + 2 * C + 2 * C
    layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
    pooler = C * C + C
    mlm = C * C + C + 2 * C + V
    return emb + L * layer + pooler + mlm + C * 2 + 2

ids  = [101, 1996, 4937, 2938, 2006, 1996, 103, 102]      # [CLS] the cat sat on the [MASK] [SEP]
segs = [0] * len(ids)
pos  = list(range(len(ids)))
print("tokens:", len(ids), "| segments unique:", set(segs), "| max pos:", max(pos))
print("Tiny BERT:", bert_params(260, 64, 2, 4, 256, 64), "params")
print("BERT-base:", bert_params(30522, 768, 12, 12, 3072), "params")`;

export const ONE_PAGE_OUT = `tokens: 8 | segments unique: {0} | max pos: 7
Tiny BERT: 129798 params
BERT-base: 110106428 params`;
