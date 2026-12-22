import type { CSSProperties } from "react";
import type { PathSpec } from "../../../lib/rough";
import { CANONICAL, GEMMA2_27B, GEMMA2_2B, GEMMA2_9B, TINY, fmt, softmax } from "../../data";

/** CSS custom-property helper for the few dynamic positions in lesson 6. */
export function cssVars(vars: Record<string, string | number>): CSSProperties {
  return vars as CSSProperties;
}

/* ==========================================================================
   Shared drawing bits
   ========================================================================== */

export function RoughPaths({ paths }: { paths: PathSpec[] }) {
  return (
    <g>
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
    </g>
  );
}

/** Mint confirmation stamp: a drawn circled tick, never a font glyph. */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`gm6-tick ${className}`.trim()}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <circle cx="12" cy="12" r="10.1" fill="#bfe3c6" stroke="#275a3a" strokeWidth="1.6" />
      <path
        d="M6.4 12.5 10.2 16.2 17.4 8.1"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Plain drawn mint tick for the static checklist: a mint underlay and an ink-green stroke. */
export function MintCheck({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`gm6-check-tick ${className}`.trim()}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M4.2 12.8 9.5 18.4 20 5.6"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M4.4 13 9.6 18.2 19.8 5.8"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/* ==========================================================================
   Lesson 6.0 — sampling helpers (deterministic, no Math.random anywhere)
   ========================================================================== */

/** First 12 draws of np.random.default_rng(0), printed to 4 dp. */
export const UNIFORMS: readonly number[] = [
  0.637, 0.2698, 0.041, 0.0165, 0.8133, 0.9128, 0.6066, 0.7295, 0.5436, 0.9351, 0.8159, 0.0027,
];

export const TOKENS: readonly string[] = CANONICAL.tokens;
export const WORDS: readonly string[] = CANONICAL.words;

/**
 * Temperature → top-k → top-p. Returns kept candidate indices (ascending) and
 * the renormalized probabilities aligned with `keep`.
 */
export function filterOdds(
  logits: readonly number[],
  temp: number,
  k: number,
  p: number
): { keep: number[]; probs: number[] } {
  const t = Math.max(temp, 0.05);
  const full = softmax(logits.map((v) => v / t));
  const ranked = logits
    .map((_, i) => i)
    .sort((a, b) => full[b] - full[a] || a - b);
  let keep = ranked.slice(0, Math.min(k, logits.length)).sort((a, b) => a - b);

  const bestFirst = [...keep].sort((a, b) => full[b] - full[a] || a - b);
  const chosen: number[] = [];
  let mass = 0;
  for (const i of bestFirst) {
    chosen.push(i);
    mass += full[i];
    if (mass >= p - 1e-12) break;
  }
  keep = chosen.sort((a, b) => a - b);

  const keptMass = keep.reduce((s, i) => s + full[i], 0);
  const probs = keep.map((i) => full[i] / keptMass);
  return { keep, probs };
}

/** Running cumulative widths; last boundary is exactly 1. */
export function cumulative(probs: readonly number[]): number[] {
  const out: number[] = [];
  let s = 0;
  for (const p of probs) {
    s += p;
    out.push(s);
  }
  if (out.length > 0) out[out.length - 1] = 1;
  return out;
}

/** Smallest index with u < cum[i] (clamped to the last beam). */
export function drawPick(probs: readonly number[], u: number): number {
  const cum = cumulative(probs);
  for (let i = 0; i < cum.length; i++) {
    if (u < cum[i]) return i;
  }
  return Math.max(0, probs.length - 1);
}

export function fmtProb4(x: number): string {
  return x.toFixed(4);
}

/* ==========================================================================
   Lesson 6.1 — KV cache models and byte math
   ========================================================================== */

export type ModelId = "Tiny" | "2B" | "9B" | "27B";

export interface KvModel {
  id: ModelId;
  name: ModelId;
  layers: number;
  kvHeads: number;
  headDim: number;
  width: number;
  ctxMax: number;
  window: number;
  precision: "fp32" | "bf16";
}

export const KV_MODELS: readonly KvModel[] = [
  {
    id: "Tiny",
    name: "Tiny",
    layers: TINY.layers,
    kvHeads: TINY.kvHeads,
    headDim: TINY.headDim,
    width: 4,
    ctxMax: TINY.block,
    window: TINY.slidingWindow,
    precision: "fp32",
  },
  {
    id: "2B",
    name: "2B",
    layers: GEMMA2_2B.layers,
    kvHeads: GEMMA2_2B.kvHeads,
    headDim: GEMMA2_2B.headDim,
    width: 2,
    ctxMax: GEMMA2_2B.block,
    window: GEMMA2_2B.slidingWindow,
    precision: "bf16",
  },
  {
    id: "9B",
    name: "9B",
    layers: GEMMA2_9B.layers,
    kvHeads: GEMMA2_9B.kvHeads,
    headDim: GEMMA2_9B.headDim,
    width: 2,
    ctxMax: GEMMA2_9B.block,
    window: GEMMA2_9B.slidingWindow,
    precision: "bf16",
  },
  {
    id: "27B",
    name: "27B",
    layers: GEMMA2_27B.layers,
    kvHeads: GEMMA2_27B.kvHeads,
    headDim: GEMMA2_27B.headDim,
    width: 2,
    ctxMax: GEMMA2_27B.block,
    window: GEMMA2_27B.slidingWindow,
    precision: "bf16",
  },
];

export function modelById(id: ModelId): KvModel {
  return KV_MODELS.find((m) => m.id === id) ?? KV_MODELS[1];
}

export interface CacheInfo {
  one: number;
  localLayers: number;
  globalLayers: number;
  localTokens: number;
  localBytes: number;
  globalBytes: number;
  totalBytes: number;
  perToken: number;
}

export function cacheFor(m: KvModel, tokens: number, cap: boolean): CacheInfo {
  const one = 2 * m.kvHeads * m.headDim * m.width;
  const localLayers = Math.floor(m.layers / 2);
  const globalLayers = m.layers - localLayers;
  const localTokens = cap ? Math.min(tokens, m.window) : tokens;
  const localBytes = localLayers * one * localTokens;
  const globalBytes = globalLayers * one * tokens;
  const totalBytes = localBytes + globalBytes;
  const perToken = m.layers * one;
  return { one, localLayers, globalLayers, localTokens, localBytes, globalBytes, totalBytes, perToken };
}

export function fmtMem(bytes: number): string {
  if (bytes === 0) return "0 MiB";
  if (bytes < 2 ** 20) {
    const kib = bytes / 1024;
    const shown = Number.isInteger(kib) ? fmt(kib) : String(Math.round(kib * 10) / 10);
    return `${shown} KiB`;
  }
  const mib = Math.round((bytes / 2 ** 20) * 10) / 10;
  return `${Number.isInteger(mib) ? fmt(mib) : mib.toFixed(1)} MiB`;
}

export function perTokenLabel(perToken: number): string {
  if (perToken < 1024) return `${fmt(perToken)} B/token`;
  return `${fmt(perToken / 1024)} KiB/token`;
}

export function perTokenAnnounce(perToken: number): string {
  if (perToken < 1024) return `${fmt(perToken)} B per token`;
  return `${fmt(perToken / 1024)} KiB per token`;
}

/* ==========================================================================
   Lesson 6.2 — presets, parameter counter and KV sizing
   ========================================================================== */

export type PresetName = "Tiny" | "2B" | "9B" | "27B";

export interface Cfg {
  V: number;
  C: number;
  L: number;
  H: number;
  KV: number;
  D: number;
  F: number;
}

export interface Preset {
  name: PresetName;
  cfg: Cfg;
  qScalar: number;
  ctx: number;
  window: number;
  precision: "fp32" | "bf16";
}

export const PRESETS: readonly Preset[] = [
  {
    name: "Tiny",
    cfg: { V: TINY.vocab, C: TINY.dModel, L: TINY.layers, H: TINY.heads, KV: TINY.kvHeads, D: TINY.headDim, F: TINY.hidden },
    qScalar: TINY.queryPreAttnScalar,
    ctx: TINY.block,
    window: TINY.slidingWindow,
    precision: "fp32",
  },
  {
    name: "2B",
    cfg: { V: GEMMA2_2B.vocab, C: GEMMA2_2B.dModel, L: GEMMA2_2B.layers, H: GEMMA2_2B.heads, KV: GEMMA2_2B.kvHeads, D: GEMMA2_2B.headDim, F: GEMMA2_2B.hidden },
    qScalar: GEMMA2_2B.queryPreAttnScalar,
    ctx: GEMMA2_2B.block,
    window: GEMMA2_2B.slidingWindow,
    precision: "bf16",
  },
  {
    name: "9B",
    cfg: { V: GEMMA2_9B.vocab, C: GEMMA2_9B.dModel, L: GEMMA2_9B.layers, H: GEMMA2_9B.heads, KV: GEMMA2_9B.kvHeads, D: GEMMA2_9B.headDim, F: GEMMA2_9B.hidden },
    qScalar: GEMMA2_9B.queryPreAttnScalar,
    ctx: GEMMA2_9B.block,
    window: GEMMA2_9B.slidingWindow,
    precision: "bf16",
  },
  {
    name: "27B",
    cfg: { V: GEMMA2_27B.vocab, C: GEMMA2_27B.dModel, L: GEMMA2_27B.layers, H: GEMMA2_27B.heads, KV: GEMMA2_27B.kvHeads, D: GEMMA2_27B.headDim, F: GEMMA2_27B.hidden },
    qScalar: GEMMA2_27B.queryPreAttnScalar,
    ctx: GEMMA2_27B.block,
    window: GEMMA2_27B.slidingWindow,
    precision: "bf16",
  },
];

export function presetByName(name: PresetName): Preset {
  return PRESETS.find((p) => p.name === name) ?? PRESETS[1];
}

export function sameCfg(a: Cfg, b: Cfg): boolean {
  return a.V === b.V && a.C === b.C && a.L === b.L && a.H === b.H && a.KV === b.KV && a.D === b.D && a.F === b.F;
}

export interface Counts {
  attn: number;
  mlp: number;
  norms: number;
  layer: number;
  total: number;
  bf16: number;
}

export function count(V: number, C: number, L: number, H: number, KV: number, D: number, F: number): Counts {
  const attn = C * H * D + 2 * C * KV * D + H * D * C;
  const mlp = 3 * C * F;
  const norms = 4 * C;
  const layer = attn + mlp + norms;
  const total = V * C + C + L * layer;
  return { attn, mlp, norms, layer, total, bf16: total * 2 };
}

export interface KvInfo {
  one: number;
  perToken: number;
  full: number;
  capped: number;
  localLayers: number;
  globalLayers: number;
  precision: "fp32" | "bf16";
  ctx: number;
  window: number;
}

export function kvFor(cfg: Cfg, base: Preset): KvInfo {
  const widthBytes = base.precision === "fp32" ? 4 : 2;
  const one = 2 * cfg.KV * cfg.D * widthBytes;
  const perToken = cfg.L * one;
  const full = perToken * base.ctx;
  const localLayers = Math.floor(cfg.L / 2);
  const globalLayers = cfg.L - localLayers;
  const localTokens = Math.min(base.ctx, base.window);
  const capped = localLayers * one * localTokens + globalLayers * one * base.ctx;
  return {
    one,
    perToken,
    full,
    capped,
    localLayers,
    globalLayers,
    precision: base.precision,
    ctx: base.ctx,
    window: base.window,
  };
}

export function fmtRatio(F: number, C: number): string {
  return F % C === 0 ? String(F / C) : (F / C).toFixed(2);
}

export function fmtGB(bytes: number): string {
  return (bytes / 1e9).toFixed(2);
}

export function fmtGiB(bytes: number): string {
  return (bytes / 2 ** 30).toFixed(2);
}

export function scaleText(qScalar: number): string {
  if (qScalar === 144) return "1/12 ≈ 0.0833";
  if (qScalar === 16) return "0.25";
  if (qScalar === 256) return "0.0625";
  return (1 / Math.sqrt(qScalar)).toFixed(4);
}

export function scaleNum(qScalar: number): string {
  if (qScalar === 16) return "0.25";
  if (qScalar === 256) return "0.0625";
  if (qScalar === 144) return "0.0833";
  return (1 / Math.sqrt(qScalar)).toFixed(4);
}

function fmtKib(bytes: number): string {
  const kib = bytes / 1024;
  if (Number.isInteger(kib)) return fmt(kib);
  const tenths = Math.round(kib * 100) / 100;
  return String(tenths);
}

export interface ScaleView {
  cfg: Cfg;
  base: Preset;
  counts: Counts;
  kv: KvInfo;
  tinyFp32: boolean;
  qWidth: number;
  differs: boolean;
  paramsLine: string;
  weightsLine: string;
  weightsAnnounce: string;
  layerLine: string;
  hiddenLine: string;
  qLine: string;
  qTag: string;
  qNote: string | null;
  scalarLine: string;
  scalarNote: string | null;
  kvLine: string;
  perTokenText: string;
  fullText: string;
  cappedText: string;
}

export function buildScaleView(cfg: Cfg, base: Preset, tinyRecipe: boolean): ScaleView {
  const counts = count(cfg.V, cfg.C, cfg.L, cfg.H, cfg.KV, cfg.D, cfg.F);
  const kv = kvFor(cfg, base);
  const qWidth = cfg.H * cfg.D;
  const differs = qWidth !== cfg.C;
  const fp32 = counts.total * 4;

  let weightsLine: string;
  let weightsAnnounce: string;
  if (tinyRecipe) {
    weightsLine = `weights fp32 ${fmt(fp32)} B = ${fmtKib(fp32)} KiB`;
    weightsAnnounce = `fp32 ${fmt(fp32)} B = ${fmtKib(fp32)} KiB`;
  } else {
    weightsLine = `weights bf16 ${fmt(counts.bf16)} B = ${fmtGB(counts.bf16)} GB / ${fmtGiB(counts.bf16)} GiB`;
    weightsAnnounce = `bf16 ${fmtGB(counts.bf16)} GB, ${fmtGiB(counts.bf16)} GiB`;
  }

  const perTokenText = perTokenLabel(kv.perToken);
  const fullText = fmtMem(kv.full);
  const cappedText = fmtMem(kv.capped);

  return {
    cfg,
    base,
    counts,
    kv,
    tinyFp32: tinyRecipe,
    qWidth,
    differs,
    paramsLine: `params ${fmt(counts.total)}`,
    weightsLine,
    weightsAnnounce,
    layerLine: `layer ${fmt(counts.layer)} = attn ${fmt(counts.attn)} + GeGLU ${fmt(counts.mlp)} + norms ${fmt(counts.norms)}`,
    hiddenLine: `GeGLU hidden ${fmt(cfg.F)} = ${fmtRatio(cfg.F, cfg.C)} × ${fmt(cfg.C)}`,
    qLine: `q-width ${fmt(qWidth)} ${differs ? "≠" : "="} hidden ${fmt(cfg.C)}`,
    qTag: differs ? "attention width ≠ hidden" : "attention width = hidden · wq and wo are square",
    qNote: !differs && base.name === "Tiny" ? "square by coincidence" : null,
    scalarLine: `query_pre_attn_scalar ${base.qScalar} → 1/√${base.qScalar} = ${scaleText(base.qScalar)}`,
    scalarNote: base.qScalar !== cfg.D ? `${base.qScalar}, not head_dim ${cfg.D}` : null,
    kvLine: `KV cache ${perTokenText} · ${fullText} ${kv.precision === "fp32" ? `at ${fmt(kv.ctx)}` : "full"} · ${cappedText} capped`,
    perTokenText,
    fullText,
    cappedText,
  };
}

export function presetSummary(preset: Preset): string {
  const view = buildScaleView(preset.cfg, preset, preset.name === "Tiny");
  const attnClause = view.differs
    ? `Attention width ${fmt(view.qWidth)} differs from hidden ${fmt(view.cfg.C)}: non-square wq and wo.`
    : `Attention width ${fmt(view.qWidth)} equals hidden ${fmt(view.cfg.C)}.`;
  return `${preset.name}: ${fmt(view.counts.total)} parameters. ${view.weightsAnnounce}. ${attnClause} Query scale ${scaleNum(preset.qScalar)}. KV cache ${perTokenAnnounce(view.kv.perToken)}, ${view.fullText} full, ${view.cappedText} capped.`;
}

export function customSummary(view: ScaleView, matchedName: PresetName | null): string {
  const tail = matchedName ? ` Matches ${matchedName}.` : "";
  return `Custom recipe: ${fmt(view.counts.total)} parameters. ${view.weightsAnnounce}. Attention width ${fmt(view.qWidth)} ${view.differs ? "≠" : "="} hidden ${fmt(view.cfg.C)}. Query scale ${scaleNum(view.base.qScalar)}.${tail}`;
}

export const DISTILL_STRIP: ReadonlyArray<{ name: PresetName; text: string }> = [
  { name: "2B", text: "2B · 2T tokens · distilled from 27B" },
  { name: "9B", text: "9B · 8T tokens · distilled from 27B" },
  { name: "27B", text: "27B · 13T tokens · teacher" },
];

/* ==========================================================================
   Lesson 6.3 — field-guide lenses and checklist
   ========================================================================== */

export type ZoneId = "furnace" | "lehr" | "bench" | "showroom";

export interface Lens {
  id: string;
  label: string;
  x: number;
  y: number;
  band: "above" | "below";
  zone: ZoneId;
  footer: string;
  lines: string[];
  codes: string[];
}

export const ZONE_LABEL: Record<ZoneId, string> = {
  furnace: "furnace shed",
  lehr: "annealing lehr",
  bench: "lens bench",
  showroom: "showroom glasshouse",
};

export const LENSES: readonly Lens[] = [
  {
    id: "catalog",
    label: "catalog",
    x: 10,
    y: 34,
    band: "above",
    zone: "furnace",
    footer: "station: furnace shed · hopper",
    lines: [
      "SentencePiece: 256,000 pieces (real Gemma 2); Tiny lab reads raw bytes, vocab 256.",
      "x = emb[ids] * √C — ×8 Tiny, ×48 2B.",
      "emb is tied to the output head: no separate lm_head.",
    ],
    codes: ["x = emb[ids] * √C", "emb[ids]", "emb", "lm_head"],
  },
  {
    id: "rmsnorm",
    label: "RMSNorm",
    x: 20,
    y: 62,
    band: "below",
    zone: "furnace",
    footer: "station: furnace shed · hopper scale",
    lines: [
      "x / √(mean(x²) + eps) * (1 + w), eps 1e-6.",
      "No mean subtraction, no beta; w starts at 0 so (1 + w) starts at 1.",
      "Four norms per layer plus final norm.",
    ],
    codes: ["x / √(mean(x²) + eps) * (1 + w)", "(1 + w)"],
  },
  {
    id: "geglu",
    label: "GeGLU",
    x: 28,
    y: 34,
    band: "above",
    zone: "furnace",
    footer: "station: furnace shed · twin bellows",
    lines: [
      "gelu_tanh(z @ w_gate) * (z @ w_up), then @ w_down.",
      "Hidden width: 256 Tiny (4 × 64), 9,216 (4 ×), 14,336 (4 ×), 36,864 (8 × for 27B).",
    ],
    codes: ["gelu_tanh(z @ w_gate) * (z @ w_up)", "@ w_down"],
  },
  {
    id: "sandwich",
    label: "sandwich norms",
    x: 41,
    y: 36,
    band: "above",
    zone: "lehr",
    footer: "station: annealing lehr · four collars",
    lines: [
      "x = x + post_attention_layernorm(attn(input_layernorm(x)))",
      "x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))",
      "After the stack: x = rmsnorm(x, final_norm), no residual after it.",
    ],
    codes: [
      "x = x + post_attention_layernorm(attn(input_layernorm(x)))",
      "x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))",
      "x = rmsnorm(x, final_norm)",
    ],
  },
  {
    id: "windows",
    label: "local + global",
    x: 47,
    y: 64,
    band: "below",
    zone: "lehr",
    footer: "station: annealing lehr · side windows",
    lines: [
      "Layer 0 local: j ≤ i and i − j < W (Tiny 8; real 4,096). Layer 1 global: j ≤ i.",
      "4 query heads share 2 KV heads (group 2); no biases anywhere.",
      "Scores: q @ kᵀ * scalar**-0.5, then 50·tanh(s/50), then mask, then softmax.",
    ],
    codes: ["j ≤ i and i − j < W", "q @ kᵀ * scalar**-0.5", "50·tanh(s/50)"],
  },
  {
    id: "rope",
    label: "RoPE",
    x: 57,
    y: 36,
    band: "above",
    zone: "bench",
    footer: "station: lens bench · optical rail",
    lines: [
      "Pair (a, b) turns by pos * θ^(-2i/D), θ = 10,000.",
      "(a cos − b sin, a sin + b cos) on q and on k.",
      "Scores depend on the gap: (2, 5) and (9, 12) both −0.0214.",
    ],
    codes: ["pos * θ^(-2i/D)", "(a cos − b sin, a sin + b cos)", "(2, 5)", "(9, 12)"],
  },
  {
    id: "loss",
    label: "loss",
    x: 63,
    y: 66,
    band: "below",
    zone: "bench",
    footer: "station: lens bench · scoring pane",
    lines: [
      "Cross-entropy = −log(prob of the right token): canonical loss 0.823, ppl 2.28.",
      "dlogits = probs − onehot(target): −0.561 for \" lens\".",
      "Back through a cap slope 1 − tanh²(z/c): 0.420 at z 50; 0.181 at z 45 cap 30.",
    ],
    codes: ["−log(prob of the right token)", "dlogits = probs − onehot(target)", "1 − tanh²(z/c)"],
  },
  {
    id: "adamw",
    label: "AdamW",
    x: 70,
    y: 38,
    band: "above",
    zone: "bench",
    footer: "station: lens bench · governor",
    lines: [
      "Lab recipe only: warmup 50, total 800, peak 3e-3, cosine to 10%.",
      "Two running ledgers m and v with decoupled decay; lr 0.050 lands w 0.44975 from 0.50.",
    ],
    codes: ["m and v", "lr 0.050 lands w 0.44975 from 0.50"],
  },
  {
    id: "tied",
    label: "tied head",
    x: 76,
    y: 66,
    band: "below",
    zone: "bench",
    footer: "station: lens bench · exit door",
    lines: [
      "logits = rmsnorm(x, n_f) @ emb.T from the raw catalog",
      "then 30·tanh(logits / 30).",
      "Tied saves 16,384 (Tiny) and 589,824,000 (2B); no separate lm_head.",
    ],
    codes: ["logits = rmsnorm(x, n_f) @ emb.T", "30·tanh(logits / 30)", "lm_head"],
  },
  {
    id: "sampling",
    label: "sampling",
    x: 83,
    y: 36,
    band: "above",
    zone: "showroom",
    footer: "station: showroom · spectroscope",
    lines: [
      "Divide logits by T; top-k keeps the best k; top-p keeps the smallest set reaching p.",
      "u from default_rng(0): 0.6370 lands \" bowl\" (0.4391 → 0.7054); greedy picks \" lens\".",
      "T 0.7 + top-p 0.90 keeps lens, bowl, vase at 0.589, 0.288, 0.122; u 0.6370 lands \" bowl\".",
    ],
    codes: ["default_rng(0): 0.6370 lands \" bowl\" (0.4391 → 0.7054)", "T 0.7 + top-p 0.90"],
  },
  {
    id: "kvcache",
    label: "KV cache",
    x: 89,
    y: 62,
    band: "below",
    zone: "showroom",
    footer: "station: showroom · two-sash window",
    lines: [
      "K and V only, no scores: 2 × layers × KV heads × head_dim × width.",
      "Tiny: 512 B/token, 32 KiB at 64. 2B: 104 KiB/token, 832 MiB full, 624 MiB capped (208 + 416).",
      "9B 2,016 MiB capped; 27B 2,208 MiB capped; local layers stop at 4,096.",
    ],
    codes: ["2 × layers × KV heads × head_dim × width", "208 + 416"],
  },
  {
    id: "scale",
    label: "scale",
    x: 95,
    y: 38,
    band: "above",
    zone: "showroom",
    footer: "station: showroom · three finished lenses",
    lines: [
      "Params: 2B 2,614,341,888 · 9B 9,241,705,984 · 27B 27,227,128,320.",
      "bf16 5.23 GB · 18.48 GB · 54.45 GB. Query scalar 256 · 256 · 144.",
      "Attention width ≠ hidden in all three; GeGLU 4×, 4×, 8×; q-widths 2,048 · 4,096 · 4,096.",
    ],
    codes: ["2B 2,614,341,888 · 9B 9,241,705,984 · 27B 27,227,128,320", "Query scalar 256 · 256 · 144"],
  },
];

export const CHECKLIST: readonly string[] = [
  "Tiny Gemma: 139,840 params · 559,360 B fp32",
  "one layer: 12,288 attn + 49,152 GeGLU + 256 norms = 61,696",
  "prompt ids (1, 26) → lookup ×8 (1, 26, 64)",
  "logits (1, 26, 256) → odds (6,)",
  "canonical odds: \" lens\" 0.439 · loss 0.823 · ppl 2.28",
  "seeded draw u = 0.6370 → \" bowl\"",
  "Tiny KV cache: 512 B/token · 32 KiB at 64",
  "2B: 2,614,341,888 params · 5.23 GB / 4.87 GiB",
  "9B: 9,241,705,984 params · 18.48 GB / 17.21 GiB",
  "27B: 27,227,128,320 params · 54.45 GB / 50.71 GiB",
];

export function reminderAnnouncement(lens: Lens): string {
  return `Reminder: ${lens.label}. ${lens.lines.join(" ")}`;
}
