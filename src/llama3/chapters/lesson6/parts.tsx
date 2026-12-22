import { CANONICAL, KV, LLAMA3_8B, LLAMA3_70B, TINY, fmt, softmaxAt } from "../../data";
import type { PathSpec } from "../../../lib/rough";
import type { ReactNode } from "react";

/* ------------------------------------------------------------------ */
/* Shared drawing helpers                                              */
/* ------------------------------------------------------------------ */

export function RoughPaths({
  paths,
  className,
  viewBox = "0 0 100 100",
  preserveAspectRatio,
  nonScaling = false,
}: {
  paths: PathSpec[];
  className?: string;
  viewBox?: string;
  preserveAspectRatio?: string;
  nonScaling?: boolean;
}) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox={viewBox}
      preserveAspectRatio={preserveAspectRatio}
      className={className}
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
          vectorEffect={nonScaling ? "non-scaling-stroke" : undefined}
        />
      ))}
    </svg>
  );
}

/** Hand-drawn mint tick stamp used by every check's solved state. */
export function TickStamp({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 48 48"
      className={`ll6-tick ${className}`.trim()}
    >
      <circle cx="24" cy="24" r="21" fill="rgba(191,227,198,0.55)" stroke="#2f6b45" strokeWidth="2.4" />
      <path
        d="M12.5 25.2 20.6 33.2 35.8 14.6"
        fill="none"
        stroke="#1f5536"
        strokeWidth="3.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/* Native slider + switch with separate visible and spoken values      */
/* ------------------------------------------------------------------ */

export interface LabSliderTick {
  label: string;
  pct: number;
}

export function LabSlider({
  id,
  label,
  min,
  max,
  step,
  value,
  onChange,
  valueText,
  ariaValueText,
  minLabel,
  maxLabel,
  disabled = false,
  className = "",
  stepper,
  ticks,
}: {
  id: string;
  label: ReactNode;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
  valueText: string;
  ariaValueText: string;
  minLabel: string;
  maxLabel: string;
  disabled?: boolean;
  className?: string;
  stepper?: { decLabel: string; incLabel: string };
  ticks?: LabSliderTick[];
}) {
  const round = (v: number) => Number(v.toFixed(6));
  return (
    <div className={`ll6-slider ${stepper ? "has-steps" : ""} ${className}`.trim()}>
      <div className="ll6-slider-head">
        <label htmlFor={id} className="ll6-slider-label">
          {label}
        </label>
        <output htmlFor={id} className="ll6-slider-value">
          {valueText}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-valuetext={ariaValueText}
        onChange={(e) => onChange(Number(e.target.value))}
        className="ll6-slider-input"
      />
      <div className="ll6-slider-ends" aria-hidden="true">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
      {ticks && ticks.length > 0 && (
        <div className="ll6-slider-ticks" aria-hidden="true">
          {ticks.map((t) => (
            <span key={t.label} style={{ left: `${t.pct * 100}%` }}>
              {t.label}
            </span>
          ))}
        </div>
      )}
      {stepper && (
        <div className="ll6-slider-steps">
          <button
            type="button"
            onClick={() => onChange(Math.max(min, round(value - step)))}
            disabled={disabled || value <= min}
            aria-label={stepper.decLabel}
          >
            −
          </button>
          <button
            type="button"
            onClick={() => onChange(Math.min(max, round(value + step)))}
            disabled={disabled || value >= max}
            aria-label={stepper.incLabel}
          >
            +
          </button>
        </div>
      )}
    </div>
  );
}

export function LabSwitch({
  id,
  label,
  checked,
  onChange,
  offText,
  onText,
  className = "",
}: {
  id: string;
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  offText: string;
  onText: string;
  className?: string;
}) {
  return (
    <div className={`ll6-switch ${className}`.trim()}>
      <span className={checked ? "ll6-switch-side" : "ll6-switch-side is-on"}>{offText}</span>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={`${label}: ${checked ? onText : offText}`}
        className="ll6-switch-btn"
        onClick={() => onChange(!checked)}
      >
        <span className="ll6-switch-knob" aria-hidden="true" />
      </button>
      <span className={checked ? "ll6-switch-side is-on" : "ll6-switch-side"}>{onText}</span>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* 6.0 — seeded stream and sampling odds                               */
/* ------------------------------------------------------------------ */

/** First 12 uniforms of np.random.default_rng(0), rounded to 4 dp. */
export const SEED_U = [
  0.637, 0.2698, 0.041, 0.0165, 0.8133, 0.9128, 0.6066, 0.7295, 0.5436, 0.9351, 0.8159, 0.0027,
] as const;

export interface SamplingOdds {
  q: number[];
  keep: number[];
  massBefore: number;
  isGreedy: boolean;
}

/** Mirrors sampling.py: temperature -> top-k -> top-p -> renormalize. */
export function computeSampling(
  T: number,
  k: number,
  p: number,
  greedy: boolean,
  logits: readonly number[] = CANONICAL.logits
): SamplingOdds {
  const n = logits.length;
  if (greedy || T === 0) {
    const q = new Array<number>(n).fill(0);
    q[0] = 1;
    return { q, keep: [0], massBefore: 1, isGreedy: true };
  }

  let p1: number[];
  if (logits === CANONICAL.logits) {
    p1 = softmaxAt(T);
  } else {
    const z = logits.map((v) => v / T);
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    p1 = e.map((v) => v / s);
  }

  const order = p1
    .map((v, i) => ({ v, i }))
    .sort((a, b) => (b.v !== a.v ? b.v - a.v : a.i - b.i))
    .map((o) => o.i);
  const topK = order.slice(0, Math.max(1, Math.min(k, n)));

  let keep = topK;
  if (p < 1) {
    const cum: number[] = [];
    let running = 0;
    for (const idx of topK) {
      running += p1[idx];
      cum.push(running);
    }
    let m = topK.length;
    for (let j = 0; j < cum.length; j++) {
      if (cum[j] >= p - 1e-12) {
        m = j + 1;
        break;
      }
    }
    keep = topK.slice(0, m);
  }

  const massBefore = keep.reduce((a, i) => a + p1[i], 0);
  const q = new Array<number>(n).fill(0);
  for (const i of keep) q[i] = p1[i] / massBefore;
  return { q: q, keep: [...keep].sort((a, b) => a - b), massBefore, isGreedy: false };
}

/** First index where the cumulative q reaches u (mirrors np.searchsorted). */
export function pickIndex(q: readonly number[], u: number): number {
  let cum = 0;
  let last = 0;
  for (let i = 0; i < q.length; i++) {
    cum += q[i];
    if (q[i] > 0) last = i;
    if (cum >= u) return i;
  }
  return last;
}

export function pctText(q: readonly number[], i: number): string {
  return `${(q[i] * 100).toFixed(1)}%`;
}

export function quoteToken(word: string): string {
  return `" ${word}"`;
}

/* ------------------------------------------------------------------ */
/* 6.1 — KV cache presets and helpers                                  */
/* ------------------------------------------------------------------ */

export type KvPresetId = "mha" | "gqa" | "tiny";

export interface KvPresetInfo {
  id: KvPresetId;
  name: string;
  plate: string;
  plateTop: string;
  plateBottom: string;
  dtype: string;
  maxCtx: number;
  step: number;
  midMarks: number[];
}

export const KV_PRESET_LIST: KvPresetInfo[] = [
  {
    id: "mha",
    name: "MHA",
    plate: "MHA · 32 KV",
    plateTop: "MHA",
    plateBottom: "32 KV",
    dtype: "bf16",
    maxCtx: 8192,
    step: 1024,
    midMarks: [2048, 4096, 6144],
  },
  {
    id: "gqa",
    name: "GQA",
    plate: "GQA · 8 KV",
    plateTop: "GQA",
    plateBottom: "8 KV",
    dtype: "bf16",
    maxCtx: 8192,
    step: 1024,
    midMarks: [2048, 4096, 6144],
  },
  {
    id: "tiny",
    name: "Tiny",
    plate: "Tiny · 2 KV",
    plateTop: "Tiny",
    plateBottom: "2 KV",
    dtype: "float32",
    maxCtx: 64,
    step: 1,
    midMarks: [16, 32, 48],
  },
];

export interface KvValues {
  layers: number;
  kvHeads: number;
  D: number;
  bytesPer: number;
  perToken: number;
  totalBytes: number;
  shelves: number;
  boxes: number;
  recompute: number;
  cached: number;
  saved: number;
  formula: string;
}

export function kvForPreset(preset: KvPresetId, ctx: number): KvValues {
  const layers = preset === "tiny" ? TINY.layers : LLAMA3_8B.layers;
  const kvHeads = preset === "mha" ? LLAMA3_8B.heads : preset === "gqa" ? LLAMA3_8B.kvHeads : TINY.kvHeads;
  const D = preset === "tiny" ? TINY.headDim : LLAMA3_8B.headDim;
  const bytesPer = preset === "tiny" ? 4 : 2;
  const perToken = 2 * layers * kvHeads * D * bytesPer;
  const totalBytes = perToken * ctx;
  const shelves = preset === "tiny" ? (ctx > 0 ? 1 : 0) : Math.floor(ctx / 1024);
  const boxes = preset === "mha" ? 4 * ctx : ctx;
  const recompute = (ctx * (ctx + 1)) / 2;
  const cached = ctx;
  const saved = recompute - cached;
  const formula = `2 × ${layers} layers × ${kvHeads} KV heads × ${D} × ${bytesPer} B`;
  return {
    layers,
    kvHeads,
    D,
    bytesPer,
    perToken,
    totalBytes,
    shelves,
    boxes,
    recompute,
    cached,
    saved,
    formula,
  };
}

/** Binary byte formatter: GiB trimmed to 2 dp, whole MiB / KiB / B. */
export function fmtKv(bytes: number): string {
  if (bytes >= 2 ** 30) {
    const v = bytes / 2 ** 30;
    const s = (Math.round(v * 100) / 100).toFixed(2).replace(/\.?0+$/, "");
    return `${s} GiB`;
  }
  if (bytes >= 2 ** 20) return `${fmt(Math.floor(bytes / 2 ** 20))} MiB`;
  if (bytes >= 2 ** 10) return `${fmt(Math.floor(bytes / 2 ** 10))} KiB`;
  return `${fmt(bytes)} B`;
}

/** Tiny box fraction label: 64 -> "¼ box", others "ctx/256 box". */
export function tinyFractionLabel(ctx: number): string {
  if (ctx === 64) return "¼ box";
  return `${ctx}/256 box`;
}

/* ------------------------------------------------------------------ */
/* 6.2 — parameter counter and scale presets                           */
/* ------------------------------------------------------------------ */

export interface ScaleCfg {
  vocab: number;
  ctx: number;
  C: number;
  layers: number;
  heads: number;
  kvHeads: number;
  hidden: number;
}

export interface ScaleResult {
  valid: boolean;
  wholeHeads: boolean;
  wholeGroups: boolean;
  D: number;
  group: number;
  emb: number;
  lmHead: number;
  attn: number;
  ffn: number;
  norms: number;
  layer: number;
  layersTotal: number;
  finalNorm: number;
  total: number;
  tinyArch: boolean;
  exactTiny: boolean;
  exact8b: boolean;
  exact70b: boolean;
  doubleVocab8b: boolean;
  doubleWidth8b: boolean;
  weightBytes: number;
  weightRowLabel: string;
  weightRowValue: string;
  kvPerToken: number;
  kvTotal: number;
  kvRowValue: string;
  kvSubLine: string;
  perTokenLabel: string;
}

export function countParams(cfg: ScaleCfg): ScaleResult {
  const { vocab, ctx, C, layers, heads, kvHeads, hidden } = cfg;
  const wholeHeads = heads > 0 && C % heads === 0;
  const wholeGroups = kvHeads > 0 && heads % kvHeads === 0;
  const valid = wholeHeads && wholeGroups;
  const D = valid ? C / heads : 0;
  const group = valid ? heads / kvHeads : 0;

  if (!valid) {
    return {
      valid: false,
      wholeHeads,
      wholeGroups,
      D: 0,
      group: 0,
      emb: 0,
      lmHead: 0,
      attn: 0,
      ffn: 0,
      norms: 0,
      layer: 0,
      layersTotal: 0,
      finalNorm: 0,
      total: 0,
      tinyArch: false,
      exactTiny: false,
      exact8b: false,
      exact70b: false,
      doubleVocab8b: false,
      doubleWidth8b: false,
      weightBytes: 0,
      weightRowLabel: "BF16 weights",
      weightRowValue: "—",
      kvPerToken: 0,
      kvTotal: 0,
      kvRowValue: "—",
      kvSubLine: "—",
      perTokenLabel: "—",
    };
  }

  const emb = vocab * C;
  const lmHead = vocab * C;
  const attn = 2 * C * C + 2 * C * (kvHeads * D);
  const ffn = 3 * C * hidden;
  const norms = 2 * C;
  const layer = attn + ffn + norms;
  const layersTotal = layers * layer;
  const finalNorm = C;
  const total = 2 * emb + layersTotal + finalNorm;

  const tinyArch =
    vocab === TINY.vocab &&
    C === TINY.dModel &&
    layers === TINY.layers &&
    heads === TINY.heads &&
    kvHeads === TINY.kvHeads &&
    hidden === TINY.hidden;

  const exactTiny = tinyArch && ctx === TINY.block;
  const exact8b =
    vocab === LLAMA3_8B.vocab &&
    ctx === LLAMA3_8B.block &&
    C === LLAMA3_8B.dModel &&
    layers === LLAMA3_8B.layers &&
    heads === LLAMA3_8B.heads &&
    kvHeads === LLAMA3_8B.kvHeads &&
    hidden === LLAMA3_8B.hidden;
  const exact70b =
    vocab === LLAMA3_70B.vocab &&
    ctx === LLAMA3_70B.block &&
    C === LLAMA3_70B.dModel &&
    layers === LLAMA3_70B.layers &&
    heads === LLAMA3_70B.heads &&
    kvHeads === LLAMA3_70B.kvHeads &&
    hidden === LLAMA3_70B.hidden;

  const doubleVocab8b = exact8b === false && ctx === 8192 && vocab === 256512 &&
    C === LLAMA3_8B.dModel && layers === LLAMA3_8B.layers && heads === LLAMA3_8B.heads &&
    kvHeads === LLAMA3_8B.kvHeads && hidden === LLAMA3_8B.hidden;
  const doubleWidth8b = exact8b === false && ctx === 8192 && vocab === LLAMA3_8B.vocab &&
    C === LLAMA3_8B.dModel * 2 && layers === LLAMA3_8B.layers && heads === LLAMA3_8B.heads * 2 &&
    kvHeads === LLAMA3_8B.kvHeads && hidden === LLAMA3_8B.hidden;

  const weightBytes = total * (tinyArch ? 4 : 2);
  let weightRowLabel = "BF16";
  let weightRowValue: string;
  if (tinyArch) {
    weightRowLabel = "float32";
    weightRowValue = `${(weightBytes / 1024).toFixed(2)} KiB`;
  } else if (weightBytes >= 1e9) {
    weightRowLabel = "BF16 weights";
    weightRowValue = `${(weightBytes / 1e9).toFixed(2)} GB (${(weightBytes / 2 ** 30).toFixed(2)} GiB)`;
  } else {
    weightRowLabel = "BF16 weights";
    weightRowValue = `${(weightBytes / 1e6).toFixed(2)} MB`;
  }

  const kvPerToken = 2 * layers * kvHeads * D * (tinyArch ? 4 : 2);
  const kvTotal = kvPerToken * ctx;
  const perTokenLabel = `${fmtKv(kvPerToken)} / token`;
  const kvRowValue = `${fmtKv(kvTotal)} at ${fmt(ctx)} tokens`;
  const kvSubLine = `${perTokenLabel} · head_dim ${D} · KV group ${group}`;

  return {
    valid: true,
    wholeHeads,
    wholeGroups,
    D,
    group,
    emb,
    lmHead,
    attn,
    ffn,
    norms,
    layer,
    layersTotal,
    finalNorm,
    total,
    tinyArch,
    exactTiny,
    exact8b,
    exact70b,
    doubleVocab8b,
    doubleWidth8b,
    weightBytes,
    weightRowLabel,
    weightRowValue,
    kvPerToken,
    kvTotal,
    kvRowValue,
    kvSubLine,
    perTokenLabel,
  };
}

export type ScaleKey62 = "layers" | "C" | "heads" | "kvHeads" | "hidden" | "vocab";

export const SCALES_62: ReadonlyArray<{
  key: ScaleKey62;
  label: string;
  min: number;
  max: number;
  step: number;
  minLabel: string;
  maxLabel: string;
}> = [
  { key: "layers", label: "layers", min: 2, max: 80, step: 1, minLabel: "2", maxLabel: "80" },
  { key: "C", label: "width (d_model)", min: 64, max: 8192, step: 64, minLabel: "64", maxLabel: "8,192" },
  { key: "heads", label: "Q heads", min: 1, max: 64, step: 1, minLabel: "1", maxLabel: "64" },
  { key: "kvHeads", label: "KV heads", min: 1, max: 32, step: 1, minLabel: "1", maxLabel: "32" },
  { key: "hidden", label: "hidden (FFN)", min: 176, max: 28672, step: 16, minLabel: "176", maxLabel: "28,672" },
  { key: "vocab", label: "vocab", min: 256, max: 256512, step: 256, minLabel: "256", maxLabel: "256,512" },
];

export const CONTEXT_SCALE_62 = {
  min: 64,
  max: 8192,
  step: 64,
  minLabel: "64",
  maxLabel: "8,192",
  midMarks: [2048, 4096],
};

export type Preset62Id = "tiny" | "8b" | "70b";

export interface Preset62 {
  id: Preset62Id;
  name: string;
  tag: string;
  shortTag: string;
  ariaLabel: string;
  cfg: ScaleCfg;
}

export const PRESETS_62: Preset62[] = [
  {
    id: "tiny",
    name: "Tiny Llama",
    tag: "Tiny Llama · 125,248",
    shortTag: "Tiny · 125k",
    ariaLabel: "Tiny Llama preset, 125,248 parameters",
    cfg: {
      vocab: TINY.vocab,
      ctx: TINY.block,
      C: TINY.dModel,
      layers: TINY.layers,
      heads: TINY.heads,
      kvHeads: TINY.kvHeads,
      hidden: TINY.hidden,
    },
  },
  {
    id: "8b",
    name: "Llama 3 8B",
    tag: "Llama 3 8B · 8.03B",
    shortTag: "8B · 8.03B",
    ariaLabel: "Llama 3 8B preset, 8,030,261,248 parameters",
    cfg: {
      vocab: LLAMA3_8B.vocab,
      ctx: LLAMA3_8B.block,
      C: LLAMA3_8B.dModel,
      layers: LLAMA3_8B.layers,
      heads: LLAMA3_8B.heads,
      kvHeads: LLAMA3_8B.kvHeads,
      hidden: LLAMA3_8B.hidden,
    },
  },
  {
    id: "70b",
    name: "Llama 3 70B",
    tag: "Llama 3 70B · 70.55B",
    shortTag: "70B · 70.55B",
    ariaLabel: "Llama 3 70B preset, 70,553,706,496 parameters",
    cfg: {
      vocab: LLAMA3_70B.vocab,
      ctx: LLAMA3_70B.block,
      C: LLAMA3_70B.dModel,
      layers: LLAMA3_70B.layers,
      heads: LLAMA3_70B.heads,
      kvHeads: LLAMA3_70B.kvHeads,
      hidden: LLAMA3_70B.hidden,
    },
  },
];

export function sameCfg(a: ScaleCfg, b: ScaleCfg): boolean {
  return (
    a.vocab === b.vocab &&
    a.ctx === b.ctx &&
    a.C === b.C &&
    a.layers === b.layers &&
    a.heads === b.heads &&
    a.kvHeads === b.kvHeads &&
    a.hidden === b.hidden
  );
}

/* ------------------------------------------------------------------ */
/* 6.3 — field-guide plaques, checklist and snippet                    */
/* ------------------------------------------------------------------ */

export type PosterStack = "sky" | "tower" | "quay" | "slate";

export interface Plaque {
  letter: string;
  title: string;
  reminder: string;
  stack: PosterStack;
  wide: { x: number; y: number };
  target: { x: number; y: number };
  aria: string;
}

export const PLAQUES: Plaque[] = [
  {
    letter: "A",
    title: "Prompt",
    stack: "sky",
    wide: { x: 100, y: 144 },
    target: { x: 180, y: 123 },
    aria: "Plaque A: Prompt",
    reminder: `"the harbor at dawn was" arrives as ids (B, T). The model never sees letters: it only guesses the next token, then appends it and repeats.`,
  },
  {
    letter: "B",
    title: "Tokens",
    stack: "quay",
    wide: { x: 20, y: 892 },
    target: { x: 116, y: 962 },
    aria: "Plaque B: Tokens",
    reminder: `128,256 pieces = 128,000 BPE + 256 specials (IDs 128,000–128,255). <|eot_id|> (128009) ends a chat turn; <|end_of_text|> (128001) ends the document. Our lab Tiny Llama reads 256 raw bytes.`,
  },
  {
    letter: "C",
    title: "Embedding vault",
    stack: "quay",
    wide: { x: 350, y: 806 },
    target: { x: 342, y: 872 },
    aria: "Plaque C: Embedding vault",
    reminder: `emb is 128,256 × 4,096 = 525,336,576 numbers. A token id picks one row, so ids (B, T) become x (B, T, 4,096). Tiny's emb is 256 × 64 = 16,384.`,
  },
  {
    letter: "D",
    title: "Residual stair + RMSNorm",
    stack: "tower",
    wide: { x: 182, y: 532 },
    target: { x: 214, y: 530 },
    aria: "Plaque D: Residual stair + RMSNorm",
    reminder: `Each sublayer reads rmsnorm(x, g) = x / √(mean(x²) + 1e-5) × g — no mean subtracted, no beta — and adds its edit back to the untouched stream.`,
  },
  {
    letter: "E",
    title: "Grouped attention",
    stack: "tower",
    wide: { x: 14, y: 300 },
    target: { x: 198, y: 370 },
    aria: "Plaque E: Grouped attention",
    reminder: `wq (4,096×4,096) and wo (4,096×4,096) sit beside wk and wv (4,096×1,024): 32 Q heads and 8 KV heads of 128 numbers each, every KV head copied 4× at compute time. Attention totals 41,943,040 per layer.`,
  },
  {
    letter: "F",
    title: "Turning lens (RoPE)",
    stack: "sky",
    wide: { x: 20, y: 190 },
    target: { x: 250, y: 198 },
    aria: "Plaque F: Turning lens (RoPE)",
    reminder: `Position turns each Q/K pair: angle = pos × 500,000^(−2i/128), applied to (2i, 2i+1) before the dot product. θ = 500,000, the same as Tiny Llama.`,
  },
  {
    letter: "G",
    title: "Causal shutter + softmax",
    stack: "tower",
    wide: { x: 196, y: 474 },
    target: { x: 228, y: 424 },
    aria: "Plaque G: Causal shutter + softmax",
    reminder: `scores = QKᵀ / √128. A causal lid sets every seat ahead to −∞, then softmax turns each row into weights summing to 1. No future token can leak back.`,
  },
  {
    letter: "H",
    title: "SwiGLU sluice",
    stack: "tower",
    wide: { x: 346, y: 604 },
    target: { x: 322, y: 650 },
    aria: "Plaque H: SwiGLU sluice",
    reminder: `gate = silu(x · w_gate) meets up = x · w_up, then w_down narrows 14,336 → 4,096. Three matrices of 4,096 × 14,336 = 58,720,256 each: 176,160,768 per layer, no biases.`,
  },
  {
    letter: "I",
    title: "Layer ledger",
    stack: "tower",
    wide: { x: 366, y: 549 },
    target: { x: 344, y: 560 },
    aria: "Plaque I: Layer ledger",
    reminder: `One layer = 41,943,040 (attention) + 176,160,768 (SwiGLU) + 8,192 (g1, g2) = 218,112,000. Times 32 layers = 6,979,584,000. Tiny layers are 46,208 each.`,
  },
  {
    letter: "J",
    title: "Final norm + untied head",
    stack: "sky",
    wide: { x: 336, y: 184 },
    target: { x: 300, y: 206 },
    aria: "Plaque J: Final norm + untied head",
    reminder: `The stair ends at rmsnorm(x, g_f), then logits = x @ lm_head.T gives (B, T, 128,256). lm_head is a second 525,336,576-number table, not emb. Tying them would save 525,336,576 and total 7,504,924,672 (7.50B).`,
  },
  {
    letter: "K",
    title: "Sampling beam",
    stack: "sky",
    wide: { x: 356, y: 236 },
    target: { x: 470, y: 196 },
    aria: "Plaque K: Sampling beam",
    reminder: `Six candidates from "the harbor at dawn was": logits [3.0, 2.5, 2.0, 1.4, 0.9, 0.2]. At T = 1: 42.4, 25.7, 15.6, 8.6, 5.2, 2.6%. At T = 0.7 with top-p 0.90: keep quiet, calm, still → [0.578, 0.283, 0.139]; u = 0.6370 picks " calm".`,
  },
  {
    letter: "L",
    title: "KV cache tanks",
    stack: "quay",
    wide: { x: 470, y: 848 },
    target: { x: 476, y: 916 },
    aria: "Plaque L: KV cache tanks",
    reminder: `Serving caches K and V for each new token: 2 × 32 layers × 8 KV heads × 128 × 2 bytes = 128 KiB per token, 1 GiB at 8,192 tokens. Full MHA (32 KV heads) would be 4 GiB. 70B: 320 KiB/token, 2.5 GiB at 8,192. Tiny: 512 B/token, 32 KiB at 64.`,
  },
  {
    letter: "M",
    title: "Tiny Llama tender",
    stack: "quay",
    wide: { x: 22, y: 1012 },
    target: { x: 168, y: 1048 },
    aria: "Plaque M: Tiny Llama tender",
    reminder: `Tiny Llama: 125,248 parameters, 2 layers, 64 wide, 4 Q heads, 2 KV heads, head_dim 16, hidden 176, context 64, vocab 256 raw bytes. Float32 weights: 500,992 bytes = 489.25 KiB; KV 512 B/token, 32 KiB at 64.`,
  },
  {
    letter: "N",
    title: "Builder's slate",
    stack: "slate",
    wide: { x: 384, y: 1142 },
    target: { x: 350, y: 1120 },
    aria: "Plaque N: Builder's slate",
    reminder: `Training: loss = −ln 0.423805 = 0.858, perplexity 2.36. Gradient at the logits = p − one-hot = [−0.576, 0.257, 0.156, 0.086, 0.052, 0.026]. AdamW: β1 0.9, β2 0.95, eps 1e-8, weight decay 0.1; peak LR 3e-4, linear warmup then cosine to 0.1× peak.`,
  },
];

export const CHECKLIST: string[] = [
  "Tokens: 128,256 = 128,000 BPE + 256 specials",
  "emb lookup: (B, T) ids → (B, T, C) rows",
  "RMSNorm: no mean, no beta; eps 1e-5",
  "RoPE: Q/K pairs rotated, θ 500,000",
  "Q, K, V and wo projections, no biases",
  "Causal scores ÷ √head_dim, masked, softmaxed",
  "GQA: 32 Q heads share 8 KV heads (Tiny 4 / 2)",
  "SwiGLU: silu(x·w_gate) × (x·w_up) · w_down",
  "Pre-norm block with residual adds, × 2 / × 32",
  "Final RMSNorm + untied lm_head → logits",
  "Cross-entropy 0.858, perplexity 2.36",
  "Backprop through gate and norm; AdamW + cosine",
  "Sampling: temperature, top-k, top-p, seeded u",
  "KV cache: 128 KiB/token, 1 GiB at 8,192 (GQA)",
];

/* ------------------------------------------------------------------ */
/* Snippets (tested with python3 + NumPy 2.5.4)                        */
/* ------------------------------------------------------------------ */

export const SAMPLING_CODE = `# sampling.py — temperature, top-k, top-p, then one seeded default_rng(0) draw
import numpy as np

tokens = [" quiet", " calm", " still", " empty", " bright", " loud"]
logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])          # (6,)
def sample(logits, rng, temp=1.0, top_k=6, top_p=1.0):
    p = np.exp((logits - logits.max()) / temp); p /= p.sum()
    order = np.argsort(-p, kind="stable")[:top_k]           # top-k survivors
    order = order[:np.searchsorted(np.cumsum(p[order]), top_p - 1e-12) + 1]
    q = np.zeros_like(p); q[order] = p[order]; q /= q.sum() # renormalized (6,)
    i = int(np.searchsorted(np.cumsum(q), rng.random()))    # one seeded draw
    return np.flatnonzero(q), q, tokens[i]

kept, q, pick = sample(logits, np.random.default_rng(0))
print("default", kept, "->", np.round(q[kept], 3), "picked", repr(pick))
kept, q, pick = sample(logits, np.random.default_rng(0), 0.7, 6, 0.90)
print("kept", kept.tolist(), "->", np.round(q[kept], 3))
print("picked", repr(pick))`;

export const SAMPLING_OUT = `default [0 1 2 3 4 5] -> [0.424 0.257 0.156 0.086 0.052 0.026] picked ' calm'
kept [0, 1, 2] -> [0.578 0.283 0.139]
picked ' calm'`;

export const KV_CODE = `# kv_cache.py — bytes cached per token, for three setups
def kv_bytes(heads, layers, head_dim, bytes_per):
    return 2 * heads * layers * head_dim * bytes_per      # K and V, every layer

def show(name, heads, layers, head_dim, bytes_per, ctx):
    per = kv_bytes(heads, layers, head_dim, bytes_per)
    total = per * ctx
    if per >= 1024:
        print(f"{name:10s} {per:>6,} B/token = {per // 1024:>3} KiB | {ctx} tokens = {total:,} B = {total // 2**30} GiB")
    else:
        print(f"{name:10s} {per:>6,} B/token | {ctx} tokens = {total:,} B = {total // 1024} KiB")

show("8B MHA", 32, 32, 128, 2, 8192)   # 32 KV heads, fp16/bf16
show("8B GQA", 8, 32, 128, 2, 8192)    # 8 shared KV heads, fp16/bf16
show("Tiny", 2, 2, 16, 4, 64)          # 2 KV heads, 2 layers, float32`;

export const KV_OUT = `8B MHA     524,288 B/token = 512 KiB | 8192 tokens = 4,294,967,296 B = 4 GiB
8B GQA     131,072 B/token = 128 KiB | 8192 tokens = 1,073,741,824 B = 1 GiB
Tiny          512 B/token | 64 tokens = 32,768 B = 32 KiB`;

export const SCALE_CODE = `# scale.py — Llama 3 parameter counter: no biases, untied head
def count_params(vocab, C, L, H, KV, F):
    D = C // H
    layer = 2 * C * C + 2 * C * (KV * D) + 3 * C * F + 2 * C   # attn + SwiGLU + g1,g2
    return 2 * vocab * C + L * layer + C                       # emb + lm_head + blocks + g_f

CFG = {"Tiny": (256, 64, 2, 4, 2, 176), "8B": (128256, 4096, 32, 32, 8, 14336),
       "70B": (128256, 8192, 80, 64, 8, 28672)}                # vocab, C, L, H, KV, F
for name, cfg in CFG.items():
    p = count_params(*cfg)
    print(f"{name:4s} {p:>13,}  " + (f"BF16 {p * 2 / 1e6:.2f} MB" if p < 1e9 else f"BF16 {p * 2 / 1e9:.2f} GB"))
v, C, L, H, KV, F = CFG["8B"]; D = C // H
layer = 2 * C * C + 2 * C * (KV * D) + 3 * C * F + 2 * C
p8 = count_params(v, C, L, H, KV, F)
print(f"8B emb {v*C:,} | layer {layer:,} | x{L} {L*layer:,} | norm {C:,}")
print(f"8B total {p8:,} | BF16 {p8*2/1e9:.2f} GB")
print(f"2x vocab {count_params(2*v, C, L, H, KV, F):,} (+{count_params(2*v, C, L, H, KV, F)-p8:,})")
print(f"2x width {count_params(v, 2*C, L, 2*H, KV, F):,} (+{count_params(v, 2*C, L, 2*H, KV, F)-p8:,})")`;

export const SCALE_OUT = `Tiny       125,248  BF16 0.25 MB
8B   8,030,261,248  BF16 16.06 GB
70B  70,553,706,496  BF16 141.11 GB
8B emb 525,336,576 | layer 218,112,000 | x32 6,979,584,000 | norm 4,096
8B total 8,030,261,248 | BF16 16.06 GB
2x vocab 9,080,934,400 (+1,050,673,152)
2x width 18,208,006,144 (+10,177,744,896)`;

export const RECAP_CODE = `# recap.py — Tiny Llama and Llama 3 8B on one page
import numpy as np
def count_params(v, C, L, H, KV, F):                    # no biases, untied head
    return 2 * v * C + L * (2 * C * C + 2 * C * KV * (C // H) + 3 * C * F + 2 * C) + C
T  = dict(v=256, C=64, L=2, H=4, KV=2, F=176, ctx=64, b=4)          # Tiny: float32 KV
L3 = dict(v=128256, C=4096, L=32, H=32, KV=8, F=14336, ctx=8192, b=2)  # 8B: bf16 KV
for name, m in [("Tiny", T), ("Llama 3 8B", L3)]:
    D = m["C"] // m["H"]; per = 2 * m["L"] * m["KV"] * D * m["b"]   # K and V, every layer
    p = count_params(m["v"], m["C"], m["L"], m["H"], m["KV"], m["F"])
    print(f"{name:10s} {p:>13,} params | D {D:>3} | KV {per:>7,} B/token, {per*m['ctx']:,} B at {m['ctx']}")
logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2]); probs = np.exp(logits - 3.0); probs /= probs.sum()
u = np.random.default_rng(0).random()
pick = [" quiet", " calm", " still", " empty", " bright", " loud"][int(np.searchsorted(np.cumsum(probs), u))]
print(f"Tiny trail (1,5): x (1,5,{T['C']}) -> logits (1,5,{T['v']}) | u={u:.4f} -> {pick!r}")`;

export const RECAP_OUT = `Tiny             125,248 params | D  16 | KV     512 B/token, 32,768 B at 64
Llama 3 8B 8,030,261,248 params | D 128 | KV 131,072 B/token, 1,073,741,824 B at 8192
Tiny trail (1,5): x (1,5,64) -> logits (1,5,256) | u=0.6370 -> ' calm'`;

export const KV_BOX = KV.kibPerToken;
