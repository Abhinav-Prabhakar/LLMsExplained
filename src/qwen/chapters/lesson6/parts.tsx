/* parts.tsx — shared helpers, pure math and map art for Qwen Lesson 6. */
import { useCallback, useState } from "react";
import { roughArrow, roughLine, roughRect, type PathSpec } from "../../../lib/rough";
import { KV, PROMPT, QWEN25_7B, QWEN25_72B, QWEN25_FAMILY, TINY, fmt } from "../../data";

/* ---------- Shared marks ---------- */

export function RoughG({ paths }: { paths: PathSpec[] }) {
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
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </>
  );
}

/** Mint drawn tick used by every solved state. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`qw6-tick ${className}`.trim()}
      viewBox="0 0 26 18"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M3 10 C 6 9, 8.5 12.5, 11 15 C 14 9, 18 4, 24 2"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/* ---------- One aria-live region per chapter ---------- */

export interface Said {
  text: string;
  n: number;
}

export function useSay(initial = ""): [Said, (text: string) => void] {
  const [msg, setMsg] = useState<Said>({ text: initial, n: 0 });
  const say = useCallback((text: string) => {
    setMsg((m) => ({ text, n: m.n + 1 }));
  }, []);
  return [msg, say];
}

export function Live({ msg }: { msg: Said }) {
  return (
    <p className="qw6-sr" role="status" aria-live="polite">
      <span key={msg.n}>{msg.text}</span>
    </p>
  );
}

/* ======================================================================
   6.0 — Sampling odds
   T clamp 0.05 → max-shifted softmax → top-k → top-p (crossing kept) →
   renormalise in candidate order.
   ====================================================================== */

/** First six draws of np.random.default_rng(0).random(6); hardcoded, never random. */
export const DRAWS = [0.636962, 0.269787, 0.040974, 0.016528, 0.81327, 0.912756] as const;

export interface Odds {
  keep: number[];
  probs: number[];
}

export function filterOdds(
  logits: readonly number[],
  temp: number,
  topK: number,
  topP: number
): Odds {
  const t = Math.max(temp, 0.05);
  const shifted = logits.map((v) => v / t);
  const m = Math.max(...shifted);
  const ex = shifted.map((v) => Math.exp(v - m));
  const sum = ex.reduce((a, b) => a + b, 0);
  const p = ex.map((v) => v / sum);

  const order = p
    .map((v, i) => ({ v, i }))
    .sort((a, b) => b.v - a.v || a.i - b.i);
  const k = Math.max(1, Math.min(Math.round(topK), p.length));
  const bestFirst = order.slice(0, k);

  const keep: number[] = [];
  let mass = 0;
  for (const o of bestFirst) {
    keep.push(o.i);
    mass += o.v;
    if (mass >= topP - 1e-12) break;
  }
  keep.sort((a, b) => a - b);
  const keptSum = keep.reduce((s, i) => s + p[i], 0);
  return { keep, probs: keep.map((i) => p[i] / keptSum) };
}

/** Cumulative bands at 6 dp over the kept probabilities; last band forced to 1. */
export function cumulative6(probs: readonly number[]): number[] {
  let running = 0;
  return probs.map((p, i) => {
    if (i === probs.length - 1) return 1;
    running += Math.round(p * 1e6) / 1e6;
    return Math.round(running * 1e6) / 1e6;
  });
}

/** First kept lantern with u < band end (np.searchsorted(..., side="right")), clamped. */
export function pickByDraw(probs: readonly number[], u: number): number {
  const cum = cumulative6(probs);
  for (let i = 0; i < cum.length; i++) {
    if (u < cum[i]) return i;
  }
  return cum.length - 1;
}

/** Largest kept probability, ties lower index. */
export function greedyPick(probs: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
}

/* ======================================================================
   6.1 — KV cache arithmetic and display
   ====================================================================== */

export function kvCache(
  layers: number,
  kvHeads: number,
  headDim: number,
  tokens: number,
  width = 2
): { perToken: number; total: number } {
  const perToken = 2 * layers * kvHeads * headDim * width;
  return { perToken, total: perToken * tokens };
}

export function fmtPerToken(bytes: number): string {
  return `${Math.round(bytes / 1024)} KiB`;
}

/** 0 → 0 KiB; < 1 MiB → integer KiB; < 1 GiB → integer MiB when whole else 1 dp; else GiB 1 dp. */
export function fmtCache(bytes: number): string {
  const KiB = 1024;
  const MiB = 1024 ** 2;
  const GiB = 1024 ** 3;
  if (bytes === 0) return "0 KiB";
  if (bytes < MiB) return `${Math.round(bytes / KiB)} KiB`;
  if (bytes < GiB) {
    const mib = bytes / MiB;
    return Math.abs(mib - Math.round(mib)) < 1e-6
      ? `${fmt(Math.round(mib))} MiB`
      : `${mib.toFixed(1)} MiB`;
  }
  return `${(bytes / GiB).toFixed(1)} GiB`;
}

/* ======================================================================
   6.2 — Scale presets and parameter counting
   ====================================================================== */

export interface Preset {
  name: string;
  layers: number;
  dModel: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  hidden: number;
  vocab: number;
  tied: boolean;
  biases: boolean;
  block: number;
  eps: number;
  kvGiBFullContext: number;
}

export const PRESETS: Preset[] = [
  {
    name: "Tiny",
    layers: TINY.layers,
    dModel: TINY.dModel,
    heads: TINY.heads,
    kvHeads: TINY.kvHeads,
    headDim: TINY.headDim,
    hidden: TINY.hidden,
    vocab: TINY.vocab,
    tied: false,
    biases: true,
    block: TINY.block,
    eps: TINY.eps,
    kvGiBFullContext: KV.tinyBytes64 / 1024 ** 3,
  },
  ...QWEN25_FAMILY.map((r) => ({
    name: r.name,
    layers: r.layers,
    dModel: r.dModel,
    heads: r.heads,
    kvHeads: r.kvHeads,
    headDim: r.headDim,
    hidden: r.hidden,
    vocab: r.vocab,
    tied: r.tied,
    biases: true,
    block: r.block,
    eps: r.eps,
    kvGiBFullContext: r.kvGiBFullContext,
  })),
];

export interface DialState {
  layers: number;
  dModel: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  hidden: number;
  vocab: number;
  tied: boolean;
  biases: boolean;
}

export function presetState(name: string): DialState {
  const p = PRESETS.find((x) => x.name === name) ?? PRESETS[4];
  return {
    layers: p.layers,
    dModel: p.dModel,
    heads: p.heads,
    kvHeads: p.kvHeads,
    headDim: p.headDim,
    hidden: p.hidden,
    vocab: p.vocab,
    tied: p.tied,
    biases: p.biases,
  };
}

export const PRESET_DEFAULT: DialState = presetState("7B");

export interface Counts {
  attn: number;
  swiglu: number;
  norms: number;
  layer: number;
  total: number;
  bf16: number;
}

export function count(s: DialState): Counts {
  const attn =
    2 * s.dModel * s.heads * s.headDim +
    2 * s.dModel * s.kvHeads * s.headDim +
    (s.biases ? (s.heads + 2 * s.kvHeads) * s.headDim : 0);
  const swiglu = 3 * s.dModel * s.hidden;
  const norms = 2 * s.dModel;
  const layer = attn + swiglu + norms;
  const total =
    (s.tied ? s.vocab * s.dModel : 2 * s.vocab * s.dModel) + s.dModel + s.layers * layer;
  return { attn, swiglu, norms, layer, total, bf16: total * 2 };
}

export function presetMatch(s: DialState): string | null {
  const hit = PRESETS.find(
    (p) =>
      p.layers === s.layers &&
      p.dModel === s.dModel &&
      p.heads === s.heads &&
      p.kvHeads === s.kvHeads &&
      p.headDim === s.headDim &&
      p.hidden === s.hidden &&
      p.vocab === s.vocab &&
      p.tied === s.tied &&
      p.biases === s.biases
  );
  return hit ? hit.name : null;
}

export function fmtGB(bytes: number): string {
  return (bytes / 1e9).toFixed(2);
}

export function fmtGiB(bytes: number): string {
  return (bytes / 1024 ** 3).toFixed(2);
}

export function kvKiB(s: DialState): number {
  return (2 * s.layers * s.kvHeads * s.headDim * 2) / 1024;
}

export function kvPerTokenText(matched: string | null, s: DialState): string {
  if (matched === "Tiny") return `${KV.tinyBytesPerToken} B`;
  return `${fmt(kvKiB(s))} KiB`;
}

export function weightsChalk(c: Counts, matched: string | null): string {
  if (matched === "Tiny") {
    return `weights fp32 ${fmt(TINY.fp32Bytes)} B = ${TINY.fp32KiB.toFixed(2)} KiB`;
  }
  return `weights bf16 ${fmt(c.bf16)} B = ${fmtGB(c.bf16)} GB / ${fmtGiB(c.bf16)} GiB`;
}

export function kvChalkLine(s: DialState, matched: string | null): string {
  if (matched === "Tiny") {
    return `KV fp32 ${KV.tinyBytesPerToken} B/token · ${KV.tinyKib64} KiB at ${TINY.block}`;
  }
  const kib = kvKiB(s);
  const preset = PRESETS.find((p) => p.name === matched);
  const small = preset ? ["0.5B", "1.5B", "3B"].includes(preset.name) : s.tied;
  if (small) {
    const block = preset ? preset.block : 32768;
    const mib = preset ? Math.round(preset.kvGiBFullContext * 1024) : Math.round((kib * block) / 1024);
    return `KV bf16 ${fmt(kib)} KiB/token · ${fmt(mib)} MiB at ${fmt(block)}`;
  }
  const block = preset ? preset.block : 131072;
  const gib = preset
    ? preset.kvGiBFullContext
    : (kib * block) / 1024 ** 2;
  return `KV bf16 ${fmt(kib)} KiB/token · ${Number.isInteger(gib) ? gib : gib.toFixed(1)} GiB at ${fmt(block)}`;
}

export function biasAddText(s: DialState): string {
  const q = s.biases ? s.heads * s.headDim : 0;
  const k = s.biases ? s.kvHeads * s.headDim : 0;
  const v = s.biases ? s.kvHeads * s.headDim : 0;
  return `biases add ${fmt(q)} + ${fmt(k)} + ${fmt(v)}`;
}

export function groupText(s: DialState): string {
  const g = s.heads / Math.max(1, s.kvHeads);
  return Number.isInteger(g) ? String(g) : g.toFixed(2);
}

export const RATIO_72_7 = (QWEN25_72B.params / QWEN25_7B.params).toFixed(2);

export function presetAnnounce(name: string): string {
  const s = presetState(name);
  const c = count(s);
  const weights =
    name === "Tiny"
      ? `fp32 ${fmt(TINY.fp32Bytes)} B, ${TINY.fp32KiB.toFixed(2)} KiB`
      : `bf16 ${fmtGB(c.bf16)} GB, ${fmtGiB(c.bf16)} GiB`;
  return `${name}: ${fmt(c.total)} parameters. ${weights}. Layer ${fmt(c.layer)}. KV ${kvPerTokenText(
    name,
    s
  )} per token. ${s.tied ? "Tied" : "Untied"}, biases ${s.biases ? "on" : "off"}.`;
}

export function customAnnounce(s: DialState): string {
  const c = count(s);
  const m = presetMatch(s);
  let line = `Custom recipe: ${fmt(c.total)} parameters, bf16 ${fmtGB(c.bf16)} GB, ${fmtGiB(
    c.bf16
  )} GiB, KV ${kvPerTokenText(m, s)} per token.`;
  if (m) line += ` Matches ${m}.`;
  return line;
}

/* ======================================================================
   6.3 — Fold-out map: hotspots, reminders, checklist
   ====================================================================== */

export interface Seg {
  t: string;
  py?: boolean;
}

const tx = (t: string): Seg => ({ t });
const code = (t: string): Seg => ({ t, py: true });

export interface Hotspot {
  id: string;
  label: string;
  zone: string;
  x: number;
  y: number;
  band: "above" | "below" | "middle";
  /** Small chip offset in px so same-band labels clear each other. */
  dx?: number;
}

export const HOTSPOTS: Hotspot[] = [
  { id: "tokens", label: "tokens & embedding", zone: "Gate sign", x: 9.5, y: 46, band: "middle" },
  { id: "norm", label: "norm & RoPE", zone: "Lantern row", x: 25, y: 44, band: "middle" },
  { id: "gqa", label: "GQA", zone: "Stall lane", x: 38, y: 25, band: "above" },
  { id: "biases", label: "Q/K/V biases", zone: "Stall lane", x: 43, y: 73, band: "below", dx: -12 },
  { id: "swiglu", label: "SwiGLU", zone: "Stall lane", x: 50.5, y: 24, band: "above" },
  { id: "residual", label: "residual", zone: "Stall lane", x: 56, y: 73, band: "below", dx: 8 },
  { id: "untied", label: "untied head", zone: "Stall lane", x: 60.5, y: 42, band: "middle" },
  { id: "loss", label: "loss", zone: "Counter", x: 71, y: 26, band: "above", dx: -12 },
  { id: "adamw", label: "AdamW", zone: "Counter", x: 77, y: 72, band: "below" },
  { id: "sampling", label: "sampling", zone: "Counter", x: 81.5, y: 29, band: "above", dx: 10 },
  { id: "kv", label: "KV cache", zone: "Handcart yard", x: 90.5, y: 71, band: "below", dx: -4 },
  { id: "scale", label: "scale", zone: "Handcart yard", x: 94.5, y: 28, band: "above", dx: 6 },
];

export const ZONES: { id: string; label: string; capX: number }[] = [
  { id: "gate", label: "Gate sign", capX: 8.5 },
  { id: "row", label: "Lantern row", capX: 25 },
  { id: "lane", label: "Stall lane", capX: 50 },
  { id: "counter", label: "Counter", capX: 76.5 },
  { id: "yard", label: "Handcart yard", capX: 92 },
];

export interface Reminder {
  heading: string;
  lines: Seg[][];
  footer: string;
}

export const REMINDERS: Record<string, Reminder> = {
  tokens: {
    heading: "tokens & embedding",
    lines: [
      [tx("Qwen 2.5: 152,064 pieces; Tiny lab reads 256 raw byte ids.")],
      [
        code("x = emb[ids]"),
        tx(
          ': one 64-number row per id, shape (2, 5, 64) for B=2, T=5. Prompt "the lantern merchant opened the" is just byte ids in.'
        ),
      ],
      [
        code("emb"),
        tx(" is 256 × 64 = 16,384 numbers; the untied "),
        code("lm_head"),
        tx(" is a second 16,384."),
      ],
    ],
    footer: "stall: gate sign",
  },
  norm: {
    heading: "norm & RoPE",
    lines: [
      [
        tx("RMSNorm: "),
        code("x / √(mean(x²) + eps) * g"),
        tx(", eps 1e-6; no mean centring. Gains "),
        code("g1, g2"),
        tx(" per block plus final norm: 64 each, 128 per block."),
      ],
      [
        tx("RoPE: pair p at seat t turns by "),
        code("t * 1,000,000 ** (-2p / 64)"),
        tx(" radians."),
      ],
      [tx("131,072 seats: pair 0 at the last seat is 131,071.0 rad; pair 31 is 0.2018 rad.")],
    ],
    footer: "stall: lantern row",
  },
  gqa: {
    heading: "GQA",
    lines: [
      [tx("4 query heads share 2 KV heads (group 2); 7B has 28 Q / 4 KV (group 7).")],
      [
        tx("Scale "),
        code("1/√16 = 1/4"),
        tx(" on Tiny; "),
        code("1/√128 ≈ 0.0884"),
        tx(" on 7B."),
      ],
    ],
    footer: "stall: stall lane",
  },
  biases: {
    heading: "Q/K/V biases",
    lines: [
      [
        tx("One learned bias on Q, K and V only: "),
        code("64 + 32 + 32 = 128"),
        tx(" per block; 256 total."),
      ],
      [
        tx("7B: "),
        code("3,584 + 512 + 512 = 4,608"),
        tx(" per layer, 129,024 over 28 layers."),
      ],
      [tx("Tiny Llama 125,248 → Tiny Qwen 125,504: exactly +256.")],
    ],
    footer: "stall: stall lane",
  },
  swiglu: {
    heading: "SwiGLU",
    lines: [
      [
        code("silu(x @ Wg) * (x @ Wu)"),
        tx(", then "),
        code("@ Wd"),
        tx("; no bias inside."),
      ],
      [tx("Hidden 176 on Tiny (33,792 numbers), 18,944 on 7B (203,685,888).")],
    ],
    footer: "stall: stall lane",
  },
  residual: {
    heading: "residual",
    lines: [
      [code("x = x + attn(rmsnorm(x, g1)); x = x + swiglu(rmsnorm(x, g2)).")],
      [tx("Two blocks on Tiny, 28 on 7B; one block is 46,336 numbers.")],
    ],
    footer: "stall: stall lane",
  },
  untied: {
    heading: "untied head",
    lines: [
      [code("logits = rmsnorm(x, final) @ lm_head.T"), tx(": (2, 5, 64) → (2, 5, 256).")],
      [tx("Tiny 16,384 + 16,384; 7B lm_head 544,997,376, tied saves the same.")],
    ],
    footer: "stall: stall lane",
  },
  loss: {
    heading: "loss",
    lines: [
      [tx('Cross-entropy on " stall": p 0.448392, loss 0.802088, ppl 2.23.')],
      [code("dlogits = probs − onehot"), tx(': −0.552 for " stall".')],
    ],
    footer: "stall: counter",
  },
  adamw: {
    heading: "AdamW",
    lines: [
      [tx("Lab recipe: 700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999.")],
      [
        tx(
          'One step: w 0.50 → 0.3995. Run: loss 5.513595 → 0.075409; "the lantern merchant opened the stall."'
        ),
      ],
    ],
    footer: "stall: counter",
  },
  sampling: {
    heading: "sampling",
    lines: [
      [
        tx(
          "T divides logits; top-k keeps k; top-p walks best-first and keeps the lantern that carries the mass past p, then renormalises."
        ),
      ],
      [
        tx(
          'First draw 0.636962 → " gate"; greedy → " stall". At T 0.70, top-p 0.90 keeps " stall", " gate", " ledger" at 0.613, 0.260, 0.127.'
        ),
      ],
    ],
    footer: "stall: counter",
  },
  kv: {
    heading: "KV cache",
    lines: [
      [
        tx("K and V only: "),
        code("2 × 28 layers × 4 KV heads × 128 × 2 bytes = 56 KiB/token."),
      ],
      [tx("448 MiB at 8,192 tokens; 7.0 GiB at 131,072; full MHA 28 heads 49 GiB.")],
      [tx("Tiny fp32: 512 B/token, 32 KiB at 64.")],
    ],
    footer: "stall: handcart yard",
  },
  scale: {
    heading: "scale",
    lines: [
      [tx("Tiny 125,504 · 0.5B–72B share the recipe; 0.5B–3B are tied, 7B–72B untied.")],
      [
        tx(
          "7B 7,615,616,512 (15.23 GB / 14.19 GiB); 72B 72,706,203,648 (145.41 GB / 135.43 GiB), 9.55×."
        ),
      ],
    ],
    footer: "stall: handcart yard",
  },
};

export function plainReminder(r: Reminder): string {
  return r.lines.map((line) => line.map((s) => s.t).join("")).join(" ");
}

export const CHECKLIST: string[] = [
  "Tiny Qwen: 125,504 params · 502,016 B fp32",
  "one layer: 12,416 attn + 33,792 SwiGLU + 128 norms = 46,336",
  "emb + untied lm_head: 16,384 + 16,384 · final norm 64",
  `prompt "${PROMPT}" → (2, 5) ids`,
  "ids (2, 5) → x (2, 5, 64) → q (2, 5, 4, 16) → logits (2, 5, 256)",
  "two blocks: 92,672 · Tiny total 125,504 · 7B total 7,615,616,512",
  "Q/K/V biases: 128 per block · 256 total · Tiny Llama +256",
  'canonical odds: " stall" 0.448 · loss 0.802 · ppl 2.23',
  'first draw 0.636962 → " gate" · greedy → " stall"',
  "7B: 56 KiB/token · 448 MiB at 8,192 · 7.0 GiB at 131,072 · 72B 145.41 GB",
];

/* ---------- Map art (one continuous sheet, viewBox 0 0 608 420) ---------- */

const INK = "#23201c";
const PENCIL = "#6e675e";
const BRASS = "#b8862f";
const BRASS_DARK = "#8a6a2a";
const PAPER = "#fbf3e0";
const GLOW = "#f6d64a";
const RED = "#c8462f";

function laneCenter(x: number): number {
  return 196 + 14 * Math.sin((Math.PI * x) / 608) + (x > 400 ? (x - 400) * 0.14 : 0);
}
const laneTop = (x: number) => laneCenter(x) - 22;
const laneBottom = (x: number) => laneCenter(x) + 22;
function sampled(fn: (x: number) => number, reverse = false): string {
  const xs = Array.from({ length: 39 }, (_, i) => i * 16);
  if (reverse) xs.reverse();
  return xs.map((x, i) => `${i === 0 ? "M" : "L"}${x.toFixed(0)} ${fn(x).toFixed(1)}`).join(" ");
}
const LANE_TOP = sampled(laneTop);
const LANE_BOTTOM = sampled(laneBottom);
const LANE_CLOSED = `${LANE_TOP} ${sampled(laneBottom, true)} Z`;
const HATCH_TOP = Array.from({ length: 25 }, (_, i) => {
  const x = 12 + i * 24;
  return `M${x} ${(laneTop(x) - 2).toFixed(1)} l4 -6`;
}).join(" ");
const HATCH_BOTTOM = Array.from({ length: 25 }, (_, i) => {
  const x = 12 + i * 24;
  return `M${x} ${(laneBottom(x) + 2).toFixed(1)} l4 6`;
}).join(" ");
const ROOF_COLS = ["#e3a35f", "#d88a52", "#ecc07c"];
const UPPER_ROOFS = Array.from({ length: 14 }, (_, i) => {
  const x = 204 + i * 14.2;
  const base = 164 - 8 * Math.sin((Math.PI * i) / 13);
  return { x, base };
});
const LOWER_ROOFS = Array.from({ length: 14 }, (_, i) => {
  const x = 204 + i * 14.2;
  const base = 272 + 8 * Math.sin((Math.PI * i) / 13);
  return { x, base };
});

const POST_L = roughLine(14, 118, 12, 342, { seed: "qw6-13-post-l", stroke: BRASS_DARK, strokeWidth: 4.4, roughness: 1.2 });
const POST_R = roughLine(88, 118, 90, 342, { seed: "qw6-13-post-r", stroke: BRASS_DARK, strokeWidth: 4.4, roughness: 1.2 });
const BEAM_A = roughLine(5, 116, 97, 114, { seed: "qw6-13-beam-a", stroke: BRASS_DARK, strokeWidth: 5, roughness: 1.3 });
const BEAM_B = roughLine(7, 125, 95, 123, { seed: "qw6-13-beam-b", stroke: BRASS_DARK, strokeWidth: 2, roughness: 1.2 });
const SIGN_FRAME = roughRect(22, 130, 58, 26, { seed: "qw6-13-sign", stroke: INK, strokeWidth: 1.3, roughness: 1.1, fill: PAPER });
const START_ARROW = roughArrow(10, 378, 112, 344, { seed: "qw6-13-start", stroke: RED, strokeWidth: 2, roughness: 1.6 });
const CHEST = roughRect(44, 294, 48, 54, { seed: "qw6-13-chest", stroke: INK, strokeWidth: 1.3, roughness: 1.2, fill: "#d9b37a" });
const BOARD_256 = roughRect(14, 158, 32, 36, { seed: "qw6-13-board256", stroke: INK, strokeWidth: 1.2, roughness: 1.1, fill: "#f8efdb" });
const BOARD_256_TICKS = Array.from({ length: 16 }, (_, r) =>
  Array.from({ length: 16 }, (_, col) => `M${17 + col * 1.6} ${161 + r * 1.6}v1.2`).join("")
).join("");
const COUNTER_SLAB = roughRect(412, 282, 110, 9, { seed: "qw6-13-counter-slab", stroke: INK, strokeWidth: 1.3, roughness: 1.1, fill: "#c99c5e" });
const COUNTER_FRONT = roughRect(419, 291, 96, 42, { seed: "qw6-13-counter-front", stroke: INK, strokeWidth: 1.3, roughness: 1.2, fill: "#e6c896" });
const CART_LEFT = roughRect(529, 300, 28, 34, { seed: "qw6-13-cart-l", stroke: INK, strokeWidth: 1.2, roughness: 1.2, fill: "#d9b37a" });
const CART_RIGHT = roughRect(569, 300, 28, 34, { seed: "qw6-13-cart-r", stroke: INK, strokeWidth: 1.2, roughness: 1.2, fill: "#d9b37a" });
const ROUTE = roughLine(100, 236, 520, 252, { seed: "qw6-13-route", stroke: RED, strokeWidth: 1.5, roughness: 2.2 });
const ROUTE_HEAD = roughArrow(500, 251, 528, 253, { seed: "qw6-13-route-head", stroke: RED, strokeWidth: 1.6, roughness: 1.4 });
const SCALE_BEAM = roughLine(550, 146, 598, 142, { seed: "qw6-13-scale-beam", stroke: BRASS_DARK, strokeWidth: 2.6, roughness: 1.1 });

function MapArt() {
  return (
    <g>
      {/* dusk sky band */}
      <rect x="0" y="0" width="608" height="112" fill="#f4e4c5" />
      <ellipse cx="312" cy="96" rx="270" ry="42" fill={GLOW} opacity="0.16" />
      <path d="M0 112 H608" stroke="#b8a98c" strokeWidth="0.8" strokeDasharray="2 4" fill="none" />

      {/* lane */}
      <path d={LANE_CLOSED} fill="#efe2c9" />
      <path d={LANE_TOP} fill="none" stroke={PENCIL} strokeWidth="1.6" />
      <path d={LANE_BOTTOM} fill="none" stroke={PENCIL} strokeWidth="1.6" />
      <path d={HATCH_TOP} fill="none" stroke={PENCIL} strokeWidth="0.9" opacity="0.65" />
      <path d={HATCH_BOTTOM} fill="none" stroke={PENCIL} strokeWidth="0.9" opacity="0.65" />

      {/* fold creases */}
      {[202.7, 405.3].map((x) => (
        <line key={`crease-${x}`} x1={x} y1="0" x2={x} y2="420" stroke={PENCIL} strokeWidth="0.9" strokeDasharray="4 5" opacity="0.55" />
      ))}

      {/* Zone 1 — gate sign */}
      <RoughG paths={POST_L} />
      <RoughG paths={POST_R} />
      {[160, 205, 250, 295, 325].map((y) => (
        <g key={`post-tick-${y}`} stroke={PENCIL} strokeWidth="0.9" opacity="0.75">
          <line x1="9" y1={y} x2="18" y2={y} />
          <line x1="84" y1={y} x2="93" y2={y} />
        </g>
      ))}
      <RoughG paths={SIGN_FRAME} />
      <RoughG paths={BEAM_A} />
      <RoughG paths={BEAM_B} />
      <text x="51" y="147" textAnchor="middle" fontSize="7.2" fill={INK} fontFamily="'Patrick Hand', cursive">
        the lantern merchant
      </text>
      <line x1="58" y1="128" x2="58" y2="170" stroke={PENCIL} strokeWidth="1" />
      <RoughG paths={BOARD_256} />
      <path d={BOARD_256_TICKS} fill="none" stroke={PENCIL} strokeWidth="1" />
      <text x="52" y="169" fontSize="7.2" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        256 byte ids
      </text>
      <RoughG paths={CHEST} />
      <line x1="44" y1="312" x2="92" y2="312" stroke={INK} strokeWidth="1" />
      <line x1="44" y1="330" x2="92" y2="330" stroke={INK} strokeWidth="1" />
      <circle cx="68" cy="304" r="1.6" fill={BRASS} />
      <circle cx="68" cy="322" r="1.6" fill={BRASS} />
      <circle cx="68" cy="341" r="1.6" fill={BRASS} />
      <text x="68" y="292" textAnchor="middle" fontSize="6" fill={INK} fontFamily="ui-monospace, monospace">
        emb
      </text>
      {[52, 61, 70, 79, 88].map((x, i) => (
        <rect
          key={`slip-${x}`}
          x={x - 3}
          y={280 - (i % 2) * 4}
          width="6"
          height="11"
          fill={PAPER}
          stroke={PENCIL}
          strokeWidth="0.8"
          transform={`rotate(${i % 2 === 0 ? -8 : 7} ${x} 284)`}
        />
      ))}
      <RoughG paths={START_ARROW} />
      <text x="12" y="392" fontSize="11" fill={RED} fontFamily="'Patrick Hand', cursive">
        start
      </text>

      {/* Zone 2 — lantern row */}
      <path d="M104 112 Q152 156 201 112" fill="none" stroke={PENCIL} strokeWidth="1.4" />
      {[0.16, 0.38, 0.62, 0.84].map((t) => {
        const x = (1 - t) ** 2 * 104 + 2 * (1 - t) * t * 152 + t ** 2 * 201;
        const y = (1 - t) ** 2 * 112 + 2 * (1 - t) * t * 156 + t ** 2 * 112;
        return (
          <g key={`str-lantern-${t}`}>
            <line x1={x} y1={y} x2={x} y2={y + 6} stroke={PENCIL} strokeWidth="0.8" />
            <ellipse cx={x} cy={y + 12} rx="5" ry="6" fill="#f7d77e" stroke={INK} strokeWidth="0.9" />
            <rect x={x - 3} y={y + 4.6} width="6" height="2.2" fill="#3a2e22" />
            <rect x={x - 2.4} y={y + 17.4} width="4.8" height="2" fill="#3a2e22" />
            <circle cx={x} cy={y + 12} r="10" fill={GLOW} opacity="0.16" />
          </g>
        );
      })}
      <g transform="translate(152 138)">
        <ellipse cx="0" cy="0" rx="8" ry="3.4" fill={BRASS} stroke={INK} strokeWidth="0.9" />
        <path d="M-3 -1 C -4 -5, 0 -7, 1 -10 C 4 -6, 4 -3, 2 -1 Z" fill="#e8912e" stroke={INK} strokeWidth="0.8" />
      </g>
      <line x1="152" y1="146" x2="152" y2="168" stroke={PENCIL} strokeWidth="0.9" />
      <g>
        <line x1="160" y1="252" x2="160" y2="344" stroke={BRASS_DARK} strokeWidth="3" strokeLinecap="round" />
        <line x1="188" y1="252" x2="188" y2="344" stroke={BRASS_DARK} strokeWidth="3" strokeLinecap="round" />
        <line x1="154" y1="264" x2="194" y2="264" stroke={BRASS} strokeWidth="3" strokeLinecap="round" />
        {[164, 168, 172, 176, 180, 184].map((x) => (
          <line key={`seat-${x}`} x1={x} y1="260" x2={x} y2="268" stroke={INK} strokeWidth="0.8" />
        ))}
        <path d="M150 282 A 22 22 0 0 1 158 256" fill="none" stroke={PENCIL} strokeWidth="1.2" />
        <path d="M154 253 L159 256 L157 261" fill="none" stroke={PENCIL} strokeWidth="1.2" />
      </g>

      {/* Zone 3 — stall lane: 28 roofs */}
      {UPPER_ROOFS.map(({ x, base }, i) => (
        <g key={`upper-roof-${i}`}>
          <path
            d={`M${x} ${base} L${x + 7.1} ${base - 16} L${x + 14.2} ${base} Z`}
            fill={ROOF_COLS[i % 3]}
            stroke={INK}
            strokeWidth="0.9"
            strokeLinejoin="round"
          />
          <line x1={x + 2} y1={base} x2={x + 2} y2={base + 16} stroke={PENCIL} strokeWidth="0.8" />
          <line x1={x + 12.2} y1={base} x2={x + 12.2} y2={base + 16} stroke={PENCIL} strokeWidth="0.8" />
        </g>
      ))}
      {LOWER_ROOFS.map(({ x, base }, i) => (
        <g key={`lower-roof-${i}`}>
          <path
            d={`M${x} ${base} L${x + 7.1} ${base - 16} L${x + 14.2} ${base} Z`}
            fill={ROOF_COLS[(i + 1) % 3]}
            stroke={INK}
            strokeWidth="0.9"
            strokeLinejoin="round"
          />
          <line x1={x + 2} y1={base - 14} x2={x + 2} y2={base} stroke={PENCIL} strokeWidth="0.8" />
          <line x1={x + 12.2} y1={base - 14} x2={x + 12.2} y2={base} stroke={PENCIL} strokeWidth="0.8" />
        </g>
      ))}
      <text x="214" y="236" fontSize="8" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        28 stalls = 28 layers
      </text>

      {/* GQA doodle above the lane */}
      <g>
        {[216, 224, 232, 240].map((x) => (
          <circle key={`q-${x}`} cx={x} cy="68" r="2.6" fill={PAPER} stroke={INK} strokeWidth="0.9" />
        ))}
        {[224, 236].map((x) => (
          <rect key={`kv-${x}`} x={x - 3.2} y="82" width="6.4" height="6" rx="1" fill="#bfe3c6" stroke={INK} strokeWidth="0.9" />
        ))}
        {[216, 224, 232, 240].map((x) => (
          <path key={`gqa-link-${x}`} d={`M${x} 70.6 L${x < 230 ? 224 : 236} 82`} stroke={PENCIL} strokeWidth="0.7" fill="none" />
        ))}
      </g>

      {/* open stall cutaway */}
      <g>
        <ellipse cx="307" cy="202" rx="42" ry="70" fill={GLOW} opacity="0.28" />
        <rect x="286" y="126" width="42" height="148" fill="#f8e3a6" stroke={INK} strokeWidth="1.3" />
        <line x1="286" y1="154" x2="328" y2="154" stroke={INK} strokeWidth="1.2" />
        <line x1="286" y1="182" x2="328" y2="182" stroke={INK} strokeWidth="1.2" />
        <line x1="286" y1="212" x2="328" y2="212" stroke={INK} strokeWidth="1.2" />
        {/* brass weights bq bk bv */}
        {[
          ["bq", 298, 139],
          ["bk", 312, 150],
          ["bv", 321, 150],
        ].map(([lab, x, y]) => (
          <g key={`weight-${lab}`}>
            <path d={`M${Number(x) - 4} ${Number(y)} l2 -6 h4 l2 6 Z`} fill={BRASS} stroke={INK} strokeWidth="0.8" />
            <text x={Number(x)} y={Number(y) - 7.4} textAnchor="middle" fontSize="4.6" fill={INK} fontFamily="ui-monospace, monospace">
              {lab}
            </text>
          </g>
        ))}
        <rect x="291" y="142" width="8" height="10" fill="#d9b37a" stroke={INK} strokeWidth="0.7" />
        <rect x="304" y="144" width="8" height="8" fill="#d9b37a" stroke={INK} strokeWidth="0.7" />
        {/* SwiGLU garlands */}
        <path d="M291 190 q 8 12 16 0 q 8 12 16 0" fill="none" stroke={INK} strokeWidth="1.1" />
        <path d="M291 198 q 8 10 16 0 q 8 10 16 0" fill="none" stroke={PENCIL} strokeWidth="1" />
        <circle cx="307" cy="196" r="1.6" fill={BRASS} />
        {/* residual rope loop */}
        <path d="M292 228 q 15 18 30 0 q -15 -12 -30 0" fill="none" stroke={INK} strokeWidth="1.1" />
        <text x="307" y="242" textAnchor="middle" fontSize="5.4" fill={PENCIL} fontFamily="ui-monospace, monospace">
          + x
        </text>
        <text x="307" y="262" textAnchor="middle" fontSize="5.4" fill={PENCIL} fontFamily="ui-monospace, monospace">
          + x
        </text>
        <path d="M286 126 L264 106 L288 114 Z" fill="#ecc07c" stroke={INK} strokeWidth="1" strokeLinejoin="round" />
        <path d="M328 126 L350 106 L326 114 Z" fill="#ecc07c" stroke={INK} strokeWidth="1" strokeLinejoin="round" />
        <ellipse cx="307" cy="206" rx="38" ry="80" fill="none" stroke={PENCIL} strokeWidth="1.1" strokeDasharray="3 3" />
        <text x="350" y="138" fontSize="8" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
          one stall = one layer
        </text>
      </g>

      {/* untied head: exit sign + separate table */}
      <g>
        <line x1="399" y1="132" x2="399" y2="206" stroke={BRASS_DARK} strokeWidth="2.2" />
        <rect x="382" y="120" width="34" height="14" fill={PAPER} stroke={INK} strokeWidth="1.1" />
        <text x="399" y="130" textAnchor="middle" fontSize="6.2" fill={INK} fontFamily="ui-monospace, monospace">
          logits
        </text>
        <rect x="366" y="216" width="34" height="15" fill="#e7cfa3" stroke={INK} strokeWidth="1.1" />
        <line x1="371" y1="231" x2="371" y2="240" stroke={PENCIL} strokeWidth="1.4" />
        <line x1="395" y1="231" x2="395" y2="240" stroke={PENCIL} strokeWidth="1.4" />
        <text x="383" y="226" textAnchor="middle" fontSize="5.4" fill={INK} fontFamily="ui-monospace, monospace">
          lm_head
        </text>
      </g>

      {/* Zone 4 — counter */}
      <g>
        <line x1="432" y1="132" x2="432" y2="140" stroke={PENCIL} strokeWidth="0.8" />
        <rect x="421" y="140" width="22" height="15" fill={PAPER} stroke={INK} strokeWidth="1" transform="rotate(-4 432 148)" />
        <text x="432" y="150" textAnchor="middle" fontSize="6.2" fill={INK} fontFamily="ui-monospace, monospace">
          loss
        </text>
        {[426, 442, 458, 474, 490, 506].map((x) => (
          <g key={`odds-lantern-${x}`}>
            <ellipse cx={x} cy="270" rx="5" ry="6" fill="#f7d77e" stroke={INK} strokeWidth="0.9" />
            <rect x={x - 3} y="262.6" width="6" height="2" fill="#3a2e22" />
            <rect x={x - 2.4} y="275.4" width="4.8" height="1.8" fill="#3a2e22" />
            <circle cx={x} cy="270" r="10" fill={GLOW} opacity="0.2" />
          </g>
        ))}
        <path d="M440 246 H462 M440 242 V250 M462 242 V250" fill="none" stroke="#2f5d8c" strokeWidth="1.1" />
        <text x="430" y="240" fontSize="5.2" fill="#2f5d8c" fontFamily="ui-monospace, monospace">
          0.448392
        </text>
        <text x="458" y="254" fontSize="5.2" fill="#2f5d8c" fontFamily="ui-monospace, monospace">
          0.694475
        </text>
        <g transform="rotate(6 458 260)">
          <rect x="446" y="254" width="24" height="8" fill={PAPER} stroke={PENCIL} strokeWidth="0.7" />
          <text x="458" y="260" textAnchor="middle" fontSize="4.6" fill={INK} fontFamily="ui-monospace, monospace">
            draw 0.636962
          </text>
        </g>
        <RoughG paths={COUNTER_SLAB} />
        <RoughG paths={COUNTER_FRONT} />
        {[440, 459, 478, 497].map((x) => (
          <line key={`plank-${x}`} x1={x} y1="292" x2={x} y2="332" stroke={PENCIL} strokeWidth="0.8" />
        ))}
        <line x1="419" y1="313" x2="515" y2="313" stroke={PENCIL} strokeWidth="0.8" />
        {/* hanging chalk ledgers */}
        <line x1="472" y1="156" x2="472" y2="176" stroke={PENCIL} strokeWidth="0.8" />
        <line x1="488" y1="170" x2="488" y2="188" stroke={PENCIL} strokeWidth="0.8" />
        <rect x="464" y="176" width="15" height="19" rx="1" fill="#2f3a37" stroke={INK} strokeWidth="1" />
        <rect x="481" y="188" width="16" height="20" rx="1" fill="#2f3a37" stroke={INK} strokeWidth="1" />
        <path d="M467 182 h9 M467 187 h7" stroke="#f3efe2" strokeWidth="0.9" />
        <path d="M484 194 h10 M484 199 h7" stroke="#f3efe2" strokeWidth="0.9" />
        {/* wind vane with draw dial */}
        <line x1="500" y1="142" x2="500" y2="196" stroke={BRASS_DARK} strokeWidth="2.4" strokeLinecap="round" />
        <line x1="484" y1="150" x2="516" y2="150" stroke={INK} strokeWidth="1.5" strokeLinecap="round" />
        <path d="M516 150 l-6 -3 M516 150 l-6 3 M484 150 l5 -4 M484 150 l5 4" fill="none" stroke={INK} strokeWidth="1.3" strokeLinecap="round" />
        <circle cx="500" cy="172" r="8" fill={PAPER} stroke={BRASS} strokeWidth="2" />
        <path d="M500 164 v4 M507 172 h-3" stroke={PENCIL} strokeWidth="0.9" />
      </g>

      {/* Zone 5 — handcart yard */}
      <g>
        <RoughG paths={CART_LEFT} />
        <RoughG paths={CART_RIGHT} />
        {[308, 317, 326].map((y) => (
          <g key={`cart-slat-${y}`} stroke={PENCIL} strokeWidth="0.8">
            <line x1="530" y1={y} x2="556" y2={y} />
            <line x1="570" y1={y} x2="596" y2={y} />
          </g>
        ))}
        {[529, 569].map((x) => (
          <g key={`crates-${x}`}>
            <rect x={x + 2} y="291" width="24" height="9" fill="#e7cfa3" stroke={INK} strokeWidth="0.9" />
            <line x1={x + 2} y1="295.5" x2={x + 26} y2="295.5" stroke={PENCIL} strokeWidth="0.7" />
          </g>
        ))}
        {[
          [537, 336],
          [549, 336],
          [577, 336],
          [589, 336],
        ].map(([cx, cy]) => (
          <g key={`cart-wheel-${cx}-${cy}`}>
            <circle cx={cx} cy={cy} r="6" fill={PAPER} stroke={INK} strokeWidth="1.2" />
            <circle cx={cx} cy={cy} r="1.6" fill={BRASS} />
          </g>
        ))}
        <text x="543" y="320" textAnchor="middle" fontSize="7" fill={INK} fontFamily="ui-monospace, monospace">
          K
        </text>
        <text x="583" y="320" textAnchor="middle" fontSize="7" fill={INK} fontFamily="ui-monospace, monospace">
          V
        </text>
        <text x="543" y="358" textAnchor="middle" fontSize="6.4" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
          K 28 KiB
        </text>
        <text x="583" y="358" textAnchor="middle" fontSize="6.4" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
          V 28 KiB
        </text>
        <path d="M530 366 H596 M530 362 V370 M596 362 V370" fill="none" stroke={PENCIL} strokeWidth="1" />
        <text x="563" y="378" textAnchor="middle" fontSize="6.4" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
          56 KiB/token
        </text>
        <RoughG paths={SCALE_BEAM} />
        {[562, 576, 592].map((x, i) => (
          <g key={`hang-scale-${x}`}>
            <line x1={x} y1="144" x2={x} y2={154 + i * 3} stroke={PENCIL} strokeWidth="0.8" />
            <path d={`M${x - 6} ${156 + i * 3} q 6 7 12 0`} fill="none" stroke={BRASS} strokeWidth="1.9" />
          </g>
        ))}
        <path d="M548 162 C 522 164, 500 168, 474 174" fill="none" stroke={PENCIL} strokeWidth="1.1" />
        <path d="M481 169 L473 174 L482 178" fill="none" stroke={PENCIL} strokeWidth="1.1" />
        <text x="500" y="160" textAnchor="middle" fontSize="7.4" fill={RED} fontFamily="'Patrick Hand', cursive">
          9.55×
        </text>
      </g>

      {/* red-pencil route */}
      <RoughG paths={ROUTE} />
      <RoughG paths={ROUTE_HEAD} />
      {[140, 200, 260, 320, 380, 440, 500].map((x) => {
        const y = 236 + ((x - 100) / 420) * 16;
        return <line key={`route-tick-${x}`} x1={x} y1={y - 4} x2={x} y2={y + 4} stroke={RED} strokeWidth="1" opacity="0.8" />;
      })}

      {/* dog-eared bottom-right corner */}
      <path d="M608 388 L608 420 L574 420 Z" fill="#e9dcc0" stroke={PENCIL} strokeWidth="1" />
      <path d="M574 420 L594 400" fill="none" stroke={PENCIL} strokeWidth="0.8" />
    </g>
  );
}

export function MapSvg() {
  return (
    <svg
      className="qw6-13-map"
      viewBox="0 0 608 420"
      preserveAspectRatio="xMidYMid meet"
      role="img"
      aria-label="Fold-out night-market lane plan at closing time, from the gate sign to the handcart yard"
    >
      <MapArt />
    </svg>
  );
}

/* ---------- Vertical zone strips (viewBox 0 0 350 120) ---------- */

function StripBase() {
  return (
    <>
      <rect x="0" y="0" width="350" height="28" fill="#f4e4c5" />
      <ellipse cx="180" cy="26" rx="160" ry="13" fill={GLOW} opacity="0.16" />
      <path d="M0 28 H350" stroke="#b8a98c" strokeWidth="0.8" strokeDasharray="2 4" fill="none" />
      <path d="M0 92 C 90 82, 250 82, 350 92 L 350 108 C 250 98, 90 98, 0 108 Z" fill="#efe2c9" />
      <path d="M0 92 C 90 82, 250 82, 350 92" fill="none" stroke={PENCIL} strokeWidth="1.4" />
      <path d="M0 108 C 90 98, 250 98, 350 108" fill="none" stroke={PENCIL} strokeWidth="1.4" />
    </>
  );
}

function StripGate() {
  return (
    <>
      <StripBase />
      <line x1="34" y1="12" x2="32" y2="104" stroke={BRASS_DARK} strokeWidth="4" strokeLinecap="round" />
      <line x1="88" y1="12" x2="90" y2="104" stroke={BRASS_DARK} strokeWidth="4" strokeLinecap="round" />
      <line x1="26" y1="14" x2="96" y2="12" stroke={BRASS_DARK} strokeWidth="4" strokeLinecap="round" />
      <rect x="40" y="20" width="44" height="20" fill={PAPER} stroke={INK} strokeWidth="1.1" />
      <text x="62" y="33" textAnchor="middle" fontSize="6.4" fill={INK} fontFamily="'Patrick Hand', cursive">
        the lantern merchant
      </text>
      <line x1="62" y1="40" x2="62" y2="56" stroke={PENCIL} strokeWidth="0.9" />
      <ellipse cx="62" cy="64" rx="7" ry="9" fill="#f7d77e" stroke={INK} strokeWidth="1" />
      <rect x="58" y="54" width="8" height="2.6" fill="#3a2e22" />
      <rect x="59" y="72" width="6" height="2.2" fill="#3a2e22" />
      <rect x="112" y="38" width="26" height="28" fill="#f8efdb" stroke={INK} strokeWidth="1" />
      {Array.from({ length: 10 }, (_, r) =>
        Array.from({ length: 10 }, (_, col) => (
          <line key={`t-${r}-${col}`} x1={115 + col * 2.1} y1={41 + r * 2.1} x2={115 + col * 2.1} y2={43 + r * 2.1} stroke={PENCIL} strokeWidth="1" />
        ))
      )}
      <text x="142" y="46" fontSize="8" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        256 byte ids
      </text>
      <rect x="106" y="70" width="46" height="26" fill="#d9b37a" stroke={INK} strokeWidth="1.1" />
      <line x1="106" y1="79" x2="152" y2="79" stroke={INK} strokeWidth="0.9" />
      <line x1="106" y1="88" x2="152" y2="88" stroke={INK} strokeWidth="0.9" />
      {[112, 122, 132, 142].map((x, i) => (
        <rect key={`slip-${x}`} x={x - 3} y={60 - (i % 2) * 3} width="6" height="10" fill={PAPER} stroke={PENCIL} strokeWidth="0.8" />
      ))}
      <text x="129" y="75" textAnchor="middle" fontSize="6.5" fill={INK} fontFamily="ui-monospace, monospace">
        emb
      </text>
      <path d="M176 102 C 210 92, 250 90, 300 88" fill="none" stroke={RED} strokeWidth="1.8" />
      <path d="M292 83 L301 88 L291 92" fill="none" stroke={RED} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      <text x="180" y="114" fontSize="11" fill={RED} fontFamily="'Patrick Hand', cursive">
        start
      </text>
    </>
  );
}

function StripRow() {
  const lamps = [0.1, 0.24, 0.38, 0.52, 0.66, 0.82].map((t) => {
    const x = (1 - t) ** 2 * 18 + 2 * (1 - t) * t * 175 + t ** 2 * 332;
    const y = (1 - t) ** 2 * 22 + 2 * (1 - t) * t * 66 + t ** 2 * 22;
    return { x, y };
  });
  return (
    <>
      <StripBase />
      <path d="M18 22 Q175 66 332 22" fill="none" stroke={PENCIL} strokeWidth="1.4" />
      {lamps.map((pt, i) => (
        <g key={`strip-lantern-${i}`}>
          <line x1={pt.x} y1={pt.y} x2={pt.x} y2={pt.y + 6} stroke={PENCIL} strokeWidth="0.8" />
          <ellipse cx={pt.x} cy={pt.y + 13} rx="5.6" ry="7" fill="#f7d77e" stroke={INK} strokeWidth="0.9" />
          <rect x={pt.x - 3.2} y={pt.y + 4.8} width="6.4" height="2.2" fill="#3a2e22" />
          <rect x={pt.x - 2.4} y={pt.y + 19.2} width="4.8" height="2" fill="#3a2e22" />
          <circle cx={pt.x} cy={pt.y + 13} r="12" fill={GLOW} opacity="0.16" />
        </g>
      ))}
      <g transform="translate(132 46)">
        <ellipse cx="0" cy="0" rx="9" ry="3.6" fill={BRASS} stroke={INK} strokeWidth="0.9" />
        <path d="M-3 -1 C -4 -5, 0 -8, 1 -11 C 5 -6, 4 -3, 2 -1 Z" fill="#e8912e" stroke={INK} strokeWidth="0.8" />
      </g>
      <g>
        <line x1="238" y1="48" x2="238" y2="100" stroke={BRASS_DARK} strokeWidth="3" strokeLinecap="round" />
        <line x1="262" y1="48" x2="262" y2="100" stroke={BRASS_DARK} strokeWidth="3" strokeLinecap="round" />
        <line x1="230" y1="60" x2="270" y2="60" stroke={BRASS} strokeWidth="3.2" strokeLinecap="round" />
        {[238, 242.5, 247, 251.5, 256, 260.5].map((x) => (
          <line key={`strip-seat-${x}`} x1={x} y1="55" x2={x} y2="65" stroke={INK} strokeWidth="0.9" />
        ))}
        <path d="M226 80 A 26 26 0 0 1 236 52" fill="none" stroke={PENCIL} strokeWidth="1.3" />
        <path d="M232 49 L238 52 L235 58" fill="none" stroke={PENCIL} strokeWidth="1.3" />
      </g>
      <text x="276" y="80" fontSize="8.4" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        norm &amp; RoPE
      </text>
    </>
  );
}

function StripLane() {
  const xs = Array.from({ length: 12 }, (_, i) => 6 + i * 29);
  return (
    <>
      <StripBase />
      {xs.map((x, i) => (
        <g key={`strip-stall-${i}`}>
          <path d={`M${x} 50 L${x + 10} 36 L${x + 20} 50 Z`} fill={ROOF_COLS[i % 3]} stroke={INK} strokeWidth="0.9" strokeLinejoin="round" />
          <line x1={x + 2} y1="50" x2={x + 2} y2="64" stroke={PENCIL} strokeWidth="0.8" />
          <line x1={x + 18} y1="50" x2={x + 18} y2="64" stroke={PENCIL} strokeWidth="0.8" />
          <path d={`M${x} 84 L${x + 10} 70 L${x + 20} 84 Z`} fill={ROOF_COLS[(i + 2) % 3]} stroke={INK} strokeWidth="0.9" strokeLinejoin="round" />
        </g>
      ))}
      <g>
        <ellipse cx="170" cy="56" rx="34" ry="38" fill={GLOW} opacity="0.3" />
        <rect x="152" y="28" width="36" height="58" fill="#f8e3a6" stroke={INK} strokeWidth="1.2" />
        <line x1="152" y1="47" x2="188" y2="47" stroke={INK} strokeWidth="1.1" />
        <line x1="152" y1="66" x2="188" y2="66" stroke={INK} strokeWidth="1.1" />
        {[
          ["bq", 161, 42],
          ["bk", 172, 42],
          ["bv", 181, 42],
        ].map(([lab, x, y]) => (
          <g key={`strip-w-${lab}`}>
            <path d={`M${Number(x) - 4} ${Number(y)} l2 -5 h4 l2 5 Z`} fill={BRASS} stroke={INK} strokeWidth="0.8" />
            <text x={Number(x)} y={Number(y) - 7} textAnchor="middle" fontSize="4.8" fill={INK} fontFamily="ui-monospace, monospace">
              {lab}
            </text>
          </g>
        ))}
        <path d="M157 54 q6 9 12 0 M173 54 q6 9 12 0" fill="none" stroke={INK} strokeWidth="1" />
        <path d="M156 76 q14 12 28 0 q -14 -9 -28 0" fill="none" stroke={INK} strokeWidth="1" />
        <text x="170" y="88" textAnchor="middle" fontSize="5" fill={PENCIL} fontFamily="ui-monospace, monospace">
          + x
        </text>
        <path d="M150 28 L132 10 L154 16 Z M190 28 L208 10 L186 16 Z" fill="#ecc07c" stroke={INK} strokeWidth="1" strokeLinejoin="round" />
        <ellipse cx="170" cy="56" rx="31" ry="40" fill="none" stroke={PENCIL} strokeWidth="1.1" strokeDasharray="3 3" />
      </g>
      <g>
        <line x1="318" y1="36" x2="318" y2="66" stroke={BRASS_DARK} strokeWidth="2" />
        <rect x="302" y="24" width="32" height="12" fill={PAPER} stroke={INK} strokeWidth="1" />
        <text x="318" y="33" textAnchor="middle" fontSize="5.8" fill={INK} fontFamily="ui-monospace, monospace">
          logits
        </text>
        <rect x="306" y="56" width="24" height="11" fill="#e7cfa3" stroke={INK} strokeWidth="1" />
        <text x="318" y="64" textAnchor="middle" fontSize="4.8" fill={INK} fontFamily="ui-monospace, monospace">
          lm_head
        </text>
      </g>
      <text x="10" y="16" fontSize="8" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        28 stalls = 28 layers
      </text>
      <text x="218" y="112" fontSize="8" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        one stall = one layer
      </text>
    </>
  );
}

function StripCounter() {
  return (
    <>
      <StripBase />
      <rect x="44" y="64" width="264" height="8" fill="#c99c5e" stroke={INK} strokeWidth="1.1" />
      <rect x="52" y="72" width="248" height="26" fill="#e6c896" stroke={INK} strokeWidth="1.1" />
      {[84, 116, 148, 180, 212, 244, 276].map((x) => (
        <line key={`strip-plank-${x}`} x1={x} y1="72" x2={x} y2="98" stroke={PENCIL} strokeWidth="0.8" />
      ))}
      {[64, 92, 120, 148, 176, 204].map((x) => (
        <g key={`strip-odd-${x}`}>
          <ellipse cx={x} cy="52" rx="6" ry="7" fill="#f7d77e" stroke={INK} strokeWidth="0.9" />
          <rect x={x - 3.4} y="43.6" width="6.8" height="2.2" fill="#3a2e22" />
          <rect x={x - 2.6} y="58.4" width="5.2" height="2" fill="#3a2e22" />
        </g>
      ))}
      <path d="M78 36 H110 M78 32 V40 M110 32 V40" fill="none" stroke="#2f5d8c" strokeWidth="1.1" />
      <text x="66" y="30" fontSize="5.4" fill="#2f5d8c" fontFamily="ui-monospace, monospace">
        0.448392
      </text>
      <text x="104" y="46" fontSize="5.4" fill="#2f5d8c" fontFamily="ui-monospace, monospace">
        0.694475
      </text>
      <g transform="rotate(-4 80 40)">
        <line x1="80" y1="16" x2="80" y2="26" stroke={PENCIL} strokeWidth="0.9" />
        <rect x="68" y="26" width="24" height="15" fill={PAPER} stroke={INK} strokeWidth="1" />
        <text x="80" y="36" textAnchor="middle" fontSize="6.4" fill={INK} fontFamily="ui-monospace, monospace">
          loss
        </text>
      </g>
      <g>
        <line x1="288" y1="12" x2="288" y2="32" stroke={PENCIL} strokeWidth="0.8" />
        <line x1="314" y1="24" x2="314" y2="42" stroke={PENCIL} strokeWidth="0.8" />
        <rect x="280" y="32" width="16" height="20" rx="1" fill="#2f3a37" stroke={INK} strokeWidth="1" />
        <rect x="306" y="42" width="17" height="22" rx="1" fill="#2f3a37" stroke={INK} strokeWidth="1" />
        <path d="M283 38 h10 M283 43 h8" stroke="#f3efe2" strokeWidth="0.9" />
        <path d="M309 48 h11 M309 53 h8" stroke="#f3efe2" strokeWidth="0.9" />
      </g>
      <g>
        <line x1="232" y1="10" x2="232" y2="48" stroke={BRASS_DARK} strokeWidth="2.4" strokeLinecap="round" />
        <line x1="216" y1="16" x2="248" y2="16" stroke={INK} strokeWidth="1.5" strokeLinecap="round" />
        <path d="M248 16 l-6 -3 M248 16 l-6 3 M216 16 l5 -4 M216 16 l5 4" fill="none" stroke={INK} strokeWidth="1.3" strokeLinecap="round" />
        <circle cx="232" cy="34" r="8" fill={PAPER} stroke={BRASS} strokeWidth="2" />
        <path d="M232 26 v4 M239 34 h-3" stroke={PENCIL} strokeWidth="0.9" />
      </g>
    </>
  );
}

function StripYard() {
  const cart = (cx: number, label: string) => (
    <g>
      <rect x={cx - 22} y="62" width="44" height="28" fill="#d9b37a" stroke={INK} strokeWidth="1.2" />
      {[70, 78, 86].map((y) => (
        <line key={`strip-cart-${label}-${y}`} x1={cx - 22} y1={y} x2={cx + 22} y2={y} stroke={PENCIL} strokeWidth="0.8" />
      ))}
      <rect x={cx - 18} y="52" width="36" height="10" fill="#e7cfa3" stroke={INK} strokeWidth="0.9" />
      <line x1={cx - 18} y1="57" x2={cx + 18} y2="57" stroke={PENCIL} strokeWidth="0.7" />
      {[-12, 12].map((d) => (
        <g key={`strip-wheel-${label}-${d}`}>
          <circle cx={cx + d} cy="94" r="8" fill={PAPER} stroke={INK} strokeWidth="1.2" />
          <circle cx={cx + d} cy="94" r="2" fill={BRASS} />
        </g>
      ))}
      <text x={cx} y="80" textAnchor="middle" fontSize="8" fill={INK} fontFamily="ui-monospace, monospace">
        {label}
      </text>
    </g>
  );
  return (
    <>
      <StripBase />
      {cart(82, "K")}
      {cart(176, "V")}
      <line x1="252" y1="32" x2="332" y2="28" stroke={BRASS_DARK} strokeWidth="3" strokeLinecap="round" />
      {[262, 286, 312].map((x, i) => (
        <g key={`strip-hang-${x}`}>
          <line x1={x} y1="31" x2={x} y2={46 + i * 3} stroke={PENCIL} strokeWidth="0.8" />
          <path d={`M${x - 8} ${48 + i * 3} q 8 8 16 0`} fill="none" stroke={BRASS} strokeWidth="2" />
        </g>
      ))}
      <path d="M250 54 C 232 58, 216 64, 198 72" fill="none" stroke={PENCIL} strokeWidth="1.1" />
      <path d="M206 67 L198 72 L207 76" fill="none" stroke={PENCIL} strokeWidth="1.1" />
      <text x="228" y="54" textAnchor="middle" fontSize="7.6" fill={RED} fontFamily="'Patrick Hand', cursive">
        9.55×
      </text>
      <text x="18" y="112" fontSize="8" fill={PENCIL} fontFamily="'Patrick Hand', cursive">
        K 28 KiB + V 28 KiB = 56 KiB/token
      </text>
    </>
  );
}

export function ZoneStrip({ zone }: { zone: string }) {
  return (
    <svg className="qw6-13-strip-svg" viewBox="0 0 350 120" preserveAspectRatio="xMidYMid meet" aria-hidden="true" focusable="false">
      {zone === "gate" && <StripGate />}
      {zone === "row" && <StripRow />}
      {zone === "lane" && <StripLane />}
      {zone === "counter" && <StripCounter />}
      {zone === "yard" && <StripYard />}
    </svg>
  );
}
