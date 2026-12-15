// Lesson 6.3 — every fact on the fold-out poster, in one place.
import { CANONICAL } from "../../data";
import { computeSampling } from "./sampling";

export type SegmentId =
  | "prompt"
  | "tokens"
  | "embed"
  | "ln1"
  | "qkv"
  | "mask"
  | "mix"
  | "ln2"
  | "mlp"
  | "head"
  | "sample"
  | "append";

export interface Hotspot {
  id: number;
  title: string;
  reminder: string;
  segmentId: SegmentId;
  /** Ring centre on the wide schematic (viewBox 0 0 608 650). */
  x: number;
  y: number;
}

export const POSTER_HOTSPOTS: Hotspot[] = [
  {
    id: 1,
    title: "Prompt",
    reminder: "Text first. The model never sees a word — only the pieces it is cut into.",
    segmentId: "prompt",
    x: 24,
    y: 22,
  },
  {
    id: 2,
    title: "Tokens",
    reminder: "Byte-level BPE: 50,257 ids. Our lab corpus skipped BPE and read 256 raw bytes.",
    segmentId: "tokens",
    x: 340,
    y: 24,
  },
  {
    id: 3,
    title: "Embed + position",
    reminder: "wte[ids] + wpe[:T]: one meaning row plus one position row per token. Shape (T, 768).",
    segmentId: "embed",
    x: 470,
    y: 22,
  },
  {
    id: 4,
    title: "ln_1",
    reminder: "ln_1 centres each row (mean 0, spread 1), then scales by γ and shifts by β.",
    segmentId: "ln1",
    x: 41,
    y: 186,
  },
  {
    id: 5,
    title: "Q, K, V and heads",
    reminder: "One c_attn matrix makes Q, K and V for every row, then splits them into 12 heads of 64.",
    segmentId: "qkv",
    x: 160,
    y: 186,
  },
  {
    id: 6,
    title: "Causal mask + softmax",
    reminder: "scores = Q·Kᵀ / √64. Add −∞ above the diagonal, then softmax each row to weights summing to 1.",
    segmentId: "mask",
    x: 246,
    y: 186,
  },
  {
    id: 7,
    title: "Mix + c_proj + add",
    reminder: "Blend V by the weights, join the 12 heads, apply c_proj, then add the block's input back.",
    segmentId: "mix",
    x: 329,
    y: 186,
  },
  {
    id: 8,
    title: "ln_2",
    reminder: "ln_2 gets the updated row ready for the MLP.",
    segmentId: "ln2",
    x: 400,
    y: 186,
  },
  {
    id: 9,
    title: "MLP + GELU + add",
    reminder: "c_fc 768 → 3,072, GELU, c_proj 3,072 → 768, add back. One block done — eleven to go.",
    segmentId: "mlp",
    x: 484,
    y: 186,
  },
  {
    id: 10,
    title: "ln_f + tied head",
    reminder: "ln_f, then logits = x @ wte.T. The same wte rows are the candidates: no separate head matrix.",
    segmentId: "head",
    x: 542,
    y: 448,
  },
  {
    id: 11,
    title: "Sample",
    reminder: "Softmax with temperature, cut with top-k and top-p, then draw one ticket with u between 0 and 1.",
    segmentId: "sample",
    x: 112,
    y: 446,
  },
  {
    id: 12,
    title: "Append + KV cache",
    reminder: "Append the token, file K and V on the tray, read only the new token next step. The window stops at 1,024.",
    segmentId: "append",
    x: 28,
    y: 448,
  },
];

export interface KeySentence {
  text: string;
  highlight: string;
}

export const KEY_SENTENCES: KeySentence[] = [
  { text: "It has one job: guess the next token.", highlight: "one job" },
  { text: "Tokens are rows of numbers; position adds its own row.", highlight: "position" },
  { text: "Each block reads left, thinks with an MLP, adds back.", highlight: "adds back" },
  { text: "The same dictionary rows are the candidates at the end.", highlight: "same dictionary rows" },
  { text: "Training measures surprise, passes blame back, and nudges every knob.", highlight: "nudges every knob" },
  { text: "Sampling picks the words; a KV cache keeps it quick.", highlight: "KV cache" },
];

export function splitHighlight(s: KeySentence): [string, string, string] {
  const at = s.text.indexOf(s.highlight);
  if (at < 0) return [s.text, "", ""];
  return [s.text.slice(0, at), s.highlight, s.text.slice(at + s.highlight.length)];
}

export const CHECKLIST: string[] = [
  "Text → ids: BPE (50,257); lab bytes (256)",
  "wte[ids] + wpe[:T]",
  "LayerNorm with γ and β",
  "Causal multi-head attention",
  "MLP with GELU (tanh approx)",
  "Pre-LN blocks with residual adds",
  "Stack × 12 + ln_f",
  "Tied LM head: x @ wte.T",
  "Softmax + cross-entropy (loss 0.848)",
  "Backprop + AdamW + warmup, cosine",
  "Temperature, top-k, top-p sampling",
  "KV cache: one pass per new token",
];

export const NEXT_STEPS: { text: string; href: string }[] = [
  { text: "Train longer. More steps, more text, lower loss.", href: "#gpt2/5/0" },
  { text: "Try real BPE: 50,257 pieces, same machine.", href: "#gpt2/1/0" },
  { text: "Load the 124M weights and check your logits match.", href: "#gpt2/4/0" },
];

export const TRAIN_TITLE = "TRAIN IT";
export const TRAIN_STEPS: string[] = [
  "1 · Guess the next token.",
  "2 · Loss = −log p(correct).",
  "3 · Backprop: pass the blame backward.",
  "4 · AdamW nudges every number: warmup, then cosine.",
  "5 · Repeat.",
];
export const TRAIN_FOOTER = "canonical split: loss 0.848 · perplexity 2.34";

/** Canonical six-candidate chances, straight from the sampler (no drift). */
const canonical = computeSampling(1.0, 6, 1.0, 0.625095);
export const CANONICAL_CHANCES = CANONICAL.tokens.map((tok, i) => ({
  token: tok,
  logit: CANONICAL.logits[i],
  q: canonical.q[i],
  pct1: (canonical.q[i] * 100).toFixed(1),
  pct0: String(Math.round(canonical.q[i] * 100)),
}));

export const POSTER_COLOPHON_LEFT = "One job · 124,439,808 numbers · one NumPy array at a time.";
export const POSTER_COLOPHON_RIGHT = ["Building LLM · Course 01", "Re-building GPT-2 from scratch"];
export const POSTER_CONFIG_LINE =
  "n_layer 12 · n_head 12 · n_embd 768 · block_size 1,024 · vocab_size 50,257";
