export const PROMPT = "[CLS] the cat sat on the [MASK] [SEP]";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: ["mat", "rug", "floor", "sofa", "porch", "moon"],
  logits: [2.8, 2.2, 1.6, 1.2, 0.8, 0.1],
  probs: [0.444, 0.243, 0.134, 0.09, 0.06, 0.03],
  target: 0,
  loss: 0.813,
  perplexity: 2.25,
} as const;

export const TINY = {
  vocab: 260,
  embd: 64,
  layers: 2,
  heads: 4,
  headDim: 16,
  intermediate: 256,
  maxPos: 64,
  typeVocab: 2,
  embeddings: 20992,
  layer: 49984,
  backbone: 120960,
  pooler: 4160,
  withPooler: 125120,
  mlmExtra: 4548,
  nsp: 130,
  params: 129798,
} as const;

export const BERT_BASE = {
  vocab: 30522,
  embd: 768,
  layers: 12,
  heads: 12,
  headDim: 64,
  intermediate: 3072,
  maxPos: 512,
  typeVocab: 2,
  embeddings: 23837184,
  layer: 7087872,
  backbone: 108891648,
  pooler: 590592,
  withPooler: 109482240,
  mlmExtra: 622650,
  nsp: 1538,
  params: 110106428,
} as const;

export const BERT_LARGE = {
  vocab: 30522,
  embd: 1024,
  layers: 24,
  heads: 16,
  headDim: 64,
  intermediate: 4096,
  maxPos: 512,
  typeVocab: 2,
  embeddings: 31782912,
  layer: 12596224,
  backbone: 334092288,
  pooler: 1049600,
  withPooler: 335141888,
  mlmExtra: 1082170,
  nsp: 2050,
  params: 336226108,
} as const;

/** Numerically stable softmax (max-subtracted) over a plain array. */
export function softmax(xs: number[]): number[] {
  const m = Math.max(...xs);
  const e = xs.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05). */
export function softmaxAt(temp: number): number[] {
  const t = Math.max(temp, 0.05);
  return softmax(CANONICAL.logits.map((v) => v / t));
}

/** Thousands-separated integer: fmt(110106428) === "110,106,428". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
