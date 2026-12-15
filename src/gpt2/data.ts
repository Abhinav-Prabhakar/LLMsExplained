// Shared numbers for the GPT-2 course. Import these instead of retyping them,
// so 1.0, 4.3, 5.0, 5.1 and 6.0 always agree.

export const PROMPT = "the cat sat on the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" mat", " rug", " floor", " sofa", " bed", " moon"],
  words: ["mat", "rug", "floor", "sofa", "bed", "moon"],
  logits: [3.0, 2.4, 2.0, 1.5, 1.0, 0.2],
  probs: [0.428, 0.235, 0.157, 0.096, 0.058, 0.026],
  target: 0,
  loss: 0.848,
  perplexity: 2.34,
} as const;

export const TINY = {
  vocab: 256,
  block: 64,
  embd: 64,
  heads: 4,
  headDim: 16,
  layers: 2,
  mlp: 256,
  params: 120576,
} as const;

export const GPT2_SMALL = {
  vocab: 50257,
  block: 1024,
  embd: 768,
  heads: 12,
  headDim: 64,
  layers: 12,
  mlp: 3072,
  params: 124439808,
} as const;

/** Softmax over the canonical logits at temperature T, clipped for display. */
export function softmaxAt(temp: number): number[] {
  const scaled = CANONICAL.logits.map((l) => l / Math.max(temp, 0.05));
  const max = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}
