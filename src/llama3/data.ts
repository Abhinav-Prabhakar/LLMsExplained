export const PROMPT = "the harbor at dawn was";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" quiet", " calm", " still", " empty", " bright", " loud"],
  words: ["quiet", "calm", "still", "empty", "bright", "loud"],
  logits: [3.0, 2.5, 2.0, 1.4, 0.9, 0.2],
  probs: [0.424, 0.257, 0.156, 0.086, 0.052, 0.026],
  target: 0,
  loss: 0.858,
  perplexity: 2.36,
} as const;

export const TINY = {
  vocab: 256,
  block: 64,
  dModel: 64,
  layers: 2,
  heads: 4,
  kvHeads: 2,
  headDim: 16,
  hidden: 176,
  ropeTheta: 500000,
  eps: 1e-5,
  params: 125248,
  emb: 16384,
  lmHead: 16384,
  finalNorm: 64,
  layer: 46208,
  layerAttn: 12288,
  layerFfn: 33792,
  layerNorms: 128,
  layersTotal: 92416,
} as const;

export const LLAMA3_8B = {
  vocab: 128256,
  block: 8192,
  dModel: 4096,
  layers: 32,
  heads: 32,
  kvHeads: 8,
  headDim: 128,
  hidden: 14336,
  ropeTheta: 500000,
  eps: 1e-5,
  params: 8030261248,
  emb: 525336576,
  lmHead: 525336576,
  finalNorm: 4096,
  layer: 218112000,
  layerAttn: 41943040,
  layerFfn: 176160768,
  layerNorms: 8192,
  layersTotal: 6979584000,
  tiedParams: 7504924672,
  untiedExtra: 525336576,
  bf16GB: 16.06,
  bf16Bytes: 16060522496,
} as const;

export const LLAMA3_70B = {
  vocab: 128256,
  block: 8192,
  dModel: 8192,
  layers: 80,
  heads: 64,
  kvHeads: 8,
  headDim: 128,
  hidden: 28672,
  ropeTheta: 500000,
  eps: 1e-5,
  params: 70553706496,
  emb: 1050673152,
  lmHead: 1050673152,
  finalNorm: 8192,
  layer: 855654400,
  layerAttn: 150994944,
  layerFfn: 704643072,
  layerNorms: 16384,
  layersTotal: 68452352000,
  bf16GB: 141.11,
  kvBytesPerToken: 327680,
} as const;

export const KV = {
  bytesPerToken: 131072,
  kibPerToken: 128,
  mhaBytesPerToken: 524288,
  bytes8k: 1073741824,
  gib8k: 1,
  mhaGib8k: 4,
  tinyBytesPerToken: 512,
  tinyBytes64: 32768,
  tinyKib64: 32,
  bytes70PerToken: 327680,
} as const;

/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05); candidate order. */
export function softmaxAt(temp: number): number[] {
  const t = Math.max(temp, 0.05);
  const z = CANONICAL.logits.map((v) => v / t);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Thousands-separated integer string: fmt(8030261248) === "8,030,261,248". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
