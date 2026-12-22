// src/qwen/data.ts — shared numbers for the Qwen 2.5 course (lead creates).
export const PROMPT = "the lantern merchant opened the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" stall", " gate", " ledger", " crate", " shutters", " curtain"],
  words: ["stall", "gate", "ledger", "crate", "shutters", "curtain"],
  logits: [3.2, 2.6, 2.1, 1.5, 1.0, 0.3], // final logits before softmax
  probs: [0.448, 0.246, 0.149, 0.082, 0.050, 0.025], // 3 dp display; exact: softmaxAt(1)
  target: 0,
  loss: 0.802,
  perplexity: 2.23,
  grad: [-0.552, 0.246, 0.149, 0.082, 0.050, 0.025], // probs - onehot(target)
} as const;

export const TINY = {
  vocab: 256, block: 64, dModel: 64, layers: 2, heads: 4, kvHeads: 2, group: 2,
  headDim: 16, hidden: 176, ropeTheta: 1_000_000, eps: 1e-6, attnScale: 0.25,
  params: 125504, emb: 16384, lmHead: 16384, finalNorm: 64,
  layer: 46336, layerAttn: 12416, layerSwiGLU: 33792, layerNorms: 128,
  layersTotal: 92672, attnQ: 4096, attnK: 2048, attnV: 2048, attnO: 4096,
  biasQ: 64, biasK: 32, biasV: 32, biasLayer: 128, biasTotal: 256,
  fp32Bytes: 502016, fp32KiB: 490.25, tiedParams: 109120, untiedExtra: 16384,
} as const;

export const QWEN25_7B = {
  vocab: 152064, block: 131072, dModel: 3584, layers: 28, heads: 28, kvHeads: 4,
  group: 7, headDim: 128, hidden: 18944, ropeTheta: 1_000_000, eps: 1e-6,
  attnScale: 1 / Math.sqrt(128), params: 7615616512,
  emb: 544997376, lmHead: 544997376, finalNorm: 3584,
  layer: 233057792, layerAttn: 29364736, layerSwiGLU: 203685888, layerNorms: 7168,
  layersTotal: 6525618176,
  biasQ: 3584, biasK: 512, biasV: 512, biasLayer: 4608, biasTotal: 129024,
  biasShare: 0.000017,
  tiedParams: 7070619136, untiedExtra: 544997376,
  bf16Bytes: 15231233024, bf16GB: 15.23, bf16GiB: 14.19,
  kvBytesPerToken: 57344, kvKiBPerToken: 56, kvMiB8k: 448,
  kvGiB128k: 7, kvBytesPerTokenMHA: 401408, kvMhaGiB128k: 49,
} as const;

export const QWEN25_72B = {
  vocab: 152064, block: 131072, dModel: 8192, layers: 80, heads: 64, kvHeads: 8,
  group: 8, headDim: 128, hidden: 29568, ropeTheta: 1_000_000, eps: 1e-5,
  attnScale: 1 / Math.sqrt(128), params: 72706203648,
  emb: 1245708288, lmHead: 1245708288, finalNorm: 8192,
  layer: 877684736, layerAttn: 151005184, layerSwiGLU: 726663168, layerNorms: 16384,
  layersTotal: 70214778880,
  biasQ: 8192, biasK: 1024, biasV: 1024, biasLayer: 10240, biasTotal: 819200,
  bf16Bytes: 145412407296, bf16GB: 145.41, bf16GiB: 135.43,
  kvBytesPerToken: 327680, kvKiBPerToken: 320, kvMiB8k: 2560, kvGiB128k: 40,
} as const;

export interface Qwen25FamilyRow {
  name: string; dModel: number; layers: number; heads: number; kvHeads: number;
  group: number; headDim: number; hidden: number; vocab: number; block: number;
  tied: boolean; eps: number; params: number; emb: number;
  layer: number; layerAttn: number; layerSwiGLU: number; biasLayer: number;
  bf16GB: number; bf16GiB: number; kvKiBPerToken: number; kvGiBFullContext: number;
}

export const QWEN25_FAMILY: Qwen25FamilyRow[] = [
  { name: "0.5B", dModel: 896, layers: 24, heads: 14, kvHeads: 2, group: 7, headDim: 64, hidden: 4864, vocab: 151936, block: 32768, tied: true, eps: 1e-6, params: 494032768, emb: 136134656, layer: 14912384, layerAttn: 1836160, layerSwiGLU: 13074432, biasLayer: 1152, bf16GB: 0.99, bf16GiB: 0.92, kvKiBPerToken: 12, kvGiBFullContext: 0.375 },
  { name: "1.5B", dModel: 1536, layers: 28, heads: 12, kvHeads: 2, group: 6, headDim: 128, hidden: 8960, vocab: 151936, block: 32768, tied: true, eps: 1e-6, params: 1543714304, emb: 233373696, layer: 46797824, layerAttn: 5507072, layerSwiGLU: 41287680, biasLayer: 2048, bf16GB: 3.09, bf16GiB: 2.88, kvKiBPerToken: 28, kvGiBFullContext: 0.875 },
  { name: "3B", dModel: 2048, layers: 36, heads: 16, kvHeads: 2, group: 8, headDim: 128, hidden: 11008, vocab: 151936, block: 32768, tied: true, eps: 1e-6, params: 3085938688, emb: 311164928, layer: 77076992, layerAttn: 9439744, layerSwiGLU: 67633152, biasLayer: 2560, bf16GB: 6.17, bf16GiB: 5.75, kvKiBPerToken: 36, kvGiBFullContext: 1.125 },
  { name: "7B", dModel: 3584, layers: 28, heads: 28, kvHeads: 4, group: 7, headDim: 128, hidden: 18944, vocab: 152064, block: 131072, tied: false, eps: 1e-6, params: 7615616512, emb: 544997376, layer: 233057792, layerAttn: 29364736, layerSwiGLU: 203685888, biasLayer: 4608, bf16GB: 15.23, bf16GiB: 14.19, kvKiBPerToken: 56, kvGiBFullContext: 7 },
  { name: "14B", dModel: 5120, layers: 48, heads: 40, kvHeads: 8, group: 5, headDim: 128, hidden: 13824, vocab: 152064, block: 131072, tied: false, eps: 1e-5, params: 14770033664, emb: 778567680, layer: 275268608, layerAttn: 62921728, layerSwiGLU: 212336640, biasLayer: 7168, bf16GB: 29.54, bf16GiB: 27.51, kvKiBPerToken: 192, kvGiBFullContext: 24 },
  { name: "32B", dModel: 5120, layers: 64, heads: 40, kvHeads: 8, group: 5, headDim: 128, hidden: 27648, vocab: 152064, block: 131072, tied: false, eps: 1e-5, params: 32763876352, emb: 778567680, layer: 487605248, layerAttn: 62921728, layerSwiGLU: 424673280, biasLayer: 7168, bf16GB: 65.53, bf16GiB: 61.03, kvKiBPerToken: 256, kvGiBFullContext: 32 },
  { name: "72B", dModel: 8192, layers: 80, heads: 64, kvHeads: 8, group: 8, headDim: 128, hidden: 29568, vocab: 152064, block: 131072, tied: false, eps: 1e-5, params: 72706203648, emb: 1245708288, layer: 877684736, layerAttn: 151005184, layerSwiGLU: 726663168, biasLayer: 10240, bf16GB: 145.41, bf16GiB: 135.43, kvKiBPerToken: 320, kvGiBFullContext: 40 },
];

export const KV = {
  tinyBytesPerToken: 512, tinyBytes64: 32768, tinyKib64: 32,
  bytesPerToken7B: 57344, kibPerToken7B: 56, bytes8k7B: 469762048,
  mib8k7B: 448, gib128k7B: 7, mhaBytesPerToken7B: 401408, mhaGib128k7B: 49,
  bytesPerToken72B: 327680, kibPerToken72B: 320, mib8k72B: 2560, gib128k72B: 40,
  bytesPerToken14B: 196608, gib128k14B: 24,
  bytesPerToken32B: 262144, gib128k32B: 32,
} as const;

/** Stable softmax over any vector of logits. */
export function softmax(z: readonly number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Softmax over CANONICAL.logits at temperature temp (clamped ≥ 0.05); candidate order. */
export function softmaxAt(temp: number): number[] {
  const t = Math.max(temp, 0.05);
  return softmax(CANONICAL.logits.map((v) => v / t));
}

/** SiLU used by SwiGLU: z * sigmoid(z). */
export function silu(z: number): number {
  return z / (1 + Math.exp(-z));
}

/** RoPE angle in radians for a pair index at a seat, with Qwen's base θ. */
export function ropeAngle(seat: number, pair: number, dim = 64, base = 1_000_000): number {
  return seat * base ** ((-2 * pair) / dim);
}

/** Qwen2.5 attention scale: 1 / sqrt(head_dim). */
export function attnScale(headDim: number): number {
  return 1 / Math.sqrt(headDim);
}

/** Thousands-separated integer string: fmt(7615616512) === "7,615,616,512". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
