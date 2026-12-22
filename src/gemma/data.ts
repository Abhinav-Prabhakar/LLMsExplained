// src/gemma/data.ts — shared numbers for the Gemma 2 course (lead creates).
export const PROMPT = "the glassblower shaped the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" lens", " bowl", " vase", " pane", " bead", " flame"],
  words: ["lens", "bowl", "vase", "pane", "bead", "flame"],
  logits: [3.1, 2.6, 2.0, 1.4, 0.8, 0.2], // final post-softcap logits
  probs: [0.439, 0.266, 0.146, 0.080, 0.044, 0.024], // 3 dp display; exact: softmaxAt(1)
  target: 0,
  loss: 0.823,
  perplexity: 2.28,
  grad: [-0.561, 0.266, 0.146, 0.080, 0.044, 0.024], // probs - onehot(target)
} as const;

export const TINY = {
  vocab: 256, block: 64, dModel: 64, layers: 2, heads: 4, kvHeads: 2, group: 2,
  headDim: 16, hidden: 256, slidingWindow: 8, ropeTheta: 10000, eps: 1e-6,
  queryPreAttnScalar: 16, attnScale: 0.25, attnSoftcap: 50, finalSoftcap: 30,
  params: 139840, emb: 16384, finalNorm: 64, layer: 61696,
  layerAttn: 12288, layerGeGLU: 49152, layerNorms: 256, layersTotal: 123392,
  attnQ: 4096, attnK: 2048, attnV: 2048, attnO: 4096,
  fp32Bytes: 559360, fp32KiB: 546.25, untiedParams: 156224, untiedExtra: 16384,
} as const;

export const GEMMA2_2B = {
  vocab: 256000, block: 8192, dModel: 2304, layers: 26, heads: 8, kvHeads: 4,
  group: 2, headDim: 256, hidden: 9216, slidingWindow: 4096, ropeTheta: 10000,
  eps: 1e-6, queryPreAttnScalar: 256, attnScale: 0.0625,
  attnSoftcap: 50, finalSoftcap: 30, attnWidth: 2048,
  params: 2614341888, emb: 589824000, finalNorm: 2304, layer: 77865984,
  layerAttn: 14155776, layerGeGLU: 63700992, layerNorms: 9216,
  layersTotal: 2024515584, untiedParams: 3204165888, untiedExtra: 589824000,
  bf16Bytes: 5228683776, bf16GB: 5.23, bf16GiB: 4.87,
  kvBytesPerToken: 106496, kvKiBPerToken: 104, kvFullMiB: 832,
  kvCappedMiB: 624, kvLocalMiB: 208, kvGlobalMiB: 416,
  kvCappedBytes: 654311424, kvLayerBytesPerToken: 4096,
} as const;

export const GEMMA2_9B = {
  vocab: 256000, block: 8192, dModel: 3584, layers: 42, heads: 16, kvHeads: 8,
  group: 2, headDim: 256, hidden: 14336, slidingWindow: 4096, ropeTheta: 10000,
  eps: 1e-6, queryPreAttnScalar: 256, attnScale: 0.0625,
  attnSoftcap: 50, finalSoftcap: 30, attnWidth: 4096,
  params: 9241705984, emb: 917504000, finalNorm: 3584, layer: 198195200,
  layerAttn: 44040192, layerGeGLU: 154140672, layerNorms: 14336,
  layersTotal: 8324198400, untiedParams: 10159209984, untiedExtra: 917504000,
  bf16Bytes: 18483411968, bf16GB: 18.48, bf16GiB: 17.21,
  kvBytesPerToken: 344064, kvKiBPerToken: 336, kvFullMiB: 2688,
  kvCappedMiB: 2016, kvLocalMiB: 672, kvGlobalMiB: 1344,
  kvCappedBytes: 2113929216, kvLayerBytesPerToken: 8192,
} as const;

export const GEMMA2_27B = {
  vocab: 256000, block: 8192, dModel: 4608, layers: 46, heads: 32, kvHeads: 16,
  group: 2, headDim: 128, hidden: 36864, slidingWindow: 4096, ropeTheta: 10000,
  eps: 1e-6, queryPreAttnScalar: 144, attnScale: 1 / 12, // 1/sqrt(144) ≈ 0.0833
  attnSoftcap: 50, finalSoftcap: 30, attnWidth: 4096,
  params: 27227128320, emb: 1179648000, finalNorm: 4608, layer: 566249472,
  layerAttn: 56623104, layerGeGLU: 509607936, layerNorms: 18432,
  layersTotal: 26047475712, untiedParams: 28406776320, untiedExtra: 1179648000,
  bf16Bytes: 54454256640, bf16GB: 54.45, bf16GiB: 50.71,
  kvBytesPerToken: 376832, kvKiBPerToken: 368, kvFullMiB: 2944,
  kvCappedMiB: 2208, kvLocalMiB: 736, kvGlobalMiB: 1472,
  kvCappedBytes: 2315255808, kvLayerBytesPerToken: 8192,
} as const;

export const KV = {
  tinyBytesPerToken: 512, tinyBytes64: 32768, tinyKib64: 32,
  bytesPerToken2B: 106496, kibPerToken2B: 104, bytes8k2B: 872415232,
  mib8k2B: 832, cappedMib2B: 624,
  bytesPerToken9B: 344064, kibPerToken9B: 336, bytes8k9B: 2818572288,
  mib8k9B: 2688, cappedMib9B: 2016,
  bytesPerToken27B: 376832, kibPerToken27B: 368, bytes8k27B: 3087007744,
  mib8k27B: 2944, cappedMib27B: 2208,
  localMib2B: 208, globalMib2B: 416, localMib9B: 672, globalMib9B: 1344,
  localMib27B: 736, globalMib27B: 1472,
  layerBytesPerToken2B: 4096, layerBytesPerToken9B: 8192,
  layerBytesPerToken27B: 8192,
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

/** GELU tanh approximation used by Gemma 2 (gelu_pytorch_tanh). */
export function geluTanh(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

/** Softcap c·tanh(x/c): attention scores use c = 50; final logits use c = 30. */
export function softcap(x: number, c = 50): number {
  return c * Math.tanh(x / c);
}

/** Thousands-separated integer string: fmt(2614341888) === "2,614,341,888". */
export function fmt(n: number): string {
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
