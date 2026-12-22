// Shared numbers for the Mixtral course.
export const PROMPT = "the train pulled into the";

export const CANONICAL = {
  prompt: PROMPT,
  tokens: [" station", " harbor", " tunnel", " siding", " bridge", " clouds"],
  words: ["station", "harbor", "tunnel", "siding", "bridge", "clouds"],
  logits: [3.1, 2.5, 2.0, 1.5, 1.0, 0.2],
  probs: [0.442, 0.243, 0.147, 0.089, 0.054, 0.024],
  target: 0,
  loss: 0.816,
  perplexity: 2.26,
} as const;

export const ROUTER = {
  logits: [2.1, 0.4, 1.6, -0.3, 0.9, 1.2, -0.8, 0.1],
  top: [0, 2],
  gates: [0.622, 0.378],
  fullProbs: [0.360, 0.066, 0.218, 0.033, 0.108, 0.146, 0.020, 0.049],
} as const;

export const TINY = {
  vocab: 256,
  block: 64,
  dModel: 64,
  heads: 4,
  kvHeads: 2,
  group: 2,
  headDim: 16,
  layers: 2,
  experts: 8,
  topK: 2,
  expertHidden: 64,
  params: 255296,
  activeParams: 107840,
  activeShare: 0.422,
  ratio: 2.37,
} as const;

export const MIXTRAL_8X7B = {
  vocab: 32000,
  block: 32768,
  dModel: 4096,
  heads: 32,
  kvHeads: 8,
  group: 4,
  headDim: 128,
  layers: 32,
  experts: 8,
  topK: 2,
  expertHidden: 14336,
  params: 46702792704,
  activeParams: 12879925248,
  activeShare: 0.276,
  ratio: 3.63,
  ropeTheta: 1000000,
  rmsEps: 1e-5,
  routerAuxLossCoef: 0.02,
  weightsGb: 93.4,
  kvPerTokenBytes: 131072,
  kvAtContextGib: 4.0,
  totalGb: 97.7,
  totalGib: 91.0,
} as const;

/** Stable softmax over any vector of logits. */
export function softmax(z: readonly number[]): number[] {
  const max = Math.max(...z);
  const exps = z.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/** Softmax over CANONICAL.logits at temperature T, clipped at 0.05. */
export function softmaxAt(temp: number): number[] {
  const scaled = CANONICAL.logits.map((l) => l / Math.max(temp, 0.05));
  return softmax(scaled);
}
