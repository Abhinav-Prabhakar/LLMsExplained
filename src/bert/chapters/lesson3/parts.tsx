import { softmax } from "../../data";

/* ------------------------------------------------------------------ */
/* 3.0 — Q · K · V pinned 7 × 7 attention weights                      */
/* ------------------------------------------------------------------ */

export const SEATS = ["[CLS]", "the", "cat", "[SEP]", "it", "slept", "[SEP]"] as const;

export const WEIGHTS: readonly (readonly number[])[] = [
  [0.22, 0.08, 0.14, 0.05, 0.07, 0.12, 0.32],
  [0.1, 0.18, 0.3, 0.04, 0.06, 0.08, 0.24],
  [0.09, 0.12, 0.28, 0.03, 0.1, 0.26, 0.12],
  [0.2, 0.06, 0.1, 0.18, 0.08, 0.1, 0.28],
  [0.06, 0.04, 0.46, 0.03, 0.12, 0.22, 0.07],
  [0.05, 0.03, 0.2, 0.02, 0.3, 0.18, 0.22],
  [0.25, 0.05, 0.12, 0.1, 0.08, 0.15, 0.25],
];

/** Slice row `q` to seats 0..q and renormalise the visible weights. */
export function causalRow(q: number): number[] {
  const prefix = WEIGHTS[q].slice(0, q + 1);
  const sum = prefix.reduce((a, b) => a + b, 0);
  return prefix.map((v) => v / sum);
}

export const QKV_CODE = `import numpy as np

rng = np.random.default_rng(0)
B, T, C, H = 1, 6, 8, 2
D = C // H
x = rng.normal(0, 1, (B, T, C))                           # (1, 6, 8)
Wq, Wk, Wv = (rng.normal(0, 0.3, (C, C)) for _ in range(3))
q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)    # (1, 2, 6, 4)
k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)         # (1, 2, 6, 6)
attn = np.exp(scores - scores.max(-1, keepdims=True))
attn /= attn.sum(-1, keepdims=True)                       # full: no mask
print(q.shape, scores.shape)
print("row sums:", round(float(attn.sum(-1).min()), 3), round(float(attn.sum(-1).max()), 3))
print("non-zero cells:", int((attn > 0).sum()), "of", attn.size)`;

export const QKV_OUT = `(1, 2, 6, 4) (1, 2, 6, 6)
row sums: 1.0 1.0
non-zero cells: 72 of 72`;

/* ------------------------------------------------------------------ */
/* 3.1 — Scores pinned 6 × 6 raw scores and divider goal               */
/* ------------------------------------------------------------------ */

export const SCORE_TOKENS = ["[CLS]", "the", "cat", "[SEP]", "it", "slept"] as const;

export const RAW_SCORES: readonly (readonly number[])[] = [
  [2.0, 1.8, 1.2, 0.8, 0.4, 0.2],
  [1.6, 2.1, 1.5, 0.7, 0.5, 0.3],
  [1.0, 1.9, 2.3, 1.1, 0.6, 0.4],
  [0.9, 0.8, 1.4, 2.0, 1.2, 0.7],
  [0.5, 0.6, 1.7, 1.3, 2.2, 1.9],
  [0.3, 0.4, 0.8, 1.5, 1.7, 2.1],
];

/** Row 0's top weight at a divider, on unrounded softmax output. */
export function goalTop(divider: number): number {
  return Math.max(...softmax(RAW_SCORES[0].map((v) => v / divider)));
}

export const SCORES_CODE = `import numpy as np

rng = np.random.default_rng(1)
T, D = 6, 4
q, k = rng.normal(0, 1, (T, D)), rng.normal(0, 1, (T, D))
scores = q @ k.T / np.sqrt(D)                  # (6, 6) full square

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

full = softmax(scores)
future = np.triu(np.ones((T, T), dtype=bool), k=1)
causal = softmax(np.where(future, -1e9, scores))
print("full  :", int((full > 0).sum()), "cells, row sums", np.round(full.sum(1), 1).tolist())
print("causal:", int((causal > 1e-6).sum()), "cells, row sums", np.round(causal.sum(1), 1).tolist())`;

export const SCORES_OUT = `full  : 36 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
causal: 21 cells, row sums [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`;

/* ------------------------------------------------------------------ */
/* 3.2 — 12 heads pinned [CLS] rows                                    */
/* ------------------------------------------------------------------ */

export const TOKENS = ["[CLS]", "the", "cat", "[SEP]", "it", "slept", "[SEP]"] as const;

export const HEADS: readonly (readonly number[])[] = [
  [0.18, 0.2, 0.12, 0.08, 0.14, 0.16, 0.12],
  [0.1, 0.06, 0.34, 0.04, 0.08, 0.28, 0.1],
  [0.14, 0.1, 0.08, 0.24, 0.06, 0.1, 0.28],
  [0.08, 0.26, 0.18, 0.04, 0.1, 0.14, 0.2],
  [0.62, 0.08, 0.05, 0.1, 0.04, 0.06, 0.05],
  [0.09, 0.07, 0.11, 0.06, 0.38, 0.19, 0.1],
  [0.12, 0.04, 0.06, 0.34, 0.05, 0.07, 0.32],
  [0.16, 0.12, 0.22, 0.05, 0.13, 0.24, 0.08],
  [0.07, 0.18, 0.31, 0.03, 0.09, 0.12, 0.2],
  [0.21, 0.05, 0.07, 0.18, 0.06, 0.08, 0.35],
  [0.11, 0.09, 0.15, 0.07, 0.22, 0.24, 0.12],
  [0.15, 0.13, 0.06, 0.12, 0.17, 0.15, 0.22],
];

export const HEADS_CODE = `import numpy as np

rng = np.random.default_rng(0)
B, T, C, H = 1, 7, 768, 12
D = C // H
x = rng.normal(0, 0.1, (B, T, C))
Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (C, C)) for _ in range(4))
q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
attn = np.exp(scores - scores.max(-1, keepdims=True))
attn /= attn.sum(-1, keepdims=True)
merged = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
out = merged @ Wo
print("heads", H, "head_dim", D)
print(q.shape, scores.shape, merged.shape, out.shape)`;

export const HEADS_OUT = `heads 12 head_dim 64
(1, 12, 7, 64) (1, 12, 7, 7) (1, 7, 768) (1, 7, 768)`;

/* ------------------------------------------------------------------ */
/* 3.3 — bert_attention in NumPy, line map and tensor strip            */
/* ------------------------------------------------------------------ */

export const ATTENTION_CODE = `import numpy as np

def bert_attention(x, mask, Wq, Wk, Wv, Wo, H):
    B, T, C = x.shape
    D = C // H
    q = (x @ Wq).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    k = (x @ Wk).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    v = (x @ Wv).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    scores = scores + (1 - mask)[:, None, None, :] * -1e9       # hide pad keys
    attn = np.exp(scores - scores.max(-1, keepdims=True))
    attn /= attn.sum(-1, keepdims=True)
    mixed = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    return mixed @ Wo, attn

rng = np.random.default_rng(0)
B, T, C, H = 2, 5, 64, 4
x = rng.normal(0, 1, (B, T, C))
mask = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
Wq, Wk, Wv, Wo = (rng.normal(0, 0.1, (C, C)) for _ in range(4))
out, attn = bert_attention(x, mask, Wq, Wk, Wv, Wo, H)
print(out.shape, attn.shape)
rs = np.round(attn.sum(-1), 3)
print("row sums:", rs.min(), rs.max())
print("pad weight max:", round(float(attn[0, :, :, 4].max()), 3))`;

export const ATTENTION_OUT = `(2, 5, 64) (2, 4, 5, 5)
row sums: 1.0 1.0
pad weight max: 0.0`;

export const NONBLANK: readonly number[] = [
  1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
];

export type StageKey = "input" | "project" | "scores" | "mask" | "mix" | "demo";

export interface StageInfo {
  stage: StageKey;
  heading: string;
  shapes: string[];
  lines: string[];
}

const INPUT_STAGE: StageInfo = {
  stage: "input",
  heading: "input",
  shapes: [
    "x (2, 5, 64)",
    "mask (2, 5)",
    "mask = [1, 1, 1, 1, 0] / [1, 1, 1, 1, 1]",
    "D = 16",
  ],
  lines: ["x[0, 0, :4] = 0.126, -0.132, 0.640, 0.105"],
};

const PROJECT_STAGE: StageInfo = {
  stage: "project",
  heading: "project",
  shapes: ["q, k, v (2, 4, 5, 16)"],
  lines: [
    "q[0, 0, 0, :4] = -0.696, -0.680, 0.326, 0.085",
    "k[0, 0, 0, :4] = -1.228, 0.852, -0.371, -0.384",
    "v[0, 0, 0, :4] = 0.429, 0.187, -0.427, 1.224",
  ],
};

const SCORES_STAGE: StageInfo = {
  stage: "scores",
  heading: "scores",
  shapes: ["scores (2, 4, 5, 5)"],
  lines: ["scores[0, 0, 0, :5] = -0.011, 0.512, 0.406, 0.431, -0.154"],
};

const MASK_STAGE: StageInfo = {
  stage: "mask",
  heading: "mask + softmax",
  shapes: ["attn (2, 4, 5, 5)", "row sums 1.0", "pad weight max 0.0"],
  lines: [
    "attn[0, 0, 0, :5] = 0.174, 0.293, 0.263, 0.270, 0.000",
    "attn[1, 0, 2, :5] = 0.088, 0.068, 0.420, 0.073, 0.351",
  ],
};

const MIX_STAGE: StageInfo = {
  stage: "mix",
  heading: "mix + merge",
  shapes: ["out (2, 5, 64)"],
  lines: ["out[0, 0, :4] = 0.070, -0.215, -0.418, 0.031"],
};

const DEMO_STAGE: StageInfo = {
  stage: "demo",
  heading: "final",
  shapes: ["(2, 5, 64)"],
  lines: ["row sums 1.0 1.0", "pad weight max 0.0", "(2, 5, 64) (2, 4, 5, 5)"],
};

export const STAGE_BY_LINE: Record<number, StageInfo> = {
  1: INPUT_STAGE,
  2: INPUT_STAGE,
  3: INPUT_STAGE,
  4: INPUT_STAGE,
  5: INPUT_STAGE,
  6: PROJECT_STAGE,
  7: PROJECT_STAGE,
  8: PROJECT_STAGE,
  9: SCORES_STAGE,
  10: MASK_STAGE,
  11: MASK_STAGE,
  12: MASK_STAGE,
  13: MIX_STAGE,
  14: MIX_STAGE,
  15: DEMO_STAGE,
  16: DEMO_STAGE,
  17: DEMO_STAGE,
  18: DEMO_STAGE,
  19: DEMO_STAGE,
  20: DEMO_STAGE,
  21: DEMO_STAGE,
  22: DEMO_STAGE,
  23: DEMO_STAGE,
  24: DEMO_STAGE,
  25: DEMO_STAGE,
};
