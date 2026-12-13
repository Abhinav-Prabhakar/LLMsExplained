import { describe, expect, it } from "vitest";
import {
  angleScore,
  attentionWeights,
  clamp,
  cosine,
  dot,
  hexToRgb,
  keyAngleFromScore,
  nearestIndices,
  rgbToHex,
  rgba,
  softmax,
  sum,
  weightedSum,
} from "./attention";
import {
  CAT,
  IT,
  KEY_ANGLES,
  N,
  SCORE_SCALE,
  SCORES,
  TOKENS,
  VALUE_RGB,
  attentionRow,
  HEAD_MATRICES,
} from "./model";

const close = (a: number, b: number, eps = 1e-9) => Math.abs(a - b) < eps;

describe("softmax and weights", () => {
  it("returns positive values that sum to 1", () => {
    const w = softmax([-2, 0.5, 3, 1]);
    expect(w.every((x) => x > 0)).toBe(true);
    expect(close(sum(w), 1)).toBe(true);
  });

  it("is stable for large scores", () => {
    const w = softmax([1000, 999, 998]);
    expect(Number.isFinite(w[0])).toBe(true);
    expect(close(sum(w), 1)).toBe(true);
  });

  it("gives equal weights for equal scores", () => {
    const w = softmax([0.3, 0.3, 0.3, 0.3]);
    w.forEach((x) => expect(close(x, 0.25)).toBe(true));
  });

  it("sharper means the top weight grows", () => {
    const soft = attentionWeights([1, 2, 0.5], 0.5);
    const base = attentionWeights([1, 2, 0.5], 1);
    const sharp = attentionWeights([1, 2, 0.5], 3);
    expect(Math.max(...sharp)).toBeGreaterThan(Math.max(...base));
    expect(Math.max(...base)).toBeGreaterThan(Math.max(...soft));
  });

  it("zero sharpness makes every weight equal", () => {
    const w = attentionWeights([5, -3, 1, 0], 0);
    w.forEach((x) => expect(close(x, 0.25)).toBe(true));
  });

  it("every row of the score matrix normalises to 1", () => {
    for (let i = 0; i < N; i++) {
      expect(close(sum(attentionRow(i)), 1)).toBe(true);
    }
  });

  it("every head matrix row normalises to 1", () => {
    for (const head of Object.keys(HEAD_MATRICES) as (keyof typeof HEAD_MATRICES)[]) {
      for (let i = 0; i < N; i++) {
        expect(close(sum(attentionRow(i, 1, head)), 1)).toBe(true);
      }
    }
  });
});

describe("the toy sentence", () => {
  it("'it' attends most strongly to 'cat'", () => {
    const w = attentionRow(IT);
    const top = w.indexOf(Math.max(...w));
    expect(top).toBe(CAT);
    expect(w[CAT]).toBeGreaterThan(0.5);
  });

  it("the 'it' row reproduces the raw scores from the angle geometry at a query angle of 0", () => {
    for (let j = 0; j < N; j++) {
      expect(close(angleScore(0, KEY_ANGLES[j], SCORE_SCALE), SCORES[IT][j], 1e-9)).toBe(true);
    }
  });

  it("key angles invert back to the score they encode", () => {
    for (const s of SCORES[IT]) {
      expect(close(SCORE_SCALE * Math.cos(keyAngleFromScore(s, SCORE_SCALE)), s, 1e-9)).toBe(true);
    }
  });

  it("has one token per row and column of the matrix", () => {
    expect(SCORES.length).toBe(TOKENS.length);
    SCORES.forEach((row) => expect(row.length).toBe(TOKENS.length));
  });
});

describe("vectors", () => {
  it("dot product", () => {
    expect(dot([1, 2, 3], [4, 5, 6])).toBe(32);
  });

  it("cosine: parallel, perpendicular, opposite", () => {
    expect(close(cosine([1, 0], [2, 0]), 1)).toBe(true);
    expect(close(cosine([1, 0], [0, 3]), 0)).toBe(true);
    expect(close(cosine([1, 0], [-1, 0]), -1)).toBe(true);
  });

  it("weightedSum picks a vector with a one-hot weight", () => {
    expect(weightedSum([0, 1, 0], [[1, 1], [2, 4], [9, 9]])).toEqual([2, 4]);
  });

  it("weightedSum with equal weights is the average", () => {
    expect(weightedSum([0.5, 0.5], [[0, 10], [10, 0]])).toEqual([5, 5]);
  });

  it("nearestIndices returns closest first and skips itself", () => {
    const pts = [[0, 0], [1, 0], [5, 5], [0.2, 0]];
    expect(nearestIndices(pts, 0, 2)).toEqual([3, 1]);
  });
});

describe("colour helpers", () => {
  it("hex round-trips through rgb", () => {
    expect(rgbToHex(hexToRgb("#1F5AA6"))).toBe("#1f5aa6");
  });

  it("clamps out-of-range channels", () => {
    expect(rgbToHex([300, -4, 128])).toBe("#ff0080");
    expect(clamp(2, 0, 1)).toBe(1);
  });

  it("uniform mixing of all value colours is a mid tone, not one of the inputs", () => {
    const uniform = Array(N).fill(1 / N);
    const mixed = weightedSum(uniform, VALUE_RGB);
    expect(mixed.every((c) => c > 0 && c < 255)).toBe(true);
  });

  it("rgba produces a valid overlay string", () => {
    expect(rgba("#F6D64A", 0.5)).toBe("rgba(246, 214, 74, 0.500)");
  });
});
