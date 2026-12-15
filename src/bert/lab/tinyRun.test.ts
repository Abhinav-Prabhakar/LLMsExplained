import { describe, expect, it } from "vitest";
import tinyRun from "./tinyRun.json";

describe("Tiny BERT lab run", () => {
  it("matches the course model spec", () => {
    expect(tinyRun.config).toEqual({
      vocab_size: 260,
      hidden_size: 64,
      n_layers: 2,
      n_heads: 4,
      intermediate_size: 256,
      max_position_embeddings: 64,
      params: 129798,
    });
  });

  it("shows real learning: masked-LM loss falls and the fill test is solved", () => {
    expect(tinyRun.loss_steps.length).toBeGreaterThan(40);
    const firstLoss = tinyRun.loss_steps[0][1];
    const lastLoss = tinyRun.loss_steps[tinyRun.loss_steps.length - 1][1];
    expect(firstLoss).toBeGreaterThan(3);
    expect(lastLoss).toBeLessThan(0.5);
    expect(tinyRun.final_loss).toBeCloseTo(lastLoss, 4);

    expect(tinyRun.checkpoints.length).toBeGreaterThanOrEqual(5);
    const last = tinyRun.checkpoints[tinyRun.checkpoints.length - 1];
    expect(last.fill.masked).toBe("the cat sat on the [MASK]");
    expect(last.fill.target).toBe("mat");
    expect(last.fill.prediction).toBe("mat");
    expect(last.sample).toContain("the cat sat on the mat");
    expect(tinyRun.corpus).toContain("the cat sat on the mat");
  });

  it("predicts 'mat' for 'the cat sat on the [MASK]' over the candidate tokens", () => {
    const fill = tinyRun.fill_test;
    expect(fill.masked).toBe("the cat sat on the [MASK]");
    expect(fill.target).toBe("mat");
    expect(fill.prediction).toBe("mat");
    expect(fill.candidates).toEqual(["mat", "rug", "floor", "sofa", "porch", "moon"]);
    expect(fill.probs).toHaveLength(6);
    const total = fill.probs.reduce((sum, p) => sum + p, 0);
    expect(total).toBeCloseTo(1, 4);
    const top = fill.probs.indexOf(Math.max(...fill.probs));
    expect(fill.candidates[top]).toBe("mat");
    expect(fill.probs[0]).toBeGreaterThan(0.9);
  });
});
