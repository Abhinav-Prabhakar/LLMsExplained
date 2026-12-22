import { describe, expect, it } from "vitest";
import tinyRun from "./tinyRun.json";

const CANON_CONFIG = {
  vocab_size: 256,
  block_size: 64,
  d_model: 64,
  n_layers: 2,
  n_heads: 4,
  n_kv_heads: 2,
  head_dim: 16,
  hidden_size: 256,
  sliding_window: 8,
  rope_theta: 10000,
  eps: 1e-6,
  params: 139840,
};

describe("Tiny Gemma lab run", () => {
  it("matches the course model spec", () => {
    expect(tinyRun.config).toEqual(CANON_CONFIG);
    expect(tinyRun.prompt).toBe("the glassblower shaped the");
    expect(tinyRun.corpus).toContain("the glassblower shaped the lens");
  });

  it("shows real learning: loss falls and samples become readable", () => {
    expect(tinyRun.loss_steps.length).toBeGreaterThan(40);
    expect(tinyRun.loss_steps[0][0]).toBe(0);
    const firstLoss = tinyRun.loss_steps[0][1];
    const lastLoss = tinyRun.loss_steps[tinyRun.loss_steps.length - 1][1];
    expect(firstLoss).toBeGreaterThan(3);
    expect(lastLoss).toBeLessThan(0.5);
    expect(tinyRun.final_loss).toBeCloseTo(lastLoss, 4);
    expect(tinyRun.checkpoints.length).toBeGreaterThanOrEqual(5);
    expect(tinyRun.checkpoints.map((cp) => cp.step)).toEqual([
      0, 70, 175, 350, 525, 700,
    ]);
    const last = tinyRun.checkpoints[tinyRun.checkpoints.length - 1];
    expect(last.sample).toContain("the glassblower shaped the lens");
    expect(last.loss).toBeCloseTo(tinyRun.final_loss, 6);
  });

  it("ranks ' lens' first among the six next-token candidates", () => {
    const { candidates, logits, probs } = tinyRun.next_token;
    expect(candidates).toEqual([
      " lens",
      " bowl",
      " vase",
      " pane",
      " bead",
      " flame",
    ]);
    expect(logits).toHaveLength(6);
    expect(probs).toHaveLength(6);
    const probSum = probs.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1, 4);
    expect(candidates[probs.indexOf(Math.max(...probs))]).toBe(" lens");
    expect(candidates[logits.indexOf(Math.max(...logits))]).toBe(" lens");

    const maxLogit = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxLogit));
    const expSum = exps.reduce((a, b) => a + b, 0);
    probs.forEach((p, i) => {
      expect(p).toBeCloseTo(exps[i] / expSum, 4);
    });
  });
});
