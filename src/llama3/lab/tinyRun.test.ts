import { describe, expect, it } from "vitest";
import tinyRun from "./tinyRun.json";

const CANON_CONFIG = {
  vocab_size: 256,
  block_size: 64,
  d_model: 64,
  n_layers: 2,
  n_heads: 4,
  n_kv_heads: 2,
  hidden_size: 176,
  rope_theta: 500000,
  params: 125248,
};

describe("Tiny Llama lab run", () => {
  it("matches the course model spec", () => {
    expect(tinyRun.config).toEqual(CANON_CONFIG);
    expect(tinyRun.prompt).toBe("the harbor at dawn was");
  });

  it("shows real learning: loss falls and samples become readable", () => {
    expect(tinyRun.loss_steps.length).toBeGreaterThan(40);
    const firstLoss = tinyRun.loss_steps[0][1];
    const lastLoss = tinyRun.loss_steps[tinyRun.loss_steps.length - 1][1];
    expect(firstLoss).toBeGreaterThan(3);
    expect(lastLoss).toBeLessThan(0.5);
    expect(tinyRun.final_loss).toBeCloseTo(lastLoss, 4);
    expect(tinyRun.checkpoints.length).toBeGreaterThanOrEqual(5);
    const last = tinyRun.checkpoints[tinyRun.checkpoints.length - 1];
    expect(last.sample).toContain("the harbor at dawn was quiet");
    expect(last.loss).toBeCloseTo(tinyRun.final_loss, 6);
  });

  it("ranks ' quiet' first among the six next-token candidates", () => {
    const { candidates, logits, probs } = tinyRun.next_token;
    expect(candidates).toEqual([
      " quiet",
      " calm",
      " still",
      " empty",
      " bright",
      " loud",
    ]);
    expect(logits).toHaveLength(6);
    expect(probs).toHaveLength(6);
    const probSum = probs.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1, 4);
    expect(candidates[probs.indexOf(Math.max(...probs))]).toBe(" quiet");
    expect(candidates[logits.indexOf(Math.max(...logits))]).toBe(" quiet");
  });
});
