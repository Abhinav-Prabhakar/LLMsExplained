import { describe, expect, it } from "vitest";
import tinyRun from "./tinyRun.json";

describe("Tiny Mixtral lab run", () => {
  it("matches the course model spec and parameter counts", () => {
    expect(tinyRun.config).toEqual({
      vocab_size: 256,
      block_size: 64,
      d_model: 64,
      n_layers: 2,
      n_heads: 4,
      n_kv_heads: 2,
      hidden_size: 64,
      num_experts: 8,
      top_k: 2,
      params: 255296,
      active_params: 107840,
    });
  });

  it("shows real learning: loss falls and the prompt completes to the station", () => {
    expect(tinyRun.loss_steps.length).toBeGreaterThan(40);
    const firstLoss = tinyRun.loss_steps[0][1];
    const lastLoss = tinyRun.loss_steps[tinyRun.loss_steps.length - 1][1];
    expect(firstLoss).toBeGreaterThan(3);
    expect(lastLoss).toBeLessThan(0.5);
    expect(tinyRun.final_loss).toBeCloseTo(lastLoss, 4);

    expect(tinyRun.checkpoints.length).toBeGreaterThanOrEqual(5);
    const last = tinyRun.checkpoints[tinyRun.checkpoints.length - 1];
    expect(last.step).toBe(tinyRun.loss_steps[tinyRun.loss_steps.length - 1][0]);
    expect(last.sample).toContain("the train pulled into the station");
    expect(tinyRun.prompt).toBe("the train pulled into the");
  });

  it("routes tokens to a healthy spread of experts across both layers", () => {
    expect(tinyRun.expert_load).toHaveLength(8);
    expect(tinyRun.expert_load.every((n) => Number.isInteger(n))).toBe(true);
    expect(tinyRun.expert_load.every((n) => n >= 0)).toBe(true);
    const total = tinyRun.expert_load.reduce((a, b) => a + b, 0);
    expect(total).toBeGreaterThan(0);
    expect(tinyRun.expert_load.filter((n) => n > 0).length).toBeGreaterThanOrEqual(6);
    expect(tinyRun.expert_load).toEqual(
      tinyRun.checkpoints[tinyRun.checkpoints.length - 1].expert_load,
    );
    for (const checkpoint of tinyRun.checkpoints) {
      expect(checkpoint.expert_load).toHaveLength(8);
      expect(checkpoint.expert_load.every((n) => Number.isInteger(n) && n >= 0)).toBe(true);
      expect(checkpoint.expert_load.reduce((a, b) => a + b, 0)).toBe(total);
    }
  });

  it("picks ' station' as the top next-token candidate with real probabilities", () => {
    const { candidates, logits, probs } = tinyRun.next_token;
    expect(candidates).toEqual([
      " station",
      " harbor",
      " tunnel",
      " siding",
      " bridge",
      " clouds",
    ]);
    expect(candidates).toHaveLength(6);
    expect(logits).toHaveLength(6);
    expect(probs).toHaveLength(6);
    expect(probs.every((p) => p >= 0 && p <= 1)).toBe(true);
    const probSum = probs.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1, 3);
    const argmax = candidates[probs.indexOf(Math.max(...probs))];
    expect(argmax).toBe(" station");
    const logitArgmax = candidates[logits.indexOf(Math.max(...logits))];
    expect(logitArgmax).toBe(" station");
  });
});
