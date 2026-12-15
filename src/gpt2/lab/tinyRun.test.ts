import { describe, expect, it } from "vitest";
import tinyRun from "./tinyRun.json";

describe("Tiny GPT-2 lab run", () => {
  it("matches the course model spec", () => {
    expect(tinyRun.config).toMatchObject({
      vocab_size: 256,
      block_size: 64,
      n_embd: 64,
      n_head: 4,
      n_layer: 2,
      params: 120576,
    });
  });

  it("shows real learning: loss falls and samples become readable", () => {
    expect(tinyRun.loss_steps.length).toBeGreaterThan(40);
    const firstLoss = tinyRun.loss_steps[0][1];
    const lastLoss = tinyRun.loss_steps[tinyRun.loss_steps.length - 1][1];
    expect(firstLoss).toBeGreaterThan(5);
    expect(lastLoss).toBeLessThan(0.2);
    expect(tinyRun.final_loss).toBeCloseTo(lastLoss, 4);
    expect(tinyRun.checkpoints.length).toBeGreaterThanOrEqual(5);
    const last = tinyRun.checkpoints[tinyRun.checkpoints.length - 1];
    expect(last.sample).toContain("the cat sat on the mat");
    expect(tinyRun.next_token.top[0]).toMatchObject({ byte: 32, text: " " });
  });
});
