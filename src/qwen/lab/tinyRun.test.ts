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
  rope_theta: 1000000,
  eps: 1e-6,
  params: 125504,
};

// Qwen 2.5 keeps Llama's RMSNorm/RoPE/SwiGLU/GQA recipe but adds learned
// biases to Q, K and V.  That is 2 layers x (64 + 32 + 32) = 256 extra
// parameters over Tiny Llama's 125,248, for 125,504 in total.  o_proj, the
// SwiGLU matrices, the norms and the untied lm_head remain bias-free.
describe("Tiny Qwen lab run", () => {
  it("matches the course model spec (RoPE 1e6, eps 1e-6, QKV biases)", () => {
    expect(tinyRun.config).toMatchObject(CANON_CONFIG);
    expect(tinyRun.config.qkv_bias).toBe(true);
    expect(tinyRun.config.params - 125248).toBe(256);
    expect(tinyRun.prompt).toBe("the lantern merchant opened the");
  });

  it("shows real learning: loss falls and samples become readable", () => {
    expect(tinyRun.loss_steps.length).toBeGreaterThan(40);
    expect(tinyRun.loss_steps[0][0]).toBe(0);
    expect(tinyRun.loss_steps.map(([step]) => step)).toEqual(
      [...tinyRun.loss_steps.map(([step]) => step)].sort((a, b) => a - b),
    );
    const firstLoss = tinyRun.loss_steps[0][1];
    const lastLoss = tinyRun.loss_steps[tinyRun.loss_steps.length - 1][1];
    expect(firstLoss).toBeGreaterThan(3);
    expect(lastLoss).toBeLessThan(0.5);
    expect(tinyRun.final_loss).toBeCloseTo(lastLoss, 4);
    expect(tinyRun.checkpoints.length).toBeGreaterThanOrEqual(5);
    expect(tinyRun.checkpoints[0].step).toBe(0);
    const last = tinyRun.checkpoints[tinyRun.checkpoints.length - 1];
    expect(last.sample).toContain("the lantern merchant opened the stall");
    expect(last.loss).toBeCloseTo(tinyRun.final_loss, 6);
  });

  it("ranks ' stall' first among the six next-token candidates", () => {
    const { candidates, logits, probs } = tinyRun.next_token;
    expect(candidates).toEqual([
      " stall",
      " gate",
      " ledger",
      " crate",
      " shutters",
      " curtain",
    ]);
    expect(logits).toHaveLength(6);
    expect(probs).toHaveLength(6);
    const probSum = probs.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1, 4);
    expect(candidates[probs.indexOf(Math.max(...probs))]).toBe(" stall");
    expect(candidates[logits.indexOf(Math.max(...logits))]).toBe(" stall");

    // probs must be a genuine softmax of the reported logits.
    const maxLogit = Math.max(...logits);
    const exps = logits.map((x) => Math.exp(x - maxLogit));
    const total = exps.reduce((a, b) => a + b, 0);
    probs.forEach((p, i) => expect(p).toBeCloseTo(exps[i] / total, 4));
  });
});
