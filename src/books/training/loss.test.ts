import { describe, expect, it } from "vitest";
import {
  captionFor,
  doubleOutcome,
  halveOutcome,
  lossFromP,
  moveCaption,
} from "./loss";

describe("4.1 halve/double feedback uses the real capped loss change", () => {
  it("default p = 0.50 → 0.99 reports a 0.68 drop, not 0.69", () => {
    const out = doubleOutcome(0.5);
    expect(out.next).toBe(0.99);
    expect(out.capped).toBe(true);
    expect(out.deltaLoss).toBeCloseTo(0.6831, 4);
    expect(moveCaption("double", out.deltaLoss)).toBe("Doubled: loss fell by 0.68.");
  });

  it("p = 0.60 doubled to the 0.99 cap reports the actual 0.50 drop", () => {
    const out = doubleOutcome(0.6);
    expect(out.next).toBe(0.99);
    expect(out.capped).toBe(true);
    expect(out.deltaLoss).toBeCloseTo(lossFromP(0.6) - lossFromP(0.99), 10);
    expect(out.deltaLoss).toBeCloseTo(0.5008, 4);
    expect(moveCaption("double", out.deltaLoss)).toBe("Doubled: loss fell by 0.50.");
  });

  it("p = 0.99 doubled stays put with zero drop", () => {
    const out = doubleOutcome(0.99);
    expect(out.next).toBe(0.99);
    expect(out.capped).toBe(true);
    expect(out.deltaLoss).toBe(0);
    expect(moveCaption("double", out.deltaLoss)).toBe("Doubled: loss fell by 0.00.");
  });

  it("uncapped doubles keep the exact 0.69 (ln 2) drop", () => {
    for (const p of [0.1, 0.25, 0.4]) {
      const out = doubleOutcome(p);
      expect(out.capped).toBe(false);
      expect(out.deltaLoss).toBeCloseTo(Math.LN2, 10);
      expect(moveCaption("double", out.deltaLoss)).toBe("Doubled: loss fell by 0.69.");
    }
  });

  it("halving reports the real rise including the 1% clamp", () => {
    const half = halveOutcome(0.5);
    expect(half.next).toBe(0.25);
    expect(moveCaption("halve", half.deltaLoss)).toBe("Halved: loss rose by 0.69.");

    const deep = halveOutcome(0.015625);
    expect(deep.next).toBe(0.01);
    expect(deep.capped).toBe(true);
    expect(deep.deltaLoss).toBeCloseTo(lossFromP(0.01) - lossFromP(0.015625), 10);
    expect(moveCaption("halve", deep.deltaLoss)).toBe("Halved: loss rose by 0.45.");
  });

  it("dynamic captions carry the actual delta for mid-range values", () => {
    expect(captionFor(0.8, "double", doubleOutcome(0.4).deltaLoss)).toBe("Doubled: loss fell by 0.69.");
    expect(captionFor(0.3, "halve", halveOutcome(0.6).deltaLoss)).toBe("Halved: loss rose by 0.69.");
    expect(captionFor(0.5, "double", doubleOutcome(0.25).deltaLoss)).toBe(
      "One slip: ln 2 ≈ 0.69 — a coin flip's price."
    );
    expect(captionFor(0.99, "double", doubleOutcome(0.5).deltaLoss)).toBe(
      "Barely a corner of a slip. A 95% guess costs about 0.05."
    );
  });
});
