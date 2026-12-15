import { describe, expect, it } from "vitest";
import { N_LOOPS, TRAJECTORY } from "./trajectory";
import { W_TRAINED } from "./toy";

const TABLE = [
  { step: 0, w: "−0.69", mat: 33, moon: 67, loss: "1.10" },
  { step: 1, w: "0.64", mat: 65, moon: 35, loss: "0.42" },
  { step: 2, w: "1.33", mat: 79, moon: 21, loss: "0.23" },
  { step: 3, w: "1.75", mat: 85, moon: 15, loss: "0.16" },
  { step: 4, w: "2.05", mat: 89, moon: 11, loss: "0.12" },
  { step: 5, w: "2.27", mat: 91, moon: 9, loss: "0.10" },
  { step: 6, w: "2.46", mat: 92, moon: 8, loss: "0.08" },
];

describe("4.7 training trajectory", () => {
  it("has 7 rows and rounded values match the blueprint table", () => {
    expect(N_LOOPS).toBe(6);
    expect(TRAJECTORY).toHaveLength(7);
    TABLE.forEach((exp, i) => {
      const r = TRAJECTORY[i];
      expect(r.step).toBe(exp.step);
      expect(r.wText).toBe(exp.w);
      expect(r.lossText).toBe(exp.loss);
      expect(r.pctMat).toBe(exp.mat);
      expect(r.pctMoon).toBe(exp.moon);
      expect(r.pctMat + r.pctMoon).toBe(100);
      expect(r.slope).toBeCloseTo(r.p - 1, 12);
    });
  });

  it("ends at the trained flag and reports the real first/last drops", () => {
    const last = TRAJECTORY[N_LOOPS];
    expect(last.w).toBeCloseTo(W_TRAINED, 3);
    expect(TRAJECTORY[0].loss - TRAJECTORY[1].loss).toBeCloseTo(0.6752, 3);
    expect(TRAJECTORY[5].loss - TRAJECTORY[6].loss).toBeCloseTo(0.016, 3);
    expect((TRAJECTORY[0].loss - TRAJECTORY[1].loss).toFixed(2)).toBe("0.68");
    expect((TRAJECTORY[5].loss - TRAJECTORY[6].loss).toFixed(2)).toBe("0.02");
  });
});
