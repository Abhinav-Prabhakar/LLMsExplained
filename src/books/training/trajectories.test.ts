import { describe, expect, it } from "vitest";
import { BATCH_LR, ERRORS, TRACE_1, TRACE_8 } from "./batches";
import { RACE, RACE_STEPS, clockAngle, clockLr, fmtGovernedLoss } from "./race";
import { TRACES } from "./valley";

describe("4.4 stride traces", () => {
  const expected = {
    tiptoe: {
      w: [0, 0.08, 0.16, 0.24, 0.31, 0.38, 0.46, 0.53, 0.6],
      loss: [8, 7.68, 7.38, 7.09, 6.81, 6.54, 6.28, 6.03, 5.79],
    },
    stroll: {
      w: [0, 1.2, 2.04, 2.63, 3.04, 3.33, 3.53, 3.67, 3.77],
      loss: [8, 3.92, 1.92, 0.94, 0.46, 0.23, 0.11, 0.05, 0.03],
    },
    long: {
      w: [0, 4.8, 3.84, 4.03, 3.99, 4, 4, 4, 4],
      loss: [8, 0.32, 0.01, 0, 0, 0, 0, 0, 0],
    },
    leap: {
      w: [0, 8.4, -0.84, 9.32, -1.86, 10.44, -3.09, 11.79, -4.57],
      loss: [8, 9.68, 11.71, 14.17, 17.15, 20.75, 25.11, 30.38, 36.76],
    },
  } as const;
  (Object.keys(expected) as Array<keyof typeof expected>).forEach((id) => {
    it(`${id} rows match the table`, () => {
      const trace = TRACES[id];
      expect(trace).toHaveLength(9);
      expect(trace.map((s) => s.step)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
      expect(trace.map((s) => Number(s.w.toFixed(2)))).toEqual([...expected[id].w]);
      expect(trace.map((s) => Number(s.loss.toFixed(2)))).toEqual([...expected[id].loss]);
    });
  });
});

describe("4.5 batch traces", () => {
  it("toy errors sum to zero and deck slopes average to the true slope", () => {
    const sum = ERRORS.reduce((a, b) => a + b, 0);
    expect(Math.abs(sum)).toBeLessThan(1e-9);
    expect(BATCH_LR).toBe(0.15);
    const row1 = TRACE_8[1];
    expect(row1.cardSlopes).toHaveLength(8);
    expect(row1.nudge).toBeCloseTo(-4, 9);
    expect(row1.cardSlopes.reduce((a, b) => a + b, 0) / 8).toBeCloseTo(-4, 9);
    expect(TRACE_1[8].nudge).toBeGreaterThan(0);
  });

  it("1-card w and loss match the table", () => {
    expect(TRACE_1.slice(1).map((r) => r.w.toFixed(2))).toEqual([
      "0.99", "1.01", "1.67", "1.69", "2.45", "2.55", "2.93", "2.81",
    ]);
    expect(TRACE_1.slice(1).map((r) => r.loss.toFixed(2))).toEqual([
      "4.53", "4.48", "2.72", "2.68", "1.20", "1.05", "0.57", "0.71",
    ]);
  });

  it("8-card w and loss match the table", () => {
    expect(TRACE_8.slice(1).map((r) => r.w.toFixed(2))).toEqual([
      "0.60", "1.11", "1.54", "1.91", "2.23", "2.49", "2.72", "2.91",
    ]);
    expect(TRACE_8.slice(1).map((r) => r.loss.toFixed(2))).toEqual([
      "5.78", "4.18", "3.02", "2.18", "1.57", "1.14", "0.82", "0.59",
    ]);
  });
});

describe("4.6 momentum race", () => {
  it("plain, ballast and governed losses match the table", () => {
    expect(RACE.plain.loss.map((l) => l.toFixed(2))).toEqual([
      "8.00", "6.77", "5.73", "4.85", "4.11", "3.48", "2.94", "2.49", "2.11", "1.78", "1.51", "1.28", "1.08",
    ]);
    expect(RACE.ballast.loss.map((l) => l.toFixed(2))).toEqual([
      "8.00", "7.22", "5.88", "4.28", "2.70", "1.39", "0.49", "0.06", "0.04", "0.32", "0.77", "1.24", "1.62",
    ]);
    expect(RACE.governed.loss.map(fmtGovernedLoss)).toEqual([
      "8.00", "7.09", "5.45", "3.40", "1.90", "0.92", "0.38", "0.13", "0.03", "0.005", "0.000", "0.001", "0.003",
    ]);
    expect(RACE.plain.loss).toHaveLength(RACE_STEPS + 1);
  });

  it("ballast bottoms out at step 8 and the clock warms up then cools down", () => {
    const min = Math.min(...RACE.ballast.loss);
    expect(RACE.ballast.loss.indexOf(min)).toBe(8);
    expect(min.toFixed(2)).toBe("0.04");
    expect(clockLr(1)).toBeCloseTo(0.2333, 3);
    expect(clockLr(3)).toBeCloseTo(0.7, 6);
    expect(clockLr(9)).toBeCloseTo(0.228, 3);
    expect(clockLr(12)).toBeCloseTo(0.07, 6);
    expect(clockAngle(0)).toBe(0);
    expect(clockAngle(3)).toBe(90);
    expect(clockAngle(12)).toBe(150);
  });
});
