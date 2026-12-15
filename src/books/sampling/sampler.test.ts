import { describe, expect, it } from "vitest";
import {
  BANDS,
  CANDIDATES,
  GEN_TABLE,
  LOGITS,
  RECIPES,
  SAMPLER_RULES,
  SHARES,
  SPOT_BUG,
  SPOT_BUG_LINES,
  STOP,
  TICKETS,
  WORDS,
  bandFor,
  cumulativeShares,
  formatU,
  generateParagraph,
  mulberry32,
  oneDecimal,
  picks,
  randomTicket,
  rolls,
  roundTenths,
  sharesAt,
  softmaxAt,
  trimTopK,
  trimTopP,
  wordFor,
} from "./sampler";

/** Ch5's printed table, recomputed from its blueprint formulas. */
function ch5Row(n: number) {
  const rereadPerTurn = 3 + n;
  const rereadTotal = (n * (n + 7)) / 2;
  const cacheThisTurn = n === 1 ? 4 : 1;
  const cacheTotal = n + 3;
  const ratio = rereadTotal / cacheTotal;
  const tag =
    n === 1
      ? `${rereadTotal} ÷ ${cacheTotal} = 1.0× — same first pass`
      : `${rereadTotal} ÷ ${cacheTotal} = ${oneDecimal(ratio)}× fewer token-visits`;
  return {
    rereadPerTurn,
    rereadTotal,
    cacheThisTurn,
    cacheTotal,
    rows: n + 3,
    entries: 2 * (n + 3),
    ratioTag: tag,
  };
}

describe("Shared canon — Maybe Fan at T = 1.0", () => {
  it("matches the six candidate rows, shares, bands, and 1000-ticket die", () => {
    expect(WORDS).toEqual(["drifted", "rocked", "turned", "sank", "sped", "sang"]);
    expect(LOGITS).toEqual([2.0, 1.6, 1.3, 0.9, 0.3, -0.5]);
    expect(SHARES).toEqual([36.2, 24.2, 18.0, 12.0, 6.6, 3.0]);
    expect(BANDS).toEqual([0.0, 0.362, 0.604, 0.784, 0.904, 0.97, 1.0]);
    expect(TICKETS).toEqual([362, 242, 180, 120, 66, 30]);
    expect(TICKETS.reduce((a, b) => a + b, 0)).toBe(1000);
    expect(TICKETS.map((t) => t / 10)).toEqual([...SHARES]);
    expect(CANDIDATES.map((c) => c.share)).toEqual([...SHARES]);
    expect(CANDIDATES[0].band).toEqual([0.0, 0.362]);
    expect(CANDIDATES[5].band).toEqual([0.97, 1.0]);
  });

  it("derives T = 1 shares with roundTenths and matches raw softmax", () => {
    const raw = softmaxAt(LOGITS, 1);
    expect(raw.map((p) => (p * 100).toFixed(2))).toEqual([
      "36.17",
      "24.25",
      "17.96",
      "12.04",
      "6.61",
      "2.97",
    ]);
    expect(sharesAt(1)).toEqual([...SHARES]);
    expect(sharesAt(1).reduce((a, b) => a + b, 0)).toBe(100);
    expect(cumulativeShares(1)).toEqual([36.2, 60.4, 78.4, 90.4, 97.0, 100.0]);
  });

  it("rounds tenths by largest remainder so every fan sums to exactly 100.0%", () => {
    for (let i = 0; i <= 18; i++) {
      const T = Math.round((0.2 + i * 0.1) * 10) / 10;
      const tenths = sharesAt(T).reduce((sum, v) => sum + Math.round(v * 10), 0);
      expect(tenths, `T=${T}`).toBe(1000);
    }
  });

  it("maps band boundaries exactly as printed", () => {
    expect(bandFor(0)).toBe(0);
    expect(bandFor(0.361)).toBe(0);
    expect(bandFor(0.362)).toBe(1);
    expect(bandFor(0.604)).toBe(2);
    expect(bandFor(0.784)).toBe(3);
    expect(bandFor(0.904)).toBe(4);
    expect(bandFor(0.97)).toBe(5);
    expect(bandFor(0.999)).toBe(5);
    expect(wordFor(0.417)).toBe("rocked");
    expect(wordFor(0.783)).toBe("turned");
    expect(wordFor(0.981)).toBe("sang");
    // Boundary checks from the blueprint.
    expect(wordFor(0.362)).toBe("rocked");
    expect(wordFor(0.604)).toBe("turned");
    expect(wordFor(0.784)).toBe("sank");
    expect(wordFor(0.904)).toBe("sped");
    expect(wordFor(0.97)).toBe("sang");
  });

  it("100-trip check numbers: 36.2 expected, 64 on the other five", () => {
    expect(Math.round(SHARES[0])).toBe(36);
    expect(Math.round(SHARES.slice(1).reduce((a, b) => a + b, 0))).toBe(64);
    expect(Math.abs(36 - 36) <= 8).toBe(true);
    expect(Math.abs(44 - 36) <= 8).toBe(true);
    expect(Math.abs(45 - 36) <= 8).toBe(false);
    expect(SHARES[5].toFixed(1)).toBe("3.0");
  });
});

describe("5.2 temperature anchor tables", () => {
  it("prints the five anchor rows exactly", () => {
    expect(sharesAt(0.2)).toEqual([85.5, 11.6, 2.6, 0.3, 0, 0]);
    expect(sharesAt(0.3)).toEqual([72.0, 19.0, 7.0, 1.8, 0.2, 0]);
    expect(sharesAt(0.5)).toEqual([54.1, 24.3, 13.4, 6.0, 1.8, 0.4]);
    expect(sharesAt(1.0)).toEqual([36.2, 24.2, 18.0, 12.0, 6.6, 3.0]);
    expect(sharesAt(2.0)).toEqual([26.2, 21.5, 18.5, 15.1, 11.2, 7.5]);
  });

  it("moves the tail monotonically: colder shrinks sang, warmer grows it", () => {
    const temps = [0.2, 0.3, 0.5, 1.0, 2.0];
    const rows = temps.map((T) => sharesAt(T));
    for (let i = 1; i < rows.length; i++) {
      expect(rows[i][5]).toBeGreaterThanOrEqual(rows[i - 1][5]);
      expect(rows[i][0]).toBeLessThanOrEqual(rows[i - 1][0]);
    }
    expect(rows[0][5]).toBe(0);
    expect(rows[4][5]).toBe(7.5);
    expect(rows[4][0]).toBe(26.2);
  });

  it("flap check options and feedback numbers", () => {
    expect(sharesAt(0.5)[5].toFixed(1)).toBe("0.4");
    expect(sharesAt(1.0)[5].toFixed(1)).toBe("3.0");
    expect(sharesAt(2.0)[5].toFixed(1)).toBe("7.5");
    expect(sharesAt(0.5)[0].toFixed(1)).toBe("54.1");
  });
});

describe("5.3 trim bench", () => {
  const raw = softmaxAt(LOGITS, 1);

  it("top-k = 3 keeps three cards and rescales to 46.2 / 30.9 / 22.9", () => {
    const t = trimTopK(raw, 3);
    expect(t.kept).toEqual([0, 1, 2]);
    expect(roundTenths(t.rescaled)).toEqual([46.2, 30.9, 22.9]);
    expect(oneDecimal(t.mass * 100)).toBe("78.4");
  });

  it("top-p = 0.85 keeps four whole cards and rescales to 40.0 / 26.8 / 19.9 / 13.3", () => {
    const t = trimTopP(raw, 0.85);
    expect(t.kept).toEqual([0, 1, 2, 3]);
    expect(roundTenths(t.rescaled)).toEqual([40.0, 26.8, 19.9, 13.3]);
    expect(oneDecimal(t.mass * 100)).toBe("90.4");
  });

  it("top-p threshold behaviour matches the table", () => {
    const count = (p: number) => trimTopP(raw, p).kept.length;
    expect(count(0.1)).toBe(1);
    expect(count(0.5)).toBe(2);
    expect(count(0.75)).toBe(3);
    expect(count(0.8)).toBe(4);
    expect(count(0.85)).toBe(4);
    expect(count(0.9)).toBe(4);
    expect(count(0.95)).toBe(5);
    expect(count(1.0)).toBe(6);
  });

  it("top-k = 1 gives 100.0 and k = 6 keeps all six", () => {
    expect(roundTenths(trimTopK(raw, 1).rescaled)).toEqual([100]);
    expect(trimTopK(raw, 6).kept).toEqual([0, 1, 2, 3, 4, 5]);
    const all = trimTopP(raw, 1.0);
    expect(all.kept).toEqual([0, 1, 2, 3, 4, 5]);
    expect(roundTenths(all.rescaled)).toEqual([36.2, 24.2, 18.0, 12.0, 6.6, 3.0]);
  });

  it("T = 2.0 check keeps five cards and rescales to 28.3 / 23.2 / 20.0 / 16.4 / 12.1", () => {
    const t2 = softmaxAt(LOGITS, 2);
    expect(roundTenths(t2)).toEqual([26.2, 21.5, 18.5, 15.1, 11.2, 7.5]);
    const t = trimTopP(t2, 0.85);
    expect(t.kept).toEqual([0, 1, 2, 3, 4]);
    expect(roundTenths(t.rescaled)).toEqual([28.3, 23.2, 20.0, 16.4, 12.1]);
    expect(oneDecimal(t.mass * 100)).toBe("92.5");
    const firstFour = trimTopP(t2, 0.85);
    expect(firstFour.kept).toHaveLength(5);
    expect(sharesAt(2).slice(0, 4).reduce((a, b) => a + b, 0)).toBeCloseTo(81.3, 10);
  });
});

describe("5.5 cache table and ratios", () => {
  it("matches every printed row n = 1..6", () => {
    expect([1, 2, 3, 4, 5, 6].map((n) => ch5Row(n))).toEqual([
      {
        rereadPerTurn: 4,
        rereadTotal: 4,
        cacheThisTurn: 4,
        cacheTotal: 4,
        rows: 4,
        entries: 8,
        ratioTag: "4 ÷ 4 = 1.0× — same first pass",
      },
      {
        rereadPerTurn: 5,
        rereadTotal: 9,
        cacheThisTurn: 1,
        cacheTotal: 5,
        rows: 5,
        entries: 10,
        ratioTag: "9 ÷ 5 = 1.8× fewer token-visits",
      },
      {
        rereadPerTurn: 6,
        rereadTotal: 15,
        cacheThisTurn: 1,
        cacheTotal: 6,
        rows: 6,
        entries: 12,
        ratioTag: "15 ÷ 6 = 2.5× fewer token-visits",
      },
      {
        rereadPerTurn: 7,
        rereadTotal: 22,
        cacheThisTurn: 1,
        cacheTotal: 7,
        rows: 7,
        entries: 14,
        ratioTag: "22 ÷ 7 = 3.1× fewer token-visits",
      },
      {
        rereadPerTurn: 8,
        rereadTotal: 30,
        cacheThisTurn: 1,
        cacheTotal: 8,
        rows: 8,
        entries: 16,
        ratioTag: "30 ÷ 8 = 3.8× fewer token-visits",
      },
      {
        rereadPerTurn: 9,
        rereadTotal: 39,
        cacheThisTurn: 1,
        cacheTotal: 9,
        rows: 9,
        entries: 18,
        ratioTag: "39 ÷ 9 = 4.3× fewer token-visits",
      },
    ]);
  });

  it("rounds half-up: 30 ÷ 8 = 3.75 → 3.8", () => {
    expect(oneDecimal(30 / 8)).toBe("3.8");
    expect(oneDecimal(22 / 7)).toBe("3.1");
    expect(oneDecimal(15 / 6)).toBe("2.5");
  });

  it("ten-word check answer is 85; cached count is 13; ratio 6.5×", () => {
    const passes = Array.from({ length: 10 }, (_, i) => 4 + i);
    const total = passes.reduce((a, b) => a + b, 0);
    expect(passes).toEqual([4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    expect(total).toBe(85);
    expect(4 + 9).toBe(13);
    expect(oneDecimal(85 / 13)).toBe("6.5");
  });
});

describe("5.6 seeds — mulberry32 vectors and receipts", () => {
  it("matches the verified six-value vectors", () => {
    const vector = (seed: number) => {
      const rng = mulberry32(seed);
      return Array.from({ length: 6 }, () => rng().toFixed(6));
    };
    expect(vector(7)).toEqual([
      "0.011705",
      "0.061958",
      "0.976908",
      "0.699029",
      "0.521445",
      "0.405522",
    ]);
    expect(vector(8)).toEqual([
      "0.156295",
      "0.625192",
      "0.300665",
      "0.695954",
      "0.585009",
      "0.449399",
    ]);
    expect(vector(2)).toEqual([
      "0.734251",
      "0.324998",
      "0.285296",
      "0.537955",
      "0.875288",
      "0.630833",
    ]);
    expect(vector(15)).toEqual([
      "0.237840",
      "0.404125",
      "0.402795",
      "0.446168",
      "0.222750",
      "0.661061",
    ]);
  });

  it("maps seed 7 and seed 8 first four rolls to the printed receipts", () => {
    const r7 = rolls(7);
    expect(r7.map((r) => r.uStr)).toEqual(["0.012", "0.062", "0.977", "0.699"]);
    expect(r7.map((r) => r.word)).toEqual(["drifted", "drifted", "sang", "turned"]);
    expect(formatU(r7[0].u)).toBe("0.012");

    const r8 = rolls(8);
    expect(r8.map((r) => r.uStr)).toEqual(["0.156", "0.625", "0.301", "0.696"]);
    expect(r8.map((r) => r.word)).toEqual(["drifted", "turned", "drifted", "turned"]);

    // Same seed, same four picks; rounding the display does not flip a pick.
    expect(picks(7)).toEqual(picks(7));
    expect(picks(8)).toEqual(picks(8));
    for (const r of [...r7, ...r8]) expect(wordFor(Number(r.u.toFixed(3)))).toBe(r.word);
  });

  it("receipt matching: seed 7 → R2/R3, seed 8 → R1", () => {
    const R1 = picks(8);
    const R2 = picks(7);
    const R3 = picks(7);
    expect(R1).toEqual(["drifted", "turned", "drifted", "turned"]);
    expect(R2).toEqual(["drifted", "drifted", "sang", "turned"]);
    expect(R3).toEqual(R2);
    expect(R1).not.toEqual(R2);
  });

  it("randomTicket stays in [0, 1) at 3-decimal resolution", () => {
    for (let i = 0; i < 50; i++) {
      const u = randomTicket();
      expect(u).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThan(1);
      expect(Math.round(u * 1000) / 1000).toBe(u);
    }
  });
});

describe("5.7 build — GEN_TABLE start row and recipes", () => {
  const startLogits = GEN_TABLE["^"].map(([, logit]) => logit);

  it("prints the start-state probabilities and top-k / temperature variants", () => {
    expect(roundTenths(softmaxAt(startLogits, 1))).toEqual([40.9, 27.4, 16.6, 10.1, 5.0]);
    expect(roundTenths(softmaxAt(startLogits.slice(0, 3), 1))).toEqual([48.1, 32.3, 19.6]);
    expect(roundTenths(softmaxAt(startLogits, 0.3))).toEqual([75.5, 19.9, 3.8, 0.7, 0.1]);
    expect(roundTenths(softmaxAt(startLogits.slice(0, 2), 0.3))).toEqual([79.1, 20.9]);
    expect(roundTenths(softmaxAt(startLogits, 1.8))).toEqual([31.5, 25.2, 19.1, 14.4, 9.8]);
    expect(softmaxAt(startLogits, 1.8).map((v) => v.toFixed(6))).toEqual([
      "0.314654",
      "0.251955",
      "0.190847",
      "0.144560",
      "0.097984",
    ]);
  });

  it("generates the three verified recipe paragraphs exactly", () => {
    expect(RECIPES.map((r) => ({ id: r.id, label: r.label, T: r.T, k: r.k, seed: r.seed }))).toEqual([
      { id: "cold", label: "Cold loop", T: 0.3, k: 2, seed: 3 },
      { id: "room", label: "Room", T: 1.0, k: 5, seed: 2 },
      { id: "warm", label: "Warm tail", T: 1.8, k: 5, seed: 15 },
    ]);
    const [cold, room, warm] = RECIPES.map((r) => generateParagraph(r.seed, r.T, r.k).text);
    expect(cold).toBe("The little paper boat drifted past. It drifted past. It drifted past.");
    expect(room).toBe("The little paper boat turned once. The brave boat rocked gently. It turned once.");
    expect(warm).toBe("The little paper boat drifted silently. The little leaf sang softly. It rocked gently.");
  });

  it("is deterministic per seed + knobs, respects bounds, and never prints an inner period or stop card", () => {
    const a = generateParagraph(2, 1.0, 5);
    const b = generateParagraph(2, 1.0, 5);
    expect(a).toEqual(b);
    expect(a.finalRoll?.word).toBe(".");
    expect(a.finalRoll?.u.toFixed(3)).toBe("0.424");
    expect(a.text.endsWith("It turned once.")).toBe(true);
    expect(a.tokens.length).toBeLessThanOrEqual(18);
    for (const r of RECIPES) {
      const res = generateParagraph(r.seed, r.T, r.k);
      expect(res.tokens.length).toBeLessThanOrEqual(18);
      expect(res.text).not.toContain(" ■stop");
      expect(res.text).not.toContain(" .");
      expect(res.tokens.every((t) => t.word !== STOP)).toBe(true);
    }
    let sawStop = false;
    for (let seed = 0; seed < 100; seed++) {
      for (const [T, k] of [
        [0.3, 2],
        [1.0, 5],
        [1.8, 5],
      ] as const) {
        const res = generateParagraph(seed, T, k);
        expect(res.text.endsWith("."), `seed ${seed} T ${T} k ${k}`).toBe(true);
        expect(res.text).not.toContain("■stop");
        expect(res.text).not.toContain(" .");
        expect(res.tokens.length, `seed ${seed} T ${T} k ${k}`).toBeLessThanOrEqual(18);
        expect(generateParagraph(seed, T, k)).toEqual(res);
        if (res.finalRoll?.word === STOP) sawStop = true;
      }
    }
    expect(sawStop).toBe(true);
  });

  it("records a picked stop card as the final token without printing it", () => {
    const res = generateParagraph(1, 1.0, 5);
    expect(res.text).toBe("The little paper boat rocked gently.");
    expect(res.finalRoll?.word).toBe(STOP);
    expect(res.finalRoll?.from).toBe(".");
    expect(res.finalRoll?.u.toFixed(3)).toBe("0.981");
    expect(res.tokens[res.tokens.length - 1].word).toBe(STOP);
    expect(res.tokens.filter((t) => t.word === STOP)).toHaveLength(1);
    expect(res.tokens.length).toBe(4);
  });

  it("warm-tail path includes leaf → sang at u = 0.939 (band begins at 0.9020)", () => {
    const warm = generateParagraph(15, 1.8, 5);
    const leafPick = warm.tokens.find((t) => t.from === "leaf");
    expect(leafPick).toEqual({ word: "sang", u: 0.9394729444757104, from: "leaf" });
    expect(leafPick?.u.toFixed(3)).toBe("0.939");
    const raw = softmaxAt(GEN_TABLE["^"].map(([, z]) => z), 1.8);
    const beforeSang = raw.slice(0, 4).reduce((sum, v) => sum + v, 0);
    expect(beforeSang).toBeCloseTo(0.902016, 5);
    expect(leafPick!.u).toBeGreaterThan(beforeSang);
  });

  it("start-state probability tables sum to 100.0 in every printed form", () => {
    const startLogits = GEN_TABLE["^"].map(([, logit]) => logit);
    const tables = [
      roundTenths(softmaxAt(startLogits, 1)),
      roundTenths(softmaxAt(startLogits.slice(0, 3), 1)),
      roundTenths(softmaxAt(startLogits, 0.3)),
      roundTenths(softmaxAt(startLogits.slice(0, 2), 0.3)),
      roundTenths(softmaxAt(startLogits, 1.8)),
    ];
    for (const row of tables) {
      expect(Math.round(row.reduce((sum, v) => sum + v, 0) * 10)).toBe(1000);
    }
  });
});

describe("5.7 sampler card and recipe-slip check", () => {
  it("prints the four sampler card rules exactly", () => {
    expect(SAMPLER_RULES.map((rule) => `${rule.label}: ${rule.body}`)).toEqual([
      "Fan: logits soften into shares that add to 100%.",
      "Dial: colder = peakier; warmer = flatter.",
      "Trim: top-k counts cards; top-p buys whole cards to p.",
      "Loop: write, feed back, keep old keys/values, seed the rolls.",
    ]);
  });

  it("marks line 3 as the bug and keeps all feedback copy exact", () => {
    expect(SPOT_BUG.prompt).toBe("Recipe slip — one line is wrong. Tap it.");
    expect(SPOT_BUG_LINES.map((line) => line.text)).toEqual([
      "T = 1.8 — flattens the fan; rare cards get a turn.",
      "top-k 3 — keeps only the three likeliest cards.",
      "Seed 7 — changes the prompt.",
    ]);
    expect(SPOT_BUG.answer).toBe(3);
    expect(SPOT_BUG_LINES.find((line) => line.n === SPOT_BUG.answer)?.text).toBe(
      "Seed 7 — changes the prompt."
    );
    expect(SPOT_BUG.right).toBe(
      "Right. A seed only sets the dice rolls. It never changes the prompt or the odds."
    );
    expect(SPOT_BUG.reveal).toBe("Seed sets the rolls; temperature and top-k shape the odds.");
    expect(SPOT_BUG.correction).toBe("Seed 7 — sets the rolls, not the prompt.");
    expect(`${SPOT_BUG.wrong1.before}${SPOT_BUG.wrong1.code}${SPOT_BUG.wrong1.after}`).toBe(
      "True. A warm dial flattens the fan, giving sang a bigger share."
    );
    expect(SPOT_BUG.wrong1.nudge).toBe("Look for a line about what a seed does.");
    expect(SPOT_BUG.wrong2.text).toBe("True. Top-k counts cards from the top.");
    expect(SPOT_BUG.wrong2.nudge).toBe("Check the seed line.");
    // Line 1's warm-dial claim is supported by the start-state numbers.
    expect(roundTenths(softmaxAt(GEN_TABLE["^"].map(([, z]) => z), 1.8))[4]).toBeGreaterThan(
      roundTenths(softmaxAt(GEN_TABLE["^"].map(([, z]) => z), 1))[4]
    );
  });
});
