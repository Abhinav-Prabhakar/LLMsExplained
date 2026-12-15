// Pocket GPT — the shared toy model used across all eight Field Notes Book 07 chapters.
// Every number here is derived from these functions (verified against the blueprint).

export const CLOTH = {
  "01": "#2F5D8C",
  "02": "#4E735F",
  "03": "#A94835",
  "04": "#B4842C",
  "05": "#3F6E72",
  "06": "#8A536F",
  "07": "#35322D",
} as const;

export type BookNo = keyof typeof CLOTH;

export const BOOKS: Record<BookNo, { name: string; cloth: string }> = {
  "01": { name: "Attention", cloth: CLOTH["01"] },
  "02": { name: "Pieces & map", cloth: CLOTH["02"] },
  "03": { name: "Block", cloth: CLOTH["03"] },
  "04": { name: "Training", cloth: CLOTH["04"] },
  "05": { name: "Sampling", cloth: CLOTH["05"] },
  "06": { name: "Alignment", cloth: CLOTH["06"] },
  "07": { name: "Capstone", cloth: CLOTH["07"] },
};

/* ---------- Verified Pocket GPT config & parameter count ---------- */

export const CONFIG = {
  vocab: 96,
  context: 8,
  dModel: 24,
  layers: 2,
  heads: 3,
  headSize: 8,
  mlpHidden: 48,
  pctBytes: 4,
} as const;

export const PARAMS = {
  pieceTable: 96 * 24, // 2,304
  seatTable: 8 * 24, // 192
  lnPerBlock: 2 * (24 + 24), // 96
  qkv: 24 * 72 + 72, // 1,800
  attnOut: 24 * 24 + 24, // 600
  mlpUp: 24 * 48 + 48, // 1,200
  mlpDown: 48 * 24 + 24, // 1,176
  block: 96 + 1800 + 600 + 1200 + 1176, // 4,872
  blocks: 2 * 4872, // 9,744
  finalLn: 24 + 24, // 48
  total: 2304 + 192 + 9744 + 48, // 12,288
} as const;

export const BYTES_F32 = PARAMS.total * CONFIG.pctBytes; // 49,152
export const KIB_F32 = BYTES_F32 / 1024; // 48

export const EXAMPLE = {
  pieces: ["the", "cat", "sat", "on", "the"],
  ids: [12, 27, 41, 33, 12],
} as const;

export const PIECE_CARD: Record<number, string> = {
  1: "a", 3: "about", 5: ".", 6: "?", 7: "!", 8: "and", 12: "the", 18: "do",
  19: "dog", 21: "france", 22: "in", 23: "i", 24: "it", 25: "is", 27: "cat",
  32: "not", 33: "on", 36: "one", 41: "sat", 44: "hat", 45: "hello", 52: "line",
  53: "know", 56: "me", 58: "mat", 61: "rain", 64: "say", 70: "write", 73: "soft",
  75: "that", 77: "tell", 79: "tired", 88: "was", 90: "[user]", 91: "[reply]",
};

export const PRIMER = [
  "the cat sat on the mat .",
  "the dog sat on the mat .",
  "the cat is soft .",
  "the rain is soft .",
  "the dog is tired .",
  "hello .",
  "i do not know that one .",
];

/* ---------- Small math helpers ---------- */

export function softmax(logits: number[]): number[] {
  const m = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function fmtPct(p: number): string {
  if (p > 0 && p < 0.0005) return "<0.1%";
  return `${(p * 100).toFixed(1)}%`;
}

export function fmtPctSpeech(p: number): string {
  if (p > 0 && p < 0.0005) return "under 0.1 percent";
  return `${(p * 100).toFixed(1)} percent`;
}

/* ---------- One-knob training toy (7.2) ---------- */

export const TRAIN_PIECES = ["cat", "dog", "hat", "mat"] as const;
export const TRAIN_BASE = [0, 1.0, 1.2, 1.8] as const; // cat's 0 is replaced by w
export const DECAY = 0.05;
export const LR_KEYS = [0.1, 1.0, 8.0] as const;
export const LR_CAPTIONS: Record<number, string> = {
  0.1: "Ten small steps. Still far from the low spot.",
  1.0: "Down, then level. The low spot is 0.91.",
  8.0: "It jumps past the low spot and flaps across it. Pick a smaller step.",
};
export const LOW_SPOT = { w: 3.2315, loss: 0.9125, ce: 0.3903 };

export function trainLogits(w: number): number[] {
  return [w, TRAIN_BASE[1], TRAIN_BASE[2], TRAIN_BASE[3]];
}

export function trainStats(w: number) {
  const probs = softmax(trainLogits(w));
  const ce = -Math.log(probs[0]);
  const loss = ce + DECAY * w * w;
  const grad = probs[0] - 1 + 0.1 * w;
  const topIndex = probs.indexOf(Math.max(...probs));
  return { probs, ce, loss, grad, topIndex, top: TRAIN_PIECES[topIndex] };
}

export function trainStep(w: number, lr: number) {
  const before = trainStats(w);
  const nextW = w - lr * before.grad;
  const after = trainStats(nextW);
  return { w: nextW, g: before.grad, loss: after.loss, probs: after.probs, stats: after };
}

export function trainTrajectory(lr: number, steps = 10): { ws: number[]; losses: number[] } {
  let w = 0;
  const ws = [w];
  const losses = [trainStats(w).loss];
  for (let i = 0; i < steps; i += 1) {
    w = trainStep(w, lr).w;
    ws.push(w);
    losses.push(trainStats(w).loss);
  }
  return { ws, losses };
}

/* ---------- Odds card + seeded picker (7.1, 7.3) ---------- */

export type OddsRow = [piece: string, logit: number][];

export const ODDS_CARD: Record<string, OddsRow> = {
  the: [["mat", 4.0], ["dog", 2.9], ["hat", 2.2], ["rain", 1.3], ["soft", 0.6]],
  mat: [[".", 4.5], ["and", 2.5], ["is", 1.8], ["the", 1.0], ["it", 0.6]],
  ".": [["the", 4.0], ["hello", 3.0], ["i", 2.4], ["one", 1.2], [".", 0.6]],
  cat: [["sat", 4.2], ["is", 3.0], ["was", 1.8], ["the", 1.0], ["and", 0.5]],
  is: [["soft", 4.4], ["tired", 2.6], ["on", 1.8], ["the", 1.0], ["a", 0.5]],
  soft: [[".", 4.6], ["and", 2.2], ["is", 1.6], ["the", 0.9], ["it", 0.5]],
  sat: [["on", 4.8], ["and", 2.0], ["the", 1.4], ["is", 0.8], ["it", 0.4]],
  on: [["the", 4.8], ["a", 2.2], ["it", 1.4], ["and", 0.9], ["is", 0.5]],
  dog: [["sat", 4.0], ["is", 2.8], ["was", 2.0], ["the", 1.2], ["and", 0.6]],
  rain: [["is", 4.6], ["sat", 2.2], ["was", 1.8], ["the", 0.9], ["and", 0.5]],
  hat: [["is", 4.0], ["sat", 3.0], ["was", 1.6], [".", 1.0], ["and", 0.5]],
  hello: [[".", 4.6], ["hello", 2.2], ["the", 1.6], ["i", 1.0], ["and", 0.5]],
  i: [["do", 4.6], ["was", 2.2], ["is", 1.6], ["the", 0.9], ["a", 0.4]],
  do: [["not", 4.8], ["the", 1.8], ["it", 1.2], ["a", 0.8], ["is", 0.4]],
  not: [["know", 4.8], ["the", 1.8], ["a", 1.2], ["it", 0.8], ["is", 0.4]],
  know: [["that", 4.7], ["the", 1.8], ["a", 1.1], ["it", 0.8], ["is", 0.4]],
  that: [["one", 4.4], ["the", 2.0], ["a", 1.4], ["is", 0.9], ["it", 0.5]],
  one: [[".", 4.8], ["and", 2.0], ["is", 1.2], ["the", 0.8], ["it", 0.4]],
  was: [["soft", 3.8], ["tired", 3.0], ["on", 1.8], ["the", 1.0], ["a", 0.5]],
  tired: [[".", 4.8], ["and", 2.0], ["is", 1.2], ["the", 0.8], ["a", 0.4]],
  and: [["the", 4.2], ["soft", 2.4], ["it", 1.6], ["is", 1.0], ["a", 0.5]],
  a: [["soft", 2.8], ["cat", 2.6], ["dog", 2.4], ["mat", 1.8], ["hat", 1.2]],
  it: [["is", 4.0], ["was", 2.8], ["sat", 2.2], ["the", 1.4], ["and", 0.8]],
};

export const DEFAULT_ROW: OddsRow = [["the", 3.0], ["mat", 2.0], [".", 1.5], ["cat", 1.0], ["soft", 0.5]];
export const OTHER_COUNT = 91;
export const OTHER_LOGIT = -12;
export const START_STRIP = ["the", "cat", "sat", "on", "the"];
export const WINDOW = 8;

export interface RowOdds {
  row: OddsRow;
  probs: number[];
  pOther: number;
}

/** Full 96-way softmax: 5 named candidates + 91 other pieces at logit -12. */
export function rowOdds(last: string, temp: number): RowOdds {
  const row = ODDS_CARD[last] ?? DEFAULT_ROW;
  const scaled = row.map(([, logit]) => logit / temp);
  const other = OTHER_COUNT * Math.exp(OTHER_LOGIT / temp);
  const z = scaled.reduce((sum, x) => sum + Math.exp(x), 0) + other;
  return {
    row,
    probs: scaled.map((x) => Math.exp(x) / z),
    pOther: other / z,
  };
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Walk cumulative exact probabilities; if the other-91 sliver is drawn, draw again. */
export function nextPick(rng: () => number, odds: RowOdds): string {
  const { row, probs, pOther } = odds;
  for (let tries = 0; tries < 64; tries += 1) {
    const u = rng();
    let acc = 0;
    for (let i = 0; i < probs.length; i += 1) {
      acc += probs[i];
      if (u < acc) return row[i][0];
    }
    if (u < acc + pOther) continue; // other-91 sliver: draw again with the next u
    return row[0][0];
  }
  return row[0][0];
}

export const TEMPS = [0.3, 1.0, 1.6] as const;
export const SEEDS = [12, 13, 16] as const;
export const TEMP_LABELS: Record<number, string> = { 0.3: "cool", 1.0: "house", 1.6: "hot" };

export const PRE_FOUND_TRACE = [
  { pull: 1, last: "the", u: 0.288151, pick: "mat" },
  { pull: 2, last: "mat", u: 0.075668, pick: "." },
  { pull: 3, last: ".", u: 0.580161, pick: "the" },
  { pull: 4, last: "the", u: 0.94136, pick: "rain" },
  { pull: 5, last: "rain", u: 0.152772, pick: "is" },
  { pull: 6, last: "is", u: 0.013688, pick: "soft" },
];
