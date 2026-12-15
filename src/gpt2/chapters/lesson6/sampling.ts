// Lesson 6.0 — the canonical raffle. Pure helpers, no React.
import { CANONICAL } from "../../data";

export const TOKENS = CANONICAL.tokens;
export const LOGITS = CANONICAL.logits;

/** Seed-7 uniform stream (np.random.default_rng(7).random(12), rounded to 6 dp). */
export const SEED_U = [
  0.625095, 0.897214, 0.775686, 0.225207, 0.300166, 0.873553, 0.005265, 0.821228, 0.797069, 0.467935, 0.303032,
  0.278426,
] as const;

export const DEFAULTS = { T: 1.0, k: 6, p: 1.0 } as const;

export interface SamplingResult {
  /** Renormalized chances for every ticket (0 for cut tickets). */
  q: number[];
  /** Which tickets survive. */
  keep: boolean[];
  /** Cumulative edges of q, one per token. */
  cum: number[];
  keptCount: number;
  /** Sum of the surviving (pre-renormalization) chance. */
  massBefore: number;
  tokenIdx: number;
  lo: number;
  hi: number;
  isGreedy: boolean;
}

/** Softmax of the canonical logits at temperature T (T > 0). */
export function softmaxT(temp: number): number[] {
  const scaled = LOGITS.map((l) => l / temp);
  const max = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/**
 * Temperature → top-k → top-p → renormalize → walk the cumulative strip with u.
 * T = 0 branches to greedy before any division.
 */
export function computeSampling(temp: number, topK: number, topP: number, u: number): SamplingResult {
  const n = LOGITS.length;
  const order = LOGITS.map((_, i) => i).sort((a, b) => LOGITS[b] - LOGITS[a] || a - b);

  if (temp <= 0) {
    const keep = LOGITS.map((_, i) => i === order[0]);
    const q = LOGITS.map((_, i) => (i === order[0] ? 1 : 0));
    const cum: number[] = [];
    let acc = 0;
    for (let i = 0; i < n; i++) {
      acc += q[i];
      cum.push(acc);
    }
    return { q, keep, cum, keptCount: 1, massBefore: 1, tokenIdx: order[0], lo: 0, hi: 1, isGreedy: true };
  }

  const p1 = softmaxT(temp);
  const keep = p1.map(() => false);
  const k = Math.max(1, Math.min(n, Math.round(topK)));
  for (let r = 0; r < k; r++) keep[order[r]] = true;

  // top-p: keep the smallest rank prefix whose surviving mass reaches p.
  if (topP < 0.999999) {
    let running = 0;
    let crossRank = 0;
    for (let r = 0; r < n; r++) {
      const i = order[r];
      if (!keep[i]) continue;
      running += p1[i];
      crossRank = r;
      if (running >= topP - 1e-9) break;
    }
    for (let r = crossRank + 1; r < n; r++) keep[order[r]] = false;
  }

  const massBefore = p1.reduce((s, v, i) => s + (keep[i] ? v : 0), 0);
  const q = p1.map((v, i) => (keep[i] ? v / massBefore : 0));
  const cum: number[] = [];
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += q[i];
    cum.push(acc);
  }
  const keptCount = keep.filter(Boolean).length;

  // First token whose cumulative q exceeds u; fall back to the last surviving one.
  let tokenIdx = -1;
  for (let i = 0; i < n; i++) {
    if (q[i] > 0 && cum[i] > u) {
      tokenIdx = i;
      break;
    }
  }
  if (tokenIdx < 0) {
    for (let i = n - 1; i >= 0; i--) {
      if (q[i] > 0) {
        tokenIdx = i;
        break;
      }
    }
  }
  const lo = tokenIdx === 0 ? 0 : cum[tokenIdx - 1];
  const hi = cum[tokenIdx];
  return { q, keep, cum, keptCount, massBefore, tokenIdx, lo, hi, isGreedy: false };
}

export const GREEDY_IDX = 0;

/** Short token label without the leading space, e.g. `" mat"` → `mat`. */
export function tokenWord(i: number): string {
  return TOKENS[i].trim();
}

export function fmtU(u: number): string {
  return u.toFixed(4);
}

export function fmtChance(q: number, whole: boolean): string {
  return whole ? `${Math.round(q * 100)}%` : `${(q * 100).toFixed(1)}%`;
}
