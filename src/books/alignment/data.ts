// Shared canonical strings and small pure helpers for Book 06 (Alignment & Chat).
// Every chapter reuses these exact strings so the running basil example never drifts.

export const PROMPT = "My basil keeps wilting on the windowsill. What should I change?";
export const RAW =
  "…I water it every day and it still droops. Any ideas? I'm in a north-facing flat…";
export const REPLY_A = "Basil needs care. Water it and give it some sun.";
export const REPLY_M =
  "Give it more sun and let the soil dry out between waterings.";
export const REPLY_B =
  "Check three things: light, drainage, and watering. Give it six to eight hours of sun, a pot with a drainage hole, and water when the top of the soil feels dry.";
export const REPLY_B_PINCH = `${REPLY_B} Pinch the top leaves to keep it bushy.`;
export const REPLY_B_PLUS = `${REPLY_B_PINCH} If it stays limp after a week, check the roots.`;
export const REPLY_HYPE =
  "Basil is the king of herbs! Drop three ice cubes in the pot each night and whisper 'grow' — guaranteed never to wilt!!";
export const REPLY_OVER =
  "Basil is the king of herbs! Give it six to eight hours of sun and water when the soil feels dry — it will reward you like royalty!";

export function wordsOf(text: string): string[] {
  return text.trim().split(/\s+/);
}

export function wordCount(text: string): number {
  return wordsOf(text).length;
}

/** Numerically stable softmax, used by 6.1's next-token odds. */
export function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/** Expected score of a policy: sum p_i * score_i. */
export function expectedScore(p: number[], scores: number[]): number {
  return p.reduce((acc, pi, i) => acc + pi * scores[i], 0);
}

/** KL(p || q) in nats; zero-probability terms contribute nothing. */
export function klDivergence(p: number[], q: number[]): number {
  return p.reduce((acc, pi, i) => {
    if (pi <= 0 || q[i] <= 0) return acc;
    return acc + pi * Math.log(pi / q[i]);
  }, 0);
}

/** Head-to-head wins of a vs b across graders' rankings (best first). */
export function pairwise(a: string, b: string, rankings: string[][]): [number, number] {
  let aw = 0;
  let bw = 0;
  for (const r of rankings) {
    if (r.indexOf(a) < r.indexOf(b)) aw += 1;
    else bw += 1;
  }
  return [aw, bw];
}

/** Total head-to-head wins per candidate across every pair. */
export function headToHeadWins(candidates: string[], rankings: string[][]): Record<string, number> {
  const wins: Record<string, number> = {};
  for (const c of candidates) wins[c] = 0;
  for (let i = 0; i < candidates.length; i += 1) {
    for (let j = i + 1; j < candidates.length; j += 1) {
      const [x, y] = pairwise(candidates[i], candidates[j], rankings);
      wins[candidates[i]] += x;
      wins[candidates[j]] += y;
    }
  }
  return wins;
}
