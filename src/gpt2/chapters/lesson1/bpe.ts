// Pure byte-level BPE trace for the toy corpus " low / lower / lowest".
// Mirrors the Python snippet in 1.1: count neighbouring pairs in first-seen
// order, pick the busiest (strict >, so ties go to the pair seen first),
// then fuse every non-overlapping copy left-to-right in every word.

export const SPACE = "␣";

export interface CorpusItem {
  text: string;
  count: number;
}

export const CORPUS: CorpusItem[] = [
  { text: " low", count: 3 },
  { text: " lower", count: 2 },
  { text: " lowest", count: 1 },
];

/** 8 base symbols in first-seen order (the ␣ bead first, then letters). */
export const BASE_VOCAB = ["␣", "l", "o", "w", "e", "r", "s", "t"] as const;

export interface Word {
  symbols: string[];
  count: number;
}

export interface PairCount {
  a: string;
  b: string;
  count: number;
  firstCol: number;
  firstPos: number;
  key: string;
}

export interface BpeStep {
  pair: [string, string];
  added: string;
  count: number;
  before: string[][];
  after: string[][];
  /** Pairs before this merge, in first-seen order (never sorted by count). */
  board: PairCount[];
}

export function pairKey(a: string, b: string): string {
  return `${a}\u0000${b}`;
}

export function pairLabel(p: { a: string; b: string }): string {
  return `${p.a} + ${p.b}`;
}

export function symbolsOf(text: string): string[] {
  return Array.from(text, (ch) => (ch === " " ? SPACE : ch));
}

export function countPairs(words: Word[]): PairCount[] {
  const map = new Map<string, PairCount>();
  words.forEach((word, col) => {
    const s = word.symbols;
    for (let i = 0; i + 1 < s.length; i++) {
      const a = s[i];
      const b = s[i + 1];
      const key = pairKey(a, b);
      const existing = map.get(key);
      if (existing) {
        existing.count += word.count;
      } else {
        map.set(key, { a, b, count: word.count, firstCol: col, firstPos: i, key });
      }
    }
  });
  return Array.from(map.values());
}

/** Fuse every non-overlapping copy of pair, left to right. */
export function mergeInSymbols(symbols: string[], pair: [string, string]): string[] {
  const [a, b] = pair;
  const out: string[] = [];
  let i = 0;
  while (i < symbols.length) {
    if (i + 1 < symbols.length && symbols[i] === a && symbols[i + 1] === b) {
      out.push(symbols[i] + symbols[i + 1]);
      i += 2;
    } else {
      out.push(symbols[i]);
      i += 1;
    }
  }
  return out;
}

export function trainBpe(corpus: CorpusItem[], maxMerges: number): BpeStep[] {
  let words: Word[] = corpus.map((c) => ({ symbols: symbolsOf(c.text), count: c.count }));
  const steps: BpeStep[] = [];
  for (let m = 0; m < maxMerges; m++) {
    const board = countPairs(words);
    if (board.length === 0) break;
    let winner = board[0];
    for (const p of board) {
      // Strict > keeps the first-seen pair on a tie (the tie? leftmost wins rule).
      if (p.count > winner.count) winner = p;
    }
    const before = words.map((w) => w.symbols);
    const pair: [string, string] = [winner.a, winner.b];
    const merged: Word[] = words.map((w) => ({
      ...w,
      symbols: mergeInSymbols(w.symbols, pair),
    }));
    steps.push({
      pair,
      added: winner.a + winner.b,
      count: winner.count,
      before,
      after: merged.map((w) => w.symbols),
      board,
    });
    words = merged;
  }
  return steps;
}

export const N_MERGES = 7;
export const STEPS: BpeStep[] = trainBpe(CORPUS, N_MERGES);
export const INITIAL_COLUMNS: string[][] = STEPS[0].before;
export const FINAL_COLUMNS: string[][] = STEPS[STEPS.length - 1].after;
export const FINAL_VOCAB: string[] = [...BASE_VOCAB, ...STEPS.map((s) => s.added)];

/** Bytes and tokens in the toy corpus: 31 bytes → 6 tokens. */
export const CORPUS_BYTES = CORPUS.reduce((n, c) => n + c.count * c.text.length, 0);
export const CORPUS_TOKENS = CORPUS.reduce((n, c) => n + c.count, 0);

/** Columns after `done` merges (0…7). */
export function columnsAt(done: number): string[][] {
  if (done <= 0) return INITIAL_COLUMNS;
  return STEPS[Math.min(done, STEPS.length) - 1].after;
}

/** Tally board before the next merge (first-seen order), empty when done. */
export function boardAt(done: number): PairCount[] {
  return done < STEPS.length ? STEPS[done].board : [];
}
