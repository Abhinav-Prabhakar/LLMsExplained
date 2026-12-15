// 3.3 Multiple heads helpers — disjoint slices, stitched notes, learned mix.
import { CARD_WORDS } from "./data";

export const TOY_ROW = [0.2, -0.4, 0.9, 0.1, -0.3, 0.5, 0.1, 0.8];

export function splitRow<T>(row: T[], parts: number): T[][] {
  const size = Math.ceil(row.length / parts);
  const out: T[][] = [];
  for (let i = 0; i < row.length; i += size) out.push(row.slice(i, i + size));
  return out;
}

export function stitch<T>(notes: T[][]): T[] {
  return notes.flat();
}

export const SLICES: [number[], number[]] = [splitRow(TOY_ROW, 2)[0], splitRow(TOY_ROW, 2)[1]];
export const STITCHED = stitch(SLICES);
export const STITCH_COUNT = 7;

export type ReaderId = "A" | "B";
export type Stage = "one" | "split" | "stitched";

/** Arcs are [source, reader] 1-based card positions: reader reads source. */
export const DESK_ARCS: Record<ReaderId, [number, number][]> = {
  A: [
    [2, 3],
    [3, 5],
  ],
  B: [
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
  ],
};

export type HabitId = "self" | "prev" | "doer" | "first";
export type PatternId = "P1" | "P2" | "P3" | "P4";

export const HABITS: Record<HabitId, { id: HabitId; label: string }> = {
  self: { id: "self", label: "Each card to itself" },
  prev: { id: "prev", label: "Previous card" },
  doer: { id: "doer", label: "Doer and action" },
  first: { id: "first", label: "The first card" },
};

/** Visual order of habit tags on the cloth strip (shuffled). */
export const HABIT_ORDER: HabitId[] = ["prev", "first", "self", "doer"];

export const PATTERNS: Record<
  PatternId,
  { id: PatternId; habit: HabitId; arcs: [number, number][]; label: string }
> = {
  P1: {
    id: "P1",
    habit: "self",
    arcs: [
      [1, 1],
      [2, 2],
      [3, 3],
      [4, 4],
      [5, 5],
    ],
    label: "each card loops to itself",
  },
  P2: {
    id: "P2",
    habit: "prev",
    arcs: [
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 5],
    ],
    label: "each card reads the one before it",
  },
  P3: {
    id: "P3",
    habit: "doer",
    arcs: [
      [2, 3],
      [3, 5],
    ],
    label: "binder to glued, glued to spine",
  },
  P4: {
    id: "P4",
    habit: "first",
    arcs: [
      [1, 2],
      [1, 3],
      [1, 4],
      [1, 5],
    ],
    label: "every later card reads The",
  },
};

export const PATTERN_ORDER: PatternId[] = ["P1", "P2", "P3", "P4"];

export const PATTERN_NUDGES: Record<PatternId, string> = {
  P1: "Look where each arc ends: right back on the same card.",
  P2: "These arcs only reach one card back. Try the simpler habit.",
  P3: "Follow the chain from 'binder' through 'glued' to 'spine'.",
  P4: "Every thread runs to card 1, 'The'.",
};

export function patternAriaLabel(id: PatternId): string {
  const p = PATTERNS[id];
  const parts = p.arcs.map(([s, r]) => `${CARD_WORDS[s - 1]} to ${CARD_WORDS[r - 1]}`);
  return `Slip ${id}: ${parts.join(", ")}`;
}
