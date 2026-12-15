// 3.6 Stack helpers — 13 verified station rows (entry + after blocks 1..12).

export const STATION_ROWS: number[][] = [
  [1, 2, 3, 5, 6, 8, 9, 14],
  [2, 1, 4, 5, 6, 9, 9, 14],
  [3, 2, 3, 4, 6, 10, 10, 13],
  [2, 3, 4, 4, 6, 10, 9, 14],
  [3, 2, 4, 5, 5, 11, 9, 14],
  [4, 3, 3, 6, 5, 10, 9, 14],
  [3, 4, 4, 5, 6, 11, 8, 14],
  [4, 3, 5, 5, 5, 11, 9, 14],
  [3, 4, 4, 6, 6, 10, 10, 14],
  [4, 3, 5, 5, 6, 11, 9, 13],
  [5, 4, 4, 6, 5, 11, 10, 12],
  [4, 5, 5, 7, 5, 11, 9, 13],
  [5, 4, 5, 6, 6, 11, 10, 12],
];

export const STATION_NOTES: Record<number, { line1: string; line2?: string }> = {
  0: { line1: "the card as it enters" },
  1: { line1: "two edits added; shape unchanged" },
  2: { line1: "same 8 slots, new edits on the ribbon" },
  3: { line1: "same 8 slots, new edits on the ribbon" },
  4: { line1: "same 8 slots, new edits on the ribbon" },
  5: { line1: "same 8 slots, new edits on the ribbon" },
  6: { line1: "same 8 slots, new edits on the ribbon" },
  7: { line1: "same 8 slots, new edits on the ribbon" },
  8: { line1: "same 8 slots, new edits on the ribbon" },
  9: { line1: "same 8 slots, new edits on the ribbon" },
  10: { line1: "same 8 slots, new edits on the ribbon" },
  11: { line1: "same 8 slots, new edits on the ribbon" },
  12: { line1: "final LN washes a copy for the readout", line2: "row still 8 numbers" },
};

export function proofNote(k: number): { line1: string; line2?: string } {
  return STATION_NOTES[k] ?? STATION_NOTES[2];
}

export function beforeRow(k: number): number[] {
  return k === 0 ? STATION_ROWS[0] : STATION_ROWS[k - 1];
}

export function afterRow(k: number): number[] {
  return STATION_ROWS[k];
}

export const INITIAL_STATUS =
  "Entry row: 1, 2, 3, 5, 6, 8, 9, 14. Slide the loupe along the twelve blocks.";

export const STATION_ANNOUNCEMENTS: Record<number, string> = {
  0: "Entry row: the card before any block.",
  1: "After block 1: same 8 numbers, two edits added.",
  2: "After block 2: the same 8 slots keep drifting.",
  3: "After block 3: same 8 slots, shape unchanged.",
  4: "After block 4: same 8 slots, shape unchanged.",
  5: "After block 5: same 8 slots, shape unchanged.",
  6: "After block 6: same 8 slots, shape unchanged.",
  7: "After block 7: same 8 slots, shape unchanged.",
  8: "After block 8: same 8 slots, shape unchanged.",
  9: "After block 9: same 8 slots, shape unchanged.",
  10: "After block 10: same 8 slots, shape unchanged.",
  11: "After block 11: same 8 slots, shape unchanged.",
  12: "After block 12: still 8 numbers. A final LN now reads a washed copy for the readout.",
};

export function valuetextFor(k: number): string {
  return k === 0 ? "entry, before block 1" : `after block ${k}`;
}
