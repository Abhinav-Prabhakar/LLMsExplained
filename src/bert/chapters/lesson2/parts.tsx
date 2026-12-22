/** Shared pins and small doodles for Lesson 2 (Three stamps). */

export interface SlotRow {
  token: string;
  id: number;
  seg: 0 | 1;
}

/** 2.0 pinned UI fixture: seven slots, real bert-base-uncased ids and segments. */
export const SLOTS: SlotRow[] = [
  { token: "[CLS]", id: 101, seg: 0 },
  { token: "the", id: 1996, seg: 0 },
  { token: "cat", id: 4937, seg: 0 },
  { token: "[SEP]", id: 102, seg: 0 },
  { token: "it", id: 2009, seg: 1 },
  { token: "slept", id: 7771, seg: 1 },
  { token: "[SEP]", id: 102, seg: 1 },
];

export const E_ROWS: number[][] = [
  [2, -1, 0, 2, 2, -1, -1, 2],
  [0, 1, -1, 1, 0, 0, 2, -2],
  [2, 1, 0, -2, -2, 1, 2, -2],
  [0, -2, 2, 0, 1, 2, 1, 1],
  [0, -2, -1, 2, -2, 0, 1, -2],
  [-2, 1, 1, -2, 2, 1, 1, -1],
  [0, -2, 2, 0, 1, 2, 1, 1],
];

export const P_ROWS: number[][] = [
  [-2, 2, 0, 2, 1, 0, -1, 2],
  [2, 1, 0, 0, -2, 0, 2, -2],
  [-2, -1, 2, -2, 0, -1, -1, 0],
  [1, -1, -2, -2, 0, 0, -2, 1],
  [0, -1, 1, -2, 0, -2, 1, -1],
  [2, -2, -2, 0, -2, 1, -2, 0],
  [-1, 2, 2, 0, 0, 2, 2, 0],
];

export const S_ROWS: number[][] = [
  [-1, -1, 0, 0, 1, 2, -1, -2],
  [-2, 0, -2, 2, 0, 0, 0, -1],
];

export const SUMS: number[][] = [
  [-1, 0, 0, 4, 4, 1, -3, 2],
  [1, 1, -1, 1, -1, 2, 3, -6],
  [-1, -1, 2, -4, -1, 2, 0, -4],
  [0, -4, 0, -2, 2, 4, -2, 0],
  [-2, -3, -2, 2, -2, -2, 2, -4],
  [-2, -1, -3, 0, 0, 2, -1, -2],
  [-3, 0, 2, 2, 1, 4, 3, 0],
];

export const CHECK_NUDGES = {
  token: "E[2009] is right for it. Check the segment stamp against the slot's place in the pair.",
  position: "Slot 4 is it's position, so P[4] is right.",
} as const;

/** 2.1 pinned chart traces (12 illustrative sublayer adds). */
export const PRE_STD: number[] = [
  1.077, 1.381, 1.76, 2.162, 2.577, 2.999, 3.427, 3.86, 4.296, 4.736, 5.179, 5.625,
];

export const POST_STD: number[] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

/** Drawn mint tick used by every check's correct state (never a glyph in copy). */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 24 24"
      className={`b2-tick ${className}`.trim()}
    >
      <path
        d="M3.5 13.2 9.2 18.6 20.5 5.4"
        fill="none"
        stroke="#2f6b45"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M5.2 14.8 9.4 17.4"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="3.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Grey pencil squiggle shown beside the pressed option after a miss. */
export function Squiggle({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 34 14"
      className={`b2-squiggle ${className}`.trim()}
    >
      <path
        d="M2 8 C 6 2, 9 12, 13 7 S 20 2, 24 8 S 30 11, 32 6"
        fill="none"
        stroke="#6e675e"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}
