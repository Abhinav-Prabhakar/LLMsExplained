// 3.7 Build it helpers — chase assembly, exact jam messages, run ledger.
import { X0 } from "./data";

export const CANONICAL_TYPES = ["LN", "Attend", "+", "LN", "MLP", "+"] as const;
export type StationType = (typeof CANONICAL_TYPES)[number];
export type TileId = "mlp" | "plus-a" | "ln-a" | "ln-b" | "plus-b" | "attend";

export interface Tile {
  id: TileId;
  type: StationType;
  label: string;
  ariaLabel: string;
}

export const TILES: Record<TileId, Tile> = {
  mlp: { id: "mlp", type: "MLP", label: "MLP", ariaLabel: "MLP station block" },
  "plus-a": { id: "plus-a", type: "+", label: "+", ariaLabel: "+ station block, first" },
  "ln-a": { id: "ln-a", type: "LN", label: "LN", ariaLabel: "LN station block, first" },
  "ln-b": { id: "ln-b", type: "LN", label: "LN", ariaLabel: "LN station block, second" },
  "plus-b": { id: "plus-b", type: "+", label: "+", ariaLabel: "+ station block, second" },
  attend: { id: "attend", type: "Attend", label: "Attend", ariaLabel: "Attend station block" },
};

export const TRAY_START: TileId[] = ["mlp", "plus-a", "ln-a", "ln-b", "plus-b", "attend"];

export interface Jam {
  index: number; // 0-based slot
  kind: "empty" | "mismatch";
  placedType?: StationType;
}

export function findJam(slots: (TileId | null)[]): Jam | null {
  for (let i = 0; i < CANONICAL_TYPES.length; i += 1) {
    const id = slots[i];
    if (!id) return { index: i, kind: "empty" };
    const type = TILES[id].type;
    if (type !== CANONICAL_TYPES[i]) return { index: i, kind: "mismatch", placedType: type };
  }
  return null;
}

/** Exact nudge per slot (0-based) and wrongly placed station type. */
export const JAM_MESSAGES: Record<number, Partial<Record<StationType, string>>> = {
  0: {
    Attend: "The bar jammed at slot 1: LN must wash a copy before attention reads it.",
    MLP: "Top shelf first: LN, then attention. The MLP waits below.",
    "+": "Nothing to add yet. An edit has to exist before the ribbon joins it.",
  },
  1: {
    LN: "One wash is enough before attention. The next LN belongs to the MLP.",
    MLP: "Attention gathers first; the MLP sits on the bottom shelf.",
    "+": "Addition comes after the edit. Where is attention?",
  },
  2: {
    LN: "LN washes a copy; it never adds. The attention edit needs its plus here.",
    Attend: "One read per shelf. Slot 3 is where the attention edit joins the page.",
    MLP: "The MLP needs a washed copy of its own first. Add the attention edit here.",
  },
  3: {
    "+": "Two adds in a row add nothing new. The MLP needs a washed copy first.",
    Attend: "Attention already ran. Slot 4 washes a copy for the MLP.",
    MLP: "The MLP reads a washed copy. LN comes before it.",
  },
  4: {
    LN: "The wash already happened in slot 4. Next comes the MLP.",
    "+": "No MLP edit exists yet — nothing to add. Think before you add.",
    Attend: "Attention lives on the top shelf. Slot 5 is the MLP.",
  },
  5: {
    LN: "The page leaves unwashed. LN reads a copy; it never closes the block.",
    Attend: "Both shelves have run. Slot 6 adds the MLP edit to the page.",
    MLP: "The MLP already ran in slot 5. Slot 6 adds its edit to the page.",
  },
};

export function jamMessage(jam: Jam): string {
  if (jam.kind === "empty") return `Slot ${jam.index + 1} is empty. Fill all six slots first.`;
  const msg = JAM_MESSAGES[jam.index]?.[jam.placedType as StationType];
  return msg ?? `Slot ${jam.index + 1} is not ready yet.`;
}

export const LOCKED_MESSAGE = "Chase is locked. Use Reassemble to try again.";
export const SUCCESS_STATUS = "Block proofed. Same 8 numbers out as in, two edits added.";

export const BUILD_INITIAL_STATUS =
  "Tap a station block, then tap a slot. Card in is at the top; card out is at the bottom.";

export const E1 = [1, 0, 0, -1, 0, 1, -1, 1];
export const E2 = [0, -1, 1, 1, 0, 0, 1, -1];
export const X1 = [2, 2, 3, 4, 6, 9, 8, 15];
export const X2 = [2, 1, 4, 5, 6, 9, 9, 14];

export const LN_X0 = [-1.25, -1, -0.75, -0.25, 0, 0.5, 0.75, 2];
export const LN_X1 = [-0.99, -0.99, -0.75, -0.51, -0.03, 0.69, 0.45, 2.13];

export interface LedgerRow {
  slot: number;
  type: StationType;
  label: string;
  note: string;
  copyLine?: string;
  edit?: number[];
  page: number[];
  pageLabel: string;
}

const rowText = (xs: readonly number[]) =>
  xs.map((x) => (x < 0 ? `\u2212${Math.abs(x)}` : String(x))).join(" ");
const signedEdit = (xs: number[]) =>
  xs.map((x) => (x > 0 ? `+${x}` : x < 0 ? `\u2212${Math.abs(x)}` : "0")).join(" ");

export const RUN_LEDGER: LedgerRow[] = [
  {
    slot: 1,
    type: "LN",
    label: "LN",
    note: "washed copy",
    copyLine: `washed copy: ${rowText(LN_X0)}`,
    page: [...X0],
    pageLabel: rowText(X0),
  },
  {
    slot: 2,
    type: "Attend",
    label: "Attend",
    note: "reads left only · 2 heads of 4",
    edit: E1,
    copyLine: `edit slip: ${signedEdit(E1)}`,
    page: [...X0],
    pageLabel: rowText(X0),
  },
  {
    slot: 3,
    type: "+",
    label: "+",
    note: "edit added",
    copyLine: `edit slip: ${signedEdit(E1)}`,
    page: [...X1],
    pageLabel: rowText(X1),
  },
  {
    slot: 4,
    type: "LN",
    label: "LN",
    note: "washed copy",
    copyLine: `washed copy: ${rowText(LN_X1)}`,
    page: [...X1],
    pageLabel: rowText(X1),
  },
  {
    slot: 5,
    type: "MLP",
    label: "MLP",
    note: "8 → 32 → 8 · soft gate (GELU)",
    edit: E2,
    copyLine: `edit slip: ${signedEdit(E2)}`,
    page: [...X1],
    pageLabel: rowText(X1),
  },
  {
    slot: 6,
    type: "+",
    label: "+",
    note: "edit added",
    copyLine: `edit slip: ${signedEdit(E2)}`,
    page: [...X2],
    pageLabel: rowText(X2),
  },
];

export const RUN_FOOTER = `out: ${rowText(X2)} · same shape`;

export interface BuildCheckOption {
  slot: number;
  type: StationType;
  label: string;
  ariaLabel: string;
}

export const BUILD_CHECK_OPTIONS: BuildCheckOption[] = CANONICAL_TYPES.map((type, i) => ({
  slot: i + 1,
  type,
  label: type,
  ariaLabel: `Station ${i + 1}, ${type}`,
}));

export const BUILD_CHECK_REVEAL =
  "Only attention gathers across cards. LN, the two adds, and the MLP each work on one card's own numbers.";

export function buildCheckNudge(type: StationType): string | null {
  if (type === "MLP") return "The MLP is the private brain: one card at a time.";
  if (type === "LN") return "LN washes one card's own numbers before a shelf.";
  if (type === "+") return "The add joins two same-shaped rows for one card; it never reads a neighbour.";
  return null;
}
