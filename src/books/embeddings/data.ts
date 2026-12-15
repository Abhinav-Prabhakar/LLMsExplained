// Book 02 — Tokens & Embeddings · shared toy counter data.
// Everything here is a small, hand-built dataset for the paper scenes and is
// internally consistent across chapters 2.0–2.7. It is NOT GPT-2 output.
// The only real-model facts are the GPT-2 small figures under REAL.

export const SP = "␣";

/* ------------------------------------------------------------------ */
/* Canonical order & shelf (2.0–2.2, 2.7)                              */
/* ------------------------------------------------------------------ */

export const TAPE = "the␣unbelievable␣bread";
export const TAPE_LEN = TAPE.length; // 22
export const TAPE_LETTERS = 20;
export const TAPE_WORDS = 3;

export const CANONICAL_GAPS = [3, 6, 12, 16];
export const CANONICAL_SLIPS = ["the", "␣un", "believ", "able", "␣bread"];
export const WHOLE_WORD_GAPS = [3, 16];
export const WHOLE_WORD_SLIPS = ["the", "␣unbelievable", "␣bread"];
export const INCREMENT_GAPS = [3, 12];
export const LETTER_SLIPS = 20;

export const RACK = [
  "the",
  "␣un",
  "believ",
  "able",
  "␣bread",
  "bread",
  "␣giant",
  "ing",
  "␣toast",
  "␣hammer",
];

export const VOCAB_SIZE = 42;
export const VOCAB_MAX = 41;

/** The 15 listed shelf cards; unlisted slots hold words never shown on the tape. */
const LISTED_SHELF: Array<[number, string]> = [
  [1, "a"],
  [3, "able"],
  [5, "␣un"],
  [6, "␣giant"],
  [8, "believ"],
  [10, "ing"],
  [12, "␣bread"],
  [14, "␣bites"],
  [17, "␣man"],
  [19, "␣hammer"],
  [21, "dog"],
  [23, "␣bank"],
  [27, "␣toast"],
  [37, "bread"],
  [41, "the"],
];

const HIDDEN_PIECES = [
  "␣river",
  "␣floods",
  "␣savings",
  "␣lends",
  "␣cat",
  "␣kitten",
  "␣puppy",
  "␣flour",
  "␣nail",
  "␣brick",
  "␣butter",
  "␣saw",
  "␣jam",
  "␣plank",
  "␣pony",
  "␣milk",
  "␣egg",
  "␣pan",
  "␣cup",
  "␣bowl",
  "␣spoon",
  "␣plate",
  "␣oven",
  "␣shelf",
  "␣shop",
  "␣warm",
  "␣sweet",
];

export interface ShelfEntry {
  id: number;
  piece: string;
}

export const SHELF: ShelfEntry[] = (() => {
  const map = new Map<number, string>(LISTED_SHELF);
  let h = 0;
  for (let id = 0; id < VOCAB_SIZE; id++) {
    if (!map.has(id)) {
      map.set(id, HIDDEN_PIECES[h] ?? `␣slip${id}`);
      h++;
    }
  }
  return Array.from({ length: VOCAB_SIZE }, (_, id) => ({ id, piece: map.get(id) ?? SP }));
})();

export const SHELF_SET = new Set(SHELF.map((e) => e.piece));

export const ID_OF: Record<string, number> = Object.fromEntries(
  SHELF.map((e) => [e.piece, e.id])
);

export function idOf(piece: string): number {
  return ID_OF[piece] ?? -1;
}

/** The 10 visible ledger rows in 2.2, sorted by ID. */
export const LEDGER: ShelfEntry[] = [
  { id: 1, piece: "a" },
  { id: 3, piece: "able" },
  { id: 5, piece: "␣un" },
  { id: 6, piece: "␣giant" },
  { id: 8, piece: "believ" },
  { id: 12, piece: "␣bread" },
  { id: 19, piece: "␣hammer" },
  { id: 23, piece: "␣bank" },
  { id: 27, piece: "␣toast" },
  { id: 41, piece: "the" },
];

/** Real GPT-2 small facts — the only real-model numbers in Book 02. */
export const REAL = {
  vocab: 50257,
  idMax: 50256,
  width: 768,
  rowNumbers: 50257 * 768, // 38,597,376
  positions: 1024,
  posMax: 1023,
  posNumbers: 1024 * 768, // 786,432
  blocks: 12,
};

/* ------------------------------------------------------------------ */
/* Toy rows (8 numbers each, index 1–8)                                */
/* ------------------------------------------------------------------ */

export const ROWS: Record<string, number[]> = {
  "␣bread": [0.7, 0.6, 0.2, -0.3, 0.5, 0.1, -0.4, 0.3],
  "␣toast": [0.6, 0.7, 0.3, -0.2, 0.4, 0.2, -0.3, 0.4],
  "␣hammer": [-0.6, -0.5, 0.1, 0.7, -0.4, 0.5, 0.2, -0.6],
  dog: [0.5, 0.1, -0.2, 0.4, 0.0, -0.1, 0.3, 0.2],
  "␣man": [0.2, 0.5, 0.1, 0.1, 0.4, 0.2, -0.1, 0.3],
  "␣bites": [0.1, 0.3, 0.6, 0.2, -0.2, 0.3, 0.1, 0.0],
  "␣bank": [0.1, 0.0, -0.2, 0.2, 0.3, -0.1, 0.0, 0.2],
  the: [0.3, -0.1, 0.4, 0.2, 0.0, 0.3, -0.2, 0.1],
  "␣river": [0.6, 0.4, 0.2, -0.2, 0.0, 0.6, -0.2, 0.2],
  "␣floods": [0.4, 0.6, 0.0, -0.4, 0.2, 0.4, -0.2, 0.0],
  "␣savings": [-0.4, 0.6, -0.2, 0.6, 0.0, -0.4, 0.4, -0.2],
  "␣lends": [-0.6, 0.4, -0.2, 0.4, 0.2, -0.6, 0.2, 0.0],
};

export const TOY_WORDS = ["␣bread", "␣toast", "␣hammer"] as const;

export const POSITION_WORDS = ["dog", "␣bites", "␣man"] as const;
export const DEFAULT_ORDER = ["dog", "␣bites", "␣man"];
export const REVERSE_ORDER = ["␣man", "␣bites", "dog"];

/** Position stamps for clips 1–3 (full 8 numbers). */
export const STAMPS: number[][] = [
  [0.1, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0, 0.1],
  [0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.0, 0.0],
  [0.2, 0.0, 0.1, 0.0, 0.0, 0.1, 0.1, 0.0],
];

/** Neighbour wash (toy 2.6). */
export const WASH_A = [0.5, 0.5, 0.1, -0.3, 0.1, 0.5, -0.2, 0.1];
export const WASH_B = [-0.5, 0.5, -0.2, 0.5, 0.1, -0.5, 0.3, -0.1];

export type SayValue = 0 | 25 | 50 | 75 | 100;
export const SAY_VALUES: SayValue[] = [0, 25, 50, 75, 100];

/** Precomputed literal coat tables (banker's-rounded once, never recomputed at runtime). */
export const SHELF_BANK = [0.1, 0.0, -0.2, 0.2, 0.3, -0.1, 0.0, 0.2];

export const COATS: Record<"A" | "B", Record<SayValue, number[]>> = {
  A: {
    0: [0.10, 0.0, -0.20, 0.20, 0.30, -0.10, 0.0, 0.20],
    25: [0.23, 0.12, -0.18, 0.12, 0.33, 0.02, -0.05, 0.23],
    50: [0.35, 0.25, -0.15, 0.05, 0.35, 0.15, -0.10, 0.25],
    75: [0.47, 0.38, -0.12, -0.02, 0.38, 0.28, -0.15, 0.28],
    100: [0.60, 0.50, -0.10, -0.10, 0.40, 0.40, -0.20, 0.30],
  },
  B: {
    0: [0.10, 0.0, -0.20, 0.20, 0.30, -0.10, 0.0, 0.20],
    25: [-0.02, 0.12, -0.25, 0.33, 0.33, -0.23, 0.07, 0.18],
    50: [-0.15, 0.25, -0.30, 0.45, 0.35, -0.35, 0.15, 0.15],
    75: [-0.28, 0.38, -0.35, 0.57, 0.38, -0.47, 0.22, 0.12],
    100: [-0.40, 0.50, -0.40, 0.70, 0.40, -0.60, 0.30, 0.10],
  },
};

export const GAPS: Record<SayValue, string> = {
  0: "0.00",
  25: "0.95",
  50: "1.90",
  75: "2.85",
  100: "3.80",
};

export const TICKETS = {
  A: {
    cells: ["a", "␣river", "␣bank", "␣floods"],
    coatLabel: "water-side coat",
    stripLabel: "river-bank coat",
    company: "company: river, floods",
    sentence: "a river bank floods",
    feedback: "Ticket A: a river bank floods. Its ␣bank wears the water-side coat.",
  },
  B: {
    cells: ["a", "␣savings", "␣bank", "␣lends"],
    coatLabel: "money-side coat",
    stripLabel: "bank-loan coat",
    company: "company: savings, lends",
    sentence: "a savings bank lends",
    feedback: "Ticket B: a savings bank lends. Its ␣bank wears the money-side coat.",
  },
} as const;

export const LEVER_NOTES: Record<SayValue, string> = {
  0: "0%: both banks wear the plain shelf row. One row, two senses — no way to tell them apart.",
  25: "25%: the coats start to part.",
  50: "50%: half the mix.",
  75: "75%: nearly full coats.",
  100: "100%: full mix",
};

export const ZERO_HALF_NOTE =
  "flip the ticket: same coat, because neighbours have no say at 0%.";

/* ------------------------------------------------------------------ */
/* Meaning map (2.4)                                                   */
/* ------------------------------------------------------------------ */

export type Huddle = "pets" | "bakery" | "tools";
export type LooseWord = "puppy" | "butter" | "saw";

export interface MapWord {
  word: string;
  x: number;
  y: number;
  huddle: Huddle;
  pinned: boolean;
}

export const HUDDLE_NAMES: Record<Huddle, string> = {
  pets: "pets",
  bakery: "bakery",
  tools: "tools",
};

export const MAP_PINS: MapWord[] = [
  { word: "cat", x: -0.7, y: 0.35, huddle: "pets", pinned: true },
  { word: "kitten", x: -0.48, y: 0.55, huddle: "pets", pinned: true },
  { word: "dog", x: -0.35, y: 0.2, huddle: "pets", pinned: true },
  { word: "bread", x: 0.7, y: 0.6, huddle: "bakery", pinned: true },
  { word: "toast", x: 0.6, y: 0.7, huddle: "bakery", pinned: true },
  { word: "flour", x: 0.82, y: 0.46, huddle: "bakery", pinned: true },
  { word: "hammer", x: -0.6, y: -0.5, huddle: "tools", pinned: true },
  { word: "nail", x: -0.72, y: -0.38, huddle: "tools", pinned: true },
  { word: "brick", x: -0.5, y: -0.68, huddle: "tools", pinned: true },
];

export interface LoosePin {
  word: LooseWord;
  x: number;
  y: number;
  huddle: Huddle;
  neighbours: [string, string];
  company: string;
  friends: string;
  nearNudge: Record<Huddle, string>;
  okLine: string;
  generalNudge: string;
  ghostStart: { x: number; y: number };
}

export const LOOSE: Record<LooseWord, LoosePin> = {
  puppy: {
    word: "puppy",
    x: -0.13,
    y: 0.4,
    huddle: "pets",
    neighbours: ["dog", "kitten"],
    company: "keeps company: dog, kitten",
    friends: "dog, kitten",
    nearNudge: {
      tools: "A puppy by the hammers? Try nearer dog.",
      bakery: "A puppy by the bread? Pets sit upper-left — try nearer dog.",
      pets: "",
    },
    okLine: "puppy keeps company with dog and kitten.",
    generalNudge: "puppy isn't used like that. Try nearer its friends: dog, kitten.",
    ghostStart: { x: -0.13, y: 0.12 },
  },
  butter: {
    word: "butter",
    x: 0.84,
    y: 0.7,
    huddle: "bakery",
    neighbours: ["bread", "toast"],
    company: "keeps company: bread, toast",
    friends: "bread, toast",
    nearNudge: {
      pets: "Butter among the pets? Try nearer bread and toast.",
      tools: "Butter among the tools? Bakery sits upper-right — try nearer bread and toast.",
      bakery: "",
    },
    okLine: "butter joins bread and toast.",
    generalNudge: "butter isn't used like that. Try nearer its friends: bread, toast.",
    ghostStart: { x: 0.6, y: 0.52 },
  },
  saw: {
    word: "saw",
    x: -0.82,
    y: -0.64,
    huddle: "tools",
    neighbours: ["hammer", "nail"],
    company: "keeps company: hammer, nail",
    friends: "hammer, nail",
    nearNudge: {
      bakery: "A saw beside the bread? Tools sit lower-left — try nearer hammer.",
      pets: "A saw among the pets? Tools sit lower-left — try nearer hammer.",
      tools: "",
    },
    okLine: "saw joins hammer and nail.",
    generalNudge: "saw isn't used like that. Try nearer its friends: hammer, nail.",
    ghostStart: { x: -0.62, y: -0.46 },
  },
};

export const LOOSE_ORDER: LooseWord[] = ["puppy", "butter", "saw"];

export const ARROW_OFFSET = { dx: 0.22, dy: 0.2 };
export const DROP_RADIUS = 0.3;
export const ARROW_SNAP_RADIUS = 0.18;
export const TIP_MATCH = 0.03;
export const KEY_STEP = 0.05;

/** Projection box (aspect-correct) for the wall map. */
export const PROJ = { x0: -0.95, x1: 1.0, y0: -0.85, y1: 0.9, pad: 28 };

export function project(x: number, y: number, w: number, h: number, pad = PROJ.pad) {
  const ww = PROJ.x1 - PROJ.x0;
  const wh = PROJ.y1 - PROJ.y0;
  const scale = Math.min((w - 2 * pad) / ww, (h - 2 * pad) / wh);
  const offX = (w - ww * scale) / 2;
  const offY = (h - wh * scale) / 2;
  return {
    x: offX + (x - PROJ.x0) * scale,
    y: offY + (PROJ.y1 - y) * scale,
    scale,
    offX,
    offY,
  };
}

export function unproject(px: number, py: number, w: number, h: number, pad = PROJ.pad) {
  const p = project(0, 0, w, h, pad);
  return {
    x: (px - p.offX) / p.scale + PROJ.x0,
    y: PROJ.y1 - (py - p.offY) / p.scale,
  };
}

export function nearestPinned(x: number, y: number): { word: string; dist: number } {
  let best = { word: MAP_PINS[0].word, dist: Infinity };
  for (const p of MAP_PINS) {
    const d = Math.hypot(p.x - x, p.y - y);
    if (d < best.dist) best = { word: p.word, dist: d };
  }
  return best;
}

export function judgeDrop(
  word: LooseWord,
  x: number,
  y: number,
  placed: Record<LooseWord, boolean>
): { ok: boolean; nudge: string; feedback: string } {
  const info = LOOSE[word];
  const dOwn = Math.hypot(x - info.x, y - info.y);
  if (dOwn <= DROP_RADIUS) {
    const allDone = LOOSE_ORDER.every((w) => w === word || placed[w]);
    const feedback = info.okLine;
    const live = allDone
      ? `${feedback} All pins placed. Now drag the twin arrow's tail onto a word.`
      : feedback;
    return { ok: true, nudge: "", feedback: live };
  }
  // Is the drop closer to another huddle than to its own target?
  let nearestOther: { word: string; dist: number; huddle: Huddle } | null = null;
  for (const p of MAP_PINS) {
    if (p.huddle === info.huddle) continue;
    const d = Math.hypot(p.x - x, p.y - y);
    if (!nearestOther || d < nearestOther.dist) {
      nearestOther = { word: p.word, dist: d, huddle: p.huddle };
    }
  }
  if (nearestOther && nearestOther.dist < dOwn) {
    const nudge = info.nearNudge[nearestOther.huddle];
    return { ok: false, nudge: nudge || info.generalNudge, feedback: nudge || info.generalNudge };
  }
  return { ok: false, nudge: info.generalNudge, feedback: info.generalNudge };
}

export const ALL_PINNED_MAP: MapWord[] = [
  ...MAP_PINS,
  { word: "puppy", x: LOOSE.puppy.x, y: LOOSE.puppy.y, huddle: "pets", pinned: true },
  { word: "butter", x: LOOSE.butter.x, y: LOOSE.butter.y, huddle: "bakery", pinned: true },
  { word: "saw", x: LOOSE.saw.x, y: LOOSE.saw.y, huddle: "tools", pinned: true },
];

export function pointOf(word: string): { x: number; y: number } | null {
  if (word in LOOSE) {
    const l = LOOSE[word as LooseWord];
    return { x: l.x, y: l.y };
  }
  const p = MAP_PINS.find((m) => m.word === word);
  return p ? { x: p.x, y: p.y } : null;
}

export function judgeArrow(tail: string): {
  kind: "original" | "same" | "ghost";
  tip: { x: number; y: number };
  note: string;
  feedback: string;
} {
  const p = pointOf(tail);
  if (!p) {
    return { kind: "ghost", tip: { x: 0, y: 0 }, note: "", feedback: "" };
  }
  const tip = { x: p.x + ARROW_OFFSET.dx, y: p.y + ARROW_OFFSET.dy };
  const landing = ALL_PINNED_MAP.find(
    (m) => Math.hypot(m.x - tip.x, m.y - tip.y) <= TIP_MATCH
  );
  if (landing) {
    if (tail === "cat") {
      return {
        kind: "original",
        tip,
        note: "same step",
        feedback: "That's the arrow we started with. Try dog.",
      };
    }
    return {
      kind: "same",
      tip,
      note: "same step",
      feedback:
        "cat → kitten and dog → puppy point the same way: the same step. Some steps line up like this; plenty don't.",
    };
  }
  const note = `the same step from ${tail} lands on no pin. Try a grown pet.`;
  return { kind: "ghost", tip, note, feedback: note };
}

/** Matching-thread check (2.4). */
export const THREAD_SLIPS = [
  { word: "jam", ring: "A", neighbourhood: "bakery", reveal: "jam sits by bread: sweet things you spread." },
  { word: "plank", ring: "B", neighbourhood: "tools", reveal: "plank sits by hammer: things you build with." },
  { word: "pony", ring: "C", neighbourhood: "pets", reveal: "pony sits by dog: animals people keep." },
] as const;

export const THREAD_RINGS = [
  { id: "A", name: "bakery", around: "bread, toast, flour" },
  { id: "B", name: "tools", around: "hammer, nail, brick" },
  { id: "C", name: "pets", around: "cat, dog, kitten" },
] as const;

/** Loose-pins check (2.3). */
export const CHECK_PINS = [
  { id: "A", x: 0.2, y: -0.5 },
  { id: "B", x: 0.7, y: 0.1 },
  { id: "C", x: 0.3, y: -0.4 },
] as const;

/* ------------------------------------------------------------------ */
/* 2.7 Stations                                                        */
/* ------------------------------------------------------------------ */

export type StationId = "cut" | "tag" | "lookup" | "stamp" | "wash";

export const STATION_ORDER: StationId[] = ["cut", "tag", "lookup", "stamp", "wash"];
export const STATION_SHUFFLED: StationId[] = ["lookup", "tag", "wash", "cut", "stamp"];

export interface Station {
  id: StationId;
  title: string;
  icon: "cut" | "tag" | "lookup" | "stamp" | "wash";
  line: string;
  output: string;
  chip: string;
  feedback: string;
}

export const STATIONS: Record<StationId, Station> = {
  cut: {
    id: "cut",
    title: "Cut",
    icon: "cut",
    line: "tape → 5 slips",
    output: "tokens: the · ␣un · believ · able · ␣bread",
    chip: "→ tokens: the · ␣un · believ · able · ␣bread",
    feedback: "Cut first: 5 tokens, all on the shelf.",
  },
  tag: {
    id: "tag",
    title: "Tag",
    icon: "tag",
    line: "slips → 41 5 8 3 12",
    output: "IDs: 41 · 5 · 8 · 3 · 12",
    chip: "→ IDs: 41 · 5 · 8 · 3 · 12",
    feedback: "Tag: every token gets its shelf address.",
  },
  lookup: {
    id: "lookup",
    title: "Look up",
    icon: "lookup",
    line: "tags → rows of numbers",
    output: "rows: 5 strips of numbers",
    chip: "→ rows: 5 strips of numbers",
    feedback: "Look up: each address pulls a row.",
  },
  stamp: {
    id: "stamp",
    title: "Stamp",
    icon: "stamp",
    line: "rows + clip numbers",
    output: "+ position: 5 sums",
    chip: "→ + position: 5 sums",
    feedback: "Stamp: each row gets its clip number, added on.",
  },
  wash: {
    id: "wash",
    title: "Wash",
    icon: "wash",
    line: "neighbours mixed in",
    output: "contextual: 5 coats, shaped by neighbours",
    chip: "→ contextual: 5 coats, shaped by neighbours",
    feedback: "Front half tied: text, tokens, IDs, rows plus position, contextual vectors.",
  },
};

export const CHAIN_PLAIN =
  "text → tokens → IDs → rows + position → contextual vectors";
export const FINAL_LIVE = `Front half tied: text, tokens, IDs, rows plus position, contextual vectors. Chain: ${CHAIN_PLAIN}.`;

export const START_CHAIN = "text: the␣unbelievable␣bread";

export const NUDGES: Record<StationId, Partial<Record<StationId, string>>> = {
  cut: {
    tag: "Nothing to tag yet. The scissors go first.",
    lookup: "No address to look up yet. Cut the tape into slips first.",
    stamp: "A clip stamp needs a row. Cut the tape first.",
    wash: "No slips to shade yet. Cut the tape first.",
  },
  tag: {
    cut: "That hand is done. What does each slip need next?",
    lookup: "Lookups need addresses. Tag each slip first.",
    stamp: "A clip stamp needs a row, and rows need addresses. Tag first.",
    wash: "Too soon for coats. Tag the slips first.",
  },
  lookup: {
    cut: "Already cut. Each tag points somewhere — follow it.",
    tag: "Already tagged. Pull the rows behind the tags.",
    stamp: "Stamping comes after the rows exist. Look up the tags next.",
    wash: "Not yet. First pull each tag's row of numbers.",
  },
  stamp: {
    cut: "That hand is done. Give the five rows their clip numbers.",
    tag: "That hand is done. Give the five rows their clip numbers.",
    lookup: "That hand is done. Give the five rows their clip numbers.",
    wash: "Before neighbours mix in, each slip needs its clip number — otherwise order is lost.",
  },
  wash: {
    cut: "One hand left: mix in the neighbours' rows.",
    tag: "One hand left: mix in the neighbours' rows.",
    lookup: "One hand left: mix in the neighbours' rows.",
    stamp: "Stamps are on. One hand left: mix in the neighbours' rows.",
  },
};

export const KEEP_STAMPS = [
  { id: "tokens", label: "tokens" },
  { id: "positions", label: "positions" },
  { id: "pins", label: "pins" },
] as const;

export type KeepStamp = (typeof KEEP_STAMPS)[number]["id"];
export type BlankId = "one" | "two";

export const BLANK_ANSWER: Record<BlankId, KeepStamp> = {
  one: "tokens",
  two: "positions",
};

export const KEEP_NUDGES: Record<string, string> = {
  "one:positions": "IDs need pieces to number, not positions. What falls out of the scissors?",
  "one:pins": "Pins live on the map. What falls out of the scissors?",
  "two:tokens": "Tokens are counted already. What did the clips add to every row?",
  "two:pins": "Pins live on the map. What did the clips add to every row?",
};

/* ------------------------------------------------------------------ */
/* Pure helpers                                                        */
/* ------------------------------------------------------------------ */

/** Split text at distinct internal gap indices (1-based character bounds). */
export function cutAt(text: string, ticks: Iterable<number>): string[] {
  const gaps = [...new Set(ticks)]
    .filter((g) => Number.isInteger(g) && g > 0 && g < text.length)
    .sort((a, b) => a - b);
  const bounds = [0, ...gaps, text.length];
  const slices: string[] = [];
  for (let i = 0; i < bounds.length - 1; i++) {
    slices.push(text.slice(bounds[i], bounds[i + 1]));
  }
  return slices;
}

export function previewSlices(
  text: string,
  cursor: number,
  ticks: Iterable<number>
): { left: string; next: string; isolatedSpace: boolean } {
  const sorted = [...new Set(ticks)]
    .filter((g) => g > 0 && g < text.length)
    .sort((a, b) => a - b);
  const before = sorted.filter((t) => t < cursor);
  const after = sorted.filter((t) => t > cursor);
  const prev = before.length ? before[before.length - 1] : 0;
  const next = after.length ? after[0] : text.length;
  const left = text.slice(prev, cursor);
  const right = text.slice(cursor, next);
  const all = cutAt(text, sorted);
  return { left, next: right, isolatedSpace: all.some((s) => s === SP) };
}

export function judgeSlips(slips: string[]): {
  ok: boolean;
  offShelf: string[];
  firstOff: string | null;
} {
  const offShelf = slips.filter((s) => !SHELF_SET.has(s));
  return {
    ok: offShelf.length === 0 && slips.length === CANONICAL_SLIPS.length,
    offShelf,
    firstOff: offShelf[0] ?? null,
  };
}

export function rowOf(word: string): number[] {
  return ROWS[word] ?? [0, 0, 0, 0, 0, 0, 0, 0];
}

/** Signed one- or two-decimal format with true minus U+2212; zero has no sign. */
export function fmtSigned(v: number, digits = 1): string {
  const clean = Math.abs(v) < 0.5 * Math.pow(10, -digits) ? 0 : v;
  if (clean === 0) return (0).toFixed(digits);
  const abs = Math.abs(clean).toFixed(digits);
  return `${clean > 0 ? "+" : "−"}${abs}`;
}

export function fmt2(v: number): string {
  return fmtSigned(v, 2);
}

/** Spoken number: "plus 0.7", "minus 0.15", "0.0". */
export function speakVal(v: number, digits = 1): string {
  const clean = Math.abs(v) < 0.5 * Math.pow(10, -digits) ? 0 : v;
  if (clean === 0) return (0).toFixed(digits);
  return `${clean > 0 ? "plus" : "minus"} ${Math.abs(clean).toFixed(digits)}`;
}

/** Replace ␣ with a spoken "space" for live regions and labels. */
export function speak(text: string): string {
  return text
    .replace(/␣([A-Za-z0-9])/g, "space $1")
    .replace(/␣/g, "space")
    .replace(/[ \t]+/g, " ")
    .trim();
}

export function speakRow(vals: number[], digits = 2): string {
  return vals.map((v) => speakVal(v, digits)).join(", ");
}

export function distCells(a: string, b: string, xCell: number, yCell: number): number {
  const ra = rowOf(a);
  const rb = rowOf(b);
  return Math.hypot(ra[xCell - 1] - rb[xCell - 1], ra[yCell - 1] - rb[yCell - 1]);
}

export function addRows(a: number[], b: number[]): number[] {
  return a.map((v, i) => Math.round((v + b[i]) * 1000) / 1000);
}

export function clampDistinct(_axis: "x" | "y", v: number, other: number): number {
  const next = ((Math.round(v) - 1 + 8) % 8) + 1;
  if (next === other) return (next % 8) + 1;
  return next;
}

/** Strip each slip's leading space notch and join with spaces. */
export function sentence(order: string[]): string {
  return order.map((s) => s.replace(/^␣/, "")).join(" ");
}

export function sentenceWithNotches(order: string[]): string {
  return order.map((s, i) => (i === 0 ? s.replace(/^␣/, "") : s)).join(" ");
}
