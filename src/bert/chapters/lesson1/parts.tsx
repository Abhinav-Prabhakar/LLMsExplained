import { BERT_BASE, TINY, fmt } from "../../data";

/* ------------------------------------------------------------------ */
/* 1.1 — greedy WordPiece rounds, specials, sentence-bracket check     */
/* ------------------------------------------------------------------ */

export type WordStep = {
  candidates: [string, string, string];
  correct: string;
  nudges: Record<string, string>;
};

export type WordRound = {
  word: string;
  steps: WordStep[];
  pieces: string[];
  ids: number[];
};

export const ROUNDS: WordRound[] = [
  {
    word: "unplayable",
    steps: [
      {
        candidates: ["un", "unp", "play"],
        correct: "un",
        nudges: {
          unp: "unp is not one of the 30,522 pieces. Start with a real piece.",
          play: "play is a real piece, but the cut takes the longest match from the left: un.",
        },
      },
      {
        candidates: ["##play", "##pl", "##playable"],
        correct: "##play",
        nudges: {
          "##pl": "Too short — the longer ##play is in the vocabulary and fits.",
          "##playable": "Not in the vocabulary. The longest real continuation is ##play.",
        },
      },
      {
        candidates: ["##able", "##a", "##abl"],
        correct: "##able",
        nudges: {
          "##a": "##a is real (id 2050), but greedy keeps the longest piece: ##able.",
          "##abl": "##abl is not in the vocabulary. Take ##able.",
        },
      },
    ],
    pieces: ["un", "##play", "##able"],
    ids: [4895, 13068, 3085],
  },
  {
    word: "tokenization",
    steps: [
      {
        candidates: ["token", "toke", "##token"],
        correct: "token",
        nudges: {
          toke: "toke is not a piece. The longest real prefix is token.",
          "##token": "Continuation pieces carry the ## notch and can't start a word. Start with token.",
        },
      },
      {
        candidates: ["##ization", "##iza", "##ing"],
        correct: "##ization",
        nudges: {
          "##iza": "##iza exists (id 21335), but greedy keeps ##ization.",
          "##ing": "##ing exists (id 2075), but it doesn't finish tokenization. Take ##ization.",
        },
      },
    ],
    pieces: ["token", "##ization"],
    ids: [19204, 3989],
  },
];

export const SPECIALS = [
  { token: "[PAD]", id: 0 },
  { token: "[UNK]", id: 100 },
  { token: "[CLS]", id: 101 },
  { token: "[SEP]", id: 102 },
  { token: "[MASK]", id: 103 },
] as const;

export type Gap = "none" | "CLS" | "SEP";

export type GapCheckResult = { ok: true } | { ok: false; gap: 0 | 1 | 2 | 3; text: string };

export const GAP_PREFIXES = [
  "gap before the",
  "gap between cat and sat",
  "gap between sat and it",
  "gap after slept",
] as const;

export const GAP_CAPTIONS = ["before the", "cat | sat", "sat | it", "after slept"] as const;

export function gapLabel(gap: Gap): string {
  return gap === "none" ? "empty" : gap === "CLS" ? "[CLS]" : "[SEP]";
}

export function nextGap(gap: Gap): Gap {
  return gap === "none" ? "CLS" : gap === "CLS" ? "SEP" : "none";
}

export function evaluateBrackets(gaps: Gap[]): GapCheckResult {
  if (gaps[0] !== "CLS") {
    return {
      ok: false,
      gap: 0,
      text: "Start with [CLS]: BERT needs one token at the front to hold the whole-sentence summary.",
    };
  }
  if (gaps[1] !== "none") {
    return { ok: false, gap: 1, text: "Specials go around sentences, never inside one." };
  }
  if (gaps[2] !== "SEP") {
    return {
      ok: false,
      gap: 2,
      text:
        gaps[2] === "none"
          ? "Sentence B needs a [SEP] between it and sentence A."
          : "[CLS] only opens the row; [SEP] marks the boundary between A and B.",
    };
  }
  if (gaps[3] !== "SEP") {
    return { ok: false, gap: 3, text: "Close the row with a [SEP] after sentence B." };
  }
  return { ok: true };
}

/* ------------------------------------------------------------------ */
/* 1.2 — packed pair strip, padding frames, segment-slot check         */
/* ------------------------------------------------------------------ */

export type Mode = "single" | "pair";

export type Frame = {
  slot: number;
  token: string;
  id: number;
  segment: 0 | 1;
  stamp: "A" | "B" | "pad";
  position: number;
  mask: 0 | 1;
};

const PAIR_REAL: Frame[] = [
  { slot: 0, token: "[CLS]", id: 101, segment: 0, stamp: "A", position: 0, mask: 1 },
  { slot: 1, token: "the", id: 1996, segment: 0, stamp: "A", position: 1, mask: 1 },
  { slot: 2, token: "cat", id: 4937, segment: 0, stamp: "A", position: 2, mask: 1 },
  { slot: 3, token: "[SEP]", id: 102, segment: 0, stamp: "A", position: 3, mask: 1 },
  { slot: 4, token: "it", id: 2009, segment: 1, stamp: "B", position: 4, mask: 1 },
  { slot: 5, token: "slept", id: 7771, segment: 1, stamp: "B", position: 5, mask: 1 },
  { slot: 6, token: "[SEP]", id: 102, segment: 1, stamp: "B", position: 6, mask: 1 },
];

const SINGLE_REAL: Frame[] = [
  { slot: 0, token: "[CLS]", id: 101, segment: 0, stamp: "A", position: 0, mask: 1 },
  { slot: 1, token: "the", id: 1996, segment: 0, stamp: "A", position: 1, mask: 1 },
  { slot: 2, token: "cat", id: 4937, segment: 0, stamp: "A", position: 2, mask: 1 },
  { slot: 3, token: "[SEP]", id: 102, segment: 0, stamp: "A", position: 3, mask: 1 },
];

export function padFrame(slot: number): Frame {
  return { slot, token: "[PAD]", id: 0, segment: 0, stamp: "pad", position: slot, mask: 0 };
}

export function framesFor(mode: Mode, pad: boolean): Frame[] {
  const real = mode === "pair" ? PAIR_REAL : SINGLE_REAL;
  const frames = real.map((f) => ({ ...f }));
  if (pad) {
    for (let slot = real.length; slot < 12; slot++) frames.push(padFrame(slot));
  }
  return frames;
}

export const CHECK_FRAMES: Frame[] = PAIR_REAL;

export function readoutSeg(f: Frame): string {
  return f.stamp === "A" ? "0 (A)" : f.stamp === "B" ? "1 (B)" : "0";
}

export function readoutLine(f: Frame): string {
  const seg = f.stamp === "A" ? "segment 0 (A)" : f.stamp === "B" ? "segment 1 (B)" : "segment 0";
  return `${f.token} · id ${f.id} · ${seg} · position ${f.position} · mask ${f.mask}`;
}

export type SegmentCheckResult =
  | { kind: "correct" }
  | { kind: "nudge"; text: string; slot: number };

export const SEGMENT_CORRECT =
  "Yes — segment 1 covers B and its closing [SEP]: slots 4, 5, 6.";
export const SEGMENT_REVEAL = "Segments: 0 0 0 0 1 1 1 for [CLS] the cat [SEP] it slept [SEP].";

export function evaluateSegmentCheck(picked: number[]): SegmentCheckResult {
  const has = (slot: number) => picked.includes(slot);
  if (has(3)) {
    return {
      kind: "nudge",
      slot: 3,
      text: "The first [SEP] closes sentence A and still carries segment 0. Everything after it is B.",
    };
  }
  for (const slot of [0, 1, 2]) {
    if (has(slot)) {
      return {
        kind: "nudge",
        slot,
        text: "Sentence A keeps segment 0 — [CLS], the, cat and its [SEP].",
      };
    }
  }
  for (const slot of [4, 5, 6]) {
    if (!has(slot)) {
      return {
        kind: "nudge",
        slot,
        text: "Slots after the first [SEP] belong to sentence B: stamp 1.",
      };
    }
  }
  return { kind: "correct" };
}

/* ------------------------------------------------------------------ */
/* 1.3 — Tiny BERT / BERT-base cutaway scales and pretraining check    */
/* ------------------------------------------------------------------ */

export type ScaleKey = "tiny" | "base";
export type PartId = "embeddings" | "layers" | "pooler" | "mlm" | "nsp";
export type PresetId = "tiny" | "backbone" | "pooler" | "base";

export const PART_IDS: PartId[] = ["embeddings", "layers", "pooler", "mlm", "nsp"];

export interface ScaleInfo {
  key: ScaleKey;
  label: "Tiny" | "BERT-base";
  title: "Tiny BERT" | "BERT-base";
  layers: number;
  perLayer: number;
  backbone: number;
  withPooler: number;
  total: number;
  values: Record<PartId, number>;
}

export const SCALES: Record<ScaleKey, ScaleInfo> = {
  tiny: {
    key: "tiny",
    label: "Tiny",
    title: "Tiny BERT",
    layers: TINY.layers,
    perLayer: TINY.layer,
    backbone: TINY.backbone,
    withPooler: TINY.withPooler,
    total: TINY.params,
    values: {
      embeddings: TINY.embeddings,
      layers: TINY.layers * TINY.layer,
      pooler: TINY.pooler,
      mlm: TINY.mlmExtra,
      nsp: TINY.nsp,
    },
  },
  base: {
    key: "base",
    label: "BERT-base",
    title: "BERT-base",
    layers: BERT_BASE.layers,
    perLayer: BERT_BASE.layer,
    backbone: BERT_BASE.backbone,
    withPooler: BERT_BASE.withPooler,
    total: BERT_BASE.params,
    values: {
      embeddings: BERT_BASE.embeddings,
      layers: BERT_BASE.layers * BERT_BASE.layer,
      pooler: BERT_BASE.pooler,
      mlm: BERT_BASE.mlmExtra,
      nsp: BERT_BASE.nsp,
    },
  },
};

export function partLabel(scale: ScaleKey, id: PartId): string {
  switch (id) {
    case "embeddings":
      return "Embeddings";
    case "layers":
      return `Encoder layers × ${SCALES[scale].layers}`;
    case "pooler":
      return "Pooler";
    case "mlm":
      return "MLM head";
    case "nsp":
      return "NSP head";
  }
}

export function partValue(scale: ScaleKey, id: PartId): number {
  return SCALES[scale].values[id];
}

export function formulaFor(scale: ScaleKey, id: PartId): { heading: string; formula: string } {
  const s = SCALES[scale];
  const heading = partLabel(scale, id);
  if (id === "layers") {
    return { heading, formula: `${s.layers} × ${fmt(s.perLayer)} = ${fmt(s.values.layers)}` };
  }
  return { heading, formula: fmt(s.values[id]) };
}

export interface PresetInfo {
  id: PresetId;
  label: string;
  scale: ScaleKey;
  parts: PartId[];
}

export const PRESETS: PresetInfo[] = [
  { id: "tiny", label: "Tiny", scale: "tiny", parts: [...PART_IDS] },
  { id: "backbone", label: "Backbone", scale: "tiny", parts: ["embeddings", "layers"] },
  { id: "pooler", label: "+ pooler", scale: "tiny", parts: ["embeddings", "layers", "pooler"] },
  { id: "base", label: "BERT-base", scale: "base", parts: [...PART_IDS] },
];

export function samePartSet(a: PartId[], b: PartId[]): boolean {
  return a.length === b.length && PART_IDS.every((id) => a.includes(id) === b.includes(id));
}

export function matchesPreset(scale: ScaleKey, onParts: PartId[]): PresetId | null {
  const hit = PRESETS.find((p) => p.scale === scale && samePartSet(p.parts, onParts));
  return hit ? hit.id : null;
}

export type CheckOption = { id: PartId; label: string };

export const CHECK_OPTIONS: CheckOption[] = [
  { id: "mlm", label: "MLM head" },
  { id: "nsp", label: "NSP head" },
  { id: "pooler", label: "Pooler" },
  { id: "layers", label: "Encoder layers" },
];

export type PretrainingCheckResult =
  | { kind: "correct" }
  | { kind: "nudge"; text: string; target: PartId | null };

export const PRETRAINING_CORRECT =
  "Yes — MLM and NSP are pretraining heads. Fine-tuning swaps in a task head; the backbone and pooler stay.";
export const PRETRAINING_REVEAL = `Pretraining-only heads: MLM (extra ${fmt(TINY.mlmExtra)} on Tiny) and NSP (${fmt(TINY.nsp)}). Keep backbone ${fmt(TINY.backbone)} + pooler ${fmt(TINY.pooler)} = ${fmt(TINY.withPooler)} when fine-tuning.`;

export function evaluatePretrainingCheck(picked: PartId[]): PretrainingCheckResult {
  const has = (id: PartId) => picked.includes(id);
  const onlyHeads = has("mlm") && has("nsp") && picked.length === 2;
  if (onlyHeads) return { kind: "correct" };
  if (has("pooler")) {
    return {
      kind: "nudge",
      target: "pooler",
      text: "The pooler stays: fine-tuned [CLS] classifiers read its pooled row.",
    };
  }
  if (has("layers")) {
    return {
      kind: "nudge",
      target: "layers",
      text: "The encoder trunk stays in every fine-tuned copy.",
    };
  }
  if (has("mlm")) {
    return {
      kind: "nudge",
      target: "nsp",
      text: "One more: the NSP head is also dropped at fine-tuning time.",
    };
  }
  if (has("nsp")) {
    return {
      kind: "nudge",
      target: "mlm",
      text: "One more: the MLM decoder is replaced by a task head.",
    };
  }
  return {
    kind: "nudge",
    target: null,
    text: "Pick two: the two heads that sit on top only for pretraining.",
  };
}
