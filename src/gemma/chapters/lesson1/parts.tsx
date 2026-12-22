import type { ReactNode } from "react";
import type { PathSpec } from "../../../lib/rough";
import { CANONICAL, GEMMA2_2B, TINY, fmt, softmax } from "../../data";

/* ---------- Small shared marks ---------- */

export function RoughG({ paths }: { paths: PathSpec[] }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill={p.fill}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </>
  );
}

export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`gm1-tick ${className}`.trim()}
      viewBox="0 0 26 18"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M3 10 C 6 9, 8.5 12.5, 11 15 C 14 9, 18 4, 24 2"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Renders ▁ (U+2581) in pen-blue inside any string. */
export function MonoMark({ text }: { text: string }) {
  const parts = text.split(/(▁)/);
  return (
    <>
      {parts.map((part, i) =>
        part === "▁" ? (
          <span key={i} className="gm1-mark">
            {"\u2581"}
          </span>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </>
  );
}

/**
 * Renders blueprint copy whose `backtick` spans become inline code.
 * Code spans that begin with a space keep it visible via .gm1-sp.
 */
export function Rich({ text }: { text: string }): ReactNode {
  const parts = text.split("`");
  return (
    <>
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          <code key={i} className={`py-inline${part.startsWith(" ") ? " gm1-sp" : ""}`}>
            {part}
          </code>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </>
  );
}

/* ======================================================================
   1.0 — One guess: toy word-swap re-weight
   ====================================================================== */

export type TileId = "a" | "kiln" | "cooled" | "molten";

export interface TileDef {
  id: TileId;
  face: string;
  sub: string;
  announce: string;
  delta: readonly number[];
  slip: string;
  state: string;
}

export const TILES: TileDef[] = [
  {
    id: "a",
    face: "the → a",
    sub: "opening the",
    announce: "opening the → a",
    delta: [-0.8, 1.1, 0.6, 0.0, 0.1, -0.2],
    slip: "Δ [-0.8, 1.1, 0.6, 0.0, 0.1, -0.2]",
    state: "on strip",
  },
  {
    id: "kiln",
    face: "glassblower → kiln",
    sub: "swap word 2",
    announce: "glassblower → kiln",
    delta: [-1.6, 0.4, 1.2, 0.0, -0.2, 0.6],
    slip: "Δ [-1.6, 0.4, 1.2, 0.0, -0.2, 0.6]",
    state: "on strip",
  },
  {
    id: "cooled",
    face: "shaped → cooled",
    sub: "swap word 3",
    announce: "shaped → cooled",
    delta: [-1.2, 0.2, 0.4, 1.9, 0.5, -0.3],
    slip: "Δ [-1.2, 0.2, 0.4, 1.9, 0.5, -0.3]",
    state: "on strip",
  },
  {
    id: "molten",
    face: "+ molten",
    sub: "clip-on ending",
    announce: "clip-on ending molten",
    delta: [-1.2, 2.2, 0.8, -0.2, 0.0, 1.4],
    slip: "Δ [-1.2, 2.2, 0.8, -0.2, 0.0, 1.4]",
    state: "clipped on",
  },
];

export function tileById(id: TileId): TileDef {
  return TILES.find((t) => t.id === id) ?? TILES[0];
}

export function boardLogits(active: ReadonlySet<TileId>): number[] {
  return CANONICAL.logits.map((base, i) => {
    let sum = base;
    for (const id of active) sum += tileById(id).delta[i];
    return sum;
  });
}

export function boardProbs(active: ReadonlySet<TileId>): number[] {
  return softmax(boardLogits(active));
}

export function topIndex(probs: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return best;
}

export function fmtLogit(v: number): string {
  return (Math.round(v * 10) / 10).toFixed(1);
}

export function logitSlip(z: readonly number[]): string {
  return `logits [${z.map(fmtLogit).join(", ")}]`;
}

export const NUDGE_NOT_YET =
  "Not this board yet: clip on ` molten` and switch the other word tiles off, then tap the top lens.";

export const NUDGES: Record<number, string> = {
  0: "` lens` led at base, but ` molten` pulls it below ` bowl`.",
  2: "` vase` rises, yet ` bowl` pulls ahead once ` molten` is on.",
  3: "` molten` pulls ` pane` down; another lens leads.",
  4: "` bead` stays near the bottom with ` molten` on.",
  5: "` flame` gains a little, not the top spot.",
};

export const REVEAL_10 =
  "` bowl` takes top odds at 0.783, up from 0.266. ` lens` falls from 0.439 to 0.043.";

/* ======================================================================
   1.1 — Catalog: toy SentencePiece table (ids 0–24, illustrative)
   ====================================================================== */

export const PIECE: Record<string, number> = {
  "<pad>": 0,
  "<eos>": 1,
  "<bos>": 2,
  "<unk>": 3,
  "▁the": 4,
  "▁glass": 5,
  "▁gemma": 6,
  "▁": 7,
  blow: 8,
  er: 9,
  "2": 10,
  "7": 11,
  b: 12,
  t: 13,
  h: 14,
  e: 15,
  g: 16,
  l: 17,
  a: 18,
  s: 19,
  m: 20,
  o: 21,
  w: 22,
  r: 23,
  d: 24,
};

export const DRAWERS = Object.entries(PIECE)
  .map(([tok, id]) => ({ tok, id }))
  .sort((a, b) => a.id - b.id);

export const SAMPLES = ["the glassblower", "gemma 2", "27b"] as const;
export type Sample = (typeof SAMPLES)[number];

export const SPECIAL: { tok: string; id: number }[] = [
  { tok: "<pad>", id: 0 },
  { tok: "<eos>", id: 1 },
  { tok: "<bos>", id: 2 },
  { tok: "<unk>", id: 3 },
  { tok: "<start_of_turn>", id: 106 },
  { tok: "<end_of_turn>", id: 107 },
];

export function mark(text: string): string {
  return "▁" + text.replace(/ /g, "▁");
}

export interface Encoded {
  s: string;
  inner: string[];
  innerIds: number[];
  tokens: string[];
  ids: number[];
  gaps: number[];
}

export function encode(text: string): Encoded {
  const s = mark(text);
  const inner: string[] = [];
  const gaps: number[] = [];
  let i = 0;
  while (i < s.length) {
    let taken: string | null = null;
    for (let j = s.length; j > i; j--) {
      const slice = s.slice(i, j);
      if (Object.prototype.hasOwnProperty.call(PIECE, slice)) {
        taken = slice;
        break;
      }
    }
    if (inner.length > 0) gaps.push(i);
    if (taken) {
      inner.push(taken);
      i += taken.length;
    } else {
      inner.push("<unk>");
      i += 1;
    }
  }
  const innerIds = inner.map((p) => PIECE[p]);
  return {
    s,
    inner,
    innerIds,
    tokens: ["<bos>", ...inner],
    ids: [PIECE["<bos>"], ...innerIds],
    gaps,
  };
}

export const NUDGE_11: Record<"3" | "5", string> = {
  "3": "Close: `▁gemma`, `▁` and `2` are three pieces; `<bos>` in front makes four.",
  "5": "Five is `the glassblower` and `27b`. `gemma 2` splits as `<bos> ▁gemma ▁ 2` — four pieces.",
};

export const REVEAL_11 = "4 pieces: `<bos> ▁gemma ▁ 2` → ids `[2, 6, 7, 10]`.";

/* ======================================================================
   1.2 — Shapes: six trays derived from TINY
   ====================================================================== */

const C = TINY.dModel;
const H = TINY.heads;
const KV = TINY.kvHeads;
const D = TINY.headDim;
const F = TINY.hidden;
const V = TINY.vocab;

export function tuple(vals: readonly number[]): string {
  return `(${vals.join(", ")})`;
}

export type TrayId = "ids" | "x" | "q" | "kv" | "gate" | "logits";

export interface TrayDef {
  id: TrayId;
  name: string;
  shape: (b: number, t: number) => string;
  job: string;
  recipe: string;
  tag?: string;
}

export const TRAYS: TrayDef[] = [
  { id: "ids", name: "ids", shape: (b, t) => tuple([b, t]), job: "one id per token slot", recipe: "B, T" },
  {
    id: "x",
    name: "x",
    shape: (b, t) => tuple([b, t, C]),
    job: "lookup ×√64 = ×8, one row each",
    recipe: `B, T, C=${C}`,
    tag: "lookup ×8",
  },
  {
    id: "q",
    name: "q",
    shape: (b, t) => tuple([b, H, t, D]),
    job: `${H} query heads, ${D} wide`,
    recipe: `B, H=${H}, T, D=${D}`,
  },
  {
    id: "kv",
    name: "k, v",
    shape: (b, t) => tuple([b, KV, t, D]),
    job: `${KV} shared KV heads, ${D} wide`,
    recipe: `B, KV=${KV}, T, D=${D}`,
  },
  {
    id: "gate",
    name: "gate",
    shape: (b, t) => tuple([b, t, F]),
    job: `GeGLU gate, ${F} hidden`,
    recipe: `B, T, F=${F}`,
  },
  {
    id: "logits",
    name: "logits",
    shape: (b, t) => tuple([b, t, V]),
    job: "one tied score per catalog piece",
    recipe: `B, T, V=${V}`,
  },
];

export function wheelValue(w: readonly [number, number, number]): number {
  return w[0] * 100 + w[1] * 10 + w[2];
}

export const REVEAL_12 =
  "256 — the tied head scores every catalog row: 256 raw bytes, one logit each. Shape `(B, T, 256)`.";

export function nudgeFor(v: number): string {
  if (v === 256) return REVEAL_12;
  if (v === 64) return "64 is the row width `C`. The tied head has one row per catalog piece.";
  if (v === 32) return "32 is the K/V projection width, `2 × 16`. Count the catalog rows.";
  if (v === 16) return "16 is `head_dim`. Logits score every catalog piece.";
  if (v === 4) return "4 is the number of query heads, not the score width.";
  return "One score per catalog piece: count Tiny Gemma's raw byte rows.";
}

/* ======================================================================
   1.3 — Parts list: 13 real tags + impostor, derived from TINY / 2B
   ====================================================================== */

export type Mode = "tiny" | "2b";
export type TagGroup = "whole" | "attention" | "geglu" | "norms";

export interface TagSide {
  shape: string;
  count: number;
  countLine: string;
}

export interface TagDef {
  id: string;
  name: string;
  group: TagGroup;
  tiny: TagSide;
  b2: TagSide;
}

function one(n: number): string {
  return `(${n},)`;
}

function rep(per: number, layers: number): { count: number; line: string } {
  const count = per * layers;
  return { count, line: `${fmt(per)} × ${layers} = ${fmt(count)}` };
}

const tL = TINY.layers;
const bL = GEMMA2_2B.layers;
const tWk = TINY.dModel * TINY.kvHeads * TINY.headDim;
const tGate = TINY.dModel * TINY.hidden;
const bWk = GEMMA2_2B.dModel * (GEMMA2_2B.kvHeads * GEMMA2_2B.headDim);
const bGate = GEMMA2_2B.dModel * GEMMA2_2B.hidden;
const tCollars = rep(TINY.dModel, tL);
const bCollars = rep(GEMMA2_2B.dModel, bL);
const tQ = rep(TINY.attnQ, tL);
const tK = rep(tWk, tL);
const tO = rep(TINY.attnO, tL);
const tG = rep(tGate, tL);
const bQ = rep(GEMMA2_2B.dModel * GEMMA2_2B.attnWidth, bL);
const bK = rep(bWk, bL);
const bO = rep(GEMMA2_2B.attnWidth * GEMMA2_2B.dModel, bL);
const bG = rep(bGate, bL);

const tinyDims = tuple([TINY.vocab, TINY.dModel]);
const b2Dims = tuple([GEMMA2_2B.vocab, GEMMA2_2B.dModel]);

function side(shape: string, count: number, line = fmt(count)): TagSide {
  return { shape, count, countLine: line };
}

export const IMPOSTOR: TagDef = {
  id: "lm_head",
  name: "separate lm_head",
  group: "whole",
  tiny: side(tuple([TINY.dModel, TINY.vocab]), TINY.untiedExtra),
  b2: side(tuple([GEMMA2_2B.dModel, GEMMA2_2B.vocab]), GEMMA2_2B.untiedExtra),
};

const REAL_TAGS: TagDef[] = [
  {
    id: "emb",
    name: "emb",
    group: "whole",
    tiny: side(tinyDims, TINY.emb),
    b2: side(b2Dims, GEMMA2_2B.emb),
  },
  {
    id: "n_f",
    name: "final norm",
    group: "whole",
    tiny: side(one(TINY.dModel), TINY.finalNorm),
    b2: side(one(GEMMA2_2B.dModel), GEMMA2_2B.finalNorm),
  },
  {
    id: "wq",
    name: "wq",
    group: "attention",
    tiny: side(tuple([TINY.dModel, TINY.heads * TINY.headDim]), tQ.count, tQ.line),
    b2: side(tuple([GEMMA2_2B.dModel, GEMMA2_2B.attnWidth]), bQ.count, bQ.line),
  },
  {
    id: "wk",
    name: "wk",
    group: "attention",
    tiny: side(tuple([TINY.dModel, TINY.kvHeads * TINY.headDim]), tK.count, tK.line),
    b2: side(tuple([GEMMA2_2B.dModel, GEMMA2_2B.kvHeads * GEMMA2_2B.headDim]), bK.count, bK.line),
  },
  {
    id: "wv",
    name: "wv",
    group: "attention",
    tiny: side(tuple([TINY.dModel, TINY.kvHeads * TINY.headDim]), tK.count, tK.line),
    b2: side(tuple([GEMMA2_2B.dModel, GEMMA2_2B.kvHeads * GEMMA2_2B.headDim]), bK.count, bK.line),
  },
  {
    id: "wo",
    name: "wo",
    group: "attention",
    tiny: side(tuple([TINY.heads * TINY.headDim, TINY.dModel]), tO.count, tO.line),
    b2: side(tuple([GEMMA2_2B.attnWidth, GEMMA2_2B.dModel]), bO.count, bO.line),
  },
  {
    id: "w_gate",
    name: "w_gate",
    group: "geglu",
    tiny: side(tuple([TINY.dModel, TINY.hidden]), tG.count, tG.line),
    b2: side(tuple([GEMMA2_2B.dModel, GEMMA2_2B.hidden]), bG.count, bG.line),
  },
  {
    id: "w_up",
    name: "w_up",
    group: "geglu",
    tiny: side(tuple([TINY.dModel, TINY.hidden]), tG.count, tG.line),
    b2: side(tuple([GEMMA2_2B.dModel, GEMMA2_2B.hidden]), bG.count, bG.line),
  },
  {
    id: "w_down",
    name: "w_down",
    group: "geglu",
    tiny: side(tuple([TINY.hidden, TINY.dModel]), tG.count, tG.line),
    b2: side(tuple([GEMMA2_2B.hidden, GEMMA2_2B.dModel]), bG.count, bG.line),
  },
  {
    id: "n_in",
    name: "n_in",
    group: "norms",
    tiny: side(one(TINY.dModel), tCollars.count, tCollars.line),
    b2: side(one(GEMMA2_2B.dModel), bCollars.count, bCollars.line),
  },
  {
    id: "n_post_a",
    name: "n_post_a",
    group: "norms",
    tiny: side(one(TINY.dModel), tCollars.count, tCollars.line),
    b2: side(one(GEMMA2_2B.dModel), bCollars.count, bCollars.line),
  },
  {
    id: "n_pre_f",
    name: "n_pre_f",
    group: "norms",
    tiny: side(one(TINY.dModel), tCollars.count, tCollars.line),
    b2: side(one(GEMMA2_2B.dModel), bCollars.count, bCollars.line),
  },
  {
    id: "n_post_f",
    name: "n_post_f",
    group: "norms",
    tiny: side(one(TINY.dModel), tCollars.count, tCollars.line),
    b2: side(one(GEMMA2_2B.dModel), bCollars.count, bCollars.line),
  },
];

export const TAGS: TagDef[] = REAL_TAGS;

export const REAL_IDS = REAL_TAGS.map((t) => t.id);

function tagSide(tag: TagDef, mode: Mode): TagSide {
  return mode === "tiny" ? tag.tiny : tag.b2;
}

export function tagCount(tag: TagDef, mode: Mode): number {
  return tagSide(tag, mode).count;
}

export function tagShape(tag: TagDef, mode: Mode): string {
  return tagSide(tag, mode).shape;
}

export function tagCountLine(tag: TagDef, mode: Mode): string {
  return tagSide(tag, mode).countLine;
}

export function fullTotal(mode: Mode): number {
  return mode === "tiny" ? TINY.params : GEMMA2_2B.params;
}

export function totalFor(hung: ReadonlySet<string>, mode: Mode): number {
  return REAL_TAGS.reduce((sum, tag) => (hung.has(tag.id) ? sum + tagCount(tag, mode) : sum), 0);
}

export function needleAngle(total: number, mode: Mode): number {
  return -60 + (120 * total) / fullTotal(mode);
}

export function groupHeading(group: TagGroup, mode: Mode): string {
  const layers = mode === "tiny" ? TINY.layers : GEMMA2_2B.layers;
  if (group === "whole") return "whole model";
  if (group === "attention") return `attention (× ${layers} layers)`;
  if (group === "geglu") return `GeGLU (× ${layers} layers)`;
  return `norms (× ${layers} layers)`;
}

export const REVEAL_13 =
  "`separate lm_head` is the impostor: Gemma 2 ties its output head to `emb`. An untied head would add 16,384 (Tiny → 156,224) or 589,824,000 (2B → 3,204,165,888).";

export function nudgeForTag(tag: TagDef, mode: Mode): string {
  if (tag.id === "emb") {
    return "`emb` is real and already serves as the output head; the impostor would add a second copy of it.";
  }
  return `\`${tag.name}\` is a real Gemma 2 part — \`${tagShape(tag, mode)}\`, \`${fmt(tagCount(tag, mode))}\` numbers. The impostor would add a second copy of the catalog.`;
}

/* Dev-only self-check: the 13 real tags must sum to Tiny and 2B totals. */
const dev = (import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV ?? false;
if (dev) {
  const all = new Set(REAL_IDS);
  if (totalFor(all, "tiny") !== TINY.params) throw new Error("Tiny Gemma tag sums drifted from TINY");
  if (totalFor(all, "2b") !== GEMMA2_2B.params) throw new Error("Gemma 2 2B tag sums drifted from GEMMA2_2B");
}
