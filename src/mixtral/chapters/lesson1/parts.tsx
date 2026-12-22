import type { ReactNode } from "react";
import type { PathSpec } from "../../../lib/rough";
import { TINY } from "../../data";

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
        />
      ))}
    </>
  );
}

export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`mx1-tick ${className}`.trim()}
      viewBox="0 0 26 18"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M3 10 C 6 9, 8.5 12.5, 11 15 C 14 9, 18 4, 24 2"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Arrow doodle used by margin notes and captions. */
export function PenArrow({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`mx1-pen-arrow ${className}`.trim()}
      viewBox="0 0 34 16"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M2 9 C 10 7, 20 9, 31 8 M 25 3 L 32 8 L 25 13"
        fill="none"
        stroke="#2f5d8c"
        strokeWidth="1.9"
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
          <span key={i} className="mx1-mark">
            {"\u2581"}
          </span>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </>
  );
}

/** Inline code that also tints ▁ glyphs. */
export function CodePy({ children }: { children: ReactNode }) {
  return <code className="py-inline mx1-codepy">{children}</code>;
}

/** 1,234,567 without relying on locale. */
export function fmt(n: number): string {
  const s = String(Math.trunc(Math.abs(n)));
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ",";
    out += s[i];
  }
  return (n < 0 ? "-" : "") + out;
}

/* ======================================================================
   1.1 — Tokens: toy SentencePiece table (ids illustrative; 0,1,2 match real)
   ====================================================================== */

export const PIECE: Record<string, number> = {
  "<unk>": 0,
  "<s>": 1,
  "</s>": 2,
  "▁the": 3,
  "▁train": 4,
  "▁station": 5,
  "▁mix": 6,
  "▁8": 7,
  "▁": 8,
  t: 9,
  h: 10,
  e: 11,
  r: 12,
  a: 13,
  i: 14,
  n: 15,
  s: 16,
  o: 17,
  m: 18,
  u: 19,
  c: 20,
  x: 21,
  "7": 22,
  B: 23,
};

export const SAMPLES = ["the train", "station", "mixture", "8x7B"] as const;
export type Sample = (typeof SAMPLES)[number];

export function mark(text: string): string {
  return "▁" + text.replace(/ /g, "▁");
}

export interface Encoded {
  s: string;
  inner: string[];
  innerIds: number[];
  wrapped: string[];
  ids: number[];
  greedyGaps: number[];
}

export function encode(text: string): Encoded {
  const s = mark(text);
  const inner: string[] = [];
  const greedyGaps: number[] = [];
  let i = 0;
  while (i < s.length) {
    let taken = "";
    for (let j = s.length; j > i; j--) {
      const slice = s.slice(i, j);
      if (Object.prototype.hasOwnProperty.call(PIECE, slice)) {
        taken = slice;
        break;
      }
    }
    if (!taken) taken = "<unk>";
    inner.push(taken);
    i += taken === "<unk>" ? 1 : taken.length;
    if (i < s.length) greedyGaps.push(i);
  }
  const innerIds = inner.map((p) => PIECE[p]);
  return {
    s,
    inner,
    innerIds,
    wrapped: ["<s>", ...inner, "</s>"],
    ids: [PIECE["<s>"], ...innerIds, PIECE["</s>"]],
    greedyGaps,
  };
}

/** Raw pieces for hand cuts; gap i sits after character i (1-based). */
export function handPieces(s: string, cuts: Set<number>): string[] {
  const pieces: string[] = [];
  let start = 0;
  [...cuts]
    .sort((a, b) => a - b)
    .forEach((g) => {
      if (g > start && g < s.length) {
        pieces.push(s.slice(start, g));
        start = g;
      }
    });
  pieces.push(s.slice(start));
  return pieces;
}

/* ======================================================================
   1.2 — Shapes: sheet table derived from TINY
   ====================================================================== */

export function tuple(vals: readonly number[]): string {
  return `(${vals.join(", ")})`;
}

const SB = 2;
const ST = 5;
const SD = TINY.dModel;
const SE = TINY.experts;
const SK = TINY.topK;

export type SheetId = "x" | "Wr" | "logits" | "top2" | "gates" | "y";

export interface SheetDef {
  id: SheetId;
  name: string;
  batch: string;
  single: string;
  job: string;
}

export const SHEETS: SheetDef[] = [
  {
    id: "x",
    name: "x",
    batch: tuple([SB, ST, SD]),
    single: tuple([1, 1, SD]),
    job: "token rows enter the router",
  },
  {
    id: "Wr",
    name: "Wr",
    batch: tuple([SD, SE]),
    single: tuple([SD, SE]),
    job: `shared router: ${SD} in, ${SE} out`,
  },
  {
    id: "logits",
    name: "logits",
    batch: tuple([SB, ST, SE]),
    single: tuple([1, 1, SE]),
    job: "one score per expert, per token",
  },
  {
    id: "top2",
    name: "top2",
    batch: tuple([SB, ST, SK]),
    single: tuple([1, 1, SK]),
    job: "two expert ids per token",
  },
  {
    id: "gates",
    name: "gates",
    batch: tuple([SB, ST, SK]),
    single: tuple([1, 1, SK]),
    job: "two softmaxed weights, sum 1",
  },
  {
    id: "y",
    name: "y",
    batch: tuple([SB, ST, SD]),
    single: tuple([1, 1, SD]),
    job: `two edits blended, rejoined to ${SD}`,
  },
];

export const SAMPLE_ROWS = [
  { sheet: "top2", label: "top2[0,0]", value: "[1, 2]", full: "top2[0,0] = [1, 2]" },
  { sheet: "gates", label: "gates[0,0]", value: "[0.552, 0.448]", full: "gates[0,0] = [0.552, 0.448]" },
] as const;

export function shapeOf(sheet: SheetDef, single: boolean): string {
  return single ? sheet.single : sheet.batch;
}

export function sheetAnnouncement(sheet: SheetDef, single: boolean): string {
  const shape = shapeOf(sheet, single);
  switch (sheet.id) {
    case "x":
      return single
        ? `x shape ${shape}. One token, ${SD} numbers.`
        : `x shape ${shape}. Token rows enter the router: ${SB} prompts, ${ST} seats, ${SD} numbers each.`;
    case "Wr":
      return `Wr shape ${shape}. Shared router matrix: ${SD} numbers in, ${SE} scores out. ${SD * SE} parameters.`;
    case "logits":
      return `logits shape ${shape}. One score per expert, per token.`;
    case "top2":
      return `top2 shape ${shape}. Two expert ids per token; top2[0,0] = [1, 2].`;
    case "gates":
      return `gates shape ${shape}. Two softmaxed weights per token, summing to 1; gates[0,0] = [0.552, 0.448].`;
    case "y":
      return `y shape ${shape}. Two weighted expert edits blended and rejoined to ${SD} numbers.`;
  }
}

export function modeAnnouncement(active: SheetDef, single: boolean): string {
  if (single) {
    return `Single token (1,1): ${active.name} shape ${active.single}.`;
  }
  return `Batch (2,5): ${active.name} shape ${active.batch}.`;
}

/* ======================================================================
   1.3 — Blueprint: bundle table derived from TINY
   ====================================================================== */

const d = TINY.dModel;
const h = TINY.expertHidden;
const E = TINY.experts;
const k = TINY.topK;
const L = TINY.layers;
const V = TINY.vocab;

const EMB = V * d;
const HEAD = V * d;
const NORM = d;
const ATTN = d * d + 2 * d * TINY.kvHeads * TINY.headDim + d * d; // Q + K + V + O
const ROUTER_P = d * E;
const NORMS = 2 * d;
const EXPERT = 3 * d * h; // SwiGLU gate, up, down
const EXPERTS_8 = E * EXPERT;
const EXPERTS2 = k * EXPERT;
const LAYER = ATTN + ROUTER_P + NORMS + EXPERTS_8;

export const TINY_SUM = {
  emb: EMB,
  head: HEAD,
  norm: NORM,
  attn: ATTN,
  router: ROUTER_P,
  norms: NORMS,
  expert: EXPERT,
  experts8: EXPERTS_8,
  activeExpert: EXPERTS2,
  layer: LAYER,
  total: EMB + HEAD + NORM + L * LAYER,
  active: EMB + HEAD + NORM + L * (ATTN + ROUTER_P + NORMS + EXPERTS2),
};

const dev = (import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV ?? false;
if (dev && (TINY_SUM.total !== TINY.params || TINY_SUM.active !== TINY.activeParams)) {
  throw new Error("Tiny Mixtral bundle table drifted from TINY");
}

export type BundleGroup = "shared" | "layer1" | "layer2";
export type BundleKind = "emb" | "head" | "norm" | "attn" | "router" | "norms" | "experts";

export interface BundleDef {
  id: string;
  group: BundleGroup;
  groupLabel: string;
  short: string;
  kind: BundleKind;
  installed: number;
  active: number;
  installedTag: string;
  activeTag: string;
  subInstalled?: string;
  subActive?: string;
  activeNote?: string;
  expert?: boolean;
}

function makeBundle(
  id: string,
  group: BundleGroup,
  short: string,
  kind: BundleKind,
  installed: number,
  active: number,
  installedTag: string,
  activeTag: string,
  extra: Partial<BundleDef> = {}
): BundleDef {
  return {
    id,
    group,
    groupLabel: group === "shared" ? "shared" : group === "layer1" ? "Layer 1" : "Layer 2",
    short,
    kind,
    installed,
    active,
    installedTag,
    activeTag,
    ...extra,
  };
}

export const BUNDLES: BundleDef[] = [
  makeBundle("emb", "shared", "emb", "emb", EMB, EMB, `emb ${fmt(EMB)}`, `emb ${fmt(EMB)}`),
  makeBundle(
    "head",
    "shared",
    "untied head",
    "head",
    HEAD,
    HEAD,
    `untied head ${fmt(HEAD)}`,
    `untied head ${fmt(HEAD)} · untied`
  ),
  makeBundle("fnorm", "shared", "final norm", "norm", NORM, NORM, `final norm ${fmt(NORM)}`, `final norm ${fmt(NORM)}`),
  makeBundle("l1attn", "layer1", "layer 1 attention", "attn", ATTN, ATTN, `attention ${fmt(ATTN)}`, `attention ${fmt(ATTN)}`),
  makeBundle("l1router", "layer1", "layer 1 router", "router", ROUTER_P, ROUTER_P, `router ${fmt(ROUTER_P)}`, `router ${fmt(ROUTER_P)}`),
  makeBundle("l1norms", "layer1", "layer 1 norms", "norms", NORMS, NORMS, `norms ${fmt(NORMS)}`, `norms ${fmt(NORMS)}`),
  makeBundle(
    "l1experts",
    "layer1",
    "layer 1 experts",
    "experts",
    EXPERTS_8,
    EXPERTS2,
    `${E} experts × ${fmt(EXPERT)} = ${fmt(EXPERTS_8)}`,
    `experts ${fmt(EXPERTS2)}`,
    {
      expert: true,
      subInstalled: `${E} × ${fmt(EXPERT)}`,
      subActive: `${k} × ${fmt(EXPERT)}`,
      activeNote: `${k} awake · ${E - k} asleep`,
    }
  ),
  makeBundle("l2attn", "layer2", "layer 2 attention", "attn", ATTN, ATTN, `attention ${fmt(ATTN)}`, `attention ${fmt(ATTN)}`),
  makeBundle("l2router", "layer2", "layer 2 router", "router", ROUTER_P, ROUTER_P, `router ${fmt(ROUTER_P)}`, `router ${fmt(ROUTER_P)}`),
  makeBundle("l2norms", "layer2", "layer 2 norms", "norms", NORMS, NORMS, `norms ${fmt(NORMS)}`, `norms ${fmt(NORMS)}`),
  makeBundle(
    "l2experts",
    "layer2",
    "layer 2 experts",
    "experts",
    EXPERTS_8,
    EXPERTS2,
    `${E} experts × ${fmt(EXPERT)} = ${fmt(EXPERTS_8)}`,
    `experts ${fmt(EXPERTS2)}`,
    {
      expert: true,
      subInstalled: `${E} × ${fmt(EXPERT)}`,
      subActive: `${k} × ${fmt(EXPERT)}`,
      activeNote: `${k} awake · ${E - k} asleep`,
    }
  ),
];

export function bundleCount(b: BundleDef, active: boolean): number {
  return active ? b.active : b.installed;
}

export function bundleSum(active: boolean, excluded: Set<string>): number {
  return BUNDLES.reduce((acc, b) => (excluded.has(b.id) ? acc : acc + bundleCount(b, active)), 0);
}
