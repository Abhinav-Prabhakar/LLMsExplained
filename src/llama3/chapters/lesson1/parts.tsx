import { CANONICAL, LLAMA3_8B, TINY, fmt } from "../../data";
import type { PathSpec } from "../../../lib/rough";

/* ------------------------------------------------------------------ */
/* Shared drawing helpers                                              */
/* ------------------------------------------------------------------ */

export function RoughPaths({
  paths,
  className,
  viewBox = "0 0 100 100",
  preserveAspectRatio,
  nonScaling = false,
}: {
  paths: PathSpec[];
  className?: string;
  viewBox?: string;
  preserveAspectRatio?: string;
  nonScaling?: boolean;
}) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox={viewBox}
      preserveAspectRatio={preserveAspectRatio}
      className={className}
    >
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect={nonScaling ? "non-scaling-stroke" : undefined}
        />
      ))}
    </svg>
  );
}

/** Hand-drawn mint tick used by every check's solved state. */
export function TickMark({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 24 24"
      className={`ll1-tick ${className}`.trim()}
    >
      <path
        d="M3.6 13.2 9.3 18.6 20.4 5.4"
        fill="none"
        stroke="#2f6b45"
        strokeWidth="2.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M5.4 14.8 9.4 17.4"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="3.3"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Code-token text that keeps a leading space visible without relying on HTML collapsing. */
export function Tok({ children }: { children: string }) {
  return <code className="ll1-tok">{children}</code>;
}

/* ------------------------------------------------------------------ */
/* 1.0 — stable softmax and toy re-weight endings                      */
/* ------------------------------------------------------------------ */

export function softmax(logits: readonly number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export type EndingId = "A" | "B";

export const ENDINGS: ReadonlyArray<{
  id: EndingId;
  label: string;
  add: string;
  aria: string;
  deltas: readonly number[];
}> = [
  {
    id: "A",
    label: "Strip A",
    add: " so loud that the gulls fled before",
    aria: "Splice Strip A: so loud that the gulls fled before",
    deltas: [-2.2, -0.8, -0.4, 0.0, 0.2, 2.4],
  },
  {
    id: "B",
    label: "Strip B",
    add: " almost perfectly",
    aria: "Splice Strip B: almost perfectly",
    deltas: [1.4, 0.6, 0.3, -0.2, -0.6, -2.0],
  },
];

export function endingProbs(id: EndingId): number[] {
  const ending = ENDINGS.find((e) => e.id === id);
  if (!ending) return [];
  return softmax(CANONICAL.logits.map((v, i) => v + ending.deltas[i]));
}

/* ------------------------------------------------------------------ */
/* 1.1 — toy byte-level BPE trace                                      */
/* ------------------------------------------------------------------ */

/** Show a leading space as the open-box glyph ␣. */
export function disp(piece: string): string {
  return piece.replace(/ /g, "␣");
}

const CORPUS_WORDS = [" shells", " shells", " shells", " kelp", " kelp", " sand", " sails"];

export const BPE_FEEDBACK: readonly string[] = [
  "Tied at 5 — space sorts first. Fused: ␣s ×5.",
  "el ×5: three in ␣shells, two in ␣kelp. Fused: el.",
  "ls ×4. ␣shells and ␣sails both end in ls.",
  "Tied at 3 — space sorts first. Fused: ␣sh ×3.",
  "Tied at 3 — space sorts first. Fused: ␣shel ×3.",
  "Six merges done. ␣shells is one piece; ␣kelp, ␣sand and ␣sails stay split.",
];

export type QueueTag = {
  key: string;
  a: string;
  b: string;
  merged: string;
  count: number;
};

export type BpeStep = {
  rows: string[][];
  queue: QueueTag[];
  winner: QueueTag;
  ties: string[];
  feedback: string;
};

export type BpeTrace = {
  steps: BpeStep[];
  finalRows: string[][];
  merges: { merged: string; count: number }[];
  encoded: string[];
  initialTypes: number;
  finalTypes: number;
};

function fuseParts(parts: string[], merged: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < parts.length) {
    const hit = i + 1 < parts.length && parts[i] + parts[i + 1] === merged;
    if (hit) {
      out.push(merged);
      i += 2;
    } else {
      out.push(parts[i]);
      i += 1;
    }
  }
  return out;
}

function buildTrace(): BpeTrace {
  let ws: string[][] = CORPUS_WORDS.map((w) => w.split(""));
  const steps: BpeStep[] = [];
  const merges: { merged: string; count: number }[] = [];

  for (let step = 0; step < 6; step++) {
    const counts = new Map<string, QueueTag>();
    for (const row of ws) {
      for (let i = 0; i + 1 < row.length; i++) {
        const a = row[i];
        const b = row[i + 1];
        const merged = a + b;
        const prev = counts.get(merged);
        if (prev) prev.count += 1;
        else counts.set(merged, { key: merged, a, b, merged, count: 1 });
      }
    }
    const queue = [...counts.values()].sort((x, y) => (x.merged < y.merged ? -1 : x.merged > y.merged ? 1 : 0));
    const ranked = [...queue].sort((x, y) =>
      y.count !== x.count ? y.count - x.count : x.merged < y.merged ? -1 : x.merged > y.merged ? 1 : 0
    );
    const winner = ranked[0];
    const ties = queue.filter((t) => t.count === winner.count).map((t) => t.merged);
    steps.push({
      rows: ws.map((r) => [...r]),
      queue,
      winner,
      ties,
      feedback: BPE_FEEDBACK[step],
    });
    merges.push({ merged: winner.merged, count: winner.count });
    ws = ws.map((row) => fuseParts(row, winner.merged));
  }

  let enc = " shells sand".split("");
  for (const m of merges) enc = fuseParts(enc, m.merged);

  const initialTypes = new Set(CORPUS_WORDS.join("")).size;
  return {
    steps,
    finalRows: ws,
    merges,
    encoded: enc,
    initialTypes,
    finalTypes: initialTypes + merges.length,
  };
}

export const BPE_TRACE: BpeTrace = buildTrace();

export const BPE_MERGES_CODE = `from collections import Counter

def fuse(parts, pair):
    pair = "".join(pair); out, i = [], 0
    while i < len(parts):
        hit = i + 1 < len(parts) and parts[i] + parts[i+1] == pair
        out.append(pair if hit else parts[i]); i += 2 if hit else 1
    return out
ws = [list(w) for w in [" shells"]*3 + [" kelp"]*2 + [" sand"] + [" sails"]]
merges = []
for _ in range(6):
    counts = Counter((a, b) for w in ws for a, b in zip(w, w[1:]))
    pair = min(counts, key=lambda p: (-counts[p], "".join(p)))  # ties: alphabetical
    merges += [("".join(pair), counts[pair])]; ws = [fuse(w, pair) for w in ws]
enc = list(" shells sand")
for pair, _ in merges: enc = fuse(enc, pair)
print("merges:", merges)
print("encoded:", len(enc), "->", " | ".join(t.replace(" ", "␣") for t in enc))`;

export const BPE_OUTPUT = `merges: [(' s', 5), ('el', 5), ('ls', 4), (' sh', 3), (' shel', 3), (' shells', 3)]
encoded: 5 -> ␣shells | ␣s | a | n | d`;

export type SpecialToken = { tok: string; id: number };

/** Six verified Llama 3 special tokens, in ID order. */
export const SPECIALS: readonly SpecialToken[] = [
  { tok: "<|begin_of_text|>", id: 128000 },
  { tok: "<|end_of_text|>", id: 128001 },
  { tok: "<|start_header_id|>", id: 128006 },
  { tok: "<|end_header_id|>", id: 128007 },
  { tok: "<|eom_id|>", id: 128008 },
  { tok: "<|eot_id|>", id: 128009 },
];

export type CheckTile = SpecialToken & {
  nudge?: string;
  correct?: boolean;
};

/** Check tiles in the blueprint's DOM order. */
export const CHECK_TILES: readonly CheckTile[] = [
  {
    tok: "<|end_of_text|>",
    id: 128001,
    nudge: "Closes the whole document. Which stamp ends only one turn?",
  },
  { tok: "<|eot_id|>", id: 128009, correct: true },
  {
    tok: "<|start_header_id|>",
    id: 128006,
    nudge: "Opens a header. Find the stamp that closes a turn.",
  },
  {
    tok: "<|begin_of_text|>",
    id: 128000,
    nudge: "Starts the whole prompt. Find the turn-ending stamp.",
  },
];

/* ------------------------------------------------------------------ */
/* 1.2 — route panels, live shapes, sentences                          */
/* ------------------------------------------------------------------ */

export type RoutePanel = {
  id: number;
  name: string;
  formula: string;
  symbolic: string;
  job: string;
  note?: string;
};

export const PANELS: readonly RoutePanel[] = [
  {
    id: 1,
    name: "ids",
    formula: "ids (B, T)",
    symbolic: "(B, T)",
    job: "one id per seat",
  },
  {
    id: 2,
    name: "emb[ids]",
    formula: "x = emb[ids]",
    symbolic: "(B, T, C)",
    job: `each id picks a ${TINY.dModel}-number row`,
  },
  {
    id: 3,
    name: "q",
    formula: "q = (x @ wq).reshape(B, T, H, D)",
    symbolic: "(B, T, H, D)",
    job: `${TINY.dModel} splits into ${TINY.heads} heads of ${TINY.headDim}`,
    note: "RoPE rotates pairs inside D",
  },
  {
    id: 4,
    name: "k, v",
    formula: "k, v = reshape(x @ wk), reshape(x @ wv)",
    symbolic: "(B, T, KV, D)",
    job: `${TINY.kvHeads} KV heads: GQA's turn`,
    note: `KV = ${TINY.kvHeads}, copied twice later`,
  },
  {
    id: 5,
    name: "w_gate",
    formula: "gate = silu(x @ w_gate)",
    symbolic: "(B, T, F)",
    job: `SwiGLU gate widens to ${TINY.hidden}`,
    note: `F = ${TINY.hidden}, the hidden size`,
  },
  {
    id: 6,
    name: "logits",
    formula: "logits = rmsnorm(x, g_f) @ lm_head.T",
    symbolic: "(B, T, vocab)",
    job: `untied head scores all ${TINY.vocab}`,
    note: "untied head: separate matrix",
  },
];

export function shapeFor(panel: number, b: number, t: number): string {
  switch (panel) {
    case 1:
      return `(${b}, ${t})`;
    case 2:
      return `(${b}, ${t}, ${TINY.dModel})`;
    case 3:
      return `(${b}, ${t}, ${TINY.heads}, ${TINY.headDim})`;
    case 4:
      return `(${b}, ${t}, ${TINY.kvHeads}, ${TINY.headDim})`;
    case 5:
      return `(${b}, ${t}, ${TINY.hidden})`;
    default:
      return `(${b}, ${t}, ${TINY.vocab})`;
  }
}

export function panelSentence(panel: number, b: number, t: number): string {
  const s = shapeFor(panel, b, t);
  switch (panel) {
    case 1:
      return `Panel 1, ids: shape ${s}. One id per seat; B prompts sit in front.`;
    case 2:
      return `Panel 2, emb[ids]: shape ${s}. Each id picks one ${TINY.dModel}-number row.`;
    case 3:
      return `Panel 3, q: shape ${s}. (${b}, ${t}, ${TINY.dModel}) reshaped into ${TINY.heads} heads of ${TINY.headDim}; RoPE turns pairs inside D.`;
    case 4:
      return `Panel 4, k, v: shape ${s}. Only ${TINY.kvHeads} KV heads; GQA repeats each twice later.`;
    case 5:
      return `Panel 5, w_gate: shape ${s}. The SwiGLU gate widens each ${TINY.dModel}-wide row to ${TINY.hidden}.`;
    default:
      return `Panel 6, logits: shape ${s}. The untied head scores all ${TINY.vocab} bytes.`;
  }
}

export const SHAPES_CODE = `import numpy as np

B, T, C, H, KV, vocab = 2, 5, 64, 4, 2, 256
D = C // H                                          # head_dim = 16
rng = np.random.default_rng(0)
emb = rng.normal(0, 0.02, (vocab, C))               # (256, 64)
wq = rng.normal(0, 0.02, (C, C)); wk = rng.normal(0, 0.02, (C, KV * D))
wv = rng.normal(0, 0.02, (C, KV * D)); lm_head = rng.normal(0, 0.02, (vocab, C))
ids = np.array([[116, 104, 101, 32, 104],           # "the h"  (2, 5)
                [ 97, 114,  98, 111, 114]])         # "arbor"
x = emb[ids]                                        # (2, 5, 64)
q = (x @ wq).reshape(B, T, H, D)                    # (2, 5, 4, 16)
k = (x @ wk).reshape(B, T, KV, D); v = (x @ wv).reshape(B, T, KV, D)
logits = x @ lm_head.T                              # (B, T, 256)
print("ids", ids.shape, "x", x.shape, "q_before", (x @ wq).shape, "q", q.shape)
print("k", k.shape, "v", v.shape, "logits", logits.shape)`;

export const SHAPES_OUTPUT = `ids (2, 5) x (2, 5, 64) q_before (2, 5, 64) q (2, 5, 4, 16)
k (2, 5, 2, 16) v (2, 5, 2, 16) logits (2, 5, 256)`;

export const SHAPE_CHIPS = ["(T, 64)", "(T, 32)", "(T, 176)"] as const;
export type ShapeChip = (typeof SHAPE_CHIPS)[number];

/* ------------------------------------------------------------------ */
/* 1.3 — parts list, counts, pan sentences                             */
/* ------------------------------------------------------------------ */

export type PartId = "emb" | "lm_head" | "attn" | "swiglu" | "norms" | "g_f";
export type PartMode = "tiny" | "big";

export type PartNumbers = { expr: string; arith: string; count: number };
export type Part = {
  id: PartId;
  num: number;
  name: string;
  ledger: string;
  tinyTag?: string;
  bigTag?: string;
  tiny: PartNumbers;
  big: PartNumbers;
};

function nums(expr: string, count: number): PartNumbers {
  return { expr, arith: `${expr} = ${fmt(count)}`, count };
}

const tD = TINY.dModel;
const bD = LLAMA3_8B.dModel;

const tWq = tD * tD;
const tWk = tD * TINY.kvHeads * TINY.headDim;
const tWv = tWk;
const tWo = tWq;
const tAttn = tWq + tWk + tWv + tWo;

const bWq = bD * bD;
const bWk = bD * LLAMA3_8B.kvHeads * LLAMA3_8B.headDim;
const bWv = bWk;
const bWo = bWq;
const bAttn = bWq + bWk + bWv + bWo;

const tFfn = 3 * tD * TINY.hidden;
const bFfn = 3 * bD * LLAMA3_8B.hidden;
const tNorms = 2 * tD;
const bNorms = 2 * bD;

export const PARTS: readonly Part[] = [
  {
    id: "emb",
    num: 1,
    name: "emb",
    ledger: "emb",
    tiny: nums(`${fmt(TINY.vocab)} × ${fmt(TINY.dModel)}`, TINY.emb),
    big: nums(`${fmt(LLAMA3_8B.vocab)} × ${fmt(LLAMA3_8B.dModel)}`, LLAMA3_8B.emb),
  },
  {
    id: "lm_head",
    num: 2,
    name: "lm_head",
    ledger: "lm_head",
    tinyTag: "separate, untied",
    tiny: nums(`${fmt(TINY.vocab)} × ${fmt(TINY.dModel)}`, TINY.lmHead),
    big: nums(`${fmt(LLAMA3_8B.vocab)} × ${fmt(LLAMA3_8B.dModel)}`, LLAMA3_8B.lmHead),
  },
  {
    id: "attn",
    num: 3,
    name: "layer attn",
    ledger: "attn",
    tinyTag: `${TINY.heads} Q / ${TINY.kvHeads} KV heads`,
    bigTag: `${LLAMA3_8B.heads} Q / ${LLAMA3_8B.kvHeads} KV heads`,
    tiny: nums(
      `wq ${fmt(tWq)} + wk ${fmt(tWk)} + wv ${fmt(tWv)} + wo ${fmt(tWo)}`,
      tAttn
    ),
    big: nums(
      `wq ${fmt(bWq)} + wk ${fmt(bWk)} + wv ${fmt(bWv)} + wo ${fmt(bWo)}`,
      bAttn
    ),
  },
  {
    id: "swiglu",
    num: 4,
    name: "layer SwiGLU trio",
    ledger: "SwiGLU",
    tinyTag: "w_gate + w_up + w_down",
    tiny: nums(`3 × ${fmt(TINY.dModel)} × ${fmt(TINY.hidden)}`, tFfn),
    big: nums(`3 × ${fmt(LLAMA3_8B.dModel)} × ${fmt(LLAMA3_8B.hidden)}`, bFfn),
  },
  {
    id: "norms",
    num: 5,
    name: "layer norms",
    ledger: "norm",
    tiny: nums(`g1 + g2 = 2 × ${fmt(TINY.dModel)}`, tNorms),
    big: nums(`g1 + g2 = 2 × ${fmt(LLAMA3_8B.dModel)}`, bNorms),
  },
  {
    id: "g_f",
    num: 6,
    name: "final norm",
    ledger: "g_f",
    tiny: nums(`g_f`, TINY.finalNorm),
    big: nums(`g_f`, LLAMA3_8B.finalNorm),
  },
];

function checkNumbers() {
  const tEmb = TINY.vocab * TINY.dModel;
  const bEmb = LLAMA3_8B.vocab * LLAMA3_8B.dModel;
  const tLayer = tAttn + tFfn + tNorms;
  const bLayer = bAttn + bFfn + bNorms;
  const tTotal = tEmb + tEmb + TINY.layers * tLayer + tD;
  const bTotal = bEmb + bEmb + LLAMA3_8B.layers * bLayer + bD;
  const ok =
    tTotal === TINY.params &&
    bTotal === LLAMA3_8B.params &&
    tEmb === TINY.emb &&
    bEmb === LLAMA3_8B.emb &&
    tAttn === TINY.layerAttn &&
    tFfn === TINY.layerFfn &&
    tNorms === TINY.layerNorms &&
    tLayer === TINY.layer &&
    tLayer * TINY.layers === TINY.layersTotal &&
    tD === TINY.finalNorm &&
    bAttn === LLAMA3_8B.layerAttn &&
    bFfn === LLAMA3_8B.layerFfn &&
    bNorms === LLAMA3_8B.layerNorms &&
    bLayer === LLAMA3_8B.layer &&
    bLayer * LLAMA3_8B.layers === LLAMA3_8B.layersTotal &&
    bD === LLAMA3_8B.finalNorm;
  if (!ok) throw new Error("Lesson 1.3 parameter derivation drifted from data.ts");
  const expectedTiny = [
    TINY.emb,
    TINY.lmHead,
    TINY.layerAttn,
    TINY.layerFfn,
    TINY.layerNorms,
    TINY.finalNorm,
  ];
  const expectedBig = [
    LLAMA3_8B.emb,
    LLAMA3_8B.lmHead,
    LLAMA3_8B.layerAttn,
    LLAMA3_8B.layerFfn,
    LLAMA3_8B.layerNorms,
    LLAMA3_8B.finalNorm,
  ];
  PARTS.forEach((p, i) => {
    if (p.tiny.count !== expectedTiny[i] || p.big.count !== expectedBig[i]) {
      throw new Error(`Lesson 1.3 part ${p.id} count drifted from data.ts`);
    }
  });
}
checkNumbers();

export function partById(id: PartId): Part {
  const p = PARTS.find((x) => x.id === id);
  if (!p) throw new Error(`Unknown part ${id}`);
  return p;
}

export function partCount(mode: PartMode, id: PartId): number {
  return partById(id)[mode].count;
}

export function modeParams(mode: PartMode): number {
  return mode === "tiny" ? TINY.params : LLAMA3_8B.params;
}

export function panStatus(mode: PartMode, panA: PartId | null, panB: PartId | null): string {
  if (panA === null && panB === null) return "Both pans empty. Balanced.";
  const ca = panA ? partCount(mode, panA) : 0;
  const cb = panB ? partCount(mode, panB) : 0;
  const labelA = panA ? `${partById(panA).name}, ${fmt(ca)}` : "empty";
  const labelB = panB ? `${partById(panB).name}, ${fmt(cb)}` : "empty";
  const verdict = ca > cb ? "Pan A is heavier." : cb > ca ? "Pan B is heavier." : "Balanced.";
  return `Pan A: ${labelA}. Pan B: ${labelB}. ${verdict}`;
}

export function panTilt(mode: PartMode, panA: PartId | null, panB: PartId | null): -10 | 0 | 10 {
  const ca = panA ? partCount(mode, panA) : 0;
  const cb = panB ? partCount(mode, panB) : 0;
  if (ca > cb) return -10;
  if (cb > ca) return 10;
  return 0;
}

export const CONFIG_CODE = `def count_params(vocab, cfg):
    C, H, KV, D, F, L = (cfg[k] for k in ("C", "H", "KV", "D", "F", "L"))
    assert D == C // H
    emb = lm_head = vocab * C                       # untied: two separate tables
    attn = C * C + 2 * (C * KV * D) + C * C          # wq, wk, wv, wo (no biases)
    ffn = 3 * C * F                                  # w_gate, w_up, w_down
    layer = attn + ffn + 2 * C                       # + g1, g2
    total = emb + lm_head + L * layer + C            # + final norm g_f
    return {"emb": emb, "lm_head": lm_head, "attn": attn, "ffn": ffn, "layer": layer, "total": total}

tiny = count_params(256, dict(C=64, H=4, KV=2, D=16, F=176, L=2))
llama = count_params(128256, dict(C=4096, H=32, KV=8, D=128, F=14336, L=32))
print("Tiny:", tiny)
print("8B:", llama)`;

export const CONFIG_OUTPUT = `Tiny: {'emb': 16384, 'lm_head': 16384, 'attn': 12288, 'ffn': 33792, 'layer': 46208, 'total': 125248}
8B: {'emb': 525336576, 'lm_head': 525336576, 'attn': 41943040, 'ffn': 176160768, 'layer': 218112000, 'total': 8030261248}`;
