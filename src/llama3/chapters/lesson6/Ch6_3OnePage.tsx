import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { CANONICAL, KV, LLAMA3_70B, LLAMA3_8B, PROMPT, TINY, fmt, softmaxAt } from "../../data";
import {
  CHECKLIST,
  PLAQUES,
  RECAP_CODE,
  RECAP_OUT,
  type Plaque,
  type PosterStack,
} from "./parts";
import "./lesson.css";

/* ------------------------------------------------------------------ */
/* Poster facts (derived from data.ts wherever possible)               */
/* ------------------------------------------------------------------ */

const PROBS = softmaxAt(1);
const ODDS = CANONICAL.words.map(
  (word, i) => `${word} ${(PROBS[i] * 100).toFixed(1)}%`
);
const LOGIT_LINE = `logits [${CANONICAL.logits.map((v) => v.toFixed(1)).join(", ")}]`;
const SAMPLING_LINE =
  'T = 0.7 + top-p 0.90: keep [0, 1, 2] → [0.578, 0.283, 0.139] → " calm" (u = 0.6370)';
const GREEDY_LINE = 'greedy → " quiet"';
const TURNING_LENS = `turning lens · RoPE: angle = pos × ${fmt(LLAMA3_8B.ropeTheta)}^(−2i/${LLAMA3_8B.headDim})`;

const LM_HEAD_LINE = `lm_head ${fmt(LLAMA3_8B.vocab)} × ${fmt(LLAMA3_8B.dModel)} = ${fmt(LLAMA3_8B.lmHead)}`;
const LOGITS_SHAPE = `logits (B, T, ${fmt(LLAMA3_8B.vocab)})`;
const TIED_LINE = `tied would save ${fmt(LLAMA3_8B.untiedExtra)} → ${(LLAMA3_8B.tiedParams / 1e9).toFixed(2)}B`;
const LENS_LINE = `g_f → rmsnorm`;

const EMB_LINE = `emb ${fmt(LLAMA3_8B.vocab)} × ${fmt(LLAMA3_8B.dModel)} = ${fmt(LLAMA3_8B.emb)}`;
const EMB_PICK = `emb[id] → x (B, T, ${fmt(LLAMA3_8B.dModel)})`;
const TINY_EMB_LINE = `Tiny emb ${fmt(TINY.vocab)} × ${fmt(TINY.dModel)} = ${fmt(TINY.emb)}`;
const TOKEN_LINE = `${fmt(LLAMA3_8B.vocab)} pieces`;
const TOKEN_BREAKDOWN = `${fmt(128000)} BPE + ${fmt(256)} specials (IDs ${fmt(128000)}–${fmt(LLAMA3_8B.vocab - 1)})`;
const TINY_BYTES_LINE = `lab Tiny: ${fmt(TINY.vocab)} raw bytes`;
const TOKENS_TRAINED = "15T+ tokens · 3.94 chars/token (English sample)";

const KV_GQA_LINE = `GQA: ${fmt(KV.kibPerToken)} KiB/token · ${fmt(KV.gib8k)} GiB at ${fmt(LLAMA3_8B.block)} tokens`;
const KV_MHA_LINE = `MHA (${fmt(LLAMA3_8B.heads)} KV): ${fmt(KV.mhaGib8k)} GiB at ${fmt(LLAMA3_8B.block)}`;
const KV_70B_LINE = `70B: ${fmt(LLAMA3_70B.kvBytesPerToken / 1024)} KiB/token · ${(
  (LLAMA3_70B.kvBytesPerToken * LLAMA3_70B.block) /
  2 ** 30
).toFixed(1)} GiB at ${fmt(LLAMA3_70B.block)}`;
const KV_TINY_LINE = `Tiny: ${fmt(KV.tinyBytesPerToken)} B/token · ${fmt(KV.tinyKib64)} KiB at ${fmt(TINY.block)}`;

const CRATE_8B_LINE = `${fmt(LLAMA3_8B.params)} params · BF16 ${LLAMA3_8B.bf16GB.toFixed(2)} GB (${(
  LLAMA3_8B.bf16Bytes /
  2 ** 30
).toFixed(2)} GiB) · ${fmt(LLAMA3_8B.layers)} layers · ${fmt(LLAMA3_8B.dModel)} wide · ${fmt(LLAMA3_8B.block)} ctx`;
const CRATE_70B_LINE = `${fmt(LLAMA3_70B.params)} params · BF16 ${LLAMA3_70B.bf16GB.toFixed(2)} GB (${(
  (LLAMA3_70B.params * 2) /
  2 ** 30
).toFixed(2)} GiB) · ${fmt(LLAMA3_70B.layers)} layers · ${fmt(LLAMA3_70B.dModel)} wide · ${LLAMA3_70B.heads} Q / ${LLAMA3_70B.kvHeads} KV · hidden ${fmt(LLAMA3_70B.hidden)}`;
const TIED_CRATE_LINE = `tied 8B: ${fmt(LLAMA3_8B.tiedParams)} (${(LLAMA3_8B.tiedParams / 1e9).toFixed(2)}B) · saves ${fmt(LLAMA3_8B.untiedExtra)}`;
const COMMON_LINE = `no biases · untied head · θ ${fmt(LLAMA3_8B.ropeTheta)} · eps 1e-5`;

const TENDER_LINE = `Tiny Llama · ${fmt(TINY.params)} params`;
const TENDER_SHAPE = `${TINY.layers} layers · ${TINY.dModel} wide · ${TINY.heads} Q / ${TINY.kvHeads} KV · d ${TINY.headDim}`;
const TENDER_CTX = `hidden ${fmt(TINY.hidden)} · ctx ${fmt(TINY.block)} · vocab ${fmt(TINY.vocab)} raw bytes`;
const TENDER_BYTES = `float32 ${((TINY.params * 4) / 1024).toFixed(2)} KiB · KV ${
  KV.tinyBytesPerToken
} B/token, ${fmt(KV.tinyKib64)} KiB at ${fmt(TINY.block)}`;

const LAYER_EQUATION = `one layer = ${fmt(LLAMA3_8B.layerAttn)} + ${fmt(LLAMA3_8B.layerFfn)} + ${fmt(
  LLAMA3_8B.layerNorms
)} = ${fmt(LLAMA3_8B.layer)}`;
const LAYERS_EQUATION = `× ${fmt(LLAMA3_8B.layers)} = ${fmt(LLAMA3_8B.layersTotal)}`;
const ATTENTION_TOTAL = `attn ${fmt(LLAMA3_8B.layerAttn)} per layer`;
const SWIGLU_TOTAL = `3 × ${fmt((LLAMA3_8B.dModel * LLAMA3_8B.hidden) / 1)} = ${fmt(
  LLAMA3_8B.layerFfn
)} per layer`;
const TINY_NOTES = [
  `g1, g2 2 × ${fmt(LLAMA3_8B.dModel)} = ${fmt(LLAMA3_8B.layerNorms)}`,
  `Tiny layer ${fmt(TINY.layer)} (× ${TINY.layers} = ${fmt(TINY.layersTotal)})`,
];

const SLATE_LINES = [
  `loss = −ln 0.423805 = ${CANONICAL.loss.toFixed(3)} · ppl ${CANONICAL.perplexity.toFixed(2)}`,
  "dlogits = p − one-hot = [−0.576, 0.257, 0.156, 0.086, 0.052, 0.026]",
  "AdamW: β1 0.9 · β2 0.95 · eps 1e-8 · wd 0.1",
  "LR: peak 3e-4 · linear warmup → cosine to 0.1×",
];

const FOOTER_LEFT = `One job · ${fmt(LLAMA3_8B.params)} numbers · one NumPy array at a time.`;
const FOOTER_RIGHT = "Building LLM · Course 02 · Re-building Llama 3 from scratch";
const SPEC_LINE = `vocab ${fmt(LLAMA3_8B.vocab)} · ctx ${fmt(LLAMA3_8B.block)} · d_model ${fmt(
  LLAMA3_8B.dModel
)} · layers ${LLAMA3_8B.layers} · Q ${LLAMA3_8B.heads} · KV ${LLAMA3_8B.kvHeads} · d ${
  LLAMA3_8B.headDim
} · hidden ${fmt(LLAMA3_8B.hidden)} · θ ${fmt(LLAMA3_8B.ropeTheta)} · eps 1e-5 · no biases · untied head`;

const LANTERN_FACTS = [LENS_LINE, LM_HEAD_LINE, "untied: a separate table from emb", LOGITS_SHAPE, TIED_LINE];
const LEFT_CALLOUTS = [
  "wq 4,096 × 4,096",
  "wk 4,096 × 1,024",
  "wv 4,096 × 1,024",
  "wo 4,096 × 4,096",
  "32 Q heads · 8 KV heads · d 128",
  "each KV head shared by 4 Q heads",
  "scores = QKᵀ / √128",
  ATTENTION_TOTAL,
];
const RIGHT_CALLOUTS = [
  "w_gate, w_up: 4,096 → 14,336",
  "w_down: 14,336 → 4,096",
  SWIGLU_TOTAL,
  "no biases anywhere",
  LAYER_EQUATION,
  LAYERS_EQUATION,
];
const ROOM_LABELS_LEFT = [
  "RMSNorm g1",
  "Q K V",
  "−∞ ahead",
  "softmax",
  "mixer",
  "wo",
  "+ stair",
];
const ROOM_LABELS_RIGHT = ["RMSNorm g2", "w_gate", "w_up", "×", "w_down", "+ stair"];
const TOWER_ROOM_FACTS = [
  `${ROOM_LABELS_LEFT.join(" · ")}`,
  `${ROOM_LABELS_RIGHT.join(" · ")}`,
];
const VAULT_FACTS = [EMB_LINE, EMB_PICK, "ids (B, T)", TINY_EMB_LINE];
const QUAY_FACTS = [TOKEN_LINE, TOKEN_BREAKDOWN, TINY_BYTES_LINE, TOKENS_TRAINED];
const TANK_FACTS = [
  "KV cache · one pass per new token",
  KV_GQA_LINE,
  KV_MHA_LINE,
  KV_70B_LINE,
  KV_TINY_LINE,
];
const TENDER_FACTS = [TENDER_LINE, TENDER_SHAPE, TENDER_CTX, TENDER_BYTES];

/* ------------------------------------------------------------------ */
/* Seeded rough drawing props                                          */
/* ------------------------------------------------------------------ */

function ArtPaths({ paths }: { paths: ReturnType<typeof roughLine> }) {
  return (
    <g>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

const ROCK_PATHS = [
  ...roughLine(6, 874, 602, 872, { seed: "ll6-rock-top", stroke: "#6e675e", strokeWidth: 1.5, roughness: 1.8 }),
  ...roughLine(10, 902, 598, 904, { seed: "ll6-rock-mid", stroke: "#6e675e", strokeWidth: 1.2, roughness: 2 }),
  ...roughLine(28, 934, 590, 932, { seed: "ll6-rock-low", stroke: "#6e675e", strokeWidth: 1.2, roughness: 2 }),
];

const SHED_PATHS = [
  ...roughLine(10, 872, 80, 844, { seed: "ll6-shed-roof-l", stroke: "#23201c", strokeWidth: 2, roughness: 1.2 }),
  ...roughLine(80, 844, 146, 872, { seed: "ll6-shed-roof-r", stroke: "#23201c", strokeWidth: 2, roughness: 1.2 }),
  ...roughLine(18, 872, 18, 1014, { seed: "ll6-shed-wall-l", stroke: "#23201c", strokeWidth: 1.7, roughness: 1 }),
  ...roughLine(142, 880, 142, 1004, { seed: "ll6-shed-wall-r", stroke: "#23201c", strokeWidth: 1.7, roughness: 1 }),
  ...roughRect(101, 954, 33, 34, { seed: "ll6-crate-a", stroke: "#6b5218", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughRect(106, 922, 30, 28, { seed: "ll6-crate-b", stroke: "#6b5218", strokeWidth: 1.3, roughness: 1.2 }),
];

const TANK_PATHS = [
  ...roughRect(420, 876, 72, 52, { seed: "ll6-tank-k", stroke: "#6b5218", strokeWidth: 1.6, roughness: 1.2 }),
  ...roughRect(514, 876, 72, 52, { seed: "ll6-tank-v", stroke: "#6b5218", strokeWidth: 1.6, roughness: 1.2 }),
  ...roughLine(378, 934, 598, 934, { seed: "ll6-tank-cradle", stroke: "#6e675e", strokeWidth: 1.6, roughness: 1.4 }),
  ...roughLine(492, 900, 514, 900, { seed: "ll6-tank-pipe", stroke: "#6e675e", strokeWidth: 3, roughness: 0.8 }),
  ...roughLine(356, 900, 420, 900, { seed: "ll6-tank-pipe2", stroke: "#6e675e", strokeWidth: 2.4, roughness: 0.8 }),
];

const DOCK_PATHS = [
  ...roughLine(374, 1144, 600, 1144, { seed: "ll6-pier-deck", stroke: "#23201c", strokeWidth: 2.2, roughness: 1.2 }),
  ...roughLine(392, 1144, 392, 1176, { seed: "ll6-pier-p1", stroke: "#23201c", strokeWidth: 1.6, roughness: 1 }),
  ...roughLine(462, 1144, 462, 1176, { seed: "ll6-pier-p2", stroke: "#23201c", strokeWidth: 1.6, roughness: 1 }),
  ...roughLine(536, 1144, 536, 1176, { seed: "ll6-pier-p3", stroke: "#23201c", strokeWidth: 1.6, roughness: 1 }),
  ...roughLine(432, 1004, 432, 1042, { seed: "ll6-crane-post", stroke: "#6e675e", strokeWidth: 2, roughness: 1 }),
  ...roughLine(432, 1004, 512, 1010, { seed: "ll6-crane-arm", stroke: "#6e675e", strokeWidth: 2, roughness: 1 }),
  ...roughLine(438, 1008, 458, 1040, { seed: "ll6-crane-arm2", stroke: "#6e675e", strokeWidth: 1.4, roughness: 1 }),
  ...roughLine(548, 1010, 548, 1024, { seed: "ll6-crane-hook", stroke: "#6e675e", strokeWidth: 1.4, roughness: 1 }),
  ...roughRect(386, 1036, 104, 104, { seed: "ll6-crate8", stroke: "#6b5218", strokeWidth: 1.7, roughness: 1.3 }),
  ...roughRect(496, 1024, 100, 116, { seed: "ll6-crate70", stroke: "#6b5218", strokeWidth: 1.7, roughness: 1.3 }),
  ...roughLine(496, 1080, 596, 1080, { seed: "ll6-crate70-split", stroke: "#6b5218", strokeWidth: 1.2, roughness: 1 }),
  ...roughLine(406, 1098, 470, 1036, { seed: "ll6-crate8-brace", stroke: "rgba(107,82,24,0.35)", strokeWidth: 1, roughness: 1.4 }),
];

const SLATE_PATHS = [
  ...roughRect(190, 1048, 190, 150, { seed: "ll6-slate-board", stroke: "#161919", strokeWidth: 2.2, roughness: 1.5 }),
];

const BOAT_PATHS = [
  ...roughLine(22, 1062, 174, 1062, { seed: "ll6-boat-gun", stroke: "#23201c", strokeWidth: 2.2, roughness: 1.1 }),
  ...roughLine(176, 1030, 176, 1062, { seed: "ll6-boat-mast", stroke: "#23201c", strokeWidth: 1.6, roughness: 0.8 }),
];

function wedgePath(ox: number, oy: number, len: number, a0: number, a1: number) {
  const r0 = (a0 * Math.PI) / 180;
  const r1 = (a1 * Math.PI) / 180;
  return `M ${ox} ${oy} L ${ox + len * Math.cos(r0)} ${oy + len * Math.sin(r0)} L ${
    ox + len * Math.cos(r1)
  } ${oy + len * Math.sin(r1)} Z`;
}

const BEAM_START = -10;
const BEAM_SPAN = 38;
const BEAM_WEDGES = PROBS.map((p, i) => {
  const before = PROBS.slice(0, i).reduce((a, b) => a + b, 0);
  const a0 = BEAM_START + before * BEAM_SPAN;
  const a1 = a0 + p * BEAM_SPAN;
  return { word: CANONICAL.words[i], a0, a1 };
});

function roomArt(offsetY: number) {
  return (
    <g>
      <line x1={176} y1={offsetY} x2={328} y2={offsetY} stroke="#23201c" strokeWidth="2.4" />
      <line x1={176} y1={offsetY + 128} x2={330} y2={offsetY + 128} stroke="#23201c" strokeWidth="2.4" />
      <line x1={250} y1={offsetY} x2={250} y2={offsetY + 128} stroke="#6e675e" strokeWidth="1.4" strokeDasharray="4 3" />
      {/* attention room pipes */}
      <line x1={186} y1={offsetY + 22} x2={186} y2={offsetY + 60} stroke="#2f5d8c" strokeWidth="2.4" />
      <line x1={198} y1={offsetY + 22} x2={198} y2={offsetY + 60} stroke="#2f5d8c" strokeWidth="2.4" />
      <line x1={210} y1={offsetY + 22} x2={210} y2={offsetY + 60} stroke="#2f5d8c" strokeWidth="2.4" />
      <circle cx={186} cy={offsetY + 34} r={3} fill="#fbf7ee" stroke="#2f5d8c" strokeWidth="1.4" />
      <circle cx={198} cy={offsetY + 34} r={3} fill="#fbf7ee" stroke="#2f5d8c" strokeWidth="1.4" />
      <circle cx={210} cy={offsetY + 34} r={3} fill="#fbf7ee" stroke="#2f5d8c" strokeWidth="1.4" />
      {/* causal shutter triangle with shaded ahead half */}
      <path d={`M 184 ${offsetY + 64} h 56 l -28 26 z`} fill="#fbf7ee" stroke="#23201c" strokeWidth="1.5" />
      <path d={`M 212 ${offsetY + 64} h 28 l -28 26 z`} fill="rgba(35,32,28,0.28)" />
      <path d={`M 184 ${offsetY + 64} h 56 l -28 26 z`} fill="none" stroke="#23201c" strokeWidth="1.5" />
      <g stroke="#6e675e" strokeWidth="1.1">
        <line x1={186} y1={offsetY + 102} x2={230} y2={offsetY + 92} />
        <line x1={186} y1={offsetY + 102} x2={226} y2={offsetY + 112} />
      </g>
      <circle cx={236} cy={offsetY + 102} r={6} fill="#e3c271" stroke="#6b5218" strokeWidth="1.3" />
      {/* swiglu room sluice */}
      <line x1={258} y1={offsetY + 22} x2={290} y2={offsetY + 22} stroke="#2f5d8c" strokeWidth="2.2" />
      <line x1={258} y1={offsetY + 44} x2={290} y2={offsetY + 44} stroke="#2f5d8c" strokeWidth="2.2" />
      <line x1={290} y1={offsetY + 22} x2={290} y2={offsetY + 44} stroke="#2f5d8c" strokeWidth="2.2" />
      <circle cx={290} cy={offsetY + 22} r={6} fill="#fbf7ee" stroke="#2f5d8c" strokeWidth="1.5" />
      <line x1={290} y1={offsetY + 44} x2={322} y2={offsetY + 62} stroke="#2f5d8c" strokeWidth="2.2" />
      <path d={`M 310 ${offsetY + 56} l 12 6 l -12 6`} fill="none" stroke="#2f5d8c" strokeWidth="1.6" />
      <line x1={314} y1={offsetY + 72} x2={314} y2={offsetY + 88} stroke="#23201c" strokeWidth="1.8" />
      <path d={`M 308 ${offsetY + 82} l 6 8 l 6 -8`} fill="none" stroke="#23201c" strokeWidth="1.6" />
      <rect x={300} y={offsetY + 88} width={34} height={16} rx={2} fill="#fbf7ee" stroke="#23201c" strokeWidth="1.3" />
      <line x1={176} y1={offsetY + 116} x2={330} y2={offsetY + 116} stroke="#2f5d8c" strokeWidth="2" />
      <path d={`M 246 ${offsetY + 112} v 8 M 242 ${offsetY + 116} h 8`} stroke="#2f5d8c" strokeWidth="1.6" />
      <path d={`M 322 ${offsetY + 112} v 8 M 318 ${offsetY + 116} h 8`} stroke="#2f5d8c" strokeWidth="1.6" />
    </g>
  );
}

/* ------------------------------------------------------------------ */
/* Wide poster (608-unit sheet)                                        */
/* ------------------------------------------------------------------ */

const WIDE_PLAQUE_STYLE = (p: Plaque): CSSProperties => ({
  left: p.wide.x,
  top: p.wide.y,
});

function PlaqueButton({
  p,
  active,
  pinned,
  registerRef,
  onFocusPlaque,
  onClickPlaque,
  onHoverPlaque,
  onKeyPlaque,
  mode,
}: {
  p: Plaque;
  active: boolean;
  pinned: boolean;
  registerRef: (letter: string, el: HTMLButtonElement | null) => void;
  onFocusPlaque: (letter: string) => void;
  onClickPlaque: (letter: string) => void;
  onHoverPlaque: (letter: string, pointerType: string) => void;
  onKeyPlaque: (e: KeyboardEvent<HTMLButtonElement>, letter: string) => void;
  mode: "wide" | "stack";
}) {
  return (
    <button
      type="button"
      ref={(el) => registerRef(p.letter, el)}
      className={`ll6-3-plaque${active ? " is-active" : ""}${pinned ? " is-pinned" : ""} ll6-3-plaque-${mode}`}
      style={
        {
          ...(mode === "wide" ? WIDE_PLAQUE_STYLE(p) : {}),
          "--ll6-3-i": p.letter.charCodeAt(0) - 65,
        } as CSSProperties
      }
      aria-label={p.aria}
      aria-pressed={pinned}
      tabIndex={active ? 0 : -1}
      onFocus={() => onFocusPlaque(p.letter)}
      onClick={() => onClickPlaque(p.letter)}
      onPointerEnter={(e: ReactPointerEvent<HTMLButtonElement>) => onHoverPlaque(p.letter, e.pointerType)}
      onKeyDown={(e) => onKeyPlaque(e, p.letter)}
    >
      <span className="ll6-3-plate">
        <span className="ll6-3-plate-letter">{p.letter}</span>
        <span className="ll6-3-plate-title">{p.title}</span>
        <span className="ll6-3-screw ll6-3-screw-a" aria-hidden="true" />
        <span className="ll6-3-screw ll6-3-screw-b" aria-hidden="true" />
      </span>
    </button>
  );
}

function WideArt() {
  return (
    <svg className="ll6-3-art" viewBox="0 0 608 1256" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="ll6Sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="rgba(246,231,196,0.8)" />
          <stop offset="70%" stopColor="rgba(246,231,196,0.25)" />
          <stop offset="100%" stopColor="rgba(246,231,196,0)" />
        </linearGradient>
      </defs>

      <rect x="0" y="0" width="608" height="360" fill="url(#ll6Sky)" />
      <ArtPaths
        paths={roughEllipse(402, 166, 96, 96, {
          seed: "ll6-sun",
          stroke: "rgba(200,150,50,0.45)",
          strokeWidth: 1.3,
          roughness: 1.6,
        })}
      />
      <circle cx="402" cy="166" r="42" fill="rgba(246,214,74,0.3)" />
      <g fill="none" stroke="#6e675e" strokeWidth="1.3" strokeLinecap="round">
        <path d="M 66 124 C 72 118, 78 118, 84 124" />
        <path d="M 88 136 C 94 131, 100 131, 106 136" />
        <path d="M 52 150 C 57 145, 62 145, 68 150" />
      </g>

      {/* Brass eyelet and twine loop */}
      <path
        d="M 304 18 C 288 4, 270 2, 254 10 M 304 18 C 320 4, 338 2, 354 10"
        fill="none"
        stroke="#8a7448"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      <circle cx="304" cy="18" r="7" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.6" />
      <circle cx="304" cy="18" r="2.6" fill="#fbf7ee" stroke="#6b5218" strokeWidth="1" />

      {/* Prompt pennant */}
      <line x1="196" y1="146" x2="196" y2="112" stroke="#23201c" strokeWidth="2" strokeLinecap="round" />
      <path d="M 196 112 L 48 112 L 64 123 L 48 134 L 196 134 Z" fill="#f4eee0" stroke="#6e675e" strokeWidth="1.2" />

      {/* Lantern room */}
      <g>
        <line x1="250" y1="130" x2="250" y2="116" stroke="#23201c" strokeWidth="2" />
        <path d="M 186 160 L 250 130 L 314 160 Z" fill="#d9b45a" stroke="#23201c" strokeWidth="2" strokeLinejoin="round" />
        <path d="M 190 156 H 310" stroke="#23201c" strokeWidth="2.2" strokeLinecap="round" />
        <line x1="196" y1="156" x2="196" y2="162" stroke="#23201c" strokeWidth="1.6" />
        <line x1="250" y1="148" x2="250" y2="162" stroke="#23201c" strokeWidth="1.6" />
        <line x1="304" y1="156" x2="304" y2="162" stroke="#23201c" strokeWidth="1.6" />
        <rect x="202" y="162" width="96" height="76" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
        <g stroke="#6e675e" strokeWidth="1.1">
          <line x1="226" y1="162" x2="226" y2="238" />
          <line x1="274" y1="162" x2="274" y2="238" />
          <line x1="202" y1="190" x2="298" y2="190" />
          <line x1="202" y1="216" x2="298" y2="216" />
        </g>
        {/* faceted lens */}
        <path d="M 250 170 L 276 198 L 250 226 L 224 198 Z" fill="#f6d64a" stroke="#6b5218" strokeWidth="1.8" />
        <path d="M 250 170 V 226 M 224 198 H 276" stroke="#b08a3c" strokeWidth="1" />
        <line x1="212" y1="178" x2="288" y2="218" stroke="#23201c" strokeWidth="1.6" strokeLinecap="round" />
        <circle cx="212" cy="178" r="3" fill="#d9b45a" stroke="#6b5218" strokeWidth="1" />
        <rect x="190" y="236" width="120" height="8" fill="#23201c" />
      </g>

      {/* Six-ray sampling beam */}
      <g className="ll6-3-beamdraw">
        {BEAM_WEDGES.map((w, i) => (
          <path
            key={w.word}
            d={wedgePath(250, 198, 238, w.a0, w.a1)}
            fill="#f6d64a"
            fillOpacity={0.12 + i * 0.025}
            stroke="#b08a3c"
            strokeWidth="0.9"
          />
        ))}
        <path
          d="M 402 292 C 432 296, 458 286, 463 260"
          fill="none"
          stroke="#6e675e"
          strokeWidth="1.2"
          strokeDasharray="5 4"
          strokeLinecap="round"
        />
        <path d="M 457 261 L 464 251 L 471 260" fill="none" stroke="#6e675e" strokeWidth="1.2" strokeLinecap="round" />
      </g>

      {/* Tower shaft */}
      <g className="ll6-3-towerdraw">
        <path
          className="ll6-3-toweroutline"
          pathLength={1}
          d="M 176 238 L 324 238 L 342 830 L 158 830 Z"
          fill="#fbf7ee"
          stroke="#23201c"
          strokeWidth="2"
          strokeLinejoin="round"
        />
        <path d="M 158 830 L 176 238" fill="none" stroke="#6e675e" strokeWidth="3.2" />
        <g stroke="#c9b98f" strokeWidth="1.1">
          {Array.from({ length: 17 }, (_, i) => {
            const y = 260 + i * 34;
            const inset = 18 + (i * 0.4);
            return <line key={i} x1={176 + inset} y1={y} x2={176 + inset + 16 - (i % 3) * 3} y2={y} />;
          })}
        </g>
        {/* floor cutaways */}
        <rect x="176" y="340" width="152" height="128" fill="#fbf7ee" stroke="#6e675e" strokeWidth="1.2" />
        <rect x="176" y="596" width="152" height="128" fill="#fbf7ee" stroke="#6e675e" strokeWidth="1.2" />
        {roomArt(340)}
        {roomArt(596)}
        <g fill="#6e675e">
          <circle cx="250" cy="516" r="2" />
          <circle cx="250" cy="524" r="2" />
          <circle cx="250" cy="532" r="2" />
        </g>
        <path d="M 342 482 V 590 M 336 482 H 346 M 336 590 H 346" fill="none" stroke="#6e675e" strokeWidth="1.4" />
        {/* residual stair */}
        <path
          d="M 250 842 V 760 L 286 760 V 684 L 214 684 V 624 L 292 624 V 530 L 214 530 V 450 L 296 450 V 372 L 212 372 V 258 L 250 258 V 236"
          fill="none"
          stroke="#2f5d8c"
          strokeWidth="2.3"
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        <g stroke="#2f5d8c" strokeWidth="1.7" strokeLinecap="round">
          <path d="M 242 704 H 250 M 246 700 V 708" />
          <path d="M 242 644 H 250 M 246 640 V 648" />
          <path d="M 242 550 H 250 M 246 546 V 554" />
          <path d="M 242 470 H 250 M 246 466 V 474" />
          <path d="M 242 392 H 250 M 246 388 V 396" />
        </g>
      </g>

      {/* Breakwater rocks + base vault */}
      <g>
        <path
          d="M 4 878 L 40 862 L 92 870 L 142 858 L 404 858 L 510 866 L 560 860 L 604 878 L 596 940 L 420 946 L 352 934 L 150 938 L 38 944 Z"
          fill="#e9e1cf"
          stroke="#6e675e"
          strokeWidth="1.4"
        />
        <ArtPaths paths={ROCK_PATHS} />
        <rect x="150" y="842" width="202" height="88" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
        <g stroke="#c9b98f" strokeWidth="1.1">
          <line x1="154" y1="860" x2="348" y2="860" />
          <line x1="154" y1="878" x2="348" y2="878" />
          <line x1="154" y1="896" x2="348" y2="896" />
          <line x1="154" y1="914" x2="348" y2="914" />
        </g>
        <path d="M 330 842 V 816 L 356 816" fill="none" stroke="#6e675e" strokeWidth="1.6" />
        <line x1="356" y1="816" x2="356" y2="842" stroke="#6e675e" strokeWidth="1.2" />
        <rect x="338" y="830" width="14" height="12" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.1" />
      </g>

      {/* Quay warehouse */}
      <g>
        <polygon points="10,872 80,844 146,872" fill="#d9b45a" stroke="#23201c" strokeWidth="1.8" strokeLinejoin="round" />
        <rect x="18" y="872" width="124" height="142" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" />
        <line x1="18" y1="1000" x2="142" y2="1000" stroke="#23201c" strokeWidth="1.5" />
        <ArtPaths paths={SHED_PATHS} />
        <circle cx="128" cy="862" r="5" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.3" />
        <line x1="128" y1="867" x2="128" y2="880" stroke="#23201c" strokeWidth="1.1" />
      </g>

      {/* Oil tanks */}
      <g>
        <ellipse cx="456" cy="878" rx="36" ry="9" fill="#e3c271" stroke="#6b5218" strokeWidth="1.4" />
        <ellipse cx="550" cy="878" rx="36" ry="9" fill="#e3c271" stroke="#6b5218" strokeWidth="1.4" />
        <rect x="420" y="878" width="72" height="52" fill="#e3c271" stroke="#6b5218" strokeWidth="1.4" />
        <rect x="514" y="878" width="72" height="52" fill="#e3c271" stroke="#6b5218" strokeWidth="1.4" />
        <ellipse cx="456" cy="930" rx="36" ry="8" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.4" />
        <ellipse cx="550" cy="930" rx="36" ry="8" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.4" />
        <ArtPaths paths={TANK_PATHS} />
      </g>

      {/* Water */}
      <g fill="none" stroke="#2f5d8c" strokeLinecap="round">
        {Array.from({ length: 9 }, (_, i) => {
          const y = 966 + i * 28;
          const x = (i % 3) * 34;
          return (
            <path
              key={i}
              d={`M ${x} ${y} q 14 -5 28 0 t 28 0 t 28 0 t 28 0`}
              strokeWidth="1.1"
              opacity={0.34 - i * 0.015}
            />
          );
        })}
        <path d="M 412 948 h 168 M 431 958 h 138 M 446 968 h 112" strokeWidth="1.1" opacity="0.35" />
        <path d="M 44 1122 h 108 M 62 1134 h 82 M 80 1146 h 56" strokeWidth="1.1" opacity="0.35" />
      </g>

      {/* Tender rowboat + tow line */}
      <g>
        <path
          d="M 22 1062 L 176 1062 L 158 1104 L 44 1104 Z"
          fill="#f4eee0"
          stroke="#23201c"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
        <polygon points="164,1040 176,1040 176,1056 164,1056" fill="#f6d64a" stroke="#6b5218" strokeWidth="1.2" />
        <line x1="164" y1="1040" x2="164" y2="1032" stroke="#6e675e" strokeWidth="1.2" />
        <path d="M 196 1006 C 228 1004, 262 1008, 286 1032" fill="none" stroke="#8a7448" strokeWidth="1.6" />
        <ArtPaths paths={BOAT_PATHS} />
      </g>

      {/* Towed spec tag */}
      <path
        d="M 190 940 L 350 940 L 370 960 L 370 1028 L 356 1038 L 190 1038 Z"
        fill="#f4eee0"
        stroke="#8a7448"
        strokeWidth="1.3"
      />

      {/* Slate */}
      <g>
        <ArtPaths paths={SLATE_PATHS} />
        <path d="M 190 1048 H 380 V 1198 H 190 Z" fill="#2e3433" />
        <ArtPaths
          paths={roughRect(190, 1048, 190, 150, {
            seed: "ll6-slate-edge",
            stroke: "#161919",
            strokeWidth: 2.2,
            roughness: 1.5,
          })}
        />
        <line x1="200" y1="1190" x2="370" y2="1190" stroke="rgba(246,241,228,0.25)" strokeWidth="1.2" />
      </g>

      {/* Pier and crates */}
      <g>
        <rect x="386" y="1036" width="104" height="104" fill="#f4eee0" stroke="#6b5218" strokeWidth="1.7" />
        <rect x="496" y="1024" width="100" height="116" fill="#f4eee0" stroke="#6b5218" strokeWidth="1.7" />
        <ArtPaths paths={DOCK_PATHS} />
      </g>
    </svg>
  );
}

function WideLabels({ active, sheetClass, ...handlers }: PosterHandlers & { sheetClass: string }) {
  const leaderStart = (p: Plaque) => ({ x: p.wide.x + 18, y: p.wide.y + 22 });
  const current = PLAQUES.find((p) => p.letter === active) ?? PLAQUES[0];
  return (
    <div className={sheetClass} onPointerLeave={handlers.onSheetLeave}>
      <div className="ll6-3-canvas">
        <WideArt />

        <header className="ll6-3-head">
          <p className="ll6-3-title">Llama 3, on one page</p>
          <p className="ll6-3-subtitle">A keeper&apos;s field guide to the 8B guesser.</p>
          <p className="ll6-3-hint">Tap or hover a plaque for the keeper&apos;s note.</p>
        </header>
        <p className="ll6-3-cornerstamp">Building LLM · Course 02 · Lesson 6</p>

        <span className="ll6-3-pennant">{PROMPT}</span>
        <span className="ll6-3-ids">ids (B, T)</span>

        <div className="ll6-3-lanternnotes">
          {LANTERN_FACTS.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>
        <p className="ll6-3-lensnote">{TURNING_LENS}</p>

        <p className="ll6-3-beamlogits">{LOGIT_LINE}</p>
        <ul className="ll6-3-wideodds" aria-label="Next-token odds at T = 1">
          {ODDS.map((line, i) => (
            <li key={i}>{line}</li>
          ))}
        </ul>
        <span className="ll6-3-ulabel">u = 0.6370</span>
        <div className="ll6-3-beamsample">
          <p>{SAMPLING_LINE}</p>
          <p>{GREEDY_LINE}</p>
        </div>

        <div className="ll6-3-leftcallouts">
          {LEFT_CALLOUTS.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>
        <div className="ll6-3-rightcallouts">
          {RIGHT_CALLOUTS.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>

        <WideFloorLabels top={340} />
        <WideFloorLabels top={596} />

        <span className="ll6-3-floorbracket">× 32 layers</span>
        <div className="ll6-3-residualnotes">
          <p className="ll6-3-residuallabel">residual stream: x + edit</p>
          {TINY_NOTES.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>

        <div className="ll6-3-vaultlabels">
          {VAULT_FACTS.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>
        <div className="ll6-3-quaylabels">
          {QUAY_FACTS.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>
        <span className="ll6-3-tankletter ll6-3-tankletter-k">K</span>
        <span className="ll6-3-tankletter ll6-3-tankletter-v">V</span>
        <div className="ll6-3-tanklabels">
          {TANK_FACTS.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>

        <div className="ll6-3-crate ll6-3-crate-8b">
          <p className="ll6-3-cratehead">8B · Llama 3</p>
          <p>{CRATE_8B_LINE}</p>
        </div>
        <div className="ll6-3-crate ll6-3-crate-70b">
          <p className="ll6-3-cratehead">70B · Llama 3</p>
          <p>{CRATE_70B_LINE}</p>
        </div>
        <div className="ll6-3-docknotes">
          <p>{TIED_CRATE_LINE}</p>
          <p>{COMMON_LINE}</p>
        </div>

        <span className="ll6-3-boatlabel">{TENDER_LINE}</span>
        <div className="ll6-3-towtag">
          <p>{TENDER_SHAPE}</p>
          <p>{TENDER_CTX}</p>
          <p>{TENDER_BYTES}</p>
        </div>

        <div className="ll6-3-slatelines">
          {SLATE_LINES.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>

        <svg
          className="ll6-3-leaders"
          viewBox="0 0 608 1256"
          aria-hidden="true"
          focusable="false"
        >
          {PLAQUES.map((p) => {
            const start = leaderStart(p);
            return (
              <g key={p.letter}>
                <line
                  className={`ll6-3-leader${active === p.letter ? " is-lit" : ""}`}
                  x1={p.target.x}
                  y1={p.target.y}
                  x2={start.x}
                  y2={start.y}
                />
                <circle
                  className={`ll6-3-leader-dot${active === p.letter ? " is-lit" : ""}`}
                  cx={p.target.x}
                  cy={p.target.y}
                  r="2.4"
                />
              </g>
            );
          })}
        </svg>

        <div className="ll6-3-plaque-layer" role="group" aria-label="Field guide plaques">
          {PLAQUES.map((p) => (
            <PlaqueButton
              key={p.letter}
              p={p}
              active={active === p.letter}
              pinned={handlers.pinned === p.letter}
              registerRef={handlers.registerRef}
              onFocusPlaque={handlers.onFocusPlaque}
              onClickPlaque={handlers.onClickPlaque}
              onHoverPlaque={handlers.onHoverPlaque}
              onKeyPlaque={handlers.onKeyPlaque}
              mode="wide"
            />
          ))}
        </div>
      </div>

      <div className="ll6-3-logbook">
        <LogbookBg />
        <div className="ll6-3-logbook-inner">
          <div className="ll6-3-logpage ll6-3-logpage-left">
            <p className="ll6-3-loghead">You built it</p>
            <Checklist />
          </div>
          <div className="ll6-3-logpage ll6-3-logpage-right">
            <ReminderCard plaque={current} />
          </div>
        </div>
      </div>

      <footer className="ll6-3-footer">
        <div className="ll6-3-footer-row">
          <span>{FOOTER_LEFT}</span>
          <span>{FOOTER_RIGHT}</span>
        </div>
        <p className="ll6-3-spec">{SPEC_LINE}</p>
      </footer>

      <span className="ll6-3-crease ll6-3-crease-1" aria-hidden="true" />
      <span className="ll6-3-crease ll6-3-crease-2" aria-hidden="true" />
      <span className="ll6-3-foldtick ll6-3-foldtick-1" aria-hidden="true" />
      <span className="ll6-3-foldtick ll6-3-foldtick-2" aria-hidden="true" />
      <span className="ll6-3-dogear" aria-hidden="true" />
    </div>
  );
}

function WideFloorLabels({ top }: { top: number }) {
  return (
    <div className="ll6-3-floorlabels" style={{ top }} aria-hidden="true">
      <span className="ll6-3-roomlabel ll6-3-f-rms1">RMSNorm g1</span>
      <span className="ll6-3-roomlabel ll6-3-f-qkv">Q K V</span>
      <span className="ll6-3-roomlabel ll6-3-f-inf">−∞ ahead</span>
      <span className="ll6-3-roomlabel ll6-3-f-soft">softmax</span>
      <span className="ll6-3-roomlabel ll6-3-f-mixer">mixer</span>
      <span className="ll6-3-roomlabel ll6-3-f-wo">wo</span>
      <span className="ll6-3-roomlabel ll6-3-f-plusl">+ stair</span>
      <span className="ll6-3-roomlabel ll6-3-f-rms2">RMSNorm g2</span>
      <span className="ll6-3-roomlabel ll6-3-f-gate">w_gate</span>
      <span className="ll6-3-roomlabel ll6-3-f-up">w_up</span>
      <span className="ll6-3-roomlabel ll6-3-f-times">×</span>
      <span className="ll6-3-roomlabel ll6-3-f-down">w_down</span>
      <span className="ll6-3-roomlabel ll6-3-f-plusr">+ stair</span>
      <span className="ll6-3-roomlabel ll6-3-f-floor">{top === 340 ? "floor 31" : "floor 0"}</span>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Shared logbook pieces                                               */
/* ------------------------------------------------------------------ */

function CheckIcon() {
  return (
    <span className="ll6-3-checkbox" aria-hidden="true">
      <svg viewBox="0 0 18 18" focusable="false">
        <path
          d="M 4 9.5 L 7.6 13 L 14 4.8"
          fill="none"
          stroke="#1f5536"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </span>
  );
}

function Checklist() {
  return (
    <ul className="ll6-3-checklist">
      {CHECKLIST.map((item, i) => (
        <li key={i}>
          <CheckIcon />
          <span>{item}</span>
        </li>
      ))}
    </ul>
  );
}

function ReminderCard({ plaque }: { plaque: Plaque }) {
  return (
    <div className="ll6-3-card" role="status" aria-live="polite" aria-atomic="true">
      <span className="ll6-3-bulldog" aria-hidden="true">
        <svg viewBox="0 0 46 30" focusable="false">
          <rect x="6" y="8" width="34" height="18" rx="4" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.6" />
          <rect x="13" y="2" width="20" height="12" rx="4" fill="none" stroke="#6b5218" strokeWidth="1.8" />
          <circle cx="14" cy="17" r="2" fill="#6b5218" />
          <circle cx="32" cy="17" r="2" fill="#6b5218" />
        </svg>
      </span>
      <div key={plaque.letter} className="ll6-3-cardinner">
        <p className="ll6-3-cardhead">
          Keeper&apos;s note · {plaque.letter} — {plaque.title}
        </p>
        <p className="ll6-3-cardbody">{plaque.reminder}</p>
      </div>
    </div>
  );
}

function LogbookBg() {
  return (
    <svg
      className="ll6-3-logbook-bg"
      viewBox="0 0 608 400"
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M 24 12 C 120 2, 250 4, 302 16 L 302 386 C 248 374, 120 376, 24 388 Z"
        fill="#f4eee0"
        stroke="#6e675e"
        strokeWidth="1.4"
      />
      <path
        d="M 304 16 C 356 4, 488 2, 584 12 L 584 388 C 488 376, 356 374, 304 386 Z"
        fill="#f4eee0"
        stroke="#6e675e"
        strokeWidth="1.4"
      />
      <path d="M 302 16 L 302 386" stroke="#c9b98f" strokeWidth="8" opacity="0.5" />
      <path d="M 526 4 L 542 4 L 534 58 L 526 48 L 518 58 Z" fill="#c8462f" />
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/* Stacked poster (< 560px)                                            */
/* ------------------------------------------------------------------ */

function StackArtSky() {
  return (
    <svg className="ll6-3-vart" viewBox="0 0 480 240" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="ll6SkyStack" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="rgba(246,231,196,0.8)" />
          <stop offset="100%" stopColor="rgba(246,231,196,0)" />
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="480" height="240" fill="url(#ll6SkyStack)" />
      <circle cx="338" cy="120" r="38" fill="rgba(246,214,74,0.3)" />
      <g fill="none" stroke="#6e675e" strokeWidth="1.2" strokeLinecap="round">
        <path d="M 40 54 C 46 48, 52 48, 58 54" />
        <path d="M 66 68 C 72 63, 78 63, 84 68" />
      </g>
      <line x1="150" y1="112" x2="150" y2="72" stroke="#23201c" strokeWidth="2" />
      <path d="M 150 72 L 24 72 L 40 84 L 24 96 L 150 96 Z" fill="#f4eee0" stroke="#6e675e" strokeWidth="1.2" />
      <line x1="200" y1="104" x2="200" y2="86" stroke="#23201c" strokeWidth="2" />
      <path d="M 144 126 L 200 98 L 256 126 Z" fill="#d9b45a" stroke="#23201c" strokeWidth="2" strokeLinejoin="round" />
      <path d="M 146 122 H 254" stroke="#23201c" strokeWidth="2" />
      <rect x="156" y="126" width="88" height="86" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
      <g stroke="#6e675e" strokeWidth="1.1">
        <line x1="178" y1="126" x2="178" y2="212" />
        <line x1="222" y1="126" x2="222" y2="212" />
        <line x1="156" y1="154" x2="244" y2="154" />
        <line x1="156" y1="182" x2="244" y2="182" />
      </g>
      <path d="M 200 140 L 222 168 L 200 196 L 178 168 Z" fill="#f6d64a" stroke="#6b5218" strokeWidth="1.7" />
      <path d="M 200 140 V 196 M 178 168 H 222" stroke="#b08a3c" strokeWidth="1" />
      {BEAM_WEDGES.map((w, i) => (
        <path
          key={w.word}
          d={wedgePath(200, 168, 220, w.a0, w.a1)}
          fill="#f6d64a"
          fillOpacity={0.12 + i * 0.025}
          stroke="#b08a3c"
          strokeWidth="0.9"
        />
      ))}
      <line x1="200" y1="212" x2="200" y2="240" stroke="#23201c" strokeWidth="3" />
    </svg>
  );
}

function StackArtTower() {
  return (
    <svg className="ll6-3-vart" viewBox="0 0 480 360" aria-hidden="true" focusable="false">
      <path d="M 146 10 H 334 L 354 344 H 126 Z" fill="#fbf7ee" stroke="#23201c" strokeWidth="2" />
      <line x1="126" y1="344" x2="146" y2="10" stroke="#6e675e" strokeWidth="3.2" />
      <g transform="translate(48, 42) scale(1.06)">
        {roomArt(0)}
        {roomArt(176)}
      </g>
      <g fill="#6e675e">
        <circle cx="252" cy="230" r="2" />
        <circle cx="252" cy="238" r="2" />
        <circle cx="252" cy="246" r="2" />
      </g>
      <path
        d="M 240 334 V 274 L 280 274 V 232 L 210 232 V 196 L 286 196 V 160 L 210 160 V 148 L 296 148 V 100 L 210 100 V 62 L 252 62 V 28"
        fill="none"
        stroke="#2f5d8c"
        strokeWidth="2.4"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <g stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round">
        <path d="M 244 250 H 252 M 248 246 V 254" />
        <path d="M 244 214 H 252 M 248 210 V 218" />
        <path d="M 244 178 H 252 M 248 174 V 182" />
        <path d="M 244 124 H 252 M 248 120 V 128" />
      </g>
    </svg>
  );
}

function StackArtQuay() {
  return (
    <svg className="ll6-3-vart" viewBox="0 0 480 300" aria-hidden="true" focusable="false">
      <path
        d="M 6 64 L 60 50 L 132 58 L 192 46 L 344 46 L 432 54 L 472 64 L 466 126 L 360 138 L 200 128 L 56 136 Z"
        fill="#e9e1cf"
        stroke="#6e675e"
        strokeWidth="1.3"
      />
      <polygon points="16,74 72,48 128,74" fill="#d9b45a" stroke="#23201c" strokeWidth="1.7" />
      <rect x="24" y="74" width="96" height="120" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" />
      <rect x="128" y="58" width="154" height="64" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" />
      <ellipse cx="330" cy="64" rx="26" ry="7" fill="#e3c271" stroke="#6b5218" strokeWidth="1.3" />
      <ellipse cx="392" cy="64" rx="26" ry="7" fill="#e3c271" stroke="#6b5218" strokeWidth="1.3" />
      <rect x="304" y="64" width="52" height="42" fill="#e3c271" stroke="#6b5218" strokeWidth="1.3" />
      <rect x="366" y="64" width="52" height="42" fill="#e3c271" stroke="#6b5218" strokeWidth="1.3" />
      <ellipse cx="330" cy="106" rx="26" ry="7" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.3" />
      <ellipse cx="392" cy="106" rx="26" ry="7" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.3" />
      <line x1="268" y1="84" x2="304" y2="84" stroke="#6e675e" strokeWidth="2.2" />
      <g fill="none" stroke="#2f5d8c" strokeWidth="1.1" strokeLinecap="round" opacity="0.4">
        <path d="M 8 152 q 12 -5 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0" />
        <path d="M 40 182 q 12 -5 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0" />
        <path d="M 6 236 q 12 -5 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0" />
        <path d="M 60 266 q 12 -5 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0 t 24 0" />
      </g>
      <path d="M 150 214 C 180 212, 206 218, 226 244" fill="none" stroke="#8a7448" strokeWidth="1.5" />
      <path d="M 276 208 L 306 208 L 318 220 L 318 270 L 276 270 Z" fill="#f4eee0" stroke="#8a7448" strokeWidth="1.2" />
      <rect x="322" y="202" width="68" height="72" fill="#f4eee0" stroke="#6b5218" strokeWidth="1.5" />
      <rect x="404" y="192" width="64" height="82" fill="#f4eee0" stroke="#6b5218" strokeWidth="1.5" />
      <line x1="404" y1="232" x2="468" y2="232" stroke="#6b5218" strokeWidth="1.1" />
      <path d="M 46 214 L 162 214 L 148 250 L 64 250 Z" fill="#f4eee0" stroke="#23201c" strokeWidth="1.7" />
      <polygon points="152,196 162,196 162,210 152,210" fill="#f6d64a" stroke="#6b5218" strokeWidth="1.1" />
      <line x1="152" y1="196" x2="152" y2="188" stroke="#6e675e" strokeWidth="1.1" />
      <line x1="324" y1="274" x2="474" y2="274" stroke="#23201c" strokeWidth="2" />
    </svg>
  );
}

function StackArtSlate() {
  return (
    <svg className="ll6-3-vart" viewBox="0 0 480 120" aria-hidden="true" focusable="false">
      <path
        d="M 4 62 L 86 46 L 206 54 L 330 44 L 420 54 L 476 68 L 470 110 L 360 118 L 190 112 L 52 116 Z"
        fill="#e9e1cf"
        stroke="#6e675e"
        strokeWidth="1.3"
      />
      <g fill="none" stroke="#2f5d8c" strokeWidth="1.1" strokeLinecap="round" opacity="0.35">
        <path d="M 18 84 q 12 -5 24 0 t 24 0 t 24 0 t 24 0" />
        <path d="M 336 86 q 12 -5 24 0 t 24 0 t 24 0 t 24 0" />
      </g>
    </svg>
  );
}

const STACK_SECTIONS: Array<{
  key: PosterStack;
  art: () => React.ReactElement;
  labels: React.ReactNode;
}> = [
  {
    key: "sky",
    art: StackArtSky,
    labels: (
      <div className="ll6-3-stacklabels">
        <div className="ll6-3-stackgroup">
          <p className="ll6-3-stackline">“{PROMPT}” · ids (B, T)</p>
          {LANTERN_FACTS.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
          <p className="ll6-3-stackline">{TURNING_LENS}</p>
        </div>
        <div className="ll6-3-stackgroup">
          <p className="ll6-3-stackline">{LOGIT_LINE}</p>
          <ul className="ll6-3-oddsgrid" aria-label="Next-token odds at T = 1">
            {ODDS.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
          <p className="ll6-3-stackline">{SAMPLING_LINE}</p>
          <p className="ll6-3-stackline">{GREEDY_LINE}</p>
        </div>
      </div>
    ),
  },
  {
    key: "tower",
    art: StackArtTower,
    labels: (
      <div className="ll6-3-stacklabels">
        <div className="ll6-3-stackgroup">
          {TOWER_ROOM_FACTS.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
          <p className="ll6-3-stackline">residual stream: x + edit · × 32 layers</p>
          <p className="ll6-3-stackline">floor 31 · floor 0</p>
          {TINY_NOTES.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
        </div>
        <div className="ll6-3-stackgroup">
          {LEFT_CALLOUTS.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
          {RIGHT_CALLOUTS.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
        </div>
      </div>
    ),
  },
  {
    key: "quay",
    art: StackArtQuay,
    labels: (
      <div className="ll6-3-stacklabels">
        <div className="ll6-3-stackgroup">
          {[...VAULT_FACTS, ...QUAY_FACTS].map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
        </div>
        <div className="ll6-3-stackgroup">
          {TANK_FACTS.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
        </div>
        <div className="ll6-3-stackgroup">
          <p className="ll6-3-stackline">
            <strong>8B · Llama 3</strong> — {CRATE_8B_LINE}
          </p>
          <p className="ll6-3-stackline">
            <strong>70B · Llama 3</strong> — {CRATE_70B_LINE}
          </p>
          <p className="ll6-3-stackline">{TIED_CRATE_LINE}</p>
          <p className="ll6-3-stackline">{COMMON_LINE}</p>
        </div>
        <div className="ll6-3-stackgroup">
          {TENDER_FACTS.map((line, i) => (
            <p key={i} className="ll6-3-stackline">
              {line}
            </p>
          ))}
        </div>
      </div>
    ),
  },
  {
    key: "slate",
    art: StackArtSlate,
    labels: (
      <div className="ll6-3-stacklabels">
        <div className="ll6-3-stacksalate">
          {SLATE_LINES.map((line, i) => (
            <p key={i}>{line}</p>
          ))}
        </div>
      </div>
    ),
  },
];

function PosterStack({ active, sheetClass, ...handlers }: PosterHandlers & { sheetClass: string }) {
  const current = PLAQUES.find((p) => p.letter === active) ?? PLAQUES[0];
  return (
    <div className={sheetClass} onPointerLeave={handlers.onSheetLeave} role="group" aria-label="Field guide plaques">
      <header className="ll6-3-stackhead">
        <p className="ll6-3-stacktitle">Llama 3, on one page</p>
        <p className="ll6-3-stacksubtitle">A keeper&apos;s field guide to the 8B guesser.</p>
        <p className="ll6-3-cornerstamp">Building LLM · Course 02 · Lesson 6</p>
        <p className="ll6-3-stackhint">Tap or hover a plaque for the keeper&apos;s note.</p>
      </header>

      {STACK_SECTIONS.map((section) => (
        <section key={section.key} className="ll6-3-vignette" aria-label={`${section.key} vignette`}>
          {section.art()}
          {section.labels}
          <div className="ll6-3-plaque-row">
            {PLAQUES.filter((p) => p.stack === section.key).map((p) => (
              <PlaqueButton
                key={p.letter}
                p={p}
                active={active === p.letter}
                pinned={handlers.pinned === p.letter}
                registerRef={handlers.registerRef}
                onFocusPlaque={handlers.onFocusPlaque}
                onClickPlaque={handlers.onClickPlaque}
                onHoverPlaque={handlers.onHoverPlaque}
                onKeyPlaque={handlers.onKeyPlaque}
                mode="stack"
              />
            ))}
          </div>
        </section>
      ))}

      <section className="ll6-3-stacklog" aria-label="Keeper's logbook">
        <ReminderCard plaque={current} />
        <p className="ll6-3-loghead">You built it</p>
        <Checklist />
      </section>

      <footer className="ll6-3-stackfooter">
        <p>{FOOTER_LEFT}</p>
        <p>{FOOTER_RIGHT}</p>
        <p className="ll6-3-spec">{SPEC_LINE}</p>
      </footer>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Interaction wrapper                                                 */
/* ------------------------------------------------------------------ */

interface PosterHandlers {
  active: string;
  pinned: string | null;
  registerRef: (letter: string, el: HTMLButtonElement | null) => void;
  onFocusPlaque: (letter: string) => void;
  onClickPlaque: (letter: string) => void;
  onHoverPlaque: (letter: string, pointerType: string) => void;
  onKeyPlaque: (e: KeyboardEvent<HTMLButtonElement>, letter: string) => void;
  onSheetLeave: () => void;
}

function PosterWideWrapper({
  scale,
  active,
  pinned,
  registerRef,
  onFocusPlaque,
  onClickPlaque,
  onHoverPlaque,
  onKeyPlaque,
  onSheetLeave,
  sheetClass,
}: PosterHandlers & { scale: number; sheetClass: string }) {
  const innerRef = useRef<HTMLDivElement>(null);
  const [innerH, setInnerH] = useState(1726);

  useLayoutEffect(() => {
    const el = innerRef.current;
    if (!el) return;
    const measure = () => {
      const next = el.offsetHeight;
      if (next > 0) setInnerH(next);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  return (
    <div className="ll6-3-scalebox" style={{ height: innerH * scale }}>
      <div
        ref={innerRef}
        className="ll6-3-scaler"
        style={{ transform: `scale(${scale})`, width: 608 }}
      >
        <WideLabels
          active={active}
          pinned={pinned}
          registerRef={registerRef}
          onFocusPlaque={onFocusPlaque}
          onClickPlaque={onClickPlaque}
          onHoverPlaque={onHoverPlaque}
          onKeyPlaque={onKeyPlaque}
          onSheetLeave={onSheetLeave}
          sheetClass={sheetClass}
        />
      </div>
    </div>
  );
}

export default function Ch6_3OnePage() {
  const reduced = usePrefersReducedMotion();
  const rootRef = useRef<HTMLDivElement>(null);
  const plaqueRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const hoverTimer = useRef<number | null>(null);

  const [active, setActive] = useState("A");
  const [pinned, setPinned] = useState<string | null>(null);
  const [isStack, setIsStack] = useState(false);
  const [rootW, setRootW] = useState(608);
  const [isDrawn, setIsDrawn] = useState(false);

  useLayoutEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.getBoundingClientRect().width;
      if (w > 0) {
        setRootW(w);
        setIsStack(w <= 560);
      }
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const clearHover = () => {
    if (hoverTimer.current !== null) {
      window.clearTimeout(hoverTimer.current);
      hoverTimer.current = null;
    }
  };

  useEffect(
    () => () => {
      if (hoverTimer.current !== null) window.clearTimeout(hoverTimer.current);
    },
    []
  );

  useEffect(() => {
    if (reduced) {
      setIsDrawn(true);
      return;
    }
    if (isDrawn) return;
    const el = rootRef.current?.querySelector(".ll6-3-sheet");
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      setIsDrawn(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setIsDrawn(true);
          observer.disconnect();
        }
      },
      { threshold: isStack ? 0.05 : 0.35 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [reduced, isDrawn, isStack]);

  const focusPlaque = (letter: string) => {
    const el = plaqueRefs.current[letter];
    if (el) el.focus();
  };

  const setActiveNow = (letter: string) => {
    clearHover();
    setActive(letter);
  };

  const registerRef = (letter: string, el: HTMLButtonElement | null) => {
    plaqueRefs.current[letter] = el;
  };

  const onFocusPlaque = (letter: string) => {
    setActiveNow(letter);
  };

  const onHoverPlaque = (letter: string, pointerType: string) => {
    if (pointerType !== "mouse") return;
    if (hoverTimer.current !== null) window.clearTimeout(hoverTimer.current);
    hoverTimer.current = window.setTimeout(() => {
      hoverTimer.current = null;
      setActive(letter);
    }, 250);
  };

  const onClickPlaque = (letter: string) => {
    clearHover();
    setActive(letter);
    setPinned((prev) => (prev === letter ? null : letter));
  };

  const togglePin = (letter: string) => {
    clearHover();
    setActive(letter);
    setPinned((prev) => (prev === letter ? null : letter));
  };

  const moveTo = (letter: string) => {
    setActiveNow(letter);
    focusPlaque(letter);
  };

  const onKeyPlaque = (e: KeyboardEvent<HTMLButtonElement>, letter: string) => {
    const idx = PLAQUES.findIndex((p) => p.letter === letter);
    if (idx < 0) return;
    const last = PLAQUES.length - 1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      moveTo(PLAQUES[(idx + 1) % PLAQUES.length].letter);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      moveTo(PLAQUES[(idx - 1 + PLAQUES.length) % PLAQUES.length].letter);
    } else if (e.key === "Home") {
      e.preventDefault();
      moveTo(PLAQUES[0].letter);
    } else if (e.key === "End") {
      e.preventDefault();
      moveTo(PLAQUES[last].letter);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      togglePin(letter);
    } else if (e.key === "Escape") {
      e.preventDefault();
      clearHover();
      setPinned(null);
    }
  };

  const onSheetLeave = () => {
    clearHover();
    setActive((prev) => pinned ?? prev);
  };

  const sheetClass = `ll6-3-sheet${isStack ? " ll6-3-stack" : " ll6-3-wide"}${isDrawn ? " is-drawn" : ""}`;
  const scale = Math.min(1, rootW / 608);

  return (
    <div className="ll6-ch3" ref={rootRef}>
      <p className="ll6-body">
        One job, one machine, one sheet. Tap or hover a brass plaque, or arrow through them; the
        keeper&apos;s note swaps while the drawing stays put.
      </p>

      {isStack ? (
        <PosterStack
          active={active}
          pinned={pinned}
          registerRef={registerRef}
          onFocusPlaque={onFocusPlaque}
          onClickPlaque={onClickPlaque}
          onHoverPlaque={onHoverPlaque}
          onKeyPlaque={onKeyPlaque}
          onSheetLeave={onSheetLeave}
          sheetClass={sheetClass}
        />
      ) : (
        <PosterWideWrapper
          scale={scale}
          active={active}
          pinned={pinned}
          registerRef={registerRef}
          onFocusPlaque={onFocusPlaque}
          onClickPlaque={onClickPlaque}
          onHoverPlaque={onHoverPlaque}
          onKeyPlaque={onKeyPlaque}
          onSheetLeave={onSheetLeave}
          sheetClass={sheetClass}
        />
      )}

      <div className="ll6-3-below">
        <button type="button" className="ll6-3-print" onClick={() => window.print()}>
          Print the field guide
        </button>

        <p className="ll6-body ll6-3-bridge">
          That is the whole build. The recap below is the same field guide in fourteen lines.
        </p>

        <section className="ll6-code" aria-label="Python: whole-model recap">
          <CodeBlock label="recap.py" code={RECAP_CODE} output={RECAP_OUT} highlightLines={[4, 11, 13, 14]} />
          <ul className="ll6-points">
            <li>
              <Py>count_params</Py> — the entire architecture in one line (two <Py>vocab × C</Py> tables,{" "}
              <Py>L</Py> layers of <Py>wq/wo</Py> <Py>C×C</Py> + <Py>wk/wv</Py> <Py>C × (KV·D)</Py> + SwiGLU{" "}
              <Py>3·C·F</Py> + two norms <Py>2C</Py>, plus final norm <Py>C</Py>); and the last two lines —
              the canonical six odds at T = 1 drawn with <Py>default_rng(0)</Py>&apos;s first uniform{" "}
              <Py>u = 0.636962 → 0.6370</Py>, landing in the <Py>calm</Py> segment (quiet cumulative
              0.4238, calm 0.6809) and printing <Py>&apos; calm&apos;</Py>, exactly as in 6.0. The shape trail{" "}
              <Py>x (1,5,64) → logits (1,5,256)</Py> is the Tiny config&apos;s promised output for a batch
              of 5 tokens (B = 1, T = 5); it is a config summary, not a forward pass.
            </li>
          </ul>
        </section>
      </div>
    </div>
  );
}
