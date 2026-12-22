import type { PathSpec } from "../../../lib/rough";
import { CANONICAL, PROMPT, TINY, geluTanh, softmaxAt } from "../../data";

/* ==========================================================================
   Shared local helpers for Lesson 4 (GeGLU, block, tied head, dry run).
   Pure tables, strings, math and tiny SVG atoms — nothing here touches state.
   ========================================================================== */

export interface Live {
  text: string;
  seq: number;
}

export function fmtCommas(n: number): string {
  return Math.round(n)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** Seeded rough paths rendered as one self-contained, non-interactive SVG. */
export function RoughPaths({
  paths,
  className = "",
  viewBox,
  preserveAspectRatio,
}: {
  paths: readonly PathSpec[];
  className?: string;
  viewBox: string;
  preserveAspectRatio?: string;
}) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      className={className}
      viewBox={viewBox}
      preserveAspectRatio={preserveAspectRatio}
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
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

/** Mint hand-drawn tick used on confirmed checks. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 28 28"
      className={`gm4-tick ${className}`.trim()}
    >
      <path
        d="M14.4 2.4c4.4-.5 9.1 2.1 10.5 6.6 1.4 4.8-.5 10.2-4.6 13-4.2 2.8-10 2.5-13.4-.8-3.4-3.4-4-8.9-1.4-13.1C7.6 4.7 10.9 2.9 14.4 2.4Z"
        fill="#bfe3c6"
        stroke="#2f6b45"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path
        d="M7.6 14.6 12.4 19.4 20.6 8.8"
        fill="none"
        stroke="#1f4a30"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/* ==========================================================================
   4.0 — GeGLU
   ========================================================================== */

export type PointId = "A" | "B" | "C" | "D";

export interface CurveMark {
  id: PointId;
  x: number;
  y: number;
  label: string;
  aria: string;
  nudge: string | null;
  tagDx: number;
  tagDy: number;
  tagPlace: "above" | "below";
}

export const POINTS_40: readonly CurveMark[] = [
  {
    id: "A",
    x: -2,
    y: -0.045,
    label: "(−2, −0.045)",
    aria: "Point A, x −2, gelu −0.045",
    nudge: "−0.045 at −2; the dip is deeper at −1.",
    tagDx: -34,
    tagDy: -26,
    tagPlace: "above",
  },
  {
    id: "B",
    x: -1,
    y: -0.159,
    label: "(−1, −0.159)",
    aria: "Point B, x −1, gelu −0.159",
    nudge: null,
    tagDx: 30,
    tagDy: -30,
    tagPlace: "above",
  },
  {
    id: "C",
    x: 1,
    y: 0.841,
    label: "(1, 0.841)",
    aria: "Point C, x 1, gelu 0.841",
    nudge: "Positive here: 0.841 climbs toward 1.955.",
    tagDx: 26,
    tagDy: 28,
    tagPlace: "below",
  },
  {
    id: "D",
    x: 2,
    y: 1.955,
    label: "(2, 1.955)",
    aria: "Point D, x 2, gelu 1.955",
    nudge: "That's the high point at 2, not the dip.",
    tagDx: 26,
    tagDy: -30,
    tagPlace: "above",
  },
];

export const REVEAL_40 =
  "B at (−1, −0.159). tanh-GELU dips just below zero near −1, unlike SiLU; it climbs to 0.841 at x = 1 and 1.955 at x = 2.";

export const SOLVED_ANN_40 =
  "Correct: B at x −1, gelu −0.159. tanh-GELU dips just below zero near −1; it climbs to 0.841 at x = 1 and 1.955 at x = 2.";

export function mark40(id: PointId): CurveMark {
  const m = POINTS_40.find((p) => p.id === id);
  if (!m) throw new Error(`unknown mark ${id}`);
  return m;
}

export function checkAnn40(id: PointId): string {
  if (id === "B") return SOLVED_ANN_40;
  const m = mark40(id);
  const lead =
    id === "A"
      ? "Not the deepest dip: point A is at x −2, gelu −0.045."
      : `Not below zero: point ${m.id} is at x ${m.x}, gelu ${m.y.toFixed(3)}.`;
  return `${lead} ${m.nudge ?? ""}`;
}

/* Curve-board geometry: x ∈ [−4, 4] across the plot, y ∈ [−0.6, 4.2] up it. */
export const PLOT_40 = { w: 560, h: 230, left: 40, right: 16, top: 14, bottom: 30 } as const;

export function curvePoint(x: number, y: number) {
  const { w, h, left, right, top, bottom } = PLOT_40;
  const px = left + ((x + 4) / 8) * (w - left - right);
  const py = top + ((4.2 - y) / 4.8) * (h - top - bottom);
  return { px, py, xPct: (px / w) * 100, yPct: (py / h) * 100 };
}

export const CURVE_PATH_40 = (() => {
  const pts: string[] = [];
  for (let i = 0; i <= 160; i += 1) {
    const x = -4 + i * 0.05;
    const { px, py } = curvePoint(x, geluTanh(x));
    pts.push(`${i === 0 ? "M" : "L"}${px.toFixed(2)} ${py.toFixed(2)}`);
  }
  return pts.join(" ");
})();

/* ==========================================================================
   4.1 — Block
   ========================================================================== */

export interface Stop41 {
  eq: string;
  readout: string;
}

export const STOPS_41: readonly Stop41[] = [
  { eq: "x (1, 5, 64)", readout: "x (1, 5, 64) enters at the mouth" },
  {
    eq: "x = x + rmsnorm(attn(rmsnorm(x, n_in)), n_post_a)",
    readout: "layer 0 · attention sandwich",
  },
  {
    eq: "x = x + rmsnorm(mlp(rmsnorm(x, n_pre_f)), n_post_f)",
    readout: "layer 0 rms 2.999",
  },
  {
    eq: "x = x + rmsnorm(attn(rmsnorm(x, n_in)), n_post_a)",
    readout: "layer 1 · attention sandwich",
  },
  {
    eq: "x = x + rmsnorm(mlp(rmsnorm(x, n_pre_f)), n_post_f)",
    readout: "layer 1 rms 4.984",
  },
  { eq: "x = rmsnorm(x, n_f)   # final_norm", readout: "(1, 5, 64) final rms 1.000" },
];

export interface Switch41 {
  id: "input" | "post_attention" | "pre_feedforward" | "post_feedforward" | "final";
  label: string;
  collar: string;
  callout: string;
  nudge: string | null;
  live: string | null;
}

export const SWITCHES_41: readonly Switch41[] = [
  {
    id: "input",
    label: "input",
    collar: "n_in",
    callout: "input_layernorm → n_in",
    nudge: "Before attention, inside the layer — a norm.",
    live:
      "input_layernorm sits before attention, inside the layer. Before attention, inside the layer — a norm.",
  },
  {
    id: "post_attention",
    label: "post_attention",
    collar: "n_post_a",
    callout: "post_attention_layernorm → n_post_a",
    nudge: "After attention, before the add — still inside.",
    live:
      "post_attention_layernorm sits after attention, before the add, inside the layer. After attention, before the add — still inside.",
  },
  {
    id: "pre_feedforward",
    label: "pre_feedforward",
    collar: "n_pre_f",
    callout: "pre_feedforward_layernorm → n_pre_f",
    nudge: "Before GeGLU, inside the layer — a norm.",
    live:
      "pre_feedforward_layernorm sits before GeGLU, inside the layer. Before GeGLU, inside the layer — a norm.",
  },
  {
    id: "post_feedforward",
    label: "post_feedforward",
    collar: "n_post_f",
    callout: "post_feedforward_layernorm → n_post_f",
    nudge: "After GeGLU, before the add — still inside.",
    live:
      "post_feedforward_layernorm sits after GeGLU, before the add, inside the layer. After GeGLU, before the add — still inside.",
  },
  {
    id: "final",
    label: "final",
    collar: "n_f",
    callout: "final_norm → n_f",
    nudge: null,
    live: null,
  },
];

export const REVEAL_41 =
  "final: final_norm comes after both layers and no add follows it. The other four — input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm — live inside each layer.";

export const SOLVED_ANN_41 =
  "Correct: final. final_norm sits after both layers and no add follows it. final_norm is the only norm outside a single layer; the other four live inside every layer.";

export function switch41(id: string): Switch41 {
  const s = SWITCHES_41.find((x) => x.id === id);
  if (!s) throw new Error(`unknown switch ${id}`);
  return s;
}

/* Carrier position along the cutaway, in grid units of 20 (mouth 1.25, bay 1, pier .45, bay 1, n_f 1.05, out 1.25). */
/* Track units: mouth 1 + bay0 8 + pier 0.4 + bay1 8 + exit 5.4 = 22.8. */
export const CARRIER_UNITS_41: readonly number[] = [0.5, 3.5, 7.5, 11.9, 15.9, 18.48];
export const CARRIER_PCT_41: readonly number[] = CARRIER_UNITS_41.map((u) => (u / 22.8) * 100);
export const COLLAR_AT_41: Record<string, { bay: 0 | 1 | 2; k: number }> = {
  input: { bay: 0, k: 0 },
  post_attention: { bay: 0, k: 2 },
  pre_feedforward: { bay: 0, k: 4 },
  post_feedforward: { bay: 0, k: 6 },
  final: { bay: 2, k: 0 },
};

/* Two-pass chip layout (≤350px) and band layout (≤280px): which chip is "carrier here". */
export type ChipKey = "mouth" | "add1" | "add2" | "add1b" | "add2b" | "out";
export const ACTIVE_CHIP_41: readonly ChipKey[] = ["mouth", "add1", "add2", "add1b", "add2b", "out"];

/* ==========================================================================
   4.2 — Tied head
   ========================================================================== */

export const CHECK_RAW_42 = 45;
export const CAP_42 = 30;
export const TARGET_42 = 30 * Math.tanh(45 / 30);

export const REVEAL_42 =
  "27.2: 30·tanh(45/30) = 30·tanh(1.5) = 27.154…, which rounds to 27.2. The final softcap keeps every logit strictly inside −30 and 30.";

export const SOLVED_ANN_42 =
  "Correct: 27.2. 30·tanh(45/30) = 30·tanh(1.5) = 27.154…, which rounds to 27.2. The final softcap keeps every logit strictly inside −30 and 30.";

export interface Judgement {
  kind: "nudge" | "reveal";
  text: string;
}

export function judge42(entry: string): Judgement {
  const s = entry.trim();
  const v = s === "" || s === "-" || s === "." || s === "-." ? Number.NaN : Number(s);
  if (!Number.isFinite(v)) {
    return { kind: "nudge", text: "Type the capped logit on the pad first." };
  }
  if (v === 45) return { kind: "nudge", text: "Raw 45 is before the cap; squeeze it with tanh." };
  if (v === 1.5) return { kind: "nudge", text: "1.5 is 45/30; now multiply tanh by 30." };
  if (v === 30) return { kind: "nudge", text: "The cap approaches 30 but never reaches it." };
  if (v < 0) return { kind: "nudge", text: "Raw 45 is positive; the capped value stays positive." };
  if (Math.abs(v - TARGET_42) <= 0.05) return { kind: "reveal", text: REVEAL_42 };
  return { kind: "nudge", text: "Try 30·tanh(1.5); round the answer to one decimal." };
}

export const PAD_KEYS_42 = ["7", "8", "9", "4", "5", "6", "1", "2", "3", ".", "0", "del"] as const;

/** Digits and at most one dot, optional leading minus, at most 6 characters. */
export function sanitizeEntry(input: string): string {
  let out = "";
  for (const ch of input) {
    if (ch === "-") {
      if (out.length === 0) out += ch;
    } else if (ch >= "0" && ch <= "9") {
      out += ch;
    } else if (ch === "." && !out.includes(".")) {
      out += ch;
    }
    if (out.length >= 6) break;
  }
  return out;
}

export function appendEntry(entry: string, key: string): string {
  if (entry.length >= 6) return entry;
  if (key === ".") return entry.includes(".") ? entry : `${entry}.`;
  return entry + key;
}

/* ==========================================================================
   4.3 — Dry run
   ========================================================================== */

export interface Station43 {
  n: number;
  full: string;
  short: string;
  title: string;
  shape: string;
  details: readonly string[];
  nudge: string | null;
}

export const STATIONS_43: readonly Station43[] = [
  {
    n: 0,
    full: "ids (1, 26)",
    short: "ids",
    title: "26 raw bytes",
    shape: "(1, 26)",
    details: ["one token per byte · vocab 256"],
    nudge: "Still raw byte ids: 26 numbers, not rows of 64.",
  },
  {
    n: 1,
    full: "lookup ×8 (1, 26, 64)",
    short: "lookup ×8",
    title: "lookup ×8",
    shape: "(1, 26, 64)",
    details: ["x = emb[ids] * np.sqrt(64)", "emb (256, 64) raw rows", "64-number rows appear here"],
    nudge: null,
  },
  {
    n: 2,
    full: "layer 0 · attention (1, 26, 64)",
    short: "L0 · attn",
    title: "layer 0 · attention",
    shape: "(1, 26, 64)",
    details: ["local window 8 · 4 Q heads share 2 KV heads · 50·tanh cap"],
    nudge: "Rows are already 64 wide; the ×8 came earlier.",
  },
  {
    n: 3,
    full: "layer 0 · GeGLU (1, 26, 64)",
    short: "L0 · GeGLU",
    title: "layer 0 · GeGLU",
    shape: "(1, 26, 64)",
    details: [
      "gate, up (1, 26, 256) → × → w_down → (1, 26, 64)",
      `${fmtCommas(TINY.layerGeGLU)} params`,
    ],
    nudge: "GeGLU runs after the lookup; rows are already 64.",
  },
  {
    n: 4,
    full: "layer 1 · attention (1, 26, 64)",
    short: "L1 · attn",
    title: "layer 1 · attention",
    shape: "(1, 26, 64)",
    details: ["global window · every earlier seat visible"],
    nudge: "Layer 1 is two stations past the lookup.",
  },
  {
    n: 5,
    full: "layer 1 · GeGLU (1, 26, 64)",
    short: "L1 · GeGLU",
    title: "layer 1 · GeGLU",
    shape: "(1, 26, 64)",
    details: ["second GeGLU · same 64-wide shape"],
    nudge: "This is layer 1's GeGLU; the lookup is earlier.",
  },
  {
    n: 6,
    full: "tied logits (1, 26, 256)",
    short: "logits",
    title: "tied logits",
    shape: "(1, 26, 256)",
    details: ["x @ emb.T (raw emb)", "then 30·tanh(logits / 30)"],
    nudge: "Tied logits widen to 256; lookup came first.",
  },
  {
    n: 7,
    full: "six odds (6,)",
    short: "odds",
    title: "six odds",
    shape: "(6,)",
    details: [
      "stable softmax over the six candidate logits at the last seat",
      "softcap already applied · do not cap again",
    ],
    nudge: "Six odds are the last stop, after softmax.",
  },
];

export const REVEAL_43 =
  "Station 1 — lookup ×8: each of the 26 byte ids picks a row of emb (256, 64), scaled by √64 = 8, giving (1, 26, 64). Station 0 is still ids (1, 26).";

export const SOLVED_ANN_43 =
  "Correct: station 1, lookup ×8, shape (1, 26, 64). Each of the 26 byte ids picks a row of emb (256, 64), scaled by √64 = 8. Station 0 is still ids (1, 26).";

export function station43(n: number): Station43 {
  const s = STATIONS_43[n];
  if (!s) throw new Error(`unknown station ${n}`);
  return s;
}

export function nudgeAnn43(n: number): string {
  const s = station43(n);
  return `Station ${n}, ${s.full}. ${s.nudge ?? ""}`;
}

export function stationAnn43(n: number): string {
  const s = station43(n);
  let out = `Station ${n}: ${s.full}.`;
  if (n === 0) out += " The prompt is 26 raw bytes.";
  if (n === 7) {
    const odds = CANONICAL.words.map((w, i) => `${w} ${CANONICAL.probs[i].toFixed(3)}`).join(", ");
    out += ` Six odds: ${odds}.`;
  }
  return out;
}

export const PROMPT_BYTES_43: readonly number[] = Array.from(PROMPT).map((c) => c.charCodeAt(0));

export const PROMPT_TILES_43: readonly { ch: string; id: number }[] = Array.from(PROMPT).map(
  (c, i) => ({ ch: c === " " ? "␣" : c, id: PROMPT_BYTES_43[i] })
);

export interface ScreenRow {
  token: string;
  quoted: string;
  probText: string;
  widthPct: number;
  top: boolean;
}

const TOP_PROB_43 = CANONICAL.probs[0];

export const SCREEN_ROWS_43: readonly ScreenRow[] = CANONICAL.tokens.map((tok, i) => ({
  token: tok,
  quoted: `"${tok}"`,
  probText: CANONICAL.probs[i].toFixed(3),
  widthPct: Math.min(100, (CANONICAL.probs[i] / TOP_PROB_43) * 100),
  top: i === 0,
}));

export const LOGIT_FOOT_43 = `logits ${CANONICAL.logits.map((v) => v.toFixed(1)).join(" ")} · already after 30·tanh`;

export const SUM_LINE_43 = (() => {
  const rounded = CANONICAL.probs.reduce((a, b) => a + b, 0);
  const exact = softmaxAt(1).reduce((a, b) => a + b, 0);
  return `rounded sum ${rounded.toFixed(3)} · unrounded ${exact.toFixed(3)}`;
})();
