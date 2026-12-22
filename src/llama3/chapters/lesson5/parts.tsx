import { useEffect, useRef, type ReactNode, type RefObject } from "react";
import type { PathSpec } from "../../../lib/rough";
import { CANONICAL, LLAMA3_8B, TINY } from "../../data";

/* ------------------------------------------------------------------ */
/* Small shared helpers                                                */
/* ------------------------------------------------------------------ */

/** Render seeded rough.js path specs without the global draw-on class. */
export function Rough({ paths }: { paths: PathSpec[] }) {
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

/** Stable wrapper for chapter point-at notes. */
export function PointNote({ children }: { children: ReactNode }) {
  return <p className="ll5-point">{children}</p>;
}

/**
 * Calls `onRelease` when the native range input inside `ref` fires its
 * `change` event (pointer release / key release), not on every input step.
 */
export function useRangeRelease(ref: RefObject<HTMLElement | null>, onRelease: () => void) {
  const cb = useRef(onRelease);
  cb.current = onRelease;
  useEffect(() => {
    const root = ref.current;
    if (!root) return;
    const inputs = Array.from(root.querySelectorAll<HTMLInputElement>('input[type="range"]'));
    if (inputs.length === 0) return;
    const handler = () => cb.current();
    for (const input of inputs) input.addEventListener("change", handler);
    return () => {
      for (const input of inputs) input.removeEventListener("change", handler);
    };
  }, [ref]);
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Drawn mint tick stamp (no Unicode tick glyphs anywhere in the UI). */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`ll5-minttick ${className}`.trim()}
      viewBox="0 0 40 40"
      aria-hidden="true"
      focusable="false"
    >
      <circle cx="20" cy="20" r="18" fill="none" stroke="#275a3a" strokeWidth="1.1" strokeDasharray="3 2.6" />
      <circle cx="20" cy="20" r="15.5" fill="#bfe3c6" stroke="#275a3a" strokeWidth="1.9" />
      <path
        d="M11.6 20.8 L17.4 26.6 L28.4 13.6"
        fill="none"
        stroke="#23201c"
        strokeWidth="3.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Max-shifted softmax over one row of logits. */
export function softmax(logits: readonly number[]): number[] {
  const m = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/* ------------------------------------------------------------------ */
/* 5.0 — Loss: cross-entropy over the canonical six logits            */
/* ------------------------------------------------------------------ */

export interface LossState {
  logits: number[];
  probs: number[];
  p: number;
  loss: number;
  ppl: number;
}

/**
 * Shift the target logit to z0 in [0, 6]; the other five logits move by
 * (CANONICAL.logits[0] - z0) / 5 so the six logits keep their sum at 10.00.
 */
export function lossState(z0: number): LossState {
  const shift = (CANONICAL.logits[0] - z0) / 5;
  const others = CANONICAL.logits.slice(1).map((v) => v + shift);
  const logits = [z0, ...others];
  const probs = softmax(logits);
  const p = probs[CANONICAL.target];
  const loss = -Math.log(p);
  return { logits, probs, p, loss, ppl: 1 / p };
}

/* ------------------------------------------------------------------ */
/* 5.1 — Backprop: local slopes, SiLU, RMSNorm toy, GQA merge          */
/* ------------------------------------------------------------------ */

export interface SiluParts {
  s: number;
  val: number;
  slope: number;
}

/** silu(z) = z * s with s = sigmoid(z) kept in its own variable. */
export function siluParts(z: number): SiluParts {
  const s = 1 / (1 + Math.exp(-z));
  return { s, val: z * s, slope: s * (1 + z * (1 - s)) };
}

/** RMSNorm toy row x = [1, 2, -1, 0], g = 1, and the diagonal slope on x[0]. */
export const RMS_TOY: { x: number[]; rms: number; diag0: number } = (() => {
  const x = [1, 2, -1, 0];
  const rms = Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length);
  const y0 = x[0] / rms;
  const diag0 = (1 / rms) * (1 - (y0 * y0) / x.length);
  return { x, rms, diag0 };
})();

/** GQA merge factor H / KV: Tiny 4 / 2 = 2, 8B 32 / 8 = 4. */
export const GQA_MERGE = {
  tiny: TINY.heads / TINY.kvHeads,
  big: LLAMA3_8B.heads / LLAMA3_8B.kvHeads,
} as const;

/** SiLU at z = 1.0 (gate value and local slope). */
export const GATE_P1 = siluParts(1.0);

/** Cross-entropy gradient wrt the canonical logits: probs - one-hot(target). */
export const DLOGITS: number[] = (() => {
  const d = softmax(CANONICAL.logits);
  d[CANONICAL.target] -= 1;
  return d;
})();

/** Signed 3-decimal gradient string: "-0.576", "+0.257". */
export function fmtSigned3(v: number): string {
  const r = Math.round(v * 1000) / 1000;
  const s = (Object.is(r, -0) ? 0 : Math.abs(r)).toFixed(3);
  return r < 0 ? `-${s}` : `+${s}`;
}

/* ------------------------------------------------------------------ */
/* 5.2 — AdamW: warmup + cosine clock and the toy ledger               */
/* ------------------------------------------------------------------ */

/** Preview horizon on the kiln chart's step axis (not a claim about 8B training length). */
export const TOTAL = 700;

export interface Preset {
  name: string;
  peakUnits: number;
  warmup: number;
  b1: number;
  b2: number;
  eps: number;
  wd: number;
}

/** peakUnits is in units of 1e-4. */
export const PRESETS: { tiny: Preset; llama: Preset } = {
  tiny: { name: "Tiny lab", peakUnits: 30, warmup: 40, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.01 },
  llama: { name: "Llama 3-style", peakUnits: 3, warmup: 40, b1: 0.9, b2: 0.95, eps: 1e-8, wd: 0.1 },
};

export type PresetKey = keyof typeof PRESETS;

/** Linear warmup from 0, then cosine down to 0.1 * peak over (total - warmup). */
export function lrAt(step: number, peak: number, warmup: number, total: number): number {
  if (step < warmup) {
    return (peak * step) / warmup;
  }
  const x = (step - warmup) / (total - warmup);
  return peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * x)));
}

/** LR label: "0", "3.00e-3", "3.00e-4". */
export function fmtLr(v: number): string {
  return v === 0 ? "0" : v.toExponential(2);
}

export interface LedgerState {
  w: number;
  m: number;
  v: number;
  lr: number;
}

/**
 * Toy weight g_f[0]: start 1.0, constant grad 0.50, update k uses lrAt(k).
 * b1 = 0.9 and eps = 1e-8 are fixed for both presets.
 */
export function ledgerAt(
  peak: number,
  warmup: number,
  total: number,
  wd: number,
  b2: number,
  step: number
): LedgerState {
  const b1 = 0.9;
  const eps = 1e-8;
  const grad = 0.5;
  let w = 1.0;
  let m = 0;
  let v = 0;
  for (let k = 1; k <= step; k++) {
    const lrK = lrAt(k, peak, warmup, total);
    m = b1 * m + (1 - b1) * grad;
    v = b2 * v + (1 - b2) * grad * grad;
    const mh = m / (1 - Math.pow(b1, k));
    const vh = v / (1 - Math.pow(b2, k));
    w = w * (1 - lrK * wd) - (lrK * mh) / (Math.sqrt(vh) + eps);
  }
  return { w, m, v, lr: lrAt(step, peak, warmup, total) };
}

/** Points for the kiln chart polyline; inserts the exact kink at warmup. */
export function buildCurve(peak: number, warmup: number, total: number): { step: number; lr: number }[] {
  const pts: { step: number; lr: number }[] = [{ step: 0, lr: warmup > 0 ? 0 : peak }];
  if (warmup > 0) {
    pts.push({ step: warmup, lr: peak });
  }
  const samples = 60;
  for (let i = 1; i <= samples; i++) {
    const s = warmup + ((total - warmup) * i) / samples;
    pts.push({ step: s, lr: lrAt(s, peak, warmup, total) });
  }
  return pts;
}

/* ------------------------------------------------------------------ */
/* 5.3 — Train: the recorded Tiny Llama lab run                        */
/* ------------------------------------------------------------------ */

export interface TinyRun {
  config: {
    vocab_size: number;
    block_size: number;
    d_model: number;
    n_layers: number;
    n_heads: number;
    n_kv_heads: number;
    hidden_size: number;
    rope_theta: number;
    params: number;
  };
  corpus: string;
  prompt: string;
  loss_steps: [number, number][];
  checkpoints: { step: number; loss: number; sample: string }[];
  final_loss: number;
  next_token: { candidates: string[]; logits: number[]; probs: number[] };
}

export type Checkpoint = TinyRun["checkpoints"][number];

/** Every loss label on the page goes through this 2-decimal format. */
export function fmtLoss(v: number): string {
  return v.toFixed(2);
}

/** Last checkpoint whose step is <= the current step. */
export function activeCheckpoint(checkpoints: readonly Checkpoint[], step: number): Checkpoint | undefined {
  let found: Checkpoint | undefined;
  for (const c of checkpoints) {
    if (c.step <= step) found = c;
  }
  return found;
}

/** Indices into loss_steps for each checkpoint step. */
export function checkpointIndices(
  lossSteps: readonly [number, number][],
  checkpoints: readonly Checkpoint[]
): number[] {
  return checkpoints
    .map((c) => lossSteps.findIndex((p) => p[0] === c.step))
    .filter((i) => i >= 0);
}

/** Byte glyph rule for the live batch strip. */
export function glyphOf(byte: number): string {
  if (byte === 32) return "␣";
  if (byte === 10) return "↵";
  if (byte >= 33 && byte <= 126) return String.fromCharCode(byte);
  return "·";
}

/** Sliding 64-byte training window that follows the playhead through the corpus. */
export function batchWindow(
  corpus: string,
  playIdx: number,
  N: number,
  win: number,
  visible: number
): { pos: number; xGlyphs: string[]; yGlyphs: string[] } {
  const bytes = new TextEncoder().encode(corpus);
  const maxPos = Math.max(0, bytes.length - win - 1);
  const pos = Math.min(maxPos, Math.round((playIdx / Math.max(1, N - 1)) * maxPos));
  const xGlyphs: string[] = [];
  const yGlyphs: string[] = [];
  for (let i = 0; i < visible; i++) {
    xGlyphs.push(glyphOf(bytes[pos + i] ?? 0));
    yGlyphs.push(glyphOf(bytes[pos + 1 + i] ?? 0));
  }
  return { pos, xGlyphs, yGlyphs };
}

/** UTF-8 byte length of a string (the lab corpus slip). */
export function byteLength(s: string): number {
  return new TextEncoder().encode(s).length;
}

/**
 * Observation sample escaping: \n -> line break, \t -> two spaces, any other
 * C0 control -> "·"; everything else (including literal "·" and U+FFFD) stays.
 */
export function renderSample(sample: string): ReactNode {
  const out: ReactNode[] = [];
  let buf = "";
  let brKey = 0;
  const flush = () => {
    if (buf) {
      out.push(buf);
      buf = "";
    }
  };
  for (const ch of sample) {
    const code = ch.codePointAt(0) ?? 0;
    if (ch === "\n") {
      flush();
      out.push(<br key={`br-${brKey++}`} />);
    } else if (ch === "\t") {
      buf += "  ";
    } else if (code < 0x20) {
      buf += "·";
    } else {
      buf += ch;
    }
  }
  flush();
  return out;
}
