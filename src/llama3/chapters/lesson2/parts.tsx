import { useRef, type KeyboardEvent } from "react";
import { TINY } from "../../data";

/** Hand-drawn mint tick stamp. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 24 24"
      className={`ll2-tick ${className}`.trim()}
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

/** Small pencil squiggle shown beside a gentle miss (never a red mark). */
export function Squiggle({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 22 16"
      className={`ll2-squiggle ${className}`.trim()}
    >
      <path
        d="M2 11 C 5 4, 8 4, 9 9 S 14 15, 16 8 S 19 5, 21 7"
        fill="none"
        stroke="#6e675e"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Fixed 2-decimal display; "-0.00" prints as "0.00". */
export function fmt2(n: number): string {
  const r = Math.round(n * 100) / 100;
  const s = (Object.is(r, -0) ? 0 : r).toFixed(2);
  return s === "-0.00" ? "0.00" : s;
}

/** Fixed 3-decimal display; "-0.000" prints as "0.000". */
export function fmt3(n: number): string {
  const r = Math.round(n * 1000) / 1000;
  const s = (Object.is(r, -0) ? 0 : r).toFixed(3);
  return s === "-0.000" ? "0.000" : s;
}

/** Roving-tabindex keyboard helper for a group of buttons. */
export function useRovingGroup<T extends string | number>(
  items: readonly T[],
  value: T,
  onChange: (next: T) => void
) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    const idx = items.indexOf(value);
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") nextIdx = (idx + 1) % items.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") nextIdx = (idx - 1 + items.length) % items.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = items.length - 1;
    if (nextIdx === null) return;
    e.preventDefault();
    const next = items[nextIdx];
    onChange(next);
    refs.current[String(next)]?.focus();
  };
  return {
    setRef: (key: T) => (el: HTMLButtonElement | null) => {
      refs.current[String(key)] = el;
    },
    onKeyDown,
    tabIndex: (key: T) => (key === value ? 0 : -1),
  };
}

/* ------------------------------------------------------------------ */
/* 2.1 — RMSNorm vs LayerNorm on the canon row                         */
/* ------------------------------------------------------------------ */

export const NORM_X = [-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9] as const;

export function rmsnormRow(x: readonly number[], g: number, eps: number = TINY.eps): number[] {
  const ms = x.reduce((a, v) => a + v * v, 0) / x.length;
  const rms = Math.sqrt(ms + eps);
  return x.map((v) => (g * v) / rms);
}

export function layerNormRow(x: readonly number[], g: number, eps: number = TINY.eps): number[] {
  const mean = x.reduce((a, v) => a + v, 0) / x.length;
  const varr = x.reduce((a, v) => a + (v - mean) * (v - mean), 0) / x.length;
  const rms = Math.sqrt(varr + eps);
  return x.map((v) => (g * (v - mean)) / rms);
}

export function rowStats(out: readonly number[]): { mean: number; rms: number; std: number } {
  const mean = out.reduce((a, v) => a + v, 0) / out.length;
  const ms = out.reduce((a, v) => a + v * v, 0) / out.length;
  const variance = out.reduce((a, v) => a + (v - mean) * (v - mean), 0) / out.length;
  return { mean, rms: Math.sqrt(ms), std: Math.sqrt(variance) };
}

/* ------------------------------------------------------------------ */
/* 2.2 — RoPE on one Tiny head                                         */
/* ------------------------------------------------------------------ */

export const ROPE_Q = [
  0.125730221093, -0.132104863291, 0.640422650443, 0.104900117153, -0.535669373161, 0.361595054909,
  1.30400004513, 0.947080963129, -0.703735235807, -1.265421471046, -0.623274462537, 0.041325979347,
  -2.325030774639, -0.218791663933, -1.245910947253, -0.732267354703,
] as const;

export const ROPE_K = [
  -0.544258982857, -0.316300156369, 0.411630536374, 1.042513369443, -0.128534662944, 1.36646347055,
  -0.665194673487, 0.351510070093, 0.903470181652, 0.094012297761, -0.743499249354, -0.921725376258,
  -0.457725825667, 0.22019512347, -1.009618183539, -0.209175574872,
] as const;

export type RopeTheta = 500000 | 10000;

/** Pair i = 0..7 of a Tiny head turns by pos * base^(-2i / D) radians. */
export function spokeAngle(pos: number, theta: number, i: number): number {
  return pos * Math.pow(theta, (-2 * i) / TINY.headDim);
}

export function rope(v: readonly number[], pos: number, base: number = TINY.ropeTheta): number[] {
  const D = TINY.headDim;
  const out = new Array<number>(D);
  for (let i = 0; i < D / 2; i++) {
    const ang = spokeAngle(pos, base, i);
    const a = v[2 * i];
    const b = v[2 * i + 1];
    out[2 * i] = a * Math.cos(ang) - b * Math.sin(ang);
    out[2 * i + 1] = a * Math.sin(ang) + b * Math.cos(ang);
  }
  return out;
}

export function dotAt(qPos: number, kPos: number, theta: number): number {
  const q = rope(ROPE_Q, qPos, theta);
  const k = rope(ROPE_K, kPos, theta);
  let s = 0;
  for (let i = 0; i < q.length; i++) s += q[i] * k[i];
  return s;
}

/* ------------------------------------------------------------------ */
/* 2.3 — Pre-norm residual stream on the toy row                       */
/* ------------------------------------------------------------------ */

export const RES_X0: number[] = Array.from(
  { length: TINY.dModel },
  (_, i) => -1 + (2 * i) / (TINY.dModel - 1)
);
export const RES_ONES: number[] = Array.from({ length: TINY.dModel }, () => 1);

export function roll(x: readonly number[], shift: number): number[] {
  const n = x.length;
  return x.map((_, i) => x[((((i - shift) % n) + n) % n)]);
}

export function rmsnorm(x: readonly number[], g: readonly number[], eps: number = TINY.eps): number[] {
  const ms = x.reduce((a, v) => a + v * v, 0) / x.length;
  const r = Math.sqrt(ms + eps);
  return x.map((v, i) => (g[i] * v) / r);
}

export function attn(x: readonly number[]): number[] {
  const r = roll(x, 1);
  return x.map((v, i) => 0.2 * r[i] - 0.15 * v);
}

export function swiglu(x: readonly number[]): number[] {
  const r = roll(x, -1);
  return x.map((v, i) => 0.2 * Math.tanh(v) - 0.1 * r[i]);
}

export function addVec(a: readonly number[], b: readonly number[]): number[] {
  return a.map((v, i) => v + b[i]);
}

export function vecNorm(v: readonly number[]): number {
  return Math.sqrt(v.reduce((a, x) => a + x * x, 0));
}

export function cosTo(v: readonly number[], ref: readonly number[]): number {
  const dot = v.reduce((a, x, i) => a + x * ref[i], 0);
  const c = dot / (vecNorm(v) * vecNorm(ref));
  return Object.is(c, -0) ? 0 : c;
}

export const RES_E1 = attn(rmsnorm(RES_X0, RES_ONES));
export const RES_X1 = addVec(RES_X0, RES_E1);
export const RES_E2 = swiglu(rmsnorm(RES_X1, RES_ONES));
export const RES_X2 = addVec(RES_X1, RES_E2);
export const RES_Y2 = swiglu(rmsnorm(RES_E1, RES_ONES));

export type ResMode = "add" | "replace";
export type ResStep = 0 | 1 | 2;

export function resVec(mode: ResMode, step: ResStep): number[] {
  if (step === 0) return RES_X0;
  if (mode === "add") return step === 1 ? RES_X1 : RES_X2;
  return step === 1 ? RES_E1 : RES_Y2;
}

export function resFeedback(mode: ResMode, step: ResStep): string {
  const vec = resVec(mode, step);
  const n = fmt2(vecNorm(vec));
  const h = fmt2(cosTo(vec, RES_X0));
  if (mode === "add") {
    if (step === 0) return `Step 0 of 2, add: start row, norm ${n}, health ${h}. x0 on the line.`;
    if (step === 1) return `Step 1 of 2, add attention: norm ${n}, health ${h}. x0 still on the line.`;
    return `Step 2 of 2, add SwiGLU: norm ${n}, health ${h}. x0 still on the line.`;
  }
  if (step === 0) return "Step 0 of 2, replace: nothing dropped yet. Step forward to see the cut.";
  if (step === 1) return `Step 1 of 2, replace attention: norm ${n}, health ${h}. x0 detached.`;
  return `Step 2 of 2, replace SwiGLU: norm ${n}, health ${h}. x0 detached.`;
}

export function resFormula(mode: ResMode, step: ResStep): string {
  if (step === 0) return "x = x0";
  if (mode === "add") {
    return step === 1 ? "x = x + attn(rmsnorm(x, g1))" : "x = x + swiglu(rmsnorm(x, g2))";
  }
  return step === 1 ? "x = attn(rmsnorm(x, g1))" : "x = swiglu(rmsnorm(x, g2))";
}
