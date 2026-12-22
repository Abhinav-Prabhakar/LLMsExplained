import type { PathSpec } from "../../../lib/rough";

/* ---------- Number formatting (locale-free, -0.00 normalised) ---------- */

export function fmtFixed(v: number, dp: number): string {
  const s = v.toFixed(dp);
  return /^-0\.0+$/.test(s) ? s.slice(1) : s;
}

export function fmt2(v: number): string {
  return fmtFixed(v, 2);
}

export function fmt3(v: number): string {
  return fmtFixed(v, 3);
}

export function fmt4(v: number): string {
  return fmtFixed(v, 4);
}

/** Positive values carry a + sign; zero and negatives print as-is. */
export function signed2(v: number): string {
  const s = fmt2(v);
  if (s.startsWith("-") || /^0\.0+$/.test(s)) return s;
  return `+${s}`;
}

/** 4194304 -> "4,194,304" without relying on locale. */
export function withCommas(n: number): string {
  const s = String(Math.trunc(Math.abs(n)));
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ",";
    out += s[i];
  }
  return (n < 0 ? "-" : "") + out;
}

export function cacheLabel(bytes: number): string {
  return bytes % 1024 === 0 ? `${bytes / 1024} KiB` : `${bytes} B`;
}

/* ---------- Row maths for 2.1 and 2.2 ---------- */

export function mean(v: readonly number[]): number {
  return v.reduce((a, b) => a + b, 0) / v.length;
}

export function rmsRow(v: readonly number[]): number {
  return Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length);
}

export function rmsNorm(x: readonly number[], gamma: number, eps: number): number[] {
  const denom = Math.sqrt(mean(x.map((v) => v * v)) + eps);
  return x.map((v) => (v * gamma) / denom);
}

export function layerNorm(x: readonly number[], gamma: number, eps: number): number[] {
  const m = mean(x);
  const xc = x.map((v) => v - m);
  const denom = Math.sqrt(mean(xc.map((v) => v * v)) + eps);
  return xc.map((v) => (v * gamma) / denom);
}

/** Radians per seat for one RoPE pair. */
export function stepFor(pair: number, base: number, dim: number): number {
  return base ** ((-2 * pair) / dim);
}

export function rot2(
  v: readonly [number, number],
  pos: number,
  base: number,
  pair: number,
  dim: number
): [number, number] {
  const ang = pos * stepFor(pair, base, dim);
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  return [c * v[0] - s * v[1], s * v[0] + c * v[1]];
}

export function dotAt(
  qPos: number,
  kPos: number,
  pair: number,
  base: number,
  dim: number
): number {
  const qr = rot2([1, 0], qPos, base, pair, dim);
  const kr = rot2([0.6, 0.8], kPos, base, pair, dim);
  return qr[0] * kr[0] + qr[1] * kr[1];
}

/* ---------- Small shared marks ---------- */

export function RoughPaths({
  paths,
  className,
  viewBox,
  preserveAspectRatio,
}: {
  paths: PathSpec[];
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

/** The same rough paths, as a group inside an existing SVG. */
export function RoughGroup({ paths, className }: { paths: PathSpec[]; className?: string }) {
  return (
    <g className={className}>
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

/** Mint hand-drawn tick. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 24 24"
      className={`mx2-tick ${className}`.trim()}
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
        d="M5.4 14.9 9.3 17.4"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="3.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Pencil squiggle under a tapped choice. */
export function Squiggle({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 48 14"
      className={`mx2-squiggle ${className}`.trim()}
    >
      <path
        d="M2 9 C 6 2, 10 12, 15 6 S 23 3, 27 8 S 36 12, 45 5"
        fill="none"
        stroke="#6e675e"
        strokeWidth="1.9"
        strokeLinecap="round"
      />
    </svg>
  );
}
