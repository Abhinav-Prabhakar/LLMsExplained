import type { PathSpec } from "../../../lib/rough";

/** Shared pure helpers and small doodles for the Lesson 5 chapters. */

/** Stable two-element softmax: returns [g0, g1]. */
export function softmax2(a: number, b: number): [number, number] {
  const m = Math.max(a, b);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  const sum = ea + eb;
  return [ea / sum, eb / sum];
}

export interface GateStats {
  g0: number;
  g2: number;
  d0: number;
  dCross: number;
  fd: number;
}

/** Gate values, analytic slopes and the central finite difference for [z0, z2]. */
export function gateStats(z0: number, z2 = 1.6): GateStats {
  const [g0, g2] = softmax2(z0, z2);
  const d0 = g0 * (1 - g0);
  const dCross = -g0 * g2;
  const eps = 1e-5;
  const fd = (softmax2(z0 + eps, z2)[0] - softmax2(z0 - eps, z2)[0]) / (2 * eps);
  return { g0, g2, d0, dCross, fd };
}

export function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** 255296 -> "255,296" without relying on locale. */
export function fmtInt(n: number): string {
  return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** Every loss on the station board prints three decimals. */
export function fmtLoss(v: number): string {
  return v.toFixed(3);
}

/** Share of a runtime total, e.g. 580 / 4096 -> "14.2%". */
export function fmtShare(count: number, sum: number): string {
  return `${((count / (sum || 1)) * 100).toFixed(1)}%`;
}

/** Render seeded rough.js paths inside a hand-drawn SVG layer. */
export function RoughPaths({
  paths,
  className,
  viewBox,
  preserveAspectRatio = "none",
}: {
  paths: PathSpec[];
  className?: string;
  viewBox: string;
  preserveAspectRatio?: string;
}) {
  return (
    <svg
      className={className}
      viewBox={viewBox}
      preserveAspectRatio={preserveAspectRatio}
      aria-hidden="true"
      focusable="false"
    >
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
    </svg>
  );
}

/** Mint pencil tick used by every check in the lesson. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg className={`mx5-tick ${className}`.trim()} viewBox="0 0 20 18" aria-hidden="true" focusable="false">
      <path className="mx5-tick-halo" d="M3 10 L8 15 L17 3" />
      <path className="mx5-tick-line" d="M3 10 L8 15 L17 3" />
    </svg>
  );
}

/** Small pencil star for the top next-token candidate. */
export function Star({ className = "" }: { className?: string }) {
  return (
    <svg className={`mx5-star ${className}`.trim()} viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path
        d="M12 2.8 14.8 8.6 21.2 9.5 16.6 13.9 17.8 20.3 12 17.2 6.2 20.3 7.4 13.9 2.8 9.5 9.2 8.6Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
    </svg>
  );
}
