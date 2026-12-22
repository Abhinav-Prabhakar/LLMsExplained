import type { PathSpec } from "../../../lib/rough";

export type Cutter = "GELU" | "ReLU" | "SiLU";

/** Abramowitz & Stegun 7.1.26 erf helper, checked against math.erf over [-3, 3]. */
export const erfAs = (x: number) => {
  const s = Math.sign(x);
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
      Math.exp(-a * a);
  return s * y;
};

export const gelu = (x: number) => 0.5 * x * (1 + erfAs(x / Math.SQRT2));
export const silu = (x: number) => x / (1 + Math.exp(-x));
export const relu = (x: number) => Math.max(0, x);

/** 3 decimal places with a true minus sign; near-zero normalised to 0.000. */
export const fmt3 = (v: number) =>
  Math.abs(v) < 5e-4 ? "0.000" : (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(3);

/** 2 decimal places with a true minus sign; near-zero normalised to 0.00. */
export const fmt2 = (v: number) =>
  Math.abs(v) < 5e-3 ? "0.00" : (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(2);

/** Render seeded rough.js paths; pass draw to expose pathLength for sketch-on animations. */
export function Rough({
  paths,
  className,
  draw = false,
}: {
  paths: PathSpec[];
  className?: string;
  draw?: boolean;
}) {
  return (
    <g className={className} aria-hidden="true">
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
          pathLength={draw ? 1 : undefined}
        />
      ))}
    </g>
  );
}

/** Drawn mint tick stamp (inline SVG, no glyph characters). */
export function TickStamp({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`b4-tick${className ? ` ${className}` : ""}`}
      viewBox="0 0 48 48"
      aria-hidden="true"
      focusable="false"
    >
      <circle cx="24" cy="24" r="21" fill="#BFE3C6" stroke="#23201C" strokeWidth="2.4" />
      <circle cx="24" cy="24" r="17.2" fill="none" stroke="#275A3A" strokeWidth="1.2" strokeDasharray="3 3" />
      <path
        d="M14 24.5 L21.5 32 L34.5 16.5"
        fill="none"
        stroke="#23201C"
        strokeWidth="3.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
