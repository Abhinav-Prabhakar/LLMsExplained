import type { PathSpec } from "../../../lib/rough";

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

/** Drawn mint tick stamp (SVG, never a glyph character). */
export function TickStamp({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 40 40"
      className={`qw2-stamp ${className}`.trim()}
    >
      <circle
        cx="20"
        cy="20"
        r="16.4"
        fill="rgba(191,227,198,0.62)"
        stroke="#3f7a55"
        strokeWidth="2.2"
        strokeDasharray="2.6 2.4"
      />
      <circle cx="20" cy="20" r="12.6" fill="none" stroke="#bfe3c6" strokeWidth="3.6" />
      <path
        d="M11.2 20.6 17.4 26.8 29.2 13.2"
        fill="none"
        stroke="#275a3a"
        strokeWidth="3.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Hand-drawn wavy underline. */
export function PencilUnderline({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 100 8"
      preserveAspectRatio="none"
      className={`qw2-underline ${className}`.trim()}
    >
      <path
        d="M2 5 C 16 2, 30 7, 48 4 S 80 2, 98 5"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

/** Small curved pencil arrow used to tie a note to a slide or cord. */
export function SketchArrow({
  className = "",
  flip = false,
}: {
  className?: string;
  flip?: boolean;
}) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 26 34"
      className={`qw2-arrow ${className}`.trim()}
      style={flip ? { transform: "scaleX(-1)" } : undefined}
    >
      <path
        d="M15 3 C 10 10, 8 17, 10 28"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
      />
      <path
        d="M4.5 22.5 10 29.5 15.5 22"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/* ---------- Pure maths for 2.1 and 2.2 ---------- */

/** RMSNorm on a two-number row: divide by sqrt(mean(x^2) + eps), then scale by g. */
export function rmsNormRow(
  x: readonly [number, number],
  eps: number,
  g = 1
): [number, number] {
  const denom = Math.sqrt((x[0] ** 2 + x[1] ** 2) / 2 + eps);
  return [(x[0] / denom) * g, (x[1] / denom) * g];
}

/** Four decimals, with negative zero normalised to 0.0000. */
export function pad4(v: number): string {
  const s = v.toFixed(4);
  return /^-0\.0+$/.test(s) ? s.slice(1) : s;
}

export function fmtBracket(v: readonly [number, number]): string {
  return `[${pad4(v[0])}, ${pad4(v[1])}]`;
}

/** RoPE wavelength in seats: 2π × base^(2·pair/64). */
export function wavelength(base: number, pair: number): number {
  return 2 * Math.PI * base ** ((2 * pair) / 64);
}

/** Locale-independent two-decimal angle with thousands commas. */
export function angleText(raw: number): string {
  return raw.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}
