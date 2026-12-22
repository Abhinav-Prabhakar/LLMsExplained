import { roughEllipse, type PathSpec } from "../../../lib/rough";

/** Plain rough.js paths (no draw-on animation) for hand-drawn SVG layers. */
export function RoughPaths({ paths, className }: { paths: PathSpec[]; className?: string }) {
  return (
    <g className={className}>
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
    </g>
  );
}

/** Pencil star drawn on winning bid slips. */
export function StarDoodle({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path
        d="M12 2.6 14.9 8.7 21.6 9.5 16.7 14.1 17.9 20.8 12 17.6 6.1 20.8 7.3 14.1 2.4 9.5 9.1 8.7Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Mint pencil tick for correct answers and finished steps. */
export function TickDoodle({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 28 24" aria-hidden="true" focusable="false">
      <path
        d="M3 12 C 6.5 14, 9 17.5, 10.8 20.5 C 14.5 13, 19.5 6.2, 25.5 3"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Gentle pencil/chalk ring around a chosen tag, strip number or reading. */
export function RingDoodle({
  seed,
  className = "",
  tone = "pencil",
}: {
  seed: string;
  className?: string;
  tone?: "pencil" | "chalk";
}) {
  const paths = roughEllipse(50, 50, 92, 82, {
    seed,
    stroke: tone === "chalk" ? "#23201c" : "#6e675e",
    strokeWidth: tone === "chalk" ? 2.2 : 1.7,
    roughness: 1.9,
  });
  return (
    <svg
      className={`mx3-ring ${className}`.trim()}
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      <RoughPaths paths={paths} />
    </svg>
  );
}

/* ---------- Number formatting (locale-free, -0 normalised) ---------- */

export function fmtFixed(v: number, dp: number): string {
  const s = v.toFixed(dp);
  return /^-0\.0+$/.test(s) ? s.slice(1) : s;
}

/** True minus sign for UI numerals. */
export function minus(s: string): string {
  return s.replace(/-/g, "−");
}

/** One-decimal router logit with a true minus glyph. */
export function logit1(v: number): string {
  return minus(fmtFixed(v, 1));
}

/** 176160768 -> "176,160,768" without relying on locale. */
export function withCommas(n: number): string {
  const s = String(Math.trunc(Math.abs(n)));
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ",";
    out += s[i];
  }
  return (n < 0 ? "-" : "") + out;
}

/**
 * Python-like rounding for display: nudge binary noise away from the halfway
 * point so JS agrees with NumPy (1.0205000000000002 -> 1.02 at 3 dp).
 */
export function roundTo(x: number, dp: number): number {
  const adj = x < 0 ? x + 1e-9 : x - 1e-9;
  const n = Number(adj.toFixed(dp));
  return Object.is(n, -0) ? 0 : n;
}

/** Trimmed, space-free-per-item list of formatted numbers. */
export function fmtNumList(v: readonly number[], dp: number): string[] {
  return v.map((x) => {
    const n = roundTo(x, dp);
    let s = n.toFixed(dp);
    if (dp > 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    return s === "-0" ? "0" : s;
  });
}

/** `[0.5205, 0.053, 0.5112, -0.002]` with trailing zeros trimmed, NumPy-style. */
export function fmtVec(v: readonly number[], dp: number): string {
  return `[${fmtNumList(v, dp).join(", ")}]`;
}
