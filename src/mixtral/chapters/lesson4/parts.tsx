import type { PathSpec } from "../../../lib/rough";

/** 41984000 -> "41,984,000" without relying on locale. */
export function withCommas(n: number): string {
  const s = String(Math.trunc(Math.abs(n)));
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ",";
    out += s[i];
  }
  return (n < 0 ? "-" : "") + out;
}

/** Fixed 3-dp value for the aux loss; 1.0 prints as "1.0", not "1.000". */
export function auxText(v: number): string {
  return v === 1 ? "1.0" : v.toFixed(3);
}

/** Compare two expert pairs without caring about order. */
export function samePair(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  const sa = [...a].sort((x, y) => x - y);
  const sb = [...b].sort((x, y) => x - y);
  return sa.every((v, i) => v === sb[i]);
}

/** Seeded rough paths as a self-contained SVG. */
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

/** Mint hand-drawn tick used beside confirmed checks. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 24 24"
      className={`mx4-tick ${className}`.trim()}
    >
      <path
        d="M3.5 13.2 9.2 18.6 20.5 5.4"
        fill="none"
        stroke="#2f6b45"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M5.4 14.9 9.3 17.4"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="3.4"
        strokeLinecap="round"
      />
    </svg>
  );
}
