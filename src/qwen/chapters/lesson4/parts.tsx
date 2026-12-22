import type { PathSpec } from "../../../lib/rough";

/** Renders seeded rough.js path specs as a decorative SVG. */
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

/** Mint hand-drawn tick shown on solved options. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 28 28"
      className={`qw4-tick ${className}`.trim()}
    >
      <path
        d="M4.4 15.4 C7.6 17.4 9.8 19.6 11.6 22.2 C15.2 15.6 19.2 9.6 24.6 4.6"
        fill="none"
        stroke="#2f6b45"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M4.6 16 C7.4 17.6 9.2 19.3 10.7 21.3"
        fill="none"
        stroke="#bfe3c6"
        strokeWidth="4.6"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Single polite live region. Bump seq to re-announce identical text. */
export function Live({
  text,
  seq,
  className = "qw4-sr",
}: {
  text: string;
  seq: number;
  className?: string;
}) {
  return (
    <div className={className} aria-live="polite" aria-atomic="true">
      <span key={seq}>{text}</span>
    </div>
  );
}
