import type { CSSProperties } from "react";
import { roughEllipse, type PathSpec } from "../../../lib/rough";

/** Locale-free comma grouping for every integer on screen. */
export function formatInt(n: number): string {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** CSS custom-property helper for the few dynamic positions in lesson 6. */
export function cssVars(vars: Record<string, string | number>): CSSProperties {
  return vars as CSSProperties;
}

export function RoughPaths({ paths }: { paths: PathSpec[] }) {
  return (
    <g>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill={p.fill}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

/** Mint hand-drawn confirmation tick (drawn, never a font glyph). */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`mx6-tick ${className}`.trim()}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      <circle cx="12" cy="12" r="10.1" fill="#bfe3c6" stroke="#275a3a" strokeWidth="1.6" />
      <path
        d="M6.4 12.5 10.2 16.2 17.4 8.1"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Pencil ring drawn around the chosen wrong answer (gentle, never a red X). */
export function PencilRing({
  seed = "mx6-pencil-ring",
  className = "",
}: {
  seed?: string;
  className?: string;
}) {
  const paths = roughEllipse(50, 50, 94, 86, {
    seed,
    stroke: "#6e675e",
    strokeWidth: 1.7,
    roughness: 1.9,
  });
  return (
    <svg
      className={`mx6-pencil-ring ${className}`.trim()}
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      <RoughPaths paths={paths} />
    </svg>
  );
}

/** Five-stroke tally clump (four uprights plus one slash). */
export function TallyGlyph({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`mx6-tally-glyph ${className}`.trim()}
      viewBox="0 0 26 24"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M5 4.2 4.4 20" />
      <path d="M9.2 3.7 9 19.6" />
      <path d="M13.3 4.1 13.6 20.3" />
      <path d="M17.5 3.6 17.9 19.4" />
      <path d="M2.7 17.4 21.6 5.8" />
    </svg>
  );
}
