import type { ReactNode } from "react";
import type { PathSpec } from "../../../lib/rough";

/** Pinned toy-check readings for 4.1 (seed-0 two-block wiring, before/after each norm). */
export const START_NORM = 8.576;
export const WIRING_READINGS = { bb: 8.752, ba: 8.0, ab: 8.001, aa: 8.0 } as const;
export type WiringKey = keyof typeof WIRING_READINGS;

/** Rounded last-seat row after rmsnorm(x, g_f) with g_f = 1, seed 0 (4.3 snippet stream). */
export const ROW64: readonly number[] = [
  -0.628, 0.154, -0.782, 2.207, -0.663, -0.426, -1.003, -0.326,
  -0.006, 0.722, -0.574, -0.175, -1.333, -0.779, 2.593, 0.98,
  -0.735, -1.258, -0.918, -0.02, 0.033, -0.7, -1.211, 1.338,
  0.425, -0.352, -0.208, -0.498, -2.763, 0.109, -1.007, -0.944,
  -0.602, 0.689, -1.101, -1.35, 0.602, 0.71, -0.902, 0.529,
  -0.274, 0.284, -1.187, 0.784, 1.132, 0.599, 0.525, -3.55,
  0.245, -0.024, -0.138, -0.593, 0.052, 0.388, -0.248, -0.436,
  1.157, -1.04, 0.969, 0.166, -0.757, -0.273, -0.866, 0.635,
];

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

/** Drawn mint tick stamp (no Unicode tick glyphs anywhere in the UI). */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`ll4-stamp-tick ${className}`.trim()}
      viewBox="0 0 40 40"
      aria-hidden="true"
      focusable="false"
    >
      <circle cx="20" cy="20" r="15.5" fill="#BFE3C6" stroke="#275A3A" strokeWidth="1.9" />
      <circle
        cx="20"
        cy="20"
        r="18"
        fill="none"
        stroke="#275A3A"
        strokeWidth="1.1"
        strokeDasharray="3 2.6"
      />
      <path
        d="M11.6 20.8 L17.4 26.6 L28.4 13.6"
        fill="none"
        stroke="#23201C"
        strokeWidth="3.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Stable wrapper for chapter point-at notes. Keeps code tokens inline and readable. */
export function PointNote({ children }: { children: ReactNode }) {
  return <p className="ll4-point">{children}</p>;
}

/** Hand-drawn pen-blue down arrow used to stack channels at narrow widths. */
export function ArrowDown({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`ll4-arrowdown ${className}`.trim()}
      viewBox="0 0 24 34"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M12 2 C 11 10, 13 20, 12 28"
        fill="none"
        stroke="#2f5d8c"
        strokeWidth="2.3"
        strokeLinecap="round"
      />
      <path
        d="M5.6 21.5 L12 29.6 L18.4 21.5"
        fill="none"
        stroke="#2f5d8c"
        strokeWidth="2.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** A strip of masking tape. Position it with the caller's class. */
export function Tape({ className = "" }: { className?: string }) {
  return <span className={`ll4-tape ${className}`.trim()} aria-hidden="true" />;
}
