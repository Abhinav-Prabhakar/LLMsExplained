import { useMemo, type CSSProperties, type ReactNode } from "react";
import { roughEllipse, roughLine, type PathSpec } from "../../lib/rough";

/** Decorative yellow bead with ink outline, white highlight arc and pencil shadow. */
export function Bead({
  className = "",
  style,
  children,
}: {
  className?: string;
  style?: CSSProperties;
  children?: ReactNode;
}) {
  return (
    <span aria-hidden="true" className={`b4-bead ${className}`} style={style}>
      <span className="b4-bead-face" />
      {children}
    </span>
  );
}

/** Strip of masking tape. Position with a scene class. */
export function Tape({ className = "", style }: { className?: string; style?: CSSProperties }) {
  return <span aria-hidden="true" className={`b4-tape ${className}`} style={style} />;
}

/** Small mint tick (never the only signal — always paired with words). */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <span aria-hidden="true" className={`b4-tickmark ${className}`}>
      <svg viewBox="0 0 20 20" focusable="false">
        <path
          d="M3.2 11.2 7.8 15.6 17 4.6"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </span>
  );
}

/** Renders fixed-seed rough.js paths inside a parent <svg>. */
export function RoughMarks({ paths, className = "" }: { paths: PathSpec[]; className?: string }) {
  return (
    <g className={className} aria-hidden="true">
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill={p.fill && p.fill !== "none" ? p.fill : "none"}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

export function RoughUnderline({
  x1,
  y1,
  x2,
  y2,
  stroke = "#B4842C",
  strokeWidth = 2.4,
  seed = "b4-underline",
  className = "",
}: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  stroke?: string;
  strokeWidth?: number;
  seed?: string;
  className?: string;
}) {
  const paths = useMemo(
    () => roughLine(x1, y1, x2, y2, { seed, stroke, strokeWidth, roughness: 1.5 }),
    [x1, y1, x2, y2, stroke, strokeWidth, seed]
  );
  return <RoughMarks paths={paths} className={className} />;
}

export function RoughRing({
  cx,
  cy,
  rx,
  ry,
  stroke = "#2f5d8c",
  strokeWidth = 2,
  seed = "b4-ring",
  className = "",
}: {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  stroke?: string;
  strokeWidth?: number;
  seed?: string;
  className?: string;
}) {
  const paths = useMemo(
    () => roughEllipse(cx, cy, rx * 2, ry * 2, { seed, stroke, strokeWidth, roughness: 1.7 }),
    [cx, cy, rx, ry, stroke, strokeWidth, seed]
  );
  return <RoughMarks paths={paths} className={className} />;
}

/** Final bridge sentence to the next chapter. */
export function Bridge({ children }: { children: ReactNode }) {
  return <p className="b4-bridge">{children}</p>;
}

/** The single polite live region for a chapter. */
export function LiveRegion({ text }: { text: string }) {
  return (
    <p className="b4-sr" role="status" aria-live="polite" aria-atomic="true">
      {text}
    </p>
  );
}

/** Double-ring rubber stamp. Words always carry the meaning; colour is a bonus. */
export function RoundStamp({
  children,
  tone = "mint",
  className = "",
}: {
  children: ReactNode;
  tone?: "mint" | "ink" | "red";
  className?: string;
}) {
  return <span className={`b4-stamp b4-stamp-${tone} ${className}`}>{children}</span>;
}
