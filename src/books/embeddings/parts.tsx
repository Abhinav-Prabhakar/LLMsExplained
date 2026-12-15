import { Fragment, type CSSProperties, type ReactNode } from "react";
import type { PathSpec } from "../../lib/rough";
import type { Station } from "./data";

/** The pen-blue space notch: a small three-sided open box. SR says "space". */
export function Notch() {
  return (
    <span className="b2-notch" role="img" aria-label="space">
      <span className="b2-notch-glyph" aria-hidden="true">
        ␣
      </span>
    </span>
  );
}

/** Render any string, swapping each ␣ for the pen-blue notch span. */
export function WithNotches({ text }: { text: string }) {
  const parts = text.split("␣");
  return (
    <>
      {parts.map((part, i) => (
        <Fragment key={i}>
          {i > 0 ? <Notch /> : null}
          {part}
        </Fragment>
      ))}
    </>
  );
}

/** Render rough.js path specs inside an SVG. */
export function RoughPaths({
  paths,
  className,
  dash,
}: {
  paths: PathSpec[];
  className?: string;
  dash?: string;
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
          strokeDasharray={dash}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

/** Mint double-ring stamp with a check mark; optional short hand word. */
export function MintStamp({
  children,
  className = "",
  style,
  justCheck = false,
}: {
  children?: ReactNode;
  className?: string;
  style?: CSSProperties;
  justCheck?: boolean;
}) {
  return (
    <span
      className={`b2-stamp b2-stamp-mint${justCheck ? " is-check" : ""} ${className}`}
      style={style}
    >
      <svg viewBox="0 0 24 24" className="b2-stamp-check" aria-hidden="true" focusable="false">
        <path
          d="m5 12.6 4.6 4.6L19 7.2"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      {!justCheck && children ? <span className="b2-stamp-word">{children}</span> : null}
    </span>
  );
}

/** Masking tape corner. */
export function MaskTape({ className = "", style }: { className?: string; style?: CSSProperties }) {
  return <span aria-hidden="true" className={`b2-mtape ${className}`} style={style} />;
}

/** Green-handled scissors, blades pointing right. */
export function ScissorsIcon({
  className = "",
  style,
}: {
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <svg
      className={`b2-scissors ${className}`}
      style={style}
      viewBox="0 0 52 38"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M23 19 47 7" fill="none" stroke="#23201c" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M23 19 47 31" fill="none" stroke="#23201c" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M40 5 47 7 44 12" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
      <ellipse cx="11" cy="10" rx="9" ry="6.4" fill="#4e735f" stroke="#23201c" strokeWidth="2" transform="rotate(-24 11 10)" />
      <ellipse cx="11" cy="28" rx="9" ry="6.4" fill="#4e735f" stroke="#23201c" strokeWidth="2" transform="rotate(24 11 28)" />
      <ellipse cx="11" cy="10" rx="4.4" ry="2.6" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.3" transform="rotate(-24 11 10)" />
      <ellipse cx="11" cy="28" rx="4.4" ry="2.6" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.3" transform="rotate(24 11 28)" />
      <circle cx="23" cy="19" r="3.2" fill="#c8462f" stroke="#23201c" strokeWidth="1.6" />
    </svg>
  );
}

/** Small station icons for the 2.7 wrapping-paper fold-out. */
export function StationIcon({ station, className = "" }: { station: Station; className?: string }) {
  const common = {
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <svg
      className={`b2-station-icon ${className}`}
      viewBox="0 0 36 36"
      aria-hidden="true"
      focusable="false"
    >
      {station.icon === "cut" && (
        <g>
          <g {...common}>
            <path d="M16 18 31 10M16 18l15 8" />
          </g>
          <ellipse cx="8.5" cy="12" rx="5.6" ry="3.8" fill="#4e735f" stroke="#23201c" strokeWidth="1.5" transform="rotate(-24 8.5 12)" />
          <ellipse cx="8.5" cy="24" rx="5.6" ry="3.8" fill="#4e735f" stroke="#23201c" strokeWidth="1.5" transform="rotate(24 8.5 24)" />
          <circle cx="16" cy="18" r="2" fill="#c8462f" stroke="#23201c" strokeWidth="1.2" />
        </g>
      )}
      {station.icon === "tag" && (
        <g {...common}>
          <rect x="4" y="8" width="28" height="20" rx="1.5" fill="#f4eee0" />
          <path d="M8 14h8M8 20h16M8 25h11" />
          <path d="M22 13h6v5h-6z" fill="#e9d6ae" />
          <circle cx="24.5" cy="15.5" r="1" fill="#23201c" />
        </g>
      )}
      {station.icon === "lookup" && (
        <g {...common}>
          <path d="M10 5h14l-3 6 3 6H10z" fill="#e9d6ae" />
          <circle cx="20.5" cy="11" r="1.6" />
          <path d="M17 17v4c0 3 4 3 4 6v5" />
          <path d="M13 27h12M15 31h8" />
        </g>
      )}
      {station.icon === "stamp" && (
        <g {...common}>
          <path d="M3 7h30" />
          <g fill="#e9d6ae">
            <rect x="6" y="10" width="7" height="7" rx="1" />
            <rect x="14.5" y="10" width="7" height="7" rx="1" />
            <rect x="23" y="10" width="7" height="7" rx="1" />
          </g>
          <path d="M9.5 10v7M18 10v7M26.5 10v7" />
          <path d="M8 22h20M8 27h20M8 31h14" />
        </g>
      )}
      {station.icon === "wash" && (
        <g>
          <circle cx="16" cy="17" r="8" fill="rgba(191,227,198,0.6)" stroke="#23201c" strokeWidth="1.7" />
          <path d="M22 22l7 7" {...common} strokeWidth={2.4} />
          <g {...common} stroke="#4e735f">
            <path d="M7 12c3-2 5-2 7 0M6 17c3-2 5-2 7 0M7 22c3-2 5-2 7 0" />
          </g>
        </g>
      )}
    </svg>
  );
}

/** Green twine bridge line closing every chapter. */
export function Bridge({ children }: { children: ReactNode }) {
  return (
    <div className="b2-bridge">
      <svg
        className="b2-bridge-line"
        viewBox="0 0 600 20"
        preserveAspectRatio="none"
        aria-hidden="true"
        focusable="false"
      >
        <path
          d="M2 12 C 62 3, 118 17, 184 10 S 304 4, 372 12 S 498 16, 568 9"
          fill="none"
          stroke="#4e735f"
          strokeWidth="2.2"
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
        <path
          d="M562 3 574 9 563 16"
          fill="none"
          stroke="#4e735f"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
        <circle cx="568" cy="9" r="3.4" fill="#4e735f" />
      </svg>
      <p className="b2-bridge-text">{children}</p>
    </div>
  );
}

/** Tiny pencil arrow / twine stroke used as inline ornament. */
export function HandArrow({ color = "currentColor", className = "" }: { color?: string; className?: string }) {
  return (
    <svg className={`b2-inline-arrow ${className}`} viewBox="0 0 34 14" aria-hidden="true" focusable="false">
      <path d="M2 10C10 2 21 2 30 7" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" />
      <path d="m25 3 6 4-6 4" fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
