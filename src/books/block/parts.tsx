import type { ButtonHTMLAttributes, ReactNode } from "react";

export function ResetIcon({ size = 15 }: { size?: number }) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      width={size}
      height={size}
      viewBox="0 0 20 20"
      className="b3-reset-icon"
    >
      <path
        d="M4.2 7.2A6.6 6.6 0 1 1 3.6 12"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.9"
        strokeLinecap="round"
      />
      <path d="M3.6 3.2v4.2h4.2" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

type ToolButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { children: ReactNode };

/** Small circular-arrow tool button used for resets/replays across the book. */
export function ToolButton({ children, className = "", ...rest }: ToolButtonProps) {
  return (
    <button type="button" className={`b3-tool ${className}`.trim()} {...rest}>
      <ResetIcon />
      <span>{children}</span>
    </button>
  );
}

export function PlusDisc({ className = "" }: { className?: string }) {
  return (
    <span aria-hidden="true" className={`b3-plus ${className}`.trim()}>
      <span className="b3-plus-sign">+</span>
    </span>
  );
}

export function MintStamp({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <span className={`b3-mintstamp ${className}`.trim()}>{children}</span>;
}

/** A row of 8 short ink bars scaled to a 0..max range. */
export function MiniTicks({
  values,
  max = 14,
  ghost,
  className = "",
}: {
  values: number[];
  max?: number;
  ghost?: boolean;
  className?: string;
}) {
  return (
    <span aria-hidden="true" className={`b3-miniticks ${ghost ? "is-ghost" : ""} ${className}`.trim()}>
      {values.map((v, i) => (
        <span
          key={i}
          className="b3-minitick"
          style={{ height: `${Math.max(3, Math.min(1, Math.abs(v) / max) * 100)}%` }}
        />
      ))}
    </span>
  );
}

/** Tiny two-shelf press glyph (used in 3.6 panels and 3.7 keep card). */
export function PressGlyph({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 40 42" className={`b3-pressglyph ${className}`.trim()}>
      <rect x="5" y="3" width="30" height="36" rx="2.5" fill="#A94835" stroke="#23201C" strokeWidth="1.6" />
      <rect x="8" y="7" width="24" height="4" rx="1" fill="#C9973F" stroke="#23201C" strokeWidth="1" />
      <rect x="9" y="14" width="22" height="9" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.1" />
      <rect x="9" y="26" width="22" height="9" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.1" />
      <path d="M13 19c2.5-4.5 5.5-4.5 8 0" fill="none" stroke="#2F5D8C" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="23.5" cy="30.5" r="2.1" fill="#F6D64A" stroke="#23201C" strokeWidth="0.9" />
      <path d="M13 30.5h6" stroke="#23201C" strokeWidth="1.3" strokeLinecap="round" />
      <path d="M5 15.5h2.5M5 27.5h2.5M32.5 15.5H35M32.5 27.5H35" stroke="#A94835" strokeWidth="1.4" />
    </svg>
  );
}
