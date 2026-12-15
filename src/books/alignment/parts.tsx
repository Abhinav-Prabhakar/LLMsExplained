import type { CSSProperties, ReactNode } from "react";

/** Red pencil pointing straight down; the nib sits at the bottom centre (13, 119). */
export function Pencil({
  className = "",
  style,
}: {
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <svg
      className={`b6-pencil ${className}`}
      style={style}
      viewBox="0 0 26 120"
      aria-hidden="true"
      focusable="false"
    >
      <path d="M13 119 6 98h14Z" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" strokeLinejoin="round" />
      <path d="M13 119 10.6 111h4.8Z" fill="#23201c" />
      <path d="M6 98h14" stroke="#23201c" strokeWidth="1.5" />
      <rect x="5.5" y="20" width="15" height="78" fill="#c8462f" stroke="#23201c" strokeWidth="1.8" />
      <path d="M5.5 28h15M5.5 90h15" stroke="#23201c" strokeWidth="1.4" />
      <rect x="5" y="6" width="16" height="14" rx="3" fill="#e9a9a0" stroke="#23201c" strokeWidth="1.8" />
      <path d="M5.5 20h15" stroke="#23201c" strokeWidth="1.6" />
    </svg>
  );
}

/** Small circular mint check stamp. */
export function MintStamp({
  children,
  className = "",
  style,
  size = 62,
  justCheck = false,
}: {
  children?: ReactNode;
  className?: string;
  style?: CSSProperties;
  size?: number;
  justCheck?: boolean;
}) {
  const check = (
    <svg viewBox="0 0 24 24" className="b6-stamp-check" aria-hidden="true" focusable="false">
      <path
        d="m5 12.6 4.6 4.6L19 7.2"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
  return (
    <span
      className={`b6-stamp b6-stamp-mint${justCheck ? " is-mini" : ""} ${className}`}
      style={{ width: size, height: size, ...style }}
    >
      {check}
      {!justCheck && children ? <span className="b6-stamp-word">{children}</span> : null}
    </span>
  );
}

/** A tiny piece of masking tape. Position it with per-chapter classes. */
export function Tape({ className = "", style }: { className?: string; style?: CSSProperties }) {
  return <span aria-hidden="true" className={`b6-tape ${className}`} style={style} />;
}

export type StationIconName = "tag" | "trace" | "compare" | "steer" | "test";

/** Hand-drawn line icons shared by the 6.7 station tickets and alignment card. */
export function StationIcon({ name, className = "" }: { name: StationIconName; className?: string }) {
  const common = {
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <svg
      className={`b6-icon ${className}`}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      {name === "tag" && (
        <g {...common}>
          <path d="M3.5 12.2 11.6 4h7.2v7.2l-8.1 8.1z" />
          <circle cx="14.4" cy="8.8" r="1.5" />
          <path d="M3.8 12 7 15.2" />
        </g>
      )}
      {name === "trace" && (
        <g {...common}>
          <path d="M4 19.5h16" />
          <path d="M6.5 14.8 14.6 6.7l3 3-8.1 8.1H6.5z" />
          <path d="M13 8.3l3 3" />
        </g>
      )}
      {name === "compare" && (
        <g {...common}>
          <rect x="3.5" y="6.5" width="7.2" height="13" rx="1" />
          <rect x="13.3" y="6.5" width="7.2" height="13" rx="1" />
          <path d="M15.2 4h4.4v2.8h-4.4z" fill="#e7c98c" />
          <path d="M5.6 10.5h3M5.6 13.5h3M15.4 10.5h3M15.4 13.5h3" />
        </g>
      )}
      {name === "steer" && (
        <g {...common}>
          <circle cx="12" cy="9" r="5.6" />
          <path d="M12 9 15.2 5.8" />
          <path d="M2.5 20c3.2-2.6 6.3-2.6 9.5 0s6.3 2.6 9.5 0" />
          <path d="M19.5 17.3 22 20l-2.5 2" />
        </g>
      )}
      {name === "test" && (
        <g {...common}>
          <rect x="4" y="3.5" width="12.5" height="16" rx="1.4" />
          <path d="M6.8 8h6.8M6.8 11.6h6.8M6.8 15.2h3.6" />
          <path d="M14 16.3a4.6 4.6 0 1 1 3.6-1.6" />
          <path d="M17.2 12.4 18 14.9l2.4-.9" />
        </g>
      )}
    </svg>
  );
}
