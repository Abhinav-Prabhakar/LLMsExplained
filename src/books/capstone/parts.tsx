import type { CSSProperties } from "react";
import { BOOKS, CLOTH, type BookNo } from "./pocket";

export type PartIconKind = "arcs" | "scissors" | "block" | "loss" | "fan" | "reply";

/** Tiny ink doodles for the six working parts (and their socket ghosts). */
export function PartIcon({ kind, className = "" }: { kind: PartIconKind; className?: string }) {
  const common = {
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.6,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <svg viewBox="0 0 48 36" aria-hidden="true" focusable="false" className={`b7-part-icon ${className}`}>
      {kind === "arcs" && (
        <g {...common}>
          <rect x="8" y="22" width="11" height="9" rx="1.2" />
          <rect x="20" y="22" width="11" height="9" rx="1.2" />
          <rect x="32" y="22" width="9" height="9" rx="1.2" />
          <path d="M13 18c-2-7 2-11 6-11" />
          <path d="M25 18c-3-9 2-14 8-14" />
          <path d="M36 18c1-5 4-8 7-8" />
          <path d="M13 26h10M25 26h10" opacity="0.45" />
        </g>
      )}
      {kind === "scissors" && (
        <g {...common}>
          <circle cx="12" cy="11" r="3.2" />
          <circle cx="12" cy="24" r="3.2" />
          <path d="M15 13l22 13M15 22l22-13" />
          <path d="M24 20l8 5" strokeDasharray="1.5 3" />
          <circle cx="41" cy="7" r="1.2" fill="currentColor" />
          <circle cx="41" cy="29" r="1.2" fill="currentColor" />
        </g>
      )}
      {kind === "block" && (
        <g {...common}>
          <path d="M13 6v24M35 6v24M9 30h30" />
          <rect x="18" y="9" width="12" height="6" rx="1" />
          <rect x="18" y="19" width="12" height="6" rx="1" />
          <path d="M10 16c8 3 10 3 26 0" stroke="#C8462F" strokeWidth="2" />
          <path d="M24 4v5M21.5 6.5h5" />
        </g>
      )}
      {kind === "loss" && (
        <g {...common}>
          <path d="M8 7v23h33" />
          <path d="M11 10c8 1 12 9 16 13 3 3 7 4 12 4" />
          <circle cx="27" cy="22" r="2.6" fill="#F6D64A" stroke="#23201C" />
          <path d="M11 31c8-1 16-6 28-17" strokeDasharray="1.5 3" opacity="0.6" />
        </g>
      )}
      {kind === "fan" && (
        <g {...common}>
          <path d="M24 31L11 13l6-4 7 17 1-22 7 1-2 21 9-13 5 5z" />
          <path d="M24 31l1-9" />
        </g>
      )}
      {kind === "reply" && (
        <g {...common}>
          <rect x="7" y="8" width="24" height="17" rx="1.5" />
          <path d="M11 13h14M11 17h10" opacity="0.55" />
          <path d="M29 28l12-14 3 2.5-12 14-4 1.5z" fill="#F4EEE0" />
          <path d="M38 15.5l3 2.5" />
        </g>
      )}
    </svg>
  );
}

/** A small stitched cloth swatch carrying a book number. */
export function BookBadge({ book, size = "sm" }: { book: BookNo; size?: "sm" | "md" }) {
  const style: CSSProperties = { backgroundColor: CLOTH[book] };
  return (
    <span
      className={`b7-bookbadge b7-bookbadge-${size}`}
      style={style}
      title={`Book ${book} · ${BOOKS[book].name}`}
      aria-hidden="true"
    >
      {book}
    </span>
  );
}

/** The Pocket Press, reduced to a tiny ink doodle for certificates and margins. */
export function TinyPress({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 96 64" aria-hidden="true" focusable="false" className={`b7-tinypress ${className}`}>
      <g fill="none" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <rect x="24" y="16" width="46" height="34" rx="4" fill="#F4EEE0" />
        <rect x="29" y="21" width="36" height="24" rx="2" fill="#35322D" opacity="0.14" />
        <path d="M29 27c9 5 27 5 36 0" stroke="#C8462F" strokeDasharray="3 3" />
        <circle cx="47" cy="33" r="6" fill="#FBF7EE" />
        <path d="M47 33l3-3" stroke="#B4842C" />
        <path d="M44 12h6v4h-6zM47 6v6" />
        <path d="M70 27h10v7H70z" fill="#F6D64A" />
        <path d="M80 30l-2.5 2.5M80 30l-2.5-2.5" />
        <path d="M24 24h-9v12h9" stroke="#C8462F" strokeWidth="2.2" />
        <path d="M15 30H8" stroke="#B4842C" strokeWidth="2.4" />
        <path d="M8 27v6M8 36c6 4 18 6 30 4" strokeDasharray="2 3" opacity="0.6" />
        <path d="M26 50l-3 8M68 50l3 8" />
      </g>
    </svg>
  );
}

/** A mint tick used for gentle correct-answer feedback. */
export function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false" className={`b7-minttick ${className}`}>
      <circle cx="10" cy="10" r="8.6" fill="#BFE3C6" stroke="#23201C" strokeWidth="1.4" />
      <path d="M5.6 10.4l2.9 3 5.7-6.6" fill="none" stroke="#23201C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** A tiny scissors mark used where a slip falls out of the seat window. */
export function ScissorsMark({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 18 18" aria-hidden="true" focusable="false" className={`b7-scissorsmark ${className}`}>
      <g fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
        <circle cx="4.5" cy="4.5" r="2.2" />
        <circle cx="4.5" cy="13.5" r="2.2" />
        <path d="M6.4 6l9.5 7.5M6.4 12l9.5-7.5" />
      </g>
    </svg>
  );
}
