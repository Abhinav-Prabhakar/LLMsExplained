import { useCallback, useState, type ReactNode } from "react";
import type { PathSpec } from "../../../lib/rough";

/* ---------- Shared marks ---------- */

export function RoughG({ paths }: { paths: PathSpec[] }) {
  return (
    <>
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
    </>
  );
}

/** Mint hand-drawn tick used by every check's solved state. */
export function Tick({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`qw1-tick ${className}`.trim()}
      viewBox="0 0 26 18"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M3 10 C 6 9, 8.5 12.5, 11 15 C 14 9, 18 4, 24 2"
        fill="none"
        stroke="#275a3a"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** Inline monospace value inside body copy. */
export function Mono({ children }: { children: ReactNode }) {
  return <code className="qw1-mono">{children}</code>;
}

/** A taped paper slip used for the blueprint's taped notes. */
export function TapeNote({ children }: { children: ReactNode }) {
  return (
    <p className="qw1-tape-note">
      <span className="qw1-tape" aria-hidden="true" />
      <span className="qw1-tape-text">{children}</span>
    </p>
  );
}

/* ---------- One live region per chapter ---------- */

export interface Said {
  text: string;
  n: number;
}

export function useSay(): [Said, (text: string) => void] {
  const [msg, setMsg] = useState<Said>({ text: "", n: 0 });
  const say = useCallback((text: string) => {
    setMsg((m) => ({ text, n: m.n + 1 }));
  }, []);
  return [msg, say];
}

export function Live({ id, msg }: { id: string; msg: Said }) {
  return (
    <p id={id} className="qw1-sr" role="status" aria-live="polite">
      <span key={msg.n}>{msg.text}</span>
    </p>
  );
}

/* ======================================================================
   1.1 — Toy phrasebook tokenizer (mirrors 1.1_tokens.py exactly)
   ====================================================================== */

/** Piece -> id, in the snippet's order. `Ġ` is U+0120. */
export const PIECE: Record<string, number> = {
  "Ġthe": 0,
  "Ġlantern": 1,
  "Ġmer": 2,
  chant: 3,
  "Ġstall": 4,
  "Ġ开": 5,
  "门": 6,
  "Ġ": 7,
  t: 8,
  h: 9,
  e: 10,
  l: 11,
  a: 12,
  n: 13,
  r: 14,
  s: 15,
};

export interface Tokens {
  pieces: string[];
  ids: number[];
}

/** Byte-level space mark, greedy longest phrasebook match, <unk> id 0. */
export function encode(text: string): Tokens {
  // Match Python over Unicode code points (not UTF-16 units).
  const chars = Array.from(text, (c) => (c === " " ? "Ġ" : c));
  const pieces: string[] = [];
  let i = 0;
  while (i < chars.length) {
    let hit = false;
    for (let j = chars.length; j > i; j--) {
      const sub = chars.slice(i, j).join("");
      if (Object.prototype.hasOwnProperty.call(PIECE, sub)) {
        pieces.push(sub);
        i = j;
        hit = true;
        break;
      }
    }
    if (!hit) {
      pieces.push("<unk>");
      i += 1;
    }
  }
  const ids = pieces.map((p) => (Object.prototype.hasOwnProperty.call(PIECE, p) ? PIECE[p] : 0));
  return { pieces, ids };
}

/** Phrasebook tags sorted by id (16 entries, ids 0–15). */
export const TAGS: { piece: string; id: number }[] = Object.keys(PIECE)
  .map((piece) => ({ piece, id: PIECE[piece] }))
  .sort((a, b) => a.id - b.id);
