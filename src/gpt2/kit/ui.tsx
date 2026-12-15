import type { CSSProperties, ReactNode } from "react";

/** Inline code in running text. */
export function Py({ children }: { children: ReactNode }) {
  return <code className="py-inline">{children}</code>;
}

/** A tensor-shape tag, e.g. (B, T, 64). */
export function ShapeTag({
  children,
  tone = "plain",
  className = "",
}: {
  children: ReactNode;
  tone?: "plain" | "blue" | "red" | "mint";
  className?: string;
}) {
  return <span className={`shape-tag shape-tag-${tone} ${className}`.trim()}>{children}</span>;
}

/** Handwritten margin note. Keep it to a phrase; pair it with an arrow in the scene. */
export function MarginNote({
  children,
  tone = "red",
  className = "",
  style,
}: {
  children: ReactNode;
  tone?: "red" | "ink" | "pencil" | "blue";
  className?: string;
  style?: CSSProperties;
}) {
  return (
    <span className={`margin-note margin-note-${tone} ${className}`.trim()} style={style}>
      {children}
    </span>
  );
}

/** A small yellow "?" bubble used only when a chapter really wants a hand-written nudge. */
export function HintMark({ children }: { children: ReactNode }) {
  return (
    <span className="hint-mark">
      <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className="h-5 w-5 shrink-0 -rotate-6">
        <circle cx="12" cy="12" r="9.6" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
        <path
          d="M8.9 9.5c.2-1.9 1.6-3.1 3.4-3 1.8.1 3.1 1.3 3.1 3 0 2.2-2.9 2.5-3.3 4.4M12 17.2v.3"
          fill="none"
          stroke="#23201C"
          strokeWidth="1.9"
          strokeLinecap="round"
        />
      </svg>
      <span>{children}</span>
    </span>
  );
}


