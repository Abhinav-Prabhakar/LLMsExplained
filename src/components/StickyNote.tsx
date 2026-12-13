import type { ReactNode } from "react";
import { RoughFrame } from "./Doodle";

interface StickyNoteProps {
  seed: string;
  children: ReactNode;
  rotate?: number;
  className?: string;
  onClick?: () => void;
  pressed?: boolean;
}

/** A paper-2 sticky note with a doodled edge. Becomes a toggle button when onClick is given. */
export function StickyNote({ seed, children, rotate = -1, className = "", onClick, pressed }: StickyNoteProps) {
  const cls =
    "relative block bg-paper-2 px-4 py-3 text-left font-hand text-xl leading-snug " +
    "shadow-[2px_3px_0_rgba(35,32,28,0.12)] transition-[translate,background-color] duration-200 " +
    "hover:-translate-y-0.5 aria-pressed:bg-highlight " + className;
  const style = { rotate: `${rotate}deg` };
  const frame = <RoughFrame seed={seed} roughness={1.6} />;

  if (onClick) {
    return (
      <button type="button" aria-pressed={!!pressed} onClick={onClick} className={cls} style={style}>
        {frame}
        {children}
      </button>
    );
  }
  return (
    <div className={cls} style={style}>
      {frame}
      {children}
    </div>
  );
}
