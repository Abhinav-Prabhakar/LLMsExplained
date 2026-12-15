import type { KeyboardEvent, MouseEvent } from "react";
import type { PathSpec } from "../../../lib/rough";
import { TOKENS } from "./data";

/** A word with its token index as a subscript: the₀ … mat₅. */
export function Tok({ i }: { i: number }) {
  return (
    <span className="l3-tok">
      {TOKENS[i]}
      <sub className="l3-sub">{i}</sub>
    </span>
  );
}

/** Plain rough.js paths (no draw-on animation) for hand-drawn SVG overlays. */
export function RoughPaths({ paths }: { paths: PathSpec[] }) {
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
        />
      ))}
    </>
  );
}

/** #RRGGBB + alpha -> rgba(). */
export function hexA(hex: string, alpha: number): string {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  const a = Math.max(0, Math.min(1, alpha));
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
}

interface EndSwitchProps {
  title: string;
  leftLabel: string;
  rightLabel: string;
  leftCaption?: string;
  rightCaption?: string;
  /** true = right end is active. */
  checked: boolean;
  onChange: (next: boolean) => void;
  ariaLabel: string;
  className?: string;
}

/**
 * A two-end light switch. One Tab stop: Space/Enter toggles; Left/Right jumps
 * straight to that end; a pointer click picks the half that was clicked.
 */
export function EndSwitch({
  title,
  leftLabel,
  rightLabel,
  leftCaption,
  rightCaption,
  checked,
  onChange,
  ariaLabel,
  className = "",
}: EndSwitchProps) {
  const onClick = (e: MouseEvent<HTMLButtonElement>) => {
    if (e.detail === 0) {
      onChange(!checked);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const wantRight = e.clientX - rect.left >= rect.width / 2;
    if (wantRight !== checked) onChange(wantRight);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (checked) onChange(false);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (!checked) onChange(true);
    }
  };

  return (
    <div className={`l3-switch-wrap ${className}`.trim()}>
      <span className="l3-switch-title">{title}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={ariaLabel}
        className="l3-switch"
        onClick={onClick}
        onKeyDown={onKeyDown}
      >
        <span className={`l3-switch-side${!checked ? " is-on" : ""}`}>
          <span className="l3-switch-main">{leftLabel}</span>
          {leftCaption && <span className="l3-switch-cap">{leftCaption}</span>}
        </span>
        <span className="l3-switch-track" aria-hidden="true">
          <span className={`l3-switch-knob${checked ? " is-right" : ""}`} />
        </span>
        <span className={`l3-switch-side${checked ? " is-on" : ""}`}>
          <span className="l3-switch-main">{rightLabel}</span>
          {rightCaption && <span className="l3-switch-cap">{rightCaption}</span>}
        </span>
      </button>
    </div>
  );
}
