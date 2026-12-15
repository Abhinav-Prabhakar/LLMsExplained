import { useEffect, useId, useState, type CSSProperties } from "react";

/** A mint rubber stamp with a drawn check; text always accompanies the colour. */
export function MintStamp({
  label,
  size = 64,
  className = "",
  style,
  justCheck = false,
}: {
  label?: string;
  size?: number;
  className?: string;
  style?: CSSProperties;
  justCheck?: boolean;
}) {
  const check = (
    <svg viewBox="0 0 24 24" className="b5-stamp-check" aria-hidden="true" focusable="false">
      <path
        d="m4.6 12.4 4.9 4.9 9.9-10.4"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
  return (
    <span
      className={`b5-stamp${justCheck ? " b5-is-mini" : ""} ${className}`}
      style={{ width: size, height: size, ...style }}
    >
      {check}
      {!justCheck && label ? <span className="b5-stamp-word">{label}</span> : null}
    </span>
  );
}

/** Six tiny cards in a fan: the book's mark, used as a stamp / ornament. */
export function FanGlyph({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 54" className={`b5-fanglyph ${className}`} aria-hidden="true" focusable="false">
      {[-42, -25, -8, 9, 26, 43].map((a, i) => (
        <rect
          key={a}
          x="26"
          y="5"
          width="12"
          height="27"
          rx="1.4"
          fill={i === 2 ? "#F6D64A" : "#F4EEE0"}
          stroke="#23201C"
          strokeWidth="1.5"
          transform={`rotate(${a} 32 44)`}
        />
      ))}
      <circle cx="32" cy="46" r="2.4" fill="#B4842C" stroke="#23201C" strokeWidth="1.2" />
    </svg>
  );
}

/**
 * The shared brass temperature dial. A real range input lies transparently over
 * the face, so pointer drag, tick tap and every arrow key work natively.
 */
export function TempDial({
  id,
  value,
  onChange,
  compact = false,
  ariaLabel = "Temperature",
}: {
  id: string;
  value: number;
  onChange: (v: number) => void;
  compact?: boolean;
  ariaLabel?: string;
}) {
  const rot = -110 + ((value - 0.2) / 1.8) * 220;
  const ticks = Array.from({ length: 19 }, (_, i) => 0.2 + i * 0.1);
  const labels = compact ? [0.2, 1.0, 2.0] : [0.2, 0.5, 1.0, 1.5, 2.0];
  // SVG text scales with the dial, so the compact dial needs bigger viewBox numerals.
  const labelSize = compact ? 17 : 9.5;

  const point = (v: number, r: number) => {
    const a = ((-110 + ((v - 0.2) / 1.8) * 220) * Math.PI) / 180;
    return { x: 100 + r * Math.sin(a), y: 100 - r * Math.cos(a) };
  };

  return (
    <div
      className={`b5-dial${compact ? " b5-dial--small" : ""}`}
      style={{ "--b5-needle": `${rot}deg` } as CSSProperties}
    >
      <div className="b5-dial-face" aria-hidden="true">
        <svg viewBox="0 0 200 200">
          <circle cx="100" cy="100" r="94" fill="#E7C98C" stroke="#23201C" strokeWidth="2.2" />
          <circle cx="100" cy="100" r="86" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.5" />
          <circle cx="100" cy="100" r="45" fill="#E7C98C" stroke="#23201C" strokeWidth="1.5" />
          {ticks.map((v, i) => {
            const major = i % 5 === 0;
            const a = point(v, major ? 76 : 80);
            const b = point(v, 86);
            return (
              <line
                key={v}
                x1={a.x}
                y1={a.y}
                x2={b.x}
                y2={b.y}
                stroke="#6E675E"
                strokeWidth={major ? 2.2 : 1.2}
                strokeLinecap="round"
              />
            );
          })}
          {labels.map((v) => {
            const p = point(v, 64);
            return (
              <text
                key={v}
                x={p.x}
                y={p.y + (compact ? 5.5 : 3)}
                textAnchor="middle"
                fontSize={labelSize}
                fontFamily="Atkinson Hyperlegible, sans-serif"
                fontWeight={compact ? 700 : 400}
                fill="#6E675E"
              >
                {v.toFixed(1)}
              </text>
            );
          })}
          <g className="b5-dial-needle">
            <line x1="100" y1="100" x2="100" y2="39" stroke="#23201C" strokeWidth="3" strokeLinecap="round" />
            <circle cx="100" cy="39" r="4.2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.6" />
          </g>
          <circle cx="100" cy="100" r="9" fill="#B4842C" stroke="#23201C" strokeWidth="2" />
          <circle cx="97" cy="97" r="2.4" fill="#E7C98C" />
          <circle cx="156" cy="146" r="2.4" fill="#6E675E" />
          <circle cx="44" cy="146" r="2.4" fill="#6E675E" />
        </svg>
        <span className="b5-dial-readout">T = {value.toFixed(1)}</span>
        <span className="b5-dial-cold">colder</span>
        <span className="b5-dial-warm">warmer</span>
      </div>
      <input
        id={id}
        type="range"
        min={0.2}
        max={2.0}
        step={0.1}
        value={value}
        aria-label={ariaLabel}
        aria-valuetext={`${ariaLabel} ${value.toFixed(1)}`}
        onChange={(e) => onChange(Number(e.target.value))}
        onKeyDown={(e) => {
          if (e.key === "PageUp" || e.key === "PageDown") {
            e.preventDefault();
            const next = value + (e.key === "PageUp" ? 0.5 : -0.5);
            onChange(Math.max(0.2, Math.min(2, Math.round(next * 10) / 10)));
          }
        }}
      />
    </div>
  );
}

/** Seed A / Seed B ticket wheel: − [ 7 ] + with a typeable window. */
export function SeedStepper({
  id,
  label,
  value,
  onChange,
}: {
  id: string;
  label: string;
  value: number;
  onChange: (v: number) => void;
}) {
  const reactId = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const inputId = `${id}-${reactId}`;
  const [draft, setDraft] = useState(String(value));

  useEffect(() => {
    setDraft(String(value));
  }, [value]);

  const commit = (raw: string) => {
    const n = Number(raw);
    if (raw.trim() === "" || !Number.isFinite(n)) {
      setDraft(String(value));
      return;
    }
    const next = Math.max(0, Math.min(99, Math.round(n)));
    onChange(next);
    setDraft(String(next));
  };

  /** Use the typed draft when it is number-like so a button never undoes typing. */
  const baseValue = () => {
    const n = Number(draft);
    if (draft.trim() === "" || !Number.isFinite(n)) return value;
    return Math.max(0, Math.min(99, Math.round(n)));
  };

  return (
    <div className="b5-stepper" role="group" aria-label={label}>
      <span className="b5-stepper-label b5-hand">{label}</span>
      <div className="b5-stepper-wheel">
        <button
          type="button"
          className="b5-step-btn"
          aria-label={`Decrease ${label}`}
          onClick={() => onChange(Math.max(0, baseValue() - 1))}
        >
          −
        </button>
        <input
          id={inputId}
          className="b5-step-window"
          type="number"
          min={0}
          max={99}
          step={1}
          inputMode="numeric"
          value={draft}
          aria-label={label}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={(e) => commit(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              commit((e.target as HTMLInputElement).value);
              (e.target as HTMLInputElement).blur();
            } else if (e.key === "ArrowUp" || e.key === "ArrowDown" || e.key === "PageUp" || e.key === "PageDown" || e.key === "Home" || e.key === "End") {
              e.preventDefault();
              const delta =
                e.key === "ArrowUp" ? 1 : e.key === "ArrowDown" ? -1 : e.key === "PageUp" ? 10 : e.key === "PageDown" ? -10 : 0;
              const next =
                e.key === "Home" ? 0 : e.key === "End" ? 99 : Math.max(0, Math.min(99, baseValue() + delta));
              onChange(next);
            }
          }}
        />
        <button
          type="button"
          className="b5-step-btn"
          aria-label={`Increase ${label}`}
          onClick={() => onChange(Math.min(99, baseValue() + 1))}
        >
          +
        </button>
      </div>
    </div>
  );
}

/** A little drawn paper clip used when two receipts share a seed. */
export function PaperClip({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 40 68" className={`b5-paperclip ${className}`} aria-hidden="true" focusable="false">
      <path
        d="M28 16v33c0 7-5 12-11 12S6 56 6 49V17c0-5 3.6-9 8-9s8 4 8 9v31c0 3-2.2 5.5-5 5.5s-5-2.5-5-5.5V22"
        fill="none"
        stroke="#8A7A55"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** A small hand-drawn arrow. Paths are drawn in place; the chapter supplies the path. */
export function DrawnArrow({
  d,
  color = "#2F5D8C",
  className = "",
  dashed = false,
}: {
  d: string;
  color?: string;
  className?: string;
  dashed?: boolean;
}) {
  return (
    <svg viewBox="0 0 120 60" className={`b5-arrow ${className}`} aria-hidden="true" focusable="false">
      <path
        d={d}
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeDasharray={dashed ? "5 5" : undefined}
      />
    </svg>
  );
}
