import { useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { CANDIDATES, PROMPT, type Candidate } from "./sampler";
import { DrawnArrow, MintStamp } from "./parts";
import "./book.css";

const ANGLE = 16;
const START = -40;
const RADIUS = 144;
const PIN_Y = 288;

function logitLabel(logit: number): string {
  return logit < 0 ? `−${Math.abs(logit).toFixed(1)}` : logit.toFixed(1);
}

function cardStyle(i: number): CSSProperties {
  const angle = START + i * ANGLE;
  const rad = (angle * Math.PI) / 180;
  const dx = RADIUS * Math.sin(rad);
  const y = PIN_Y - RADIUS * Math.cos(rad);
  return {
    "--b5-x": `calc(50% + ${dx.toFixed(2)}px)`,
    "--b5-y": `${y.toFixed(2)}px`,
    "--b5-a": `${angle}deg`,
    "--b5-tilt": `${i % 2 === 0 ? -1.4 : 1.4}deg`,
    zIndex: 8 - Math.round(Math.abs(i - 2.5)),
  } as CSSProperties;
}

function dialAngle(guess: number): number {
  return -135 + (guess / 100) * 270;
}

function dotAt(guess: number, r: number): { x: number; y: number } {
  const a = (dialAngle(guess) * Math.PI) / 180;
  return { x: 80 + r * Math.sin(a), y: 80 - r * Math.cos(a) };
}

const DIAL_TICKS = Array.from({ length: 11 }, (_, i) => i * 10);

export default function Ch0() {
  const reduced = usePrefersReducedMotion();
  const [picked, setPicked] = useState<Candidate | null>(null);
  const [focusIndex, setFocusIndex] = useState(0);
  const [guess, setGuess] = useState(50);
  const [stamped, setStamped] = useState(false);
  const [fanNews, setFanNews] = useState("");
  const cardRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const drag = useRef({ active: false, x: 0, y: 0, pid: -1, moved: false });
  const suppress = useRef(false);

  const pick = (card: Candidate) => {
    setPicked(card);
    setFanNews(`Picked ${card.word}, ${card.share.toFixed(1)} percent.`);
  };

  const reset = () => {
    setPicked(null);
    setFanNews("Fan reset. No card picked.");
    setFocusIndex(0);
    requestAnimationFrame(() => cardRefs.current[0]?.focus());
  };

  const moveFocus = (next: number) => {
    const clamped = (next + CANDIDATES.length) % CANDIDATES.length;
    setFocusIndex(clamped);
    cardRefs.current[clamped]?.focus();
  };

  const onCardKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      moveFocus(i + 1);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      moveFocus(i - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      moveFocus(0);
    } else if (e.key === "End") {
      e.preventDefault();
      moveFocus(CANDIDATES.length - 1);
    }
  };

  const onDown = (e: PointerEvent<HTMLButtonElement>, i: number) => {
    if (e.button !== 0) return;
    drag.current = { active: true, x: e.clientX, y: e.clientY, pid: e.pointerId, moved: false };
    suppress.current = false;
    setFocusIndex(i);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onMove = (e: PointerEvent<HTMLButtonElement>) => {
    const d = drag.current;
    if (!d.active || e.pointerId !== d.pid) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) >= 24) d.moved = true;
  };

  const onUp = (e: PointerEvent<HTMLButtonElement>, card: Candidate) => {
    const d = drag.current;
    if (!d.active || e.pointerId !== d.pid) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (d.moved) {
      suppress.current = true;
      pick(card);
    }
  };

  const onCardClick = (card: Candidate) => {
    if (suppress.current) {
      suppress.current = false;
      return;
    }
    pick(card);
  };

  const stamp = () => {
    setStamped(true);
  };

  const goodGuess = Math.abs(guess - 36) <= 8;
  const dot = dotAt(36, 64);

  return (
    <div className="b5-root b5-ch0">
      <p className="b5-handline b5-hand">
        Six maybe-cards. Zero picked.
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch0-stage">
        <div className="b5-ch0-prompt">
          <span className="b5-hand b5-ch0-prompt-label">prompt · 4 tokens</span>
          <p className="b5-hand b5-ch0-slip">{PROMPT}</p>
          <span className="b5-pencil-note b5-ch0-token-note">
            toy model: one word = one token. Real tokenizers split finer.
          </span>
        </div>

        <DrawnArrow
          className="b5-ch0-flow"
          d="M6 46C34 12 80 8 112 26"
          dashed
        />
        <span className="b5-hand b5-ch0-flow-label">scores → shares</span>

        <div className="b5-ch0-fan" role="radiogroup" aria-label="Next-word cards">
          {CANDIDATES.map((card, i) => {
            const isPicked = picked?.word === card.word;
            const dimmed = picked !== null && !isPicked && !reduced;
            return (
              <button
                key={card.word}
                ref={(el) => {
                  cardRefs.current[i] = el;
                }}
                type="button"
                role="radio"
                aria-checked={isPicked}
                aria-label={`${card.word}, ${card.share.toFixed(1)} percent, logit ${logitLabel(card.logit)}`}
                tabIndex={focusIndex === i ? 0 : -1}
                className={`b5-ch0-card${isPicked ? " b5-is-picked" : ""}${dimmed ? " b5-is-dimmed" : ""}${
                  stamped && card.word === "drifted" ? " b5-is-answer" : ""
                }`}
                style={cardStyle(i)}
                onClick={() => onCardClick(card)}
                onKeyDown={(e) => onCardKey(e, i)}
                onPointerDown={(e) => onDown(e, i)}
                onPointerMove={onMove}
                onPointerUp={(e) => onUp(e, card)}
                onPointerCancel={(e) => {
                  drag.current.active = false;
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
                }}
              >
                <span className="b5-hand b5-ch0-card-word">{card.word}</span>
                <span className="b5-ch0-bar" aria-hidden="true">
                  <span style={{ width: `${card.share}%` }} />
                </span>
                <span className="b5-ch0-pct">{card.share.toFixed(1)}%</span>
                <span className="b5-ch0-logit" aria-hidden="true">{logitLabel(card.logit)}</span>
                {isPicked ? <span className="b5-hand b5-ch0-picked-tag">picked</span> : null}
                {stamped && card.word === "drifted" ? <span className="b5-ch0-answerdot" aria-hidden="true" /> : null}
              </button>
            );
          })}
          <span className="b5-ch0-pin" aria-hidden="true">
            <span className="b5-ch0-pin-spiral" />
          </span>
          <span className="b5-hand b5-ch0-fan-note" aria-hidden="true">one fan, six shares</span>
        </div>

        <div className="b5-ch0-output">
          <span className="b5-hand b5-ch0-slot-label">picked card</span>
          <div className={`b5-ch0-slot${picked ? " b5-is-filled" : ""}`}>
            {picked ? (
              <>
                <span className="b5-hand b5-ch0-slot-word">{picked.word}</span>
                <span className="b5-ch0-slot-pct">{picked.share.toFixed(1)}%</span>
                <span className="b5-hand b5-ch0-picked-tag">picked</span>
              </>
            ) : (
              <span className="b5-ch0-slot-dash" aria-hidden="true" />
            )}
          </div>
          <DrawnArrow className="b5-ch0-pick-arrow" d="M8 8C28 6 34 26 29 46" color="#2F5D8C" dashed />
          <span className="b5-hand b5-ch0-pick-label" aria-hidden="true">pick</span>

          <div className={`b5-ch0-tape${picked ? " b5-is-done" : ""}`}>
            <span>{PROMPT}</span>
            {picked ? <span className="b5-ch0-tape-word"> {picked.word}</span> : <span className="b5-ch0-blank" aria-hidden="true" />}
          </div>
          <span className="b5-hand b5-ch0-write-note" aria-hidden="true">
            write
            <svg viewBox="0 0 48 18" aria-hidden="true" focusable="false">
              <path d="M2 14C15 3 31 3 44 9" fill="none" stroke="#6E675E" strokeWidth="1.7" strokeLinecap="round" />
              <path d="m38 4 7 5-8 4" fill="none" stroke="#6E675E" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            the picked word lands here
          </span>

          <div className="b5-ch0-feedback">
            {picked ? (
              <>
                <p className="b5-hand">
                  You picked {picked.word} — a {picked.share.toFixed(1)}% card.
                </p>
                {picked.word === "sang" ? (
                  <p className="b5-hand b5-ch0-rare">Rare, not impossible: about 3 trips in 100.</p>
                ) : null}
              </>
            ) : null}
          </div>

          {picked ? (
            <button type="button" className="b5-btn b5-ch0-again" onClick={reset}>
              <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                <path d="M4 12a8 8 0 1 0 3-6.2M4 4v5h5" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              Fan again
            </button>
          ) : null}
        </div>

        <aside className="b5-ch0-check" aria-label="Estimate out of one hundred trips">
          <p className="b5-hand b5-ch0-check-title">100 trips</p>
          <div className="b5-ch0-dial-wrap">
            <div className="b5-ch0-dial-read">
              <span className="b5-ch0-dial-value">{guess}</span>
              <span className="b5-ch0-dial-unit">of 100</span>
            </div>
            <div className="b5-ch0-dial">
              <svg viewBox="0 0 160 160" aria-hidden="true" focusable="false">
                <circle cx="80" cy="80" r="74" fill="#E7C98C" stroke="#23201C" strokeWidth="2" />
                <circle cx="80" cy="80" r="66" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.4" />
                {DIAL_TICKS.map((t) => {
                  const a = (dialAngle(t) * Math.PI) / 180;
                  const r1 = t % 50 === 0 ? 52 : 57;
                  return (
                    <line
                      key={t}
                      x1={80 + r1 * Math.sin(a)}
                      y1={80 - r1 * Math.cos(a)}
                      x2={80 + 63 * Math.sin(a)}
                      y2={80 - 63 * Math.cos(a)}
                      stroke="#6E675E"
                      strokeWidth={t % 50 === 0 ? 2.2 : 1.2}
                      strokeLinecap="round"
                    />
                  );
                })}
                <g className="b5-ch0-needle" style={{ "--b5-gauge": `${dialAngle(guess)}deg` } as CSSProperties}>
                  <line x1="80" y1="80" x2="80" y2="30" stroke="#C8462F" strokeWidth="2.6" strokeLinecap="round" />
                  <circle cx="80" cy="30" r="3.2" fill="#C8462F" />
                </g>
                <circle cx="80" cy="80" r="7" fill="#B4842C" stroke="#23201C" strokeWidth="1.8" />
                {stamped ? (
                  <circle cx={dot.x} cy={dot.y} r="6" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" className="b5-ch0-reveal-dot" />
                ) : null}
                {[0, 50, 100].map((t) => {
                  const a = (dialAngle(t) * Math.PI) / 180;
                  return (
                    <text
                      key={t}
                      x={80 + 45 * Math.sin(a)}
                      y={80 - 45 * Math.cos(a) + 3}
                      textAnchor="middle"
                      fontSize="8.5"
                      fontFamily="Atkinson Hyperlegible, sans-serif"
                      fill="#6E675E"
                    >
                      {t}
                    </text>
                  );
                })}
              </svg>
              <input
                type="range"
                min={0}
                max={100}
                step={1}
                value={guess}
                aria-label="Guesses out of 100 trips for drifted"
                aria-valuetext={`${guess} of 100 trips`}
                onChange={(e) => {
                  setGuess(Number(e.target.value));
                  setStamped(false);
                }}
              />
            </div>
            <div className="b5-ch0-tallies" aria-hidden="true">
              {[0, 1, 2, 3].map((g) => (
                <span key={g}>
                  {[0, 1, 2, 3, 4].map((n) => <i key={n} />)}
                </span>
              ))}
            </div>
          </div>
          <p className="b5-ch0-check-prompt">
            Run this prompt 100 times. About how many trips land on{" "}
            <span className="b5-code">drifted</span>?
          </p>
          <button type="button" className="b5-btn b5-ch0-stamp" onClick={stamp}>
            Stamp guess
          </button>
          <div className="b5-ch0-check-result" aria-live="polite">
            {stamped ? (
              <>
                {goodGuess ? (
                  <div className="b5-ch0-goodrow">
                    <MintStamp label="good eye" size={58} className="b5-ch0-goodstamp" />
                    <p className="b5-ch0-gentle">Good eye: 36 of 100 trips (36.2%).</p>
                  </div>
                ) : (
                  <p className="b5-ch0-gentle">
                    {guess > 60 ? (
                      "It is the biggest card, but only about a third of trips — 36 in 100."
                    ) : guess < 15 ? (
                      <>
                        More than that: <span className="b5-code">drifted</span> takes roughly one trip in three — 36
                        in 100.
                      </>
                    ) : (
                      "Close. The dial lands on 36 of 100 trips (36.2%)."
                    )}
                  </p>
                )}
                <p className="b5-ch0-reveal">
                  36 of 100 trips (36.2%). The other 64 trips belong to the other five cards.
                </p>
                <button type="button" className="b5-textbtn" onClick={() => setStamped(false)}>
                  Move the dial and stamp again
                </button>
              </>
            ) : null}
          </div>
        </aside>

        <p className="b5-hand b5-ch0-margin" aria-hidden="true">odds first, words later.</p>
        <div className="b5-sr" aria-live="polite">{fanNews}</div>
      </div>

      <p className="b5-bodytext b5-prose">
        The model reads <span className="b5-code">{PROMPT}</span> and ends with six scores, one per candidate
        word. Those scores soften into shares that add to 100%. That is all it makes: a fan of odds, not a
        sentence. Picking is the next step — and you can do it by hand.
      </p>

      <p className="b5-bridge">Picking by hand is fun once; generation needs a rule for choosing every time.</p>
    </div>
  );
}
