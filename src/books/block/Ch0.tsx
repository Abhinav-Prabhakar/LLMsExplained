import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import "./book.css";
import {
  CARDS,
  CRANK_CHIP_START,
  CRANK_LIVE_START,
  CRANK_STEPS,
  DELIVERY_ROW,
  FEED_TICKS,
  X0,
  fmtInt,
} from "./data";
import { MiniTicks, PlusDisc, ToolButton } from "./parts";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";

type Detent = 0 | 1 | 2 | 3;
type StampWord = "THINK" | "REPLACE" | "ERASE";

const STAMP_WORDS: StampWord[] = ["THINK", "REPLACE", "ERASE"];

const STAMP_CORRECT =
  "Read gathers from earlier cards. Think works on one card alone. Add back keeps what was already there.";

const STAMP_NUDGES: Record<Exclude<StampWord, "THINK">, string> = {
  REPLACE: "If the press replaced the card, nothing old would survive. Watch the red ribbon.",
  ERASE: "Nothing here erases. The edit is added on top of the old numbers.",
};

const ARC_STARTS = [22, 58, 94, 130];
const ARC_LABELS = ["The", "binder", "glued", "the"];

function SpineCardMini({ className = "" }: { className?: string }) {
  return (
    <span className={`b3-tokcard b3-tokcard--mini ${className}`.trim()}>
      <span className="b3-tokcard-corner">5</span>
      <span className="b3-tokcard-word">spine</span>
      <span className="b3-tokcard-ticks">
        <MiniTicks values={[...X0]} max={14} />
      </span>
    </span>
  );
}

export default function Ch0() {
  const reduced = usePrefersReducedMotion();
  const [detent, setDetent] = useState<Detent>(0);
  const [status, setStatus] = useState(CRANK_LIVE_START);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [wrong, setWrong] = useState<{ word: StampWord; n: number } | null>(null);
  const [ambient, setAmbient] = useState(false);
  const [ambientDone, setAmbientDone] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const crankRef = useRef<HTMLButtonElement>(null);
  const nameplateRef = useRef<HTMLDivElement>(null);
  const playedRef = useRef(false);
  const ambientTimer = useRef<number | null>(null);

  const stepTo = useCallback((next: Detent, live: string) => {
    setDetent(next);
    setStatus(live);
  }, []);

  const stopAmbient = useCallback(() => {
    if (ambientTimer.current !== null) {
      window.clearTimeout(ambientTimer.current);
      ambientTimer.current = null;
    }
    setAmbient(false);
    setAmbientDone(true);
  }, []);

  const advance = useCallback(() => {
    stopAmbient();
    if (detent === 3) {
      stepTo(0, "Back to the start. spine is ready at the feed slot. Turn the crank.");
    } else {
      const next = (detent + 1) as Detent;
      stepTo(next, CRANK_STEPS[next - 1].live);
    }
  }, [detent, stepTo, stopAmbient]);

  const stepBack = useCallback(() => {
    stopAmbient();
    if (detent === 0) return;
    const next = (detent - 1) as Detent;
    stepTo(next, next === 0 ? CRANK_LIVE_START : CRANK_STEPS[next - 1].live);
  }, [detent, stepTo, stopAmbient]);

  const reset = useCallback(() => {
    stopAmbient();
    stepTo(0, "Back to the start. spine is ready at the feed slot. Turn the crank.");
    crankRef.current?.focus();
  }, [stepTo, stopAmbient]);

  const onCrankKey = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      advance();
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      stepBack();
    } else if (e.key === "Home") {
      e.preventDefault();
      reset();
    }
  };

  // One-pass ambient loop when the press first scrolls into view (never under reduced motion).
  useEffect(() => {
    if (reduced) {
      setAmbientDone(true);
      return;
    }
    const el = stageRef.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setAmbientDone(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting && !playedRef.current) {
            playedRef.current = true;
            setAmbient(true);
            ambientTimer.current = window.setTimeout(() => {
              setAmbient(false);
              setAmbientDone(true);
              ambientTimer.current = null;
            }, 1650);
            io.disconnect();
          }
        }
      },
      { threshold: 0.35 }
    );
    io.observe(el);
    return () => {
      io.disconnect();
      if (ambientTimer.current !== null) window.clearTimeout(ambientTimer.current);
    };
  }, [reduced]);

  const stamp = (word: StampWord) => {
    stopAmbient();
    if (word === "THINK") {
      setSolved(true);
      setWrong(null);
      setFeedback(STAMP_CORRECT);
      window.setTimeout(() => nameplateRef.current?.focus(), 80);
    } else {
      setWrong((w) => ({ word, n: (w?.n ?? 0) + 1 }));
      setFeedback(STAMP_NUDGES[word]);
    }
  };

  const chip = detent === 0 ? CRANK_CHIP_START : CRANK_STEPS[detent - 1].chip;
  const earlier = detent === 1;
  const showAlready = reduced || ambientDone;

  const stampTray = (placement: string) => (
    <div className={`b3-hook-stamps ${placement}`}>
      <p className="b3-hook-prompt">Which word is missing from the nameplate?</p>
      <div className="b3-hook-stamprow" role="group" aria-label="Letter stamps">
        {STAMP_WORDS.map((word) => {
          const isWrongNow = wrong?.word === word;
          return (
            <button
              key={word}
              type="button"
              className={`b3-stampbtn${isWrongNow ? " is-wrong" : ""}${solved && word === "THINK" ? " is-used" : ""}`}
              onClick={() => stamp(word)}
              aria-label={`Stamp ${word}`}
              data-word={word}
            >
              <span className="b3-stampbtn-handle" aria-hidden="true" />
              <span className="b3-stampbtn-block" aria-hidden="true">
                {word}
              </span>
              {isWrongNow && <span key={wrong?.n} className="b3-stampbtn-squash" aria-hidden="true" />}
            </button>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="b3-ch b3-hook" data-detent={detent} data-solved={solved || undefined}>
      <p className="b3-hand b3-hook-hand">Turn the crank. Watch one card go through.</p>

      <div
        className={`b3-hook-stage${ambient ? " is-ambient" : ""}`}
        ref={stageRef}
        onMouseEnter={() => setAmbient(false)}
      >
        {/* Feed table / card strip */}
        <div className="b3-hook-feed" aria-label="Feed table: five cards">
          <div className="b3-hook-feed-head" aria-hidden="true">
            <span>feed</span>
            <span className="b3-hook-feed-slotdot" />
          </div>
          <div className="b3-hook-rack">
            {CARDS.map((card) => {
              const isSpine = card.id === "spine";
              return (
                <div
                  key={card.id}
                  className={`b3-tokcard b3-hook-feedcard${isSpine ? " is-spine" : ""}${
                    earlier && !isSpine ? " is-read" : ""
                  }${isSpine && detent > 0 ? " is-away" : ""}`}
                >
                  <span className="b3-tokcard-corner">{card.pos}</span>
                  <span className="b3-tokcard-word">{card.word}</span>
                  <span className="b3-tokcard-ticks">
                    <MiniTicks values={FEED_TICKS[card.id]} max={14} />
                  </span>
                </div>
              );
            })}
          </div>
          <span className="b3-hook-feedslot" aria-hidden="true">
            slot
          </span>
        </div>

        <div className="b3-hook-machine">
          <span className="b3-hook-vribbon" aria-hidden="true" />

          <div className="b3-hook-press">
            <div
              className="b3-hook-nameplate"
              ref={nameplateRef}
              tabIndex={-1}
              aria-label={solved ? "Nameplate: READ, THINK, ADD BACK" : "Nameplate: READ, blank, ADD BACK"}
            >
              <span className="b3-hook-screw b3-hook-screw--l" aria-hidden="true" />
              <span className="b3-hook-screw b3-hook-screw--r" aria-hidden="true" />
              <span className="b3-hook-beats">
                <span
                  className={`b3-hook-beat${detent === 1 ? " is-on" : ""}`}
                  aria-current={detent === 1 ? "step" : undefined}
                >
                  Read
                </span>
                <span className="b3-hook-arrow" aria-hidden="true">
                  →
                </span>
                <span
                  className={`b3-hook-beat b3-hook-blank${detent === 2 ? " is-on" : ""}${solved ? " is-set" : ""}`}
                  aria-current={detent === 2 ? "step" : undefined}
                >
                  {solved ? "Think" : "?"}
                </span>
                <span className="b3-hook-arrow" aria-hidden="true">
                  →
                </span>
                <span
                  className={`b3-hook-beat${detent === 3 ? " is-on" : ""}`}
                  aria-current={detent === 3 ? "step" : undefined}
                >
                  Add back
                </span>
              </span>
              <span className={`b3-hook-set${solved ? " is-on" : ""}`} aria-hidden="true">
                set ✓
              </span>
            </div>

            {stampTray("b3-hook-stamps--inline")}

            <div className="b3-hook-frame">
              {/* Top shelf: READ / attention */}
              <section className="b3-hook-shelf b3-hook-shelf-top" aria-label="Top shelf: Read, attention">
                <header className="b3-hook-shelf-head">
                  <span className="b3-hook-shelf-name">READ</span>
                  <span className="b3-hook-shelf-sub">attention</span>
                </header>
                <div className="b3-hook-readzone">
                  <span className="b3-roller b3-hook-rol b3-hook-rol--1" aria-hidden="true" />
                  <span className="b3-roller b3-hook-rol b3-hook-rol--2" aria-hidden="true" />
                  <span className="b3-roller b3-hook-rol b3-hook-rol--3" aria-hidden="true" />
                  <span className="b3-roller b3-hook-rol b3-hook-rol--4" aria-hidden="true" />
                  <svg
                    className="b3-hook-arcs"
                    viewBox="0 0 300 96"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    {ARC_STARTS.map((x, i) => (
                      <path
                        key={x}
                        className="b3-hook-arc"
                        style={{ transitionDelay: `${i * 70}ms` }}
                        d={`M ${x} 76 Q ${(x + 192) / 2} ${-26 - i * 7} 192 36`}
                        pathLength={1}
                        fill="none"
                        stroke="#2F5D8C"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        vectorEffect="non-scaling-stroke"
                      />
                    ))}
                    <ellipse
                      className="b3-hook-arc"
                      cx="206"
                      cy="10"
                      rx="8"
                      ry="7"
                      pathLength={1}
                      fill="none"
                      stroke="#2F5D8C"
                      strokeWidth="2"
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                  <span className="b3-hook-readwords" aria-hidden="true">
                    {ARC_LABELS.map((w, i) => (
                      <span key={w + i} style={{ left: `${(ARC_STARTS[i] / 300) * 100}%` }}>
                        {w}
                      </span>
                    ))}
                  </span>
                  <span className="b3-hook-readslot">
                    {detent === 1 ? <SpineCardMini className="b3-hook-readcard" /> : null}
                  </span>
                  <span className="b3-hook-itself" aria-hidden="true">
                    itself
                  </span>
                </div>
                <p className="b3-hook-note">reads earlier cards only</p>
              </section>

              {/* Bottom shelf: THINK / MLP */}
              <section className="b3-hook-shelf b3-hook-shelf-bot" aria-label="Bottom shelf: Think, MLP">
                <header className="b3-hook-shelf-head">
                  <span className="b3-hook-shelf-name">THINK</span>
                  <span className="b3-hook-shelf-sub">MLP</span>
                </header>
                <div className="b3-hook-thinkzone">
                  <span className="b3-hook-wideguide" aria-hidden="true" />
                  <span className="b3-hook-niprollers" aria-hidden="true">
                    {Array.from({ length: 11 }).map((_, i) => (
                      <span key={i} className="b3-nip" />
                    ))}
                  </span>
                  {detent === 2 ? (
                    <span className="b3-hook-thinkcard">
                      <SpineCardMini />
                    </span>
                  ) : null}
                </div>
                <p className="b3-hook-note">one card at a time</p>
              </section>

              {/* Red residual ribbon rail (horizontal at wide widths) */}
              <div className="b3-hook-ribrail" aria-hidden="true">
                <span className="b3-bobbin b3-hook-bobbin" />
                <span className="b3-ribband b3-hook-ribband">
                  <span className="b3-ribband-label">original row</span>
                  <span className="b3-ribband-ticks">{X0.map((v) => fmtInt(v)).join(" ")}</span>
                </span>
              </div>
            </div>
          </div>

          <div className="b3-hook-side">
            <div className="b3-hook-crankrow">
              <button
                type="button"
                ref={crankRef}
                className="b3-crank"
                aria-label="Turn the crank"
                onClick={advance}
                onKeyDown={onCrankKey}
                style={{ "--turn": `${detent * 90}deg` } as CSSProperties}
              >
                <span className="b3-crank-visual" aria-hidden="true">
                  <svg viewBox="0 0 78 82" focusable="false">
                    <circle cx="34" cy="58" r="12" fill="#C9973F" stroke="#23201C" strokeWidth="2" />
                    <circle cx="34" cy="58" r="5" fill="#E8C577" stroke="#23201C" strokeWidth="1.5" />
                    <g className="b3-crank-arm">
                      <path d="M34 58 L62 20" stroke="#8A5C32" strokeWidth="7" strokeLinecap="round" />
                      <path d="M34 58 L62 20" stroke="#B98552" strokeWidth="3" strokeLinecap="round" />
                      <circle cx="62" cy="20" r="9" fill="#C8462F" stroke="#23201C" strokeWidth="2" />
                      <circle cx="59" cy="17" r="2.4" fill="#FBF7EE" opacity="0.55" />
                    </g>
                    <circle cx="34" cy="58" r="2.6" fill="#23201C" />
                  </svg>
                </span>
                <span className="b3-crank-text">{detent === 3 ? "Turn again ↺" : "Turn the crank"}</span>
              </button>
              <ToolButton className="b3-hook-reset" onClick={reset}>
                Start over
              </ToolButton>
            </div>

            <div className="b3-hook-deliveryrow">
              <span className="b3-hook-pluswrap">
                <PlusDisc className="b3-hook-plus" />
              </span>
              <div className="b3-hook-ledge">
                <span className="b3-hook-ledgelabel" aria-hidden="true">
                  delivery
                </span>
                {detent === 3 ? (
                  <div className="b3-hook-delcard">
                    <span className="b3-tokcard-corner">5</span>
                    <span className="b3-tokcard-word">spine</span>
                    <span className="b3-hook-delticks">
                      <span className="b3-hook-delghost">
                        <MiniTicks values={[...X0]} max={14} ghost />
                      </span>
                      <span className="b3-hook-delink">
                        <MiniTicks values={[...DELIVERY_ROW]} max={14} />
                      </span>
                    </span>
                  </div>
                ) : (
                  <span className="b3-hook-emptyledge" aria-hidden="true" />
                )}
                {showAlready && (
                  <span className="b3-hook-already" aria-hidden="true">
                    ‹ already run ›
                  </span>
                )}
              </div>
            </div>

            <p className="b3-hook-chip" aria-hidden="true">
              {chip}
            </p>

            {stampTray("b3-hook-stamps--side")}

            <p className="b3-hook-shape">
              <span className="b3-hook-pin" aria-hidden="true" />
              5 × 8 → 5 × 8
            </p>
          </div>
        </div>

        <div className="b3-hook-meta">
          <div className="b3-hook-bracket">
            <svg viewBox="0 0 24 220" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <path
                d="M5 4 C 17 4, 17 14, 17 34 L17 92 C17 104, 19 110, 22 110 C19 110, 17 116, 17 128 L17 186 C17 206, 17 216, 5 216"
                fill="none"
                stroke="#6E675E"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
            <span className="b3-hook-oneblock">one block</span>
          </div>
          <p className="b3-hook-gptnote">GPT-2 small stacks 12 of these.</p>
        </div>

        <span className="b3-hook-ghost" aria-hidden="true" />
      </div>

      <p className="b3-hook-feedback" aria-live="polite" aria-atomic="true">
        {feedback}
        {wrong && !solved ? (wrong.n % 2 === 1 ? "\u200B" : "") : ""}
      </p>

      <p className="b3-status b3-hook-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          One card enters, gets read by earlier cards, thinks alone in a wider bed, and leaves with its numbers
          edited. Nothing is replaced: a red ribbon carries the original along.
        </p>
        <p>In GPT-2 small, a card carries 768 numbers, and the press repeats 12 times.</p>
      </div>

      <p className="b3-bridge">First, the press squares up each card's numbers before the heavy rollers.</p>
    </div>
  );
}
