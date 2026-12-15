import { useEffect, useRef, useState } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { PROMPT, RAW, REPLY_B } from "./data";
import { MintStamp, Pencil, Tape } from "./parts";
import "./book.css";

type Route = "continue" | "answer";
type Guess = "answer" | "more" | null;

function routeCopy(route: Route): string {
  return route === "continue"
    ? "Continue: the base model adds to the thread."
    : "Answer: a trained assistant replies directly.";
}

export default function Ch0() {
  const reduced = usePrefersReducedMotion();
  const [route, setRoute] = useState<Route>("continue");
  const [hint, setHint] = useState(false);
  const [guess, setGuess] = useState<Guess>(null);
  const [flapOpen, setFlapOpen] = useState(false);

  const leverRef = useRef<HTMLDivElement>(null);
  const drag = useRef({ active: false, moved: false, pid: -1 });
  const suppressClick = useRef(false);

  useEffect(() => {
    if (reduced) {
      setHint(true);
      return;
    }
    const t = window.setTimeout(() => setHint(true), 6000);
    return () => window.clearTimeout(t);
  }, [reduced]);

  const choose = (next: Route) => {
    setRoute(next);
    setHint(false);
  };

  const onHandleKey = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowUp" || e.key === "Home") {
      e.preventDefault();
      choose("continue");
    } else if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "End") {
      e.preventDefault();
      choose("answer");
    }
  };

  const routeFromPointer = (clientY: number): Route => {
    const rect = leverRef.current?.getBoundingClientRect();
    if (!rect) return route;
    return clientY < rect.top + rect.height * 0.5 ? "continue" : "answer";
  };

  const onHandleDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    drag.current = { active: true, moved: false, pid: e.pointerId };
    suppressClick.current = false;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onHandleMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const d = drag.current;
    if (!d.active || e.pointerId !== d.pid) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const dx = e.clientX - (rect.left + rect.width / 2);
    const dy = e.clientY - (rect.top + rect.height / 2);
    if (!d.moved && Math.hypot(dx, dy) < 10) return;
    d.moved = true;
    const next = routeFromPointer(e.clientY);
    if (next !== route) choose(next);
  };

  const onHandleUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    const d = drag.current;
    if (!d.active || e.pointerId !== d.pid) return;
    if (d.moved) {
      suppressClick.current = true;
      const next = routeFromPointer(e.clientY);
      if (next !== route) choose(next);
      else setHint(false);
    }
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const onHandleClick = () => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    choose(route === "continue" ? "answer" : "continue");
  };

  const isAnswer = route === "answer";

  return (
    <div className="b6-root b6-ch0">
      <section className="b6-ch0-desk" aria-label="Two-way desk lever">
        <div className="b6-ch0-top">
          <div className="b6-ch0-prompt">
            <Tape className="b6-ch0-tape-tl" />
            <Tape className="b6-ch0-tape-tr" />
            <span className="b6-hand b6-ch0-slip-label">your prompt</span>
            <p className="b6-ch0-prompt-text">{PROMPT}</p>
            <span className="b6-ch0-dogear" aria-hidden="true" />
          </div>

          <div className={`b6-ch0-lever-wrap${hint && !isAnswer ? " is-hinting" : ""}`}>
            <div className="b6-ch0-lever" ref={leverRef}>
              <div className="b6-ch0-lever-wood" aria-hidden="true">
                <span className="b6-ch0-notch b6-ch0-notch-up" />
                <span className="b6-ch0-notch b6-ch0-notch-down" />
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={isAnswer}
                aria-label="Route the prompt: continue or answer"
                className={`b6-ch0-handle${isAnswer ? " is-down" : ""}`}
                onClick={onHandleClick}
                onKeyDown={onHandleKey}
                onPointerDown={onHandleDown}
                onPointerMove={onHandleMove}
                onPointerUp={onHandleUp}
                onPointerCancel={onHandleUp}
              >
                <span className="b6-ch0-handle-bar" aria-hidden="true">
                  <span className="b6-ch0-handle-band" />
                  <span className="b6-ch0-handle-band" />
                </span>
                <span className="b6-ch0-pivot" aria-hidden="true" />
              </button>
            </div>

            <div className="b6-ch0-notches" role="group" aria-label="Lever notches">
              <button
                type="button"
                className="b6-ch0-notch-btn"
                aria-pressed={!isAnswer}
                onClick={() => choose("continue")}
              >
                <span className="b6-ch0-notch-dot" aria-hidden="true" />
                continue
              </button>
              <button
                type="button"
                className="b6-ch0-notch-btn"
                aria-pressed={isAnswer}
                onClick={() => choose("answer")}
              >
                <span className="b6-ch0-notch-dot" aria-hidden="true" />
                answer
              </button>
            </div>

            {hint && !isAnswer ? (
              <span className="b6-hand b6-ch0-hint" aria-hidden="true">
                flip me
                <svg viewBox="0 0 34 22" className="b6-ch0-hint-arrow" focusable="false">
                  <path
                    d="M2 18C8 4 20 3 30 8"
                    fill="none"
                    stroke="#c8462f"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                  <path
                    d="m24 3 7 5-7 4"
                    fill="none"
                    stroke="#c8462f"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </span>
            ) : null}

            <p className="b6-hand b6-ch0-handline">Same next-token machine. New training.</p>
          </div>
        </div>

        <div className={`b6-ch0-lanes${isAnswer ? " is-answer" : ""}`}>
          <div className={`b6-ch0-lane b6-ch0-lane-a${!isAnswer ? " is-active" : " is-dim"}`}>
            <span className="b6-oval-stamp b6-ch0-lane-stamp">base model</span>
            <div className="b6-ch0-lane-body">
              <div className="b6-ch0-strip">
                <p className="b6-ch0-strip-text">{RAW}</p>
                <span className="b6-ch0-yourturn">
                  <span className="b6-ch0-yourturn-notch" aria-hidden="true" />
                  your turn →
                </span>
                <span className="b6-ch0-curl" aria-hidden="true" />
              </div>
              <div className="b6-ch0-lane-notes">
                <span className="b6-hand b6-ch0-arrownote">
                  <svg viewBox="0 0 40 18" className="b6-ch0-inline-arrow" aria-hidden="true" focusable="false">
                    <path d="M2 14C10 2 24 2 36 9" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                    <path d="m30 4 7 5-7 4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                  still a thread, not a reply
                </span>
                <p className="b6-ch0-margin-note">
                  Web pages contain Q&A too, so a base model sometimes echoes an answer — it just has
                  no steady habit of answering you.
                </p>
              </div>
            </div>
          </div>

          <div className="b6-ch0-crease" aria-hidden="true">
            <span className="b6-ch0-crease-line" />
            <span className="b6-ch0-foldlabel b6-hand">
              <Pencil className="b6-ch0-foldpencil" />
              fold here
            </span>
            <span className="b6-ch0-crease-line" />
          </div>

          <div className={`b6-ch0-lane b6-ch0-lane-b${isAnswer ? " is-active" : " is-ghost"}`}>
            <span className="b6-oval-stamp b6-ch0-lane-stamp">chat assistant</span>
            <div className="b6-ch0-lane-body">
              <div className="b6-ch0-bubble-wrap">
                <span className="b6-feedback-tab b6-ch0-tab">
                  <span className="b6-feedback-clip" aria-hidden="true" />
                  learned behaviour
                </span>
                <div className="b6-ch0-bubble">
                  <svg
                    className="b6-ch0-bubble-svg"
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    <rect
                      className="b6-ch0-bubble-outline"
                      x="1.4"
                      y="1.4"
                      width="97.2"
                      height="97.2"
                      rx="4"
                      pathLength={1}
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                  <svg className="b6-ch0-bubble-tail" viewBox="0 0 30 34" aria-hidden="true" focusable="false">
                    <path d="M29 2C17 4 6 14 2 31 10 23 19 20 29 20Z" />
                  </svg>
                  <p className="b6-ch0-bubble-text">{REPLY_B}</p>
                </div>
                <MintStamp className="b6-ch0-mint" size={58} justCheck />
              </div>
            </div>
          </div>

          <div className="b6-ch0-annotations">
            <span className="b6-hand b6-ch0-bracket-note">
              <svg viewBox="0 0 16 46" className="b6-ch0-bracket" aria-hidden="true" focusable="false">
                <path d="M12 2H7v42h5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
              same next-token machine
            </span>
            <span className="b6-hand b6-ch0-training-note">
              <svg viewBox="0 0 96 30" className="b6-ch0-dash-arrow" aria-hidden="true" focusable="false">
                <path
                  d="M4 6C26 2 48 12 62 22"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeDasharray="5 5"
                  strokeLinecap="round"
                />
                <path d="m55 15 9 8-11 3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              further training (Ch 1–6)
            </span>
          </div>

          <p className="b6-status b6-ch0-status" role="status" aria-live="polite">
            {routeCopy(route)}
          </p>
        </div>
      </section>

      <div className="b6-ch0-bottom">
        <p className="b6-bodytext b6-ch0-prose">
          Ask a base model a question and it does what it was trained to do: continue the text. You
          get more questions, a forum thread, sometimes something that looks like an answer. A chat
          assistant is that same model after further training. Answering is a learned habit.
        </p>

        <div className={`b6-ch0-flap${flapOpen ? " is-open" : ""}`}>
          <span className="b6-ch0-flap-corner" aria-hidden="true" />
          <p className="b6-hand b6-ch0-flap-cap">
            before you flip
            <svg viewBox="0 0 46 22" className="b6-ch0-flap-arrow" aria-hidden="true" focusable="false">
              <path d="M2 18C12 4 28 3 41 11" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
              <path d="m35 5 7 6-8 4" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </p>
          <p className="b6-ch0-flap-prompt">
            Before you flip: a friend types a question into a base model. What comes back?
          </p>

          <div className="b6-ch0-chips" role="group" aria-label="Your prediction">
            <button
              type="button"
              className={`b6-chip${guess === "answer" ? " is-tucked" : ""}`}
              aria-pressed={guess === "answer"}
              onClick={() => setGuess("answer")}
            >
              A direct answer
              {guess === "answer" ? <span className="b6-chip-tuck"> · tucked</span> : null}
            </button>
            <button
              type="button"
              className={`b6-chip${guess === "more" ? " is-tucked" : ""}`}
              aria-pressed={guess === "more"}
              onClick={() => setGuess("more")}
            >
              More text, maybe the question again
              {guess === "more" ? <span className="b6-chip-tuck"> · tucked</span> : null}
            </button>
          </div>

          <button
            type="button"
            className="b6-ch0-flap-btn"
            aria-expanded={flapOpen}
            aria-controls="b6-ch0-reveal"
            onClick={() => setFlapOpen((v) => !v)}
          >
            <span className="b6-ch0-flap-btn-circle" aria-hidden="true" />
            {flapOpen ? "Fold it down" : "Lift the flap"}
          </button>

          <div id="b6-ch0-reveal" className="b6-ch0-reveal" aria-live="polite">
            {flapOpen ? (
              <>
                <p className="b6-ch0-reveal-text">
                  Usually more text — a base model continues the page. It sometimes echoes answers,
                  but it has no steady habit of answering you.
                </p>
                {guess === "answer" ? (
                  <p className="b6-ch0-reveal-note">
                    Sometimes! Web pages include Q&A too. But the model is still continuing — it
                    isn't answering on purpose.
                  </p>
                ) : null}
              </>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}
