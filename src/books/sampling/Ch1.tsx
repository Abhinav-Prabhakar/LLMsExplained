import { useState, type KeyboardEvent } from "react";
import {
  BANDS,
  CANDIDATES,
  PROMPT,
  SHARES,
  WORDS,
  bandFor,
  randomTicket,
  type Roll,
  type Word,
} from "./sampler";
import { MintStamp } from "./parts";
import "./book.css";

type Mode = "top" | "dice";

const INITIALS = ["D", "R", "T", "S", "Sp", "Sa"];
const TAPE_A: Word[] = ["drifted", "drifted", "drifted", "drifted"];
const TAPE_B: Word[] = ["turned", "sank", "rocked", "drifted"];
const EXAMPLE_U = 0.417;

export default function Ch1() {
  const [mode, setMode] = useState<Mode>("top");
  const [focusMode, setFocusMode] = useState(0);
  const [greedy, setGreedy] = useState<Word[]>([]);
  const [rolled, setRolled] = useState<Roll[]>([]);
  const [news, setNews] = useState("");
  const [checkPick, setCheckPick] = useState<"A" | "B" | null>(null);

  const active = mode === "top" ? greedy : rolled;
  const full = active.length >= 4;
  const totalPicks = greedy.length + rolled.length;
  const last = rolled[rolled.length - 1];
  const shownU = last ? last.uStr : EXAMPLE_U.toFixed(3);
  const shownWord = last ? last.word : "rocked";

  const setModeAt = (m: Mode, index: number) => {
    setMode(m);
    setFocusMode(index);
  };

  const onModeKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const dir = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
      const next = (i + dir + 2) % 2;
      setModeAt(next === 0 ? "top" : "dice", next);
      document.getElementById(`b5-ch1-mode-${next}`)?.focus();
    }
  };

  const pick = () => {
    if (full) return;
    if (mode === "top") {
      setGreedy((prev) => [...prev, "drifted"]);
      setNews("Top card again: drifted, 36.2 percent.");
    } else {
      const u = randomTicket();
      const idx = bandFor(u);
      const word = WORDS[idx];
      setRolled((prev) => [...prev, { u, uStr: u.toFixed(3), word }]);
      setNews(`Rolled ${u.toFixed(3)}: ${word}, ${SHARES[idx].toFixed(1)} percent.`);
    }
  };

  const clear = () => {
    setGreedy([]);
    setRolled([]);
    setNews("Tapes cleared.");
  };

  const diceKinds = new Set(rolled.map((r) => r.word)).size;
  const activeCount = active.length;

  return (
    <div className="b5-root b5-ch1">
      <p className="b5-handline b5-hand">
        Same top. Same story. Again?
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch1-stage">
        <div className="b5-ch1-lanes">
          <section className={`b5-ch1-lane${mode === "top" ? " b5-is-active" : ""}`} aria-label="Always top lane">
            <div className="b5-ch1-lane-head">
              <span className="b5-ch1-tag b5-hand">ALWAYS TOP</span>
              {mode === "top" ? <span className="b5-ch1-lane-arrow b5-hand" aria-hidden="true">→</span> : null}
            </div>
            <div className="b5-ch1-chute" aria-hidden="true">
              <span className="b5-ch1-chute-wood" />
              <span className="b5-ch1-chute-cards">
                <span />
                <span />
                <span className="b5-ch1-chute-top">
                  <em>drifted</em>
                  <b>36.2%</b>
                </span>
              </span>
            </div>
            <div className="b5-ch1-receipt b5-ch1-receipt--top">
              <span className="b5-ch1-sprockets" aria-hidden="true" />
              <p className="b5-ch1-receipt-prompt">{PROMPT}</p>
              <ol aria-label="Always-top tape">
                {greedy.map((w, i) => (
                  <li key={`${w}-${i}`} className="b5-hand">{w}</li>
                ))}
              </ol>
              {greedy.length >= 3 ? (
                <div className="b5-ch1-loop" aria-hidden="true">
                  <svg viewBox="0 0 92 54">
                    <path
                      d="M6 8C2 32 34 46 56 38c20-7 24-28 6-31-14-2-19 13-7 20 9 5 24 2 30-6"
                      fill="none"
                      stroke="#C8462F"
                      strokeWidth="1.9"
                      strokeLinecap="round"
                    />
                    <path d="m79 15 7 6-9 2" fill="none" stroke="#C8462F" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                  <span className="b5-hand">again</span>
                </div>
              ) : null}
              {greedy.length >= 3 ? <p className="b5-pencil-note b5-ch1-noexit">same card, no exit</p> : null}
            </div>
          </section>

          <div className="b5-ch1-divider" aria-hidden="true" />

          <section className={`b5-ch1-lane${mode === "dice" ? " b5-is-active" : ""}`} aria-label="Loaded dice lane">
            <div className="b5-ch1-lane-head">
              <span className="b5-ch1-tag b5-hand">ROLL LOADED DICE</span>
              {mode === "dice" ? <span className="b5-ch1-lane-arrow b5-hand" aria-hidden="true">→</span> : null}
            </div>
            <div className="b5-ch1-dice-top">
              <div className="b5-ch1-cup" aria-hidden="true">
                <span className="b5-ch1-cup-body" />
                <span className="b5-ch1-cup-band" />
                <span className="b5-ch1-cup-tongue">{shownU}</span>
              </div>
              <div className="b5-ch1-cards" aria-label="Candidate cards with shares">
                {CANDIDATES.map((c) => (
                  <span
                    key={c.word}
                    className={`b5-ch1-mini${last?.word === c.word ? " b5-is-landed" : ""}`}
                  >
                    <span className="b5-hand">{c.word}</span>
                    <b>{c.share.toFixed(1)}%</b>
                    {last?.word === c.word ? <em className="b5-hand">picked</em> : null}
                  </span>
                ))}
              </div>
            </div>

            <div className="b5-ch1-ruler-wrap">
              <div className="b5-ch1-ruler">
                <div className="b5-ch1-bands">
                  {CANDIDATES.map((c, i) => (
                    <span
                      key={c.word}
                      role="img"
                      aria-label={`${c.word}, ${BANDS[i].toFixed(3)} to ${BANDS[i + 1].toFixed(3)}`}
                      className="b5-ch1-band"
                      style={{ width: `${c.share}%` }}
                    >
                      <i className="b5-hand" aria-hidden="true">{INITIALS[i]}</i>
                    </span>
                  ))}
                  <span
                    className="b5-ch1-pointer"
                    aria-hidden="true"
                    style={{ left: `${(last ? last.u : EXAMPLE_U) * 100}%` }}
                  />
                </div>
                <div className="b5-ch1-bounds" aria-hidden="true">
                  {BANDS.map((b) => (
                    <span key={b} style={{ left: `${b * 100}%` }}>
                      {b.toFixed(3)}
                    </span>
                  ))}
                </div>
              </div>
              <div className="b5-ch1-ticket">
                <span className="b5-ch1-ticket-u b5-hand">u = {shownU}</span>
                <span className="b5-ch1-ticket-arrow" aria-hidden="true">→</span>
                <span className="b5-ch1-ticket-word b5-hand">{shownWord}</span>
              </div>
              <span className="b5-hand b5-ch1-where" aria-hidden="true">where it lands wins</span>
            </div>

            <div className="b5-ch1-receipt b5-ch1-receipt--dice">
              <span className="b5-ch1-sprockets" aria-hidden="true" />
              <p className="b5-ch1-receipt-prompt">{PROMPT}</p>
              <ol aria-label="Loaded-dice tape">
                {rolled.map((r, i) => (
                  <li key={`${r.word}-${i}`} className="b5-hand">{r.word}</li>
                ))}
              </ol>
            </div>
          </section>
        </div>

        <div className="b5-ch1-controls">
          <div className="b5-ch1-modes" role="radiogroup" aria-label="How to pick">
            <button
              id="b5-ch1-mode-0"
              type="button"
              role="radio"
              aria-checked={mode === "top"}
              aria-current={mode === "top" ? "true" : undefined}
              tabIndex={focusMode === 0 ? 0 : -1}
              className="b5-ch1-mode"
              onClick={() => setModeAt("top", 0)}
              onKeyDown={(e) => onModeKey(e, 0)}
            >
              <span className="b5-ch1-mode-dot" aria-hidden="true" />
              Always top
            </button>
            <button
              id="b5-ch1-mode-1"
              type="button"
              role="radio"
              aria-checked={mode === "dice"}
              aria-current={mode === "dice" ? "true" : undefined}
              tabIndex={focusMode === 1 ? 0 : -1}
              className="b5-ch1-mode"
              onClick={() => setModeAt("dice", 1)}
              onKeyDown={(e) => onModeKey(e, 1)}
            >
              <span className="b5-ch1-mode-dot" aria-hidden="true" />
              Loaded dice
            </button>
          </div>

          <div className="b5-ch1-actions">
            <button type="button" className="b5-btn b5-ch1-pick" onClick={pick} disabled={full}>
              {mode === "top" ? "Take top card" : "Roll loaded die"}
            </button>
            {totalPicks > 0 ? (
              <button type="button" className="b5-textbtn b5-ch1-clear" onClick={clear}>
                Clear tapes
              </button>
            ) : null}
            <span className="b5-ch1-count b5-hand">
              {totalPicks > 0 ? `picks on this tape: ${activeCount} of 4` : ""}
            </span>
          </div>
          {full ? <p className="b5-pencil-note b5-ch1-full">Tape full — clear to roll again.</p> : null}
        </div>

        <div className="b5-ch1-marginline">
          {rolled.length > 0 ? (
            <p className="b5-pencil-note">
              {greedy.length > 0 ? `greedy: 1 kind · dice: ${diceKinds} kinds` : `your rolls: ${diceKinds} kinds`}
            </p>
          ) : null}
          <p className="b5-pencil-note">slices are 36.2 / 24.2 / 18.0 / 12.0 / 6.6 / 3.0% wide</p>
        </div>

        <aside className="b5-ch1-check" aria-label="Which tape came from always top?">
          <p className="b5-ch1-check-title">Which tape came from the 'always top' setting? Tap one tape.</p>
          <div className="b5-ch1-check-tapes">
            <button
              type="button"
              className={`b5-ch1-answer-tape${checkPick === "A" ? " b5-is-chosen" : ""}`}
              aria-pressed={checkPick === "A"}
              onClick={() => setCheckPick("A")}
            >
              <span className="b5-ch1-answer-tag b5-hand">Tape A</span>
              <span className="b5-ch1-answer-lines">
                <em>{PROMPT}</em>
                {TAPE_A.map((w, i) => <span key={`${w}-${i}`} className="b5-hand">{w}</span>)}
              </span>
              {checkPick === "A" ? <MintStamp justCheck size={28} className="b5-ch1-tape-stamp" /> : null}
            </button>
            <button
              type="button"
              className={`b5-ch1-answer-tape${checkPick === "B" ? " b5-is-chosen" : ""}`}
              aria-pressed={checkPick === "B"}
              onClick={() => setCheckPick("B")}
            >
              <span className="b5-ch1-answer-tag b5-hand">Tape B</span>
              <span className="b5-ch1-answer-lines">
                <em>{PROMPT}</em>
                {TAPE_B.map((w, i) => (
                  <span key={`${w}-${i}`} className={`b5-hand${checkPick === "B" && i === 0 ? " b5-is-underlined" : ""}`}>
                    {w}
                  </span>
                ))}
              </span>
            </button>
          </div>
          <div className="b5-ch1-check-feedback" aria-live="polite">
            {checkPick ? (
              <>
                <p className={checkPick === "A" ? "b5-ch1-yes" : "b5-ch1-wander"}>
                  {checkPick === "A" ? (
                    <>
                      Yes — greedy takes <span className="b5-code">drifted</span> every time on this fan.
                    </>
                  ) : (
                    <>
                      This one wandered. Always-top would pick <span className="b5-code">drifted</span> all four times.
                    </>
                  )}
                </p>
                <p className="b5-pencil-note">Always top = the same highest card at every step.</p>
              </>
            ) : null}
          </div>
        </aside>

        <div className="b5-sr" aria-live="polite">{news}</div>
      </div>

      <p className="b5-bodytext b5-prose">
        Greedy is the simplest rule: take the highest share every time. On this fixed fan that is always{" "}
        <span className="b5-code">drifted</span>, so the tape drones. A real model's fan changes each step, yet a
        confident loop can still pull it back to the same phrase. Sampling rolls a loaded die instead: each roll
        prints a ticket from 0 to 1. Each card owns a slice as wide as its share; where the ticket lands wins. The
        story wobbles into <span className="b5-code">rocked</span>, <span className="b5-code">sank</span>, even{" "}
        <span className="b5-code">sang</span>.
      </p>

      <p className="b5-bridge">But one die setting gives every card its old say. What if you could redraw the slices?</p>
    </div>
  );
}
