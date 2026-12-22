import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import type { Gap, GapCheckResult, WordRound } from "./parts";
import {
  GAP_CAPTIONS,
  GAP_PREFIXES,
  ROUNDS,
  SPECIALS,
  evaluateBrackets,
  gapLabel,
  nextGap,
} from "./parts";
import "./lesson.css";

const WORDPIECE_CODE = `vocab = {"[UNK]", "un", "##play", "##able", "token", "##ization"}

def wordpiece(word, vocab):
    pieces, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start and (word[start:end] if start == 0 else "##" + word[start:end]) not in vocab:
            end -= 1
        if end == start:
            return ["[UNK]"]
        pieces.append(word[start:end] if start == 0 else "##" + word[start:end])
        start = end
    return pieces

for word in ["unplayable", "tokenization"]:
    print(word, wordpiece(word, vocab))`;

const WORDPIECE_OUT = `unplayable ['un', '##play', '##able']
tokenization ['token', '##ization']`;

const REVEAL_TEXT =
  "[CLS] the cat sat [SEP] it slept [SEP] — specials wrap the pair; none sit inside a sentence.";

const RAIL_TOP = roughLine(2, 5, 574, 4, {
  seed: "b1-11-stick-rail-top",
  stroke: "#23201C",
  strokeWidth: 2.2,
});
const RAIL_BOTTOM = roughLine(2, 79, 574, 78, {
  seed: "b1-11-stick-rail-bottom",
  stroke: "#23201C",
  strokeWidth: 2.2,
});
const RAIL_LIP = roughLine(3, 5, 3, 79, {
  seed: "b1-11-stick-lip",
  stroke: "#23201C",
  strokeWidth: 2.6,
});
const NOTE_BOX = roughRect(2, 2, 192, 32, {
  seed: "b1-11-note-box",
  stroke: "#6E675E",
  strokeWidth: 1.4,
  roughness: 1.2,
});

const LONGEST_ARROW = roughArrow(24, 4, 8, 22, {
  seed: "b1-11-longest-arrow",
  stroke: "#2F5D8C",
  strokeWidth: 1.7,
});
const BOX_ARROW = roughArrow(24, 4, 5, 16, {
  seed: "b1-11-box-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});
const NUDGE_ARROW = roughArrow(6, 18, 26, 4, {
  seed: "b1-11-nudge-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});

function PencilPaths({ paths }: { paths: ReturnType<typeof roughLine> }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </>
  );
}

function isContinuation(piece: string): boolean {
  return piece.startsWith("##");
}

export default function Ch1_1WordPiece() {
  const reduced = usePrefersReducedMotion();

  const [round, setRound] = useState<0 | 1>(0);
  const [step, setStep] = useState(0);
  const [locked, setLocked] = useState<string[]>([]);
  const [wrong, setWrong] = useState<{ piece: string; nonce: number } | null>(null);
  const [focusTick, setFocusTick] = useState(0);
  const pendingFocus = useRef<"candidate" | "slip" | null>(null);
  const slipRef = useRef<HTMLDivElement | null>(null);
  const firstCandidateRef = useRef<HTMLButtonElement | null>(null);

  const [gaps, setGaps] = useState<Gap[]>(["none", "none", "none", "none"]);
  const [feedback, setFeedback] = useState("");
  const [solved, setSolved] = useState(false);
  const [problemGap, setProblemGap] = useState<number | null>(null);
  const [announceKey, setAnnounceKey] = useState(0);

  const currentRound: WordRound = ROUNDS[round];
  const complete = step === currentRound.steps.length;
  const currentStep = complete ? null : currentRound.steps[step];
  const candidates = currentStep ? currentStep.candidates : [];

  useEffect(() => {
    if (focusTick === 0) return;
    const target = pendingFocus.current;
    pendingFocus.current = null;
    if (target === "slip") slipRef.current?.focus({ preventScroll: true });
    else if (target === "candidate") firstCandidateRef.current?.focus({ preventScroll: true });
  }, [focusTick]);

  const focusLater = (target: "candidate" | "slip") => {
    pendingFocus.current = target;
    setFocusTick((t) => t + 1);
  };

  const pick = (piece: string) => {
    if (!currentStep) return;
    if (piece === currentStep.correct) {
      const nextStep = step + 1;
      setLocked((prev) => [...prev, piece]);
      setStep(nextStep);
      setWrong(null);
      focusLater(nextStep === currentRound.steps.length ? "slip" : "candidate");
    } else {
      setWrong((prev) => ({ piece, nonce: (prev?.nonce ?? 0) + 1 }));
    }
  };

  const nextWord = () => {
    setRound(1);
    setStep(0);
    setLocked([]);
    setWrong(null);
    focusLater("candidate");
  };

  const startOver = () => {
    setRound(0);
    setStep(0);
    setLocked([]);
    setWrong(null);
    focusLater("candidate");
  };

  const cycleGap = (index: number) => {
    setGaps((prev) => prev.map((g, i) => (i === index ? nextGap(g) : g)));
    setFeedback("");
    setSolved(false);
    setProblemGap(null);
  };

  const stampIt = () => {
    const result: GapCheckResult = evaluateBrackets(gaps);
    if (result.ok) {
      setFeedback(REVEAL_TEXT);
      setSolved(true);
      setProblemGap(null);
    } else {
      setFeedback(result.text);
      setSolved(false);
      setProblemGap(result.gap);
    }
    setAnnounceKey((k) => k + 1);
  };

  const slipLabel = `${currentRound.word}: ${currentRound.pieces.join(", ")}. ids ${currentRound.ids.join(", ")}.`;

  const renderGap = (index: 0 | 1 | 2 | 3) => (
    <button
      type="button"
      className={`b1-11-gap${problemGap === index ? " is-problem" : ""}`}
      aria-label={`${GAP_PREFIXES[index]}: ${gapLabel(gaps[index])}`}
      onClick={() => cycleGap(index)}
    >
      <span className="b1-11-gap-caption" aria-hidden="true">
        {GAP_CAPTIONS[index]}
      </span>
      <span className={`b1-11-gap-state is-${gaps[index].toLowerCase()}`} aria-hidden="true">
        {gapLabel(gaps[index])}
      </span>
    </button>
  );

  return (
    <section className={`b1-11${reduced ? " b1-11-reduced" : ""}`} aria-label="WordPiece">
      <div className="b1-11-demo">
        <div className="b1-11-top">
          <div className="b1-11-tabs" role="group" aria-label="Words">
            {ROUNDS.map((r, i) => (
              <span
                key={r.word}
                className={`b1-11-tab${i === round ? " is-active" : " is-upcoming"}`}
                aria-current={i === round ? "step" : undefined}
              >
                {r.word}
              </span>
            ))}
          </div>
          <button type="button" className="b1-11-start" onClick={startOver}>
            Start over
          </button>
        </div>

        <div className="b1-11-stick">
          <svg
            className="b1-11-stick-svg"
            viewBox="0 0 576 84"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <PencilPaths paths={RAIL_TOP} />
            <PencilPaths paths={RAIL_BOTTOM} />
            <PencilPaths paths={RAIL_LIP} />
          </svg>
          <div className="b1-11-slots">
            {Array.from({ length: currentRound.pieces.length }, (_, i) => {
              if (i < locked.length) {
                const piece = locked[i];
                const cont = isContinuation(piece);
                return (
                  <span
                    key={`${round}-${i}-${piece}`}
                    className={`b1-11-sort-face b1-11-locked-sort${cont ? " is-continuation" : " is-leading"}`}
                  >
                    {piece}
                  </span>
                );
              }
              return <span key={`${round}-slot-${i}`} className="b1-11-stick-slot" aria-hidden="true" />;
            })}
          </div>
        </div>

        <div className="b1-11-specials-row">
          <div className="b1-11-tray">
            <span className="b1-11-tray-label">specials tray</span>
            <div className="b1-11-specials">
              {SPECIALS.map((s) => (
                <span key={s.token} className="b1-11-special">
                  <span className="b1-11-special-tok">{s.token}</span>{" "}
                  <span className="b1-11-special-id">{s.id}</span>
                </span>
              ))}
            </div>
          </div>
          <div className="b1-11-boxnote">
            <svg
              className="b1-11-boxnote-svg"
              viewBox="0 0 196 36"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <PencilPaths paths={NOTE_BOX} />
            </svg>
            <svg className="b1-11-boxnote-arrow" viewBox="0 0 28 20" aria-hidden="true" focusable="false">
              <PencilPaths paths={BOX_ARROW} />
            </svg>
            <MarginNote tone="pencil" className="b1-11-boxnote-text">
              ## = joins the last sort
            </MarginNote>
          </div>
        </div>

        <div className="b1-11-casehead">
          <div className="b1-11-longest">
            <MarginNote tone="blue">longest piece first</MarginNote>
            <svg className="b1-11-longest-arrow" viewBox="0 0 32 28" aria-hidden="true" focusable="false">
              <PencilPaths paths={LONGEST_ARROW} />
            </svg>
          </div>
          <div className="b1-11-stampwrap">
            <span className="b1-11-stamp">unbelievable · 23653</span>
            <MarginNote tone="ink" className="b1-11-callout">
              unbelievable (23,653) is one piece — frequency decides
            </MarginNote>
          </div>
        </div>

        {!complete && (
          <div key={`${round}-${step}`} className="b1-11-case">
            {candidates.map((piece, i) => {
              const cont = isContinuation(piece);
              const isWrong = wrong?.piece === piece;
              return (
                <button
                  key={piece}
                  ref={i === 0 ? firstCandidateRef : undefined}
                  type="button"
                  className="b1-11-candidate"
                  onClick={() => pick(piece)}
                >
                  <span
                    key={`${piece}-${isWrong ? wrong?.nonce ?? 0 : 0}`}
                    className={`b1-11-sort-face b1-11-cand-face${cont ? " is-continuation" : " is-leading"}${
                      isWrong ? " is-shaking" : ""
                    }`}
                  >
                    {piece}
                  </span>
                </button>
              );
            })}
          </div>
        )}

        <div className="b1-11-nudge">
          {wrong && currentStep && (
            <p className="b1-11-nudge-text">
              <svg className="b1-11-nudge-arrow" viewBox="0 0 32 24" aria-hidden="true" focusable="false">
                <PencilPaths paths={NUDGE_ARROW} />
              </svg>
              <span>{currentStep.nudges[wrong.piece]}</span>
            </p>
          )}
        </div>

        {complete && (
          <div ref={slipRef} tabIndex={-1} className="b1-11-slip" aria-label={slipLabel}>
            <p className="b1-11-slip-pieces">{currentRound.pieces.join(" · ")}</p>
            <p className="b1-11-ids">ids: {currentRound.ids.join(" · ")}</p>
          </div>
        )}

        {complete && round === 0 && (
          <button type="button" className="b1-11-next" onClick={nextWord}>
            Next word: tokenization
          </button>
        )}

      </div>

      <div className="b1-11-check" role="group" aria-label="Sentence bracket check">
        <p className="b1-11-check-sentence">the cat sat it slept</p>
        <div className="b1-11-gaps">
          {renderGap(0)}
          <span className="b1-11-word">the</span>
          <span className="b1-11-word">cat</span>
          {renderGap(1)}
          <span className="b1-11-word">sat</span>
          {renderGap(2)}
          <span className="b1-11-word">it</span>
          <span className="b1-11-word">slept</span>
          {renderGap(3)}
        </div>
        <div className="b1-11-check-actions">
          <button type="button" className="b1-11-stamp-it" onClick={stampIt}>
            Stamp it
          </button>
          {solved && (
            <span className="b1-11-mintmark" aria-hidden="true">
              <svg viewBox="0 0 44 44" focusable="false">
                <path
                  d="M22 5 C 33 5 39 13 38 23 C 37 34 28 40 18 38 C 8 36 4 27 6 18 C 8 9 16 5 24 5"
                  fill="none"
                  stroke="#275A3A"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <path
                  d="M13 23 L19.5 29.5 L31.5 15"
                  fill="none"
                  stroke="#275A3A"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
          )}
        </div>
        <div className="b1-11-feedback" role="status" aria-live="polite" aria-atomic="true">
          {feedback !== "" && (
            <p key={announceKey} className={`b1-11-fb-msg${solved ? " is-good" : " is-nudge"}`}>
              {solved ? (
                <>
                  <code className="b1-11-seq">[CLS] the cat sat [SEP] it slept [SEP]</code>{" "}
                  — specials wrap the pair; none sit inside a sentence.
                </>
              ) : (
                <>
                  <svg className="b1-11-fb-arrow" viewBox="0 0 36 22" aria-hidden="true" focusable="false">
                    <PencilPaths paths={NUDGE_ARROW} />
                  </svg>
                  <span>{feedback}</span>
                </>
              )}
            </p>
          )}
        </div>
      </div>

      <p className="b1-11-copy">
        BERT never sees a whole rare word. It reads pieces: a common word stays in one sort, while
        the rest of a word rides on a <Py>##</Py> sort that must follow the first piece. The cut is
        greedy: at each step take the longest piece the vocabulary knows, then keep going until
        nothing is left. Anything truly unseen becomes <Py>[UNK]</Py>.
      </p>

      <div className="b1-code-wrap">
        <CodeBlock label="wordpiece.py" code={WORDPIECE_CODE} output={WORDPIECE_OUT} />
      </div>
    </section>
  );
}
