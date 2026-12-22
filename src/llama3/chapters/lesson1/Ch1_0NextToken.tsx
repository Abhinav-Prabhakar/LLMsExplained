import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { CANONICAL, LLAMA3_8B, PROMPT, fmt } from "../../data";
import { ENDINGS, Tok, TickMark, RoughPaths, endingProbs, type EndingId } from "./parts";
import "./lesson.css";

const NEXT_TOKEN_CODE = `import numpy as np

words  = [" quiet", " calm", " still", " empty", " bright", " loud"]
logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])     # raw scores for "the harbor at dawn was"
z = logits - logits.max()                              # stable softmax: shift by the max
probs = np.exp(z) / np.exp(z).sum()                    # six odds, summing to 1
np.set_printoptions(precision=3, suppress=True)
print(words[probs.argmax()], np.round(probs, 3))       # top pick " quiet" and six odds`;

const NEXT_TOKEN_OUT = ` quiet [0.424 0.257 0.156 0.086 0.052 0.026]`;

const PLANK_PATHS = [
  ...roughRect(3, 4, 602, 312, { seed: "ll10-plank", stroke: "rgba(143,127,101,0.55)", strokeWidth: 1.4, roughness: 1.6 }),
  ...roughLine(14, 112, 594, 108, { seed: "ll10-plank-seam-a", stroke: "rgba(154,138,113,0.45)", strokeWidth: 1.2, roughness: 1.9 }),
  ...roughLine(14, 226, 594, 230, { seed: "ll10-plank-seam-b", stroke: "rgba(154,138,113,0.45)", strokeWidth: 1.2, roughness: 1.9 }),
];

const BRACE_PATHS = [
  ...roughLine(300, 22, 300, 34, { seed: "ll10-brace", stroke: "#c8462f", strokeWidth: 2.1, roughness: 1.4 }),
  ...roughLine(6, 6, 18, 6, { seed: "ll10-brace-left", stroke: "#c8462f", strokeWidth: 2.1, roughness: 1.4 }),
  ...roughLine(582, 6, 594, 6, { seed: "ll10-brace-right", stroke: "#c8462f", strokeWidth: 2.1, roughness: 1.4 }),
];

const CIRCLE_PATHS = roughEllipse(50, 56, 92, 112, {
  seed: "ll10-circle",
  stroke: "#6e675e",
  strokeWidth: 1.9,
  roughness: 2.1,
});

const CHECK_ARROW_PATHS = roughArrow(34, 34, 8, 6, {
  seed: "ll10-arrow",
  stroke: "#2f5d8c",
  strokeWidth: 2,
  roughness: 1.7,
});

const INITIAL_STATUS = "Prompt only: quiet leads at 0.424. Pick Strip A or Strip B.";
const REVEAL = (
  <>
    A. Context moves the odds: the loud ending drops<Tok> quiet</Tok> to 0.067, while
    <Tok> almost perfectly</Tok> lifts it to 0.688.
  </>
);

function Paperclip({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 26 42" className={`ll1-10-clip ${className}`.trim()}>
      <path
        d="M8 31 V10 a5.4 5.4 0 0 1 10.8 0 V31 a7.2 7.2 0 0 1 -14.4 0 V12"
        fill="none"
        stroke="#8f6f31"
        strokeWidth="3.4"
        strokeLinecap="round"
      />
      <path
        d="M8 31 V10 a5.4 5.4 0 0 1 10.8 0 V31 a7.2 7.2 0 0 1 -14.4 0 V12"
        fill="none"
        stroke="#e2c171"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default function Ch1_0NextToken() {
  const reduce = usePrefersReducedMotion();
  const [spliced, setSpliced] = useState<"none" | EndingId>("none");
  const [sceneStatus, setSceneStatus] = useState(INITIAL_STATUS);
  const [checkPick, setCheckPick] = useState<"A" | "B" | null>(null);
  const [solved, setSolved] = useState(false);
  const [checkTick, setCheckTick] = useState(0);

  const probs = useMemo<number[]>(
    () => (spliced === "none" ? [...CANONICAL.probs] : endingProbs(spliced)),
    [spliced]
  );
  const lead = probs.indexOf(Math.max(...probs));
  const ending = ENDINGS.find((e) => e.id === spliced);

  const splice = (id: EndingId) => {
    if (spliced === id) return;
    setSpliced(id);
    setSceneStatus(
      id === "A"
        ? "Strip A spliced. loud leads at 0.406; quiet falls to 0.067."
        : "Strip B spliced. quiet leads at 0.688."
    );
  };

  const foldBack = () => {
    if (spliced === "none") return;
    setSpliced("none");
    setSceneStatus("Ending folded away. quiet leads at 0.424.");
  };

  const tapCheck = (id: "A" | "B") => {
    setCheckPick(id);
    if (id === "A") setSolved(true);
    setCheckTick((t) => t + 1);
  };

  const checkAnnouncement = solved
    ? "A. Context moves the odds: the loud ending drops quiet to 0.067, while almost perfectly lifts it to 0.688."
    : checkPick === "B"
      ? "almost perfectly suits quiet. Try the loud ending."
      : "";

  return (
    <div className={`ll1-root ll1-c10${reduce ? " ll1-10-no-tween" : ""}`}>
      <p className="ll1-hand-line">Splice an ending. Watch the six cards re-weight.</p>

      <section className="ll1-10-board" aria-label="Dock board: accordion oracle strip and six prediction cards">
        <svg
          aria-hidden="true"
          focusable="false"
          viewBox="0 0 608 320"
          preserveAspectRatio="none"
          className="ll1-10-plank-art"
        >
          {PLANK_PATHS.map((p, i) => (
            <path
              key={i}
              d={p.d}
              stroke={p.stroke}
              strokeWidth={p.strokeWidth}
              fill={p.fill}
              vectorEffect="non-scaling-stroke"
              strokeLinecap="round"
            />
          ))}
          <path
            d="M 12 286 C 84 274, 146 298, 220 286 S 356 276, 428 288 S 536 296, 596 282"
            fill="none"
            stroke="rgba(110,103,94,0.3)"
            strokeWidth="1.3"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <span className="ll1-10-nail ll1-10-nail-a" aria-hidden="true" />
        <span className="ll1-10-nail ll1-10-nail-b" aria-hidden="true" />

        <div className="ll1-10-strip-zone">
          <div className="ll1-10-strip-wrap">
            <div className={`ll1-10-strip${spliced !== "none" ? " ll1-is-spliced" : ""}`}>
              <div className="ll1-10-panel ll1-10-panel-prompt">
                <span className="ll1-10-prompt-text">{PROMPT}</span>
              </div>
              <div className="ll1-10-hinge" aria-hidden="true">
                <span />
                <span />
              </div>
              <div className="ll1-10-panel ll1-10-panel-fold">
                {ending ? (
                  <span key={ending.id} className="ll1-10-fold-text">
                    {ending.add}
                  </span>
                ) : (
                  <span className="ll1-10-fold-dots" aria-hidden="true" />
                )}
              </div>
            </div>
          </div>

          <div className="ll1-10-strip-foot">
            <div className={`ll1-10-splice-note${spliced === "none" ? "" : " ll1-is-hidden"}`}>
              <svg aria-hidden="true" focusable="false" viewBox="0 0 42 40" className="ll1-10-splice-arrow">
                <path
                  d="M4 36 C 18 32, 30 22, 34 5"
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                <path
                  d="M25 10 34 5 36 15"
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span className="ll1-10-splice-label">splice an ending here</span>
            </div>
            <button
              type="button"
              className="ll1-10-fold-btn"
              onClick={foldBack}
              disabled={spliced === "none"}
            >
              Fold back
            </button>
          </div>

          <div className="ll1-10-endings">
            <span className="ll1-10-endings-band" aria-hidden="true" />
            {ENDINGS.map((e) => (
              <button
                key={e.id}
                type="button"
                className={`ll1-10-ending${spliced === e.id ? " ll1-is-active" : ""}`}
                aria-pressed={spliced === e.id}
                aria-label={e.aria}
                onClick={() => splice(e.id)}
              >
                <span className="ll1-10-ending-top">{e.label}</span>
                <span className="ll1-10-ending-add">{e.add}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="ll1-10-cards-zone">
          <div className="ll1-10-length-row">
            <span className="ll1-10-length-note">length = odds</span>
          </div>

          <div className="ll1-10-cards" role="list" aria-label="Six prediction cards">
            {CANONICAL.tokens.map((tok, i) => {
              const p = probs[i];
              const isLead = i === lead;
              return (
                <div
                  key={tok}
                  role="listitem"
                  className={`ll1-10-card${isLead ? " ll1-is-lead" : ""}`}
                  aria-label={`${CANONICAL.words[i]} ${p.toFixed(3)}${isLead ? ", top pick" : ""}`}
                >
                  <span className="ll1-10-card-token" aria-hidden="true">
                    {tok}
                  </span>
                  <span className="ll1-10-card-odds" aria-hidden="true">
                    {p.toFixed(3)}
                  </span>
                  <span className="ll1-10-card-track" aria-hidden="true">
                    <span
                      className="ll1-10-card-bar"
                      style={{ width: `${Math.max(4, p * 100)}%` }}
                    />
                  </span>
                  {isLead && (
                    <span className="ll1-10-localmark" aria-hidden="true">
                      <RoughPaths
                        paths={CIRCLE_PATHS}
                        viewBox="0 0 100 112"
                        preserveAspectRatio="none"
                        nonScaling
                        className="ll1-10-local-circle"
                      />
                      <Paperclip className="ll1-10-local-clip" />
                      <span className="ll1-10-local-top">top pick</span>
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          <div className="ll1-10-brace" aria-hidden="true">
            <svg viewBox="0 0 600 36" preserveAspectRatio="none" className="ll1-10-brace-svg">
              <path
                d="M6 7 C 120 7, 208 21, 288 19 C 297 19, 300 25, 300 33 C 300 25, 303 19, 312 19 C 392 21, 480 7, 594 7"
                fill="none"
                stroke="#c8462f"
                strokeWidth="2"
                vectorEffect="non-scaling-stroke"
                strokeLinecap="round"
              />
              {BRACE_PATHS.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  fill="none"
                  vectorEffect="non-scaling-stroke"
                  strokeLinecap="round"
                />
              ))}
            </svg>
            <span className="ll1-10-brace-label">six candidate cards</span>
          </div>

          <p className="ll1-10-toy-note">toy re-weight: six base logits nudged by the chosen ending</p>
        </div>
      </section>

      <p className="ll1-sr-only" aria-live="polite">
        {sceneStatus}
      </p>

      <section className="ll1-10-check" aria-label="Check yourself: which ending moves quiet?">
        <div className="ll1-10-tie" aria-hidden="true">
          <RoughPaths paths={CHECK_ARROW_PATHS} viewBox="0 0 40 40" className="ll1-10-tie-svg" />
        </div>
        <p className="ll1-10-check-prompt">
          Tap the extension that makes &quot;<Tok> quiet</Tok>&quot; less likely.
        </p>
        <div className="ll1-10-check-strips">
          <button
            type="button"
            className={`ll1-10-strip-card${checkPick === "A" ? " ll1-is-picked" : ""}${solved ? " ll1-is-correct" : ""}`}
            aria-pressed={checkPick === "A"}
            onClick={() => tapCheck("A")}
          >
            <span className="ll1-10-check-tape" aria-hidden="true">
              Strip A
              {solved && (
                <span className="ll1-10-tape-stamp">
                  <TickMark />
                </span>
              )}
            </span>
            <span className="ll1-10-check-text">…was so loud that the gulls fled before</span>
          </button>
          <button
            type="button"
            className={`ll1-10-strip-card${checkPick === "B" ? " ll1-is-picked" : ""}`}
            aria-pressed={checkPick === "B"}
            onClick={() => tapCheck("B")}
          >
            <span className="ll1-10-check-tape" aria-hidden="true">
              Strip B
            </span>
            <span className="ll1-10-check-text">…was almost perfectly</span>
          </button>
        </div>

        {!solved && checkPick === "B" && (
          <div className="ll1-10-nudge">
            <span className="ll1-10-nudge-text">
              <Tok> almost perfectly</Tok> suits<Tok> quiet</Tok>. Try the loud ending.
            </span>
            <svg aria-hidden="true" focusable="false" viewBox="0 0 46 30" className="ll1-10-nudge-arrow">
              <path d="M4 24 C 14 20, 26 14, 40 6" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" />
              <path d="M31 5 40 6 36 15" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
        )}

        {solved && (
          <p className="ll1-10-reveal">
            <TickMark />
            <span>{REVEAL}</span>
          </p>
        )}

        <div className="ll1-sr-only" aria-live="polite">
          <span key={checkTick}>{checkAnnouncement}</span>
        </div>
      </section>

      <div className="ll1-prose">
        <p>Same job as before: read the tokens so far, hand back six odds for what comes next.</p>
        <p>Splice a different ending onto the prompt and the six cards move. The context changes, so the guess changes.</p>
        <p className="ll1-bridge">
          Before the guess, the text must become tokens. Llama 3 keeps {fmt(LLAMA3_8B.vocab)} of them.
        </p>
      </div>

      <section className="ll1-code" aria-label="Python: stable softmax and argmax">
        <CodeBlock
          label="next_token.py"
          code={NEXT_TOKEN_CODE}
          output={NEXT_TOKEN_OUT}
          highlightLines={[5, 8]}
        />
        <ul className="ll1-points">
          <li>
            <Py>z = logits - logits.max()</Py> — shift by the largest score so <code>exp</code> never
            overflows.
          </li>
          <li>
            <Py>{"print(words[probs.argmax()], np.round(probs, 3))"}</Py> — argmax reads the top card,{" "}
            <Tok> quiet</Tok>; the six odds sum to 1.
          </li>
        </ul>
      </section>
    </div>
  );
}
