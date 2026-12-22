import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import "./lesson.css";

const WORDS = ["sat", "slept", "ran", "mat", "the", "moon"] as const;

type LampMode = "left" | "right" | "both";

const MODES: Record<LampMode, { label: string; probs: number[]; topIndex: number }> = {
  left: { label: "Left only", probs: [0.268, 0.327, 0.242, 0.066, 0.049, 0.049], topIndex: 1 },
  right: { label: "Right only", probs: [0.516, 0.19, 0.104, 0.07, 0.057, 0.063], topIndex: 0 },
  both: { label: "Both", probs: [0.585, 0.263, 0.107, 0.02, 0.012, 0.013], topIndex: 0 },
};

const MODE_ORDER: LampMode[] = ["left", "right", "both"];

const NUDGE_LEFT =
  "There is nothing left of the blank. Everything that tells you what belongs there sits to its right.";
const CORRECT =
  "Yes — the blank is the first word; only the right side can tell you what belongs there.";
const REVEAL =
  "BERT reads the whole sentence at once, so a blank at the start can see every word after it.";

const FILL_BLANK_CODE = `import numpy as np

words = ["sat", "slept", "ran", "mat", "the", "moon"]
left  = np.array([1.8, 2.0, 1.7, 0.4, 0.1, 0.1])   # left of the blank
right = np.array([2.2, 1.2, 0.6, 0.2, 0.0, 0.1])   # right of the blank

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

for name, s in [("left", left), ("both", left + right)]:
    p = softmax(s)
    print(f"{name:4s}: {words[p.argmax()]:5s} {np.round(p, 3)}")`;

const FILL_BLANK_OUT = `left: slept [0.268 0.327 0.242 0.066 0.049 0.049]
both: sat   [0.585 0.263 0.107 0.02  0.012 0.013]`;

const DESK = roughLine(6, 160, 570, 161, {
  seed: "b1-10-desk",
  stroke: "#6E675E",
  strokeWidth: 1.4,
  roughness: 1.6,
});
const GRAIN_1 = roughLine(30, 168, 180, 167, {
  seed: "b1-10-desk-g1",
  stroke: "#6E675E",
  strokeWidth: 1,
  roughness: 1.5,
});
const GRAIN_2 = roughLine(268, 171, 430, 170, {
  seed: "b1-10-desk-g2",
  stroke: "#6E675E",
  strokeWidth: 1,
  roughness: 1.5,
});
const GRAIN_3 = roughLine(452, 166, 548, 167, {
  seed: "b1-10-desk-g3",
  stroke: "#6E675E",
  strokeWidth: 1,
  roughness: 1.5,
});

const BASE = roughEllipse(288, 15, 48, 14, {
  seed: "b1-10-base",
  stroke: "#23201C",
  strokeWidth: 1.8,
  fill: "#ECE3D0",
});
const ARM_L = [
  ...roughLine(288, 28, 196, 34, { seed: "b1-10-arm-l", stroke: "#23201C", strokeWidth: 2.4 }),
  ...roughLine(196, 34, 118, 68, { seed: "b1-10-arm-l-2", stroke: "#23201C", strokeWidth: 2.4 }),
];
const ARM_R = [
  ...roughLine(288, 28, 380, 34, { seed: "b1-10-arm-r", stroke: "#23201C", strokeWidth: 2.4 }),
  ...roughLine(380, 34, 458, 68, { seed: "b1-10-arm-r-2", stroke: "#23201C", strokeWidth: 2.4 }),
];

const BEAM_L_EDGES = [
  ...roughLine(104, 95, 72, 173, { seed: "b1-10-beam-l", stroke: "#6E675E", strokeWidth: 1.5 }),
  ...roughLine(136, 95, 250, 173, { seed: "b1-10-beam-l-2", stroke: "#6E675E", strokeWidth: 1.5 }),
];
const BEAM_R_EDGES = [
  ...roughLine(440, 95, 504, 173, { seed: "b1-10-beam-r", stroke: "#6E675E", strokeWidth: 1.5 }),
  ...roughLine(472, 95, 326, 173, { seed: "b1-10-beam-r-2", stroke: "#6E675E", strokeWidth: 1.5 }),
];

const NUDGE_ARROW = roughArrow(30, 18, 8, 4, {
  seed: "b1-10-nudge-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});
const NOTE_ARROW_L = roughArrow(18, 22, 18, 4, {
  seed: "b1-10-note-arrow-l",
  stroke: "#6E675E",
  strokeWidth: 1.7,
});
const NOTE_ARROW_R = roughArrow(18, 3, 18, 22, {
  seed: "b1-10-note-arrow-r",
  stroke: "#2F5D8C",
  strokeWidth: 1.7,
});
const STAMP_CIRCLE = roughEllipse(22, 22, 36, 36, {
  seed: "b1-10-stamp",
  stroke: "#275A3A",
  strokeWidth: 2,
});
const SWOOSH = roughLine(0, 6, 100, 4, {
  seed: "b1-10-swoosh",
  stroke: "#2F5D8C",
  strokeWidth: 2.4,
  roughness: 1.2,
});

function RoughPaths({ paths, className }: { paths: ReturnType<typeof roughLine>; className?: string }) {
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
          className={className}
        />
      ))}
    </>
  );
}

export default function Ch1_0FillBlank() {
  const reduced = usePrefersReducedMotion();
  const [mode, setMode] = useState<LampMode>("both");
  const [checkPick, setCheckPick] = useState<"left" | "right" | null>(null);
  const [solved, setSolved] = useState(false);
  const [announceKey, setAnnounceKey] = useState(0);

  const current = MODES[mode];
  const leftOn = mode === "left" || mode === "both";
  const rightOn = mode === "right" || mode === "both";

  const pressTab = (tab: "left" | "right") => {
    if (tab === "right") {
      setCheckPick("right");
      setSolved(true);
      setAnnounceKey((k) => k + 1);
      return;
    }
    if (!solved) setCheckPick("left");
    setAnnounceKey((k) => k + 1);
  };

  return (
    <section
      className={`b1-10${reduced ? " b1-10-reduced" : ""}`}
      data-mode={mode}
      aria-label="Fill blank"
    >
      <div className="b1-10-scene">
        <div className="b1-10-lamp-mini">
          <svg viewBox="0 0 240 48" aria-hidden="true" focusable="false">
            <line x1="112" y1="10" x2="72" y2="12" stroke="#23201C" strokeWidth="2" strokeLinecap="round" />
            <line x1="128" y1="10" x2="168" y2="12" stroke="#23201C" strokeWidth="2" strokeLinecap="round" />
            <circle cx="120" cy="8" r="5" fill="#ECE3D0" stroke="#23201C" strokeWidth="1.6" />
            <polygon
              className={`b1-10-beam-fill${leftOn ? " is-on" : " is-off"}`}
              points="52,20 96,20 108,44 30,44"
            />
            <polygon
              className={`b1-10-beam-fill${rightOn ? " is-on" : " is-off"}`}
              points="144,20 188,20 210,44 132,44"
            />
            <path
              className={`b1-10-mini-shade${leftOn ? " is-on" : " is-off"}`}
              d="M48 15 L100 15 L96 20 L52 20 Z"
            />
            <path
              className={`b1-10-mini-shade${rightOn ? " is-on" : " is-off"}`}
              d="M140 15 L192 15 L188 20 L144 20 Z"
            />
            <path
              className={`b1-10-beam-edge${leftOn ? " is-on" : " is-off"}`}
              d="M52 20 L30 44 M96 20 L108 44"
              fill="none"
            />
            <path
              className={`b1-10-beam-edge${rightOn ? " is-on" : " is-off"}`}
              d="M144 20 L132 44 M188 20 L210 44"
              fill="none"
            />
          </svg>
          <div className="b1-10-mini-labels" aria-hidden="true">
            <span>left beam</span>
            <span>right beam</span>
          </div>
        </div>

        <div className="b1-10-strip">
          <span className="b1-10-strip-part">
            the cat <span className="b1-10-blank">___</span>
          </span>{" "}
          <span className="b1-10-strip-part">on the mat</span>
        </div>

        <span className="b1-10-beam-label is-left" aria-hidden="true">
          left beam
        </span>
        <span className="b1-10-beam-label is-right" aria-hidden="true">
          right beam
        </span>

        <svg
          className="b1-10-lamp-svg"
          viewBox="0 0 576 180"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <RoughPaths paths={DESK} />
          <g opacity="0.45">
            <RoughPaths paths={GRAIN_1} />
            <RoughPaths paths={GRAIN_2} />
            <RoughPaths paths={GRAIN_3} />
          </g>

          <polygon
            className={`b1-10-beam-fill${leftOn ? " is-on" : " is-off"}`}
            points="104,95 136,95 250,173 72,173"
          />
          <polygon
            className={`b1-10-beam-fill${rightOn ? " is-on" : " is-off"}`}
            points="440,95 472,95 504,173 326,173"
          />
          <g className={`b1-10-beam-edge${leftOn ? " is-on" : " is-off"}`}>
            <RoughPaths paths={BEAM_L_EDGES} />
          </g>
          <g className={`b1-10-beam-edge${rightOn ? " is-on" : " is-off"}`}>
            <RoughPaths paths={BEAM_R_EDGES} />
          </g>

          <line x1="288" y1="20" x2="288" y2="30" stroke="#23201C" strokeWidth="2.4" strokeLinecap="round" />
          <RoughPaths paths={BASE} />
          <circle cx="288" cy="29" r="4.2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.8" />
          <RoughPaths paths={ARM_L} />
          <RoughPaths paths={ARM_R} />
          <circle cx="196" cy="34" r="3.2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
          <circle cx="380" cy="34" r="3.2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />

          <g className={`b1-10-shade b1-10-shade-l${leftOn ? " is-on" : " is-off"}`}>
            <path
              d="M100 68 L136 68 L128 93 L108 93 Z"
              fill={leftOn ? "#F4EEE0" : "none"}
              stroke={leftOn ? "#23201C" : "#6E675E"}
              strokeWidth="1.8"
              strokeDasharray={leftOn ? undefined : "4 3"}
              strokeLinejoin="round"
            />
            {!leftOn && (
              <path
                d="M107 91 L120 72 M115 91 L128 72 M123 91 L132 76"
                stroke="#6E675E"
                strokeWidth="1.2"
                fill="none"
              />
            )}
          </g>
          <g className={`b1-10-shade b1-10-shade-r${rightOn ? " is-on" : " is-off"}`}>
            <path
              d="M476 68 L440 68 L448 93 L468 93 Z"
              fill={rightOn ? "#F4EEE0" : "none"}
              stroke={rightOn ? "#23201C" : "#6E675E"}
              strokeWidth="1.8"
              strokeDasharray={rightOn ? undefined : "4 3"}
              strokeLinejoin="round"
            />
            {!rightOn && (
              <path
                d="M469 91 L456 72 M461 91 L448 72 M453 91 L444 76"
                stroke="#6E675E"
                strokeWidth="1.2"
                fill="none"
              />
            )}
          </g>

        </svg>
      </div>

      <div className="b1-10-seg" role="group" aria-label="Lamp switches">
        {MODE_ORDER.map((id) => (
          <button
            key={id}
            type="button"
            className="b1-10-segbtn"
            aria-pressed={mode === id}
            onClick={() => setMode(id)}
          >
            {MODES[id].label}
          </button>
        ))}
      </div>

      <div className="b1-10-notes">
        <div className="b1-10-note b1-10-note-left">
          <MarginNote tone="pencil">left alone leans slept</MarginNote>
          <svg className="b1-10-note-arrow" viewBox="0 0 36 26" aria-hidden="true" focusable="false">
            <RoughPaths paths={NOTE_ARROW_L} />
          </svg>
        </div>
        <div className="b1-10-note b1-10-note-right">
          <MarginNote tone="blue">both beams vote</MarginNote>
          <svg className="b1-10-note-arrow" viewBox="0 0 36 26" aria-hidden="true" focusable="false">
            <RoughPaths paths={NOTE_ARROW_R} />
          </svg>
        </div>
      </div>

      <p className="b1-10-heading">guess odds</p>

      <ol className="b1-10-cards">
        {WORDS.map((word, i) => {
          const p = current.probs[i];
          const isTop = current.topIndex === i;
          return (
            <li key={word} className="b1-10-card" style={{ "--b1-10-p": p } as CSSProperties}>
              <span className="b1-10-card-top">
                <span className="b1-10-word">{word}</span>
                <span key={`${mode}-${word}`} className="b1-10-prob">
                  {p.toFixed(3)}
                </span>
              </span>
              <span className="b1-10-bar" aria-hidden="true">
                <span className="b1-10-bar-fill" />
              </span>
              {isTop && (
                <span key={`${mode}-top`} className="b1-10-ribbon">
                  top
                </span>
              )}
            </li>
          );
        })}
      </ol>

      <div className="b1-10-check">
        <p className="b1-10-prompt">
          Tap the side you need: <span className="b1-10-blank">___</span> the cat sat on the mat.
        </p>
        <div className="b1-10-tabs">
          <button
            type="button"
            className="b1-10-tab"
            aria-pressed={checkPick === "left"}
            onClick={() => pressTab("left")}
          >
            Left
          </button>
          <button
            type="button"
            className="b1-10-tab"
            aria-pressed={checkPick === "right"}
            onClick={() => pressTab("right")}
          >
            Right
            {solved && (
              <span className="b1-10-tab-stamp" aria-hidden="true">
                <svg viewBox="0 0 44 44" focusable="false">
                  <RoughPaths paths={STAMP_CIRCLE} />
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
          </button>
        </div>
        <div
          className="b1-10-feedback"
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          {checkPick !== null && (
            <p key={announceKey} className={`b1-10-live-msg${solved ? " is-good" : " is-nudge"}`}>
              {solved ? (
                <>
                  <span>{CORRECT}</span>{" "}
                  <span className="b1-10-reveal">{REVEAL}</span>
                </>
              ) : (
                <>
                  <svg className="b1-10-nudge-arrow" viewBox="0 0 36 22" aria-hidden="true" focusable="false">
                    <RoughPaths paths={NUDGE_ARROW} />
                  </svg>
                  <span>{NUDGE_LEFT}</span>
                </>
              )}
            </p>
          )}
        </div>
      </div>

      <p className="b1-10-copy">
        GPT-2 only looks left. BERT reads the whole sentence at once, so a blank can see the words on{" "}
        <span className="b1-10-swoosh">
          both sides
          <svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <RoughPaths paths={SWOOSH} />
          </svg>
        </span>
        . Light one side of the desk and the guesses wobble. Light both and the missing word settles
        into place.
      </p>

      <div className="b1-code-wrap">
        <CodeBlock label="fill_blank.py" code={FILL_BLANK_CODE} output={FILL_BLANK_OUT} />
      </div>
    </section>
  );
}
