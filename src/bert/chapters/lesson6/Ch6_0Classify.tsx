import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Toggle } from "../../../components/Toggle";
import { roughLine, roughRect } from "../../../lib/rough";
import { fmt } from "../../data";
import {
  CLASSIFY_OUT,
  CLASSIFY_PY,
  CLASS_NAMES_60,
  PROBS_60,
  RoughPaths,
  leadOf,
  scallopPath,
  trainable60,
  type Card60,
} from "./parts";
import "./lesson.css";

type Pick60 = "1538" | "2304" | "2307" | null;

const CARDS_60: readonly { id: Card60; header: string; sentence: string }[] = [
  { id: "A", header: "A · the mat was warm", sentence: "the mat was warm" },
  { id: "B", header: "B · the film was dull", sentence: "the film was dull" },
];

const OPTIONS_60 = [
  { id: "1538", label: "1,538" },
  { id: "2304", label: "2,304" },
  { id: "2307", label: "2,307" },
] as const;

const NUDGES_60: Record<"1538" | "2304", string> = {
  "1538": "1,538 is the 2-class head (768 × 2 + 2). Three classes need another column plus its bias.",
  "2304": "That's 768 × 3 — the weights alone. Don't forget the 3 bias numbers.",
};

const CORRECT_60 =
  "Yes — 768 × 3 + 3 = 2,307. A 2-class head was 1,538; a 3-class head adds 769 numbers.";
const REVEAL_60 =
  "K classes need 768 × K + K: 2 classes → 1,538; 3 classes → 2,307. In full fine-tuning all 109,483,778 numbers train; freezing the backbone leaves only the head.";

const WAX_PATH = scallopPath(50, 50, 46, 42, 16);

export default function Ch6_0Classify() {
  const [full, setFull] = useState(true);
  const [step, setStep] = useState<0 | 1 | 2>(2);
  const [pick, setPick] = useState<Pick60>(null);

  const mode = full ? "full" : "frozen";
  const trainable = fmt(trainable60(full));

  const benchPaths = useMemo(
    () => ({
      slab: roughRect(3, 3, 602, 38, {
        seed: "b6-bench-slab",
        stroke: "#23201C",
        strokeWidth: 1.7,
        roughness: 1.25,
      }),
      rail: roughLine(20, 44, 588, 44, {
        seed: "b6-bench-rail",
        stroke: "#6E675E",
        strokeWidth: 1.1,
        roughness: 1.1,
      }),
      stamp: [
        ...roughRect(4, 4, 192, 58, {
          seed: "b6-stamp-outer",
          stroke: "#A43B27",
          strokeWidth: 2.6,
          roughness: 1.7,
        }),
        ...roughRect(10, 10, 180, 46, {
          seed: "b6-stamp-inner",
          stroke: "#A43B27",
          strokeWidth: 1.3,
          roughness: 1.5,
        }),
      ],
    }),
    []
  );

  const pickCorrect = pick === "2307";
  const feedback =
    pick === null ? null : pick === "2307" ? CORRECT_60 : NUDGES_60[pick];
  const statusText =
    pick === null
      ? ""
      : pick === "2307"
        ? `${CORRECT_60} ${REVEAL_60}`
        : NUDGES_60[pick];

  return (
    <div className="b6-ch0">
      <p className="b6-sr" role="status" aria-live="polite" aria-atomic="true">
        {statusText}
      </p>

      <div className="b6-ch0-scene">
        <div className="b6-ch0-cards">
          {CARDS_60.map((card) => {
            const pair = PROBS_60[card.id][mode][step];
            const lead = leadOf(pair);
            return (
              <article key={card.id} className="b6-ch0-card">
                <span className="b6-ch0-clip" aria-hidden="true" />
                <h3 className="b6-ch0-card-head">{card.header}</h3>
                <p className="b6-ch0-card-sentence">{card.sentence}</p>
                <div className="b6-ch0-seals">
                  {CLASS_NAMES_60.map((name, i) => {
                    const p = pair[i];
                    const isLead = i === lead;
                    return (
                      <div key={name} className={`b6-ch0-seal${isLead ? " is-lead" : ""}`}>
                        <svg className="b6-ch0-wax" viewBox="0 0 100 100" aria-hidden="true" focusable="false">
                          <path
                            d={WAX_PATH}
                            fill={i === 0 ? "#F2DC9A" : "#EBC0B4"}
                            stroke="#23201C"
                            strokeWidth="2.4"
                          />
                          <circle cx="50" cy="50" r="35" fill="none" stroke="#23201C" strokeWidth="1.3" opacity="0.5" />
                          {isLead && (
                            <>
                              <circle cx="50" cy="50" r="43.5" fill="none" stroke="#23201C" strokeWidth="2.4" />
                              <circle cx="50" cy="50" r="40" fill="none" stroke="#23201C" strokeWidth="1.6" />
                            </>
                          )}
                        </svg>
                        <span className="b6-ch0-seal-name">{name}</span>
                        <span
                          key={`val-${card.id}-${mode}-${step}-${i}`}
                          className="b6-ch0-seal-val"
                        >
                          {p.toFixed(3)}
                        </span>
                        <span className="b6-ch0-seal-bar" aria-hidden="true">
                          <span
                            className="b6-ch0-seal-fill"
                            style={{ width: `${p * 100}%` }}
                          />
                        </span>
                        {isLead && (
                          <span
                            key={`tag-${card.id}-${mode}-${step}-${i}`}
                            className="b6-ch0-lead-tag"
                          >
                            <svg viewBox="0 0 34 18" aria-hidden="true" focusable="false">
                              <path
                                d="M3 3 C 10 3, 18 6, 29 12 M21 12 L30 13 L27 5"
                                fill="none"
                                stroke="#2F5D8C"
                                strokeWidth="2"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                              />
                            </svg>
                            <span>→ {name}</span>
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              </article>
            );
          })}
        </div>
        <p className="b6-ch0-margin">class order: positive, negative</p>

        <div className="b6-ch0-bench">
          <div className="b6-ch0-bench-slab" aria-hidden="true">
            <svg viewBox="0 0 608 48" preserveAspectRatio="none" focusable="false">
              <RoughPaths paths={benchPaths.slab} />
              <RoughPaths paths={benchPaths.rail} />
            </svg>
          </div>

          <div className="b6-ch0-chutes">
            <div className="b6-ch0-chute">
              <svg
                className="b6-ch0-trough"
                viewBox="0 0 170 82"
                aria-hidden="true"
                focusable="false"
              >
                <polygon
                  points="4,4 166,4 148,78 36,78"
                  fill="#E9CB84"
                  stroke="#23201C"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
                <path d="M4 4 L36 78 M166 4 L148 78" fill="none" stroke="#8C6A22" strokeWidth="1.2" opacity="0.55" />
                <path d="M22 18 H150" fill="none" stroke="#6E675E" strokeWidth="1" strokeDasharray="4 5" opacity="0.55" />
                <circle cx="42" cy="14" r="2.2" fill="#8C6A22" />
                <circle cx="128" cy="14" r="2.2" fill="#8C6A22" />
              </svg>
              <div className="b6-ch0-tray">
                <span className="b6-ch0-tray-label">positive</span>
                <svg className="b6-ch0-tray-arrow" viewBox="0 0 46 10" aria-hidden="true" focusable="false">
                  <path
                    d="M43 5 H7 M15 1.5 L5.5 5 L15 8.5"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
            </div>

            <div className="b6-ch0-divider" aria-hidden="true" />

            <div className="b6-ch0-chute">
              <svg
                className="b6-ch0-trough b6-ch0-trough-r"
                viewBox="0 0 170 82"
                aria-hidden="true"
                focusable="false"
              >
                <polygon
                  points="4,4 166,4 148,78 36,78"
                  fill="#E9CB84"
                  stroke="#23201C"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
                <path d="M4 4 L36 78 M166 4 L148 78" fill="none" stroke="#8C6A22" strokeWidth="1.2" opacity="0.55" />
                <path d="M22 18 H150" fill="none" stroke="#6E675E" strokeWidth="1" strokeDasharray="4 5" opacity="0.55" />
                <circle cx="42" cy="14" r="2.2" fill="#8C6A22" />
                <circle cx="128" cy="14" r="2.2" fill="#8C6A22" />
              </svg>
              <div className="b6-ch0-tray">
                <span className="b6-ch0-tray-label">negative</span>
                <svg
                  className="b6-ch0-tray-arrow b6-ch0-tray-arrow-r"
                  viewBox="0 0 46 10"
                  aria-hidden="true"
                  focusable="false"
                >
                  <path
                    d="M43 5 H7 M15 1.5 L5.5 5 L15 8.5"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
            </div>
          </div>

          <div className="b6-ch0-front">
            <p className="b6-ch0-formula">
              [CLS] → pooler tanh → Wc, bc (768 × 2 + 2 = 1,538)
            </p>
            <div className="b6-ch0-front-notes">
              <span className="b6-ch0-tiny-note">Tiny 2-class head: 130</span>
              <span className="b6-ch0-pencil-calc">
                <span className="b6-ch0-pencil-group">
                  <span className="b6-ch0-pencil-tag">Wc</span>
                  <svg viewBox="0 0 86 7" aria-hidden="true" focusable="false">
                    <path
                      d="M2 5.5 Q 43 0.5 84 5.5"
                      fill="none"
                      stroke="#6E675E"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                    />
                  </svg>
                  <span>768 × 2</span>
                </span>
                <span className="b6-ch0-pencil-group b6-ch0-pencil-bc">
                  <span className="b6-ch0-pencil-tag">bc</span>
                  <span>+ 2</span>
                </span>
                <span>= 1,538</span>
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="b6-ch0-controls">
        <div className="b6-ch0-toggle">
          <Toggle
            id="b6-backbone"
            label="Backbone"
            checked={full}
            onChange={setFull}
            offText="Freeze backbone"
            onText="Full fine-tune"
          />
        </div>

        <div className="b6-ch0-steps" role="group" aria-label="Training step">
          {([0, 1, 2] as const).map((s) => (
            <button
              key={s}
              type="button"
              className={`b6-ch0-step${step === s ? " is-on" : ""}`}
              aria-pressed={step === s}
              onClick={() => setStep(s)}
            >
              Step {s}
            </button>
          ))}
        </div>

        <div className="b6-ch0-stamp" key={full ? "full" : "frozen"}>
          <svg
            className="b6-ch0-stamp-outline"
            viewBox="0 0 200 66"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <RoughPaths paths={benchPaths.stamp} />
          </svg>
          <span className="b6-ch0-stamp-label">trainable</span>
          <span className="b6-ch0-stamp-num">{trainable}</span>
        </div>
      </div>

      <div className="b6-ch0-check">
        <p className="b6-ch0-prompt">
          BERT-base gets a 3-class task head. How many numbers are in that head alone?
        </p>
        <div className="b6-ch0-plates" role="group" aria-label="Numbers in a 3-class head">
          {OPTIONS_60.map((o) => (
            <button
              key={o.id}
              type="button"
              className={`b6-ch0-plate-btn${pick === o.id ? " is-on" : ""}`}
              aria-pressed={pick === o.id}
              aria-label={o.label}
              onClick={() => setPick(o.id)}
            >
              <span>{o.label}</span>
              {o.id === "2307" && pick === "2307" && (
                <svg className="b6-ch0-tick" viewBox="0 0 34 34" aria-hidden="true" focusable="false">
                  <path
                    d="M17 3 C 26 2.6, 31 8, 31 17 C 31 26, 25 31, 16 31 C 8 31, 3 25, 3 16 C 3 8, 8 3, 17 3 Z"
                    fill="#BFE3C6"
                    stroke="#23201C"
                    strokeWidth="1.8"
                  />
                  <path
                    d="M10 18 L15 23 L25 11"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="2.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              )}
            </button>
          ))}
        </div>

        {feedback !== null && (
          <div className={`b6-ch0-feedback${pickCorrect ? " is-good" : " is-nudge"}`}>
            {!pickCorrect && (
              <svg className="b6-nudge-arrow" viewBox="0 0 26 16" aria-hidden="true" focusable="false">
                <path
                  d="M2 12 C 8 3, 15 4, 22 8 M17 3 L23 8 L16 11"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
            <p>{feedback}</p>
          </div>
        )}
        {pickCorrect && (
          <p className="b6-ch0-reveal">
            K classes need 768 × K + K: 2 classes → 1,538; 3 classes → 2,307. In full
            fine-tuning all 109,483,778 numbers train; freezing the backbone leaves only the head.
          </p>
        )}
      </div>

      <p className="b6-body">
        Fine-tuning swaps the pretraining heads for one small task head. Take the pooled{" "}
        <code className="b6-inline">[CLS]</code> row — a 768-number summary of the whole review — and
        pass it through a 768 × 2 matrix plus a bias. That head holds just 1,538 numbers. Then train
        everything: 109,483,778 weights. Freeze the backbone and only the 1,538 head moves — slower
        to adapt, much cheaper.
      </p>

      <p className="b6-code-note">
        Point at <code className="b6-inline">cls = x[:, 0]</code> — only the{" "}
        <code className="b6-inline">[CLS]</code> slot at index 0 feeds the pooler and task head; the
        pooler applies <code className="b6-inline">tanh(cls @ Wp + bp)</code> before{" "}
        <code className="b6-inline">Wc, bc</code>. And <code className="b6-inline">C * K + K</code> —
        one weight column plus one bias per class: 2 classes → 1,538, 3 classes → 2,307, Tiny
        2-class → 130. The snippet uses random weights, so{" "}
        <code className="b6-inline">logits [[-1.27, 2.48], [2.24, -0.11]]</code> is a shape demo and
        is not the UI verdicts (those are the pinned table above).
      </p>
      <CodeBlock
        code={CLASSIFY_PY}
        label="classify.py"
        className="b6-code"
        highlightLines={[8, 13]}
        output={CLASSIFY_OUT}
      />
    </div>
  );
}
