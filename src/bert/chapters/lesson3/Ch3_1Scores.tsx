import { useState } from "react";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { Sketch, Swoosh } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { roughLine, roughRect } from "../../../lib/rough";
import { softmax } from "../../data";
import { RAW_SCORES, SCORE_TOKENS, SCORES_CODE, SCORES_OUT, goalTop } from "./parts";
import "./lesson.css";

function weightsFor(row: number, divider: number, causal: boolean): number[] {
  return softmax(RAW_SCORES[row].map((v, c) => (causal && c > row ? -1e9 : v / divider)));
}

function passSentence(top: number): string {
  return `Split — ${top.toFixed(3)} is under 0.25. A wider divider flattens the row: 0.341 → ${top.toFixed(
    3
  )}.`;
}

const STAND_PATHS = [
  ...roughRect(44, 4, 312, 11, {
    seed: "b3-scores-stand-rail",
    stroke: "#7C5A32",
    strokeWidth: 1.8,
    fill: "#D2AD7B",
    roughness: 1.2,
  }),
  ...roughLine(78, 15, 62, 30, {
    seed: "b3-scores-stand-leg-l",
    stroke: "#7C5A32",
    strokeWidth: 2.6,
    roughness: 1.2,
  }),
  ...roughLine(322, 15, 340, 30, {
    seed: "b3-scores-stand-leg-r",
    stroke: "#7C5A32",
    strokeWidth: 2.6,
    roughness: 1.2,
  }),
];

const ARROW = "M2 12 C 11 3, 24 3, 36 8 M29 3 L37 8 L29 13";

export default function Ch3_1Scores() {
  const [row, setRow] = useState(0);
  const [divider, setDivider] = useState(1);
  const [causal, setCausal] = useState(false);

  const [goalDivider, setGoalDivider] = useState(1);
  const [passed, setPassed] = useState(false);
  const [announce, setAnnounce] = useState("");

  const roundDivider = (v: number) => Math.min(3, Math.max(0.5, Math.round(v * 10) / 10));

  const setSceneDivider = (v: number) => setDivider(roundDivider(v));

  const applyGoalDivider = (v: number) => {
    const next = roundDivider(v);
    const nextTop = goalTop(next);
    if (!passed && nextTop < 0.25) {
      setPassed(true);
      setAnnounce(passSentence(nextTop));
    }
    setGoalDivider(next);
  };

  const matrix = RAW_SCORES.map((_, r) => weightsFor(r, divider, causal));
  const activeWeights = matrix[row];
  const top = Math.max(...activeWeights);
  const rowSum = activeWeights.reduce((a, b) => a + b, 0);
  const rawValues = RAW_SCORES[row].map((v) => v / divider);
  const rawText = rawValues
    .map((v) => (Number.isInteger(divider) ? v.toFixed(1) : v.toFixed(2)))
    .join(", ");
  const gridLabel = `Attention weights for row ${row}, ${SCORE_TOKENS[row]}, ${
    causal ? "causal" : "full"
  } grid, divider ${divider.toFixed(1)}: ${activeWeights
    .map((w, c) => (causal && c > row ? "hidden" : w.toFixed(3)))
    .join(", ")}; row sum ${rowSum.toFixed(3)}`;
  const sceneValueText = `divider ${divider.toFixed(1)}, top weight ${top.toFixed(3)}`;

  const goalWeights = weightsFor(0, goalDivider, false);
  const goalTopValue = goalTop(goalDivider);
  const goalBelow = goalTopValue < 0.25;
  const goalValueText = `divider ${goalDivider.toFixed(1)}, top weight ${goalTopValue.toFixed(3)}`;
  const notYet = `Not yet — ${goalTopValue.toFixed(3)} at ${goalDivider.toFixed(
    1
  )} is still above 0.25. Nudge the divider a little higher.`;
  const goalFeedback = goalBelow ? passSentence(goalTopValue) : notYet;

  return (
    <section className={`b3-scores${causal ? " is-causal" : ""}`} aria-label="Scores and softmax">
      <p className="b3-copy b3-scores-copy">
        Attention scores are dot products: each query meets every key, scaled by 1/√d. Softmax turns
        one row of six scores into six weights that sum to 1. With no future to hide, all 36 cells of
        the 6 × 6 grid stay live — the{" "}
        <Swoosh seed="b3-scores-copy-swoosh" color="#2F5D8C">
          full square
        </Swoosh>
        . A bigger divider flattens the row; a smaller one sharpens it.
      </p>

      <div className="b3-scores-stage">
        <div className="b3-scores-cardwrap">
          <div className="b3-scores-card">
            {causal && <span className="b3-scores-livetag">21 live</span>}
            <div className="b3-scores-gridarea">
              <div className="b3-scores-colheads" aria-hidden="true">
                {SCORE_TOKENS.map((token, i) => (
                  <span key={`${token}-${i}`} className="b3-scores-colhead">
                    <span className="b3-scores-colnum">{i}</span>
                    <span className="b3-scores-coltok">{token}</span>
                  </span>
                ))}
              </div>

              <div className="b3-scores-rowbtns" role="group" aria-label="Choose the query row">
                {SCORE_TOKENS.map((token, i) => (
                  <button
                    key={`${token}-${i}`}
                    type="button"
                    className={`b3-scores-rowbtn b3-scores-rowbtn-${i}${row === i ? " is-active" : ""}`}
                    aria-pressed={row === i}
                    onClick={() => setRow(i)}
                  >
                    <span className="b3-scores-rownum">{i}</span>
                    <span>{token}</span>
                  </button>
                ))}
              </div>

              <div className="b3-scores-grid" role="img" aria-label={gridLabel}>
                <div className="b3-scores-gridcells">
                  {RAW_SCORES.map((_, r) =>
                    SCORE_TOKENS.map((token, c) => {
                      const hidden = causal && c > r;
                      const w = matrix[r][c];
                      const ticks = hidden ? 0 : Math.min(4, Math.round(w * 8));
                      return (
                        <div
                          key={`${r}-${c}`}
                          className={`b3-scores-cell${r === row ? " is-row" : ""}${
                            hidden ? " is-hidden" : ""
                          }`}
                          style={{
                            backgroundColor: hidden ? undefined : `rgba(47, 93, 140, ${0.04 + 0.42 * w})`,
                          }}
                        >
                          <span className="b3-scores-cellval">{hidden ? "·" : w.toFixed(3)}</span>
                          {!hidden &&
                            Array.from({ length: ticks }, (_, t) => (
                              <span key={t} className={`b3-scores-tick b3-scores-tick-${t + 1}`} aria-hidden="true" />
                            ))}
                          <span className="b3-scores-sr">{hidden ? `${token} hidden` : `${token} ${w.toFixed(3)}`}</span>
                        </div>
                      );
                    })
                  )}
                </div>

                <div className="b3-scores-mini" aria-hidden="true">
                  {RAW_SCORES.map((_, r) =>
                    SCORE_TOKENS.map((__, c) => {
                      const hidden = causal && c > r;
                      const w = matrix[r][c];
                      const ticks = hidden ? 0 : Math.min(4, Math.round(w * 8));
                      return (
                        <span
                          key={`${r}-${c}`}
                          className={`b3-scores-minicell${hidden ? " is-hidden" : ""}`}
                          style={{
                            backgroundColor: hidden ? undefined : `rgba(47, 93, 140, ${0.04 + 0.42 * w})`,
                          }}
                        >
                          {!hidden &&
                            Array.from({ length: ticks }, (_, t) => (
                              <span key={t} className={`b3-scores-tick b3-scores-tick-${t + 1}`} />
                            ))}
                        </span>
                      );
                    })
                  )}
                </div>

                <ul className="b3-scores-cellchips" aria-hidden="true">
                  {SCORE_TOKENS.map((token, c) => {
                    const hidden = causal && c > row;
                    const w = matrix[row][c];
                    return (
                      <li key={`${token}-${c}`} className={`b3-scores-cellchip${hidden ? " is-hidden" : ""}`}>
                        <span className="b3-scores-chip-token">{token}</span>
                        <span className="b3-scores-chip-val">{hidden ? "· hidden" : w.toFixed(3)}</span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            </div>
          </div>
          <svg className="b3-scores-stand" viewBox="0 0 400 34" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <Sketch paths={STAND_PATHS} />
          </svg>
        </div>

        <div className="b3-scores-controls">
          <div className="b3-scores-sliderwrap">
            <Slider
              id="b3-scores-divider"
              label="Score divider"
              min={0.5}
              max={3}
              step={0.1}
              value={divider}
              onChange={setSceneDivider}
              minLabel="0.5"
              maxLabel="3.0"
              valueText={sceneValueText}
            />
          </div>

          <div className="b3-scores-raw">
            <span className="b3-scores-rawlabel">scores ÷ d</span>
            <code>{`scores ÷ ${divider.toFixed(1)}: ${rawText}`}</code>
          </div>

          <div className="b3-scores-togglewrap">
            <Toggle
              id="b3-scores-grid"
              label="Grid"
              checked={causal}
              onChange={setCausal}
              offText="Full grid"
              onText="Causal"
            />
          </div>

          <p className="b3-scores-readout">{`row ${row} top weight ${top.toFixed(3)}`}</p>

          <div className="b3-scores-notes">
            <MarginNote tone="pencil">rows sum to 1</MarginNote>
            <span className="b3-scores-legend">weight (3dp)</span>
            <span className="b3-scores-rowsum">{`row sum ${rowSum.toFixed(3)}`}</span>
          </div>

          <div className="b3-scores-marginwrap">
            <MarginNote tone="blue">÷ √d keeps dot products calm</MarginNote>
            <svg className="b3-scores-marginarrow" viewBox="0 0 40 16" aria-hidden="true" focusable="false">
              <path d={ARROW} fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
        </div>
      </div>

      <div className="b3-code-wrap">
        <CodeBlock label="scores.py" code={SCORES_CODE} output={SCORES_OUT} />
      </div>

      <div className="b3-scores-goal">
        <p className="b3-scores-goallabel">goal slip · row 0 · [CLS] · full grid</p>
        <div className="b3-scores-goalweights">
          {goalWeights.map((w, i) => (
            <span key={`${SCORE_TOKENS[i]}-${i}`} className="b3-scores-goalweight">
              <span className="b3-scores-gw-token">{SCORE_TOKENS[i]}</span>
              <span className="b3-scores-gw-val">{w.toFixed(3)}</span>
            </span>
          ))}
        </div>
        <p className="b3-scores-goaltop">
          top weight{" "}
          <strong className={`b3-scores-goaltopval${goalBelow ? " is-below" : ""}`}>
            {goalTopValue.toFixed(3)}
          </strong>
          {passed && (
            <span className="b3-scores-stamp">
              <svg viewBox="0 0 26 26" aria-hidden="true" focusable="false">
                <path d="M4 14 L10 20 L22 5" fill="none" stroke="#2F7A55" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              stamped
            </span>
          )}
        </p>
        <p className="b3-scores-goalprompt">Slide Score divider until row 0's top weight drops below 0.25.</p>
        <div className="b3-scores-goalcontrol">
          <div className="b3-scores-goalsliderwrap">
            <Slider
              id="b3-goal-divider"
              label="Score divider"
              min={0.5}
              max={3}
              step={0.1}
              value={goalDivider}
              onChange={applyGoalDivider}
              minLabel="0.5"
              maxLabel="3.0"
              valueText={goalValueText}
            />
          </div>
          <div className="b3-scores-steppers">
            <button
              type="button"
              className="b3-scores-stepper"
              aria-label="decrease divider by 0.1"
              disabled={goalDivider <= 0.5 + 1e-9}
              onClick={() => applyGoalDivider(goalDivider - 0.1)}
            >
              −
            </button>
            <button
              type="button"
              className="b3-scores-stepper"
              aria-label="increase divider by 0.1"
              disabled={goalDivider >= 3 - 1e-9}
              onClick={() => applyGoalDivider(goalDivider + 0.1)}
            >
              +
            </button>
          </div>
        </div>
        <p className={`b3-scores-goalfeedback${goalBelow ? " is-good" : ""}`}>{goalFeedback}</p>
        <div className="b3-scores-sr" role="status" aria-live="polite" aria-atomic="true">
          {announce}
        </div>
        {passed && (
          <p className="b3-scores-reveal">
            Dividing scores by 2.1 before softmax drops the top weight from 0.341 to 0.247 — under
            0.25.
          </p>
        )}
      </div>
    </section>
  );
}
