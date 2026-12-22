import { useEffect, useState, type CSSProperties } from "react";
import tinyRun from "../../lab/tinyRun.json";
import { fmt } from "../../data";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { Slider } from "../../../components/Slider";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughEllipse, roughArrow } from "../../../lib/rough";
import {
  buildCurve,
  checkpointFor,
  nearestLoss,
  fmtLoss,
  fmtProb,
  type TinyRun,
} from "./parts";
import "./lesson.css";

const RUN: TinyRun = tinyRun;
const LOSS_STEPS = RUN.loss_steps;
const FIRST_STEP = LOSS_STEPS[0][0];
const TOTAL_STEPS = LOSS_STEPS[LOSS_STEPS.length - 1][0];
const Y_MAX = Math.ceil(Math.max(...LOSS_STEPS.map((p) => p[1])));
const FIRST_CP = RUN.checkpoints[0];
const LAST_CP = RUN.checkpoints[RUN.checkpoints.length - 1];

const CHART_W = 280;
const CHART_H = 200;
const X0 = 34;
const X1 = 268;
const Y0 = 14;
const Y1 = 168;

const CURVE_POINTS = buildCurve(LOSS_STEPS, X0, X1, Y0, Y1, Y_MAX);

function stepX(step: number): number {
  return X0 + ((step - FIRST_STEP) / (TOTAL_STEPS - FIRST_STEP)) * (X1 - X0);
}

function lossY(loss: number): number {
  return Y0 + ((Y_MAX - loss) / Y_MAX) * (Y1 - Y0);
}

const CP_RINGS = RUN.checkpoints.map((cp, i) => ({
  cp,
  i,
  paths: roughEllipse(stepX(cp.step), lossY(cp.loss), 9, 9, {
    seed: `b5-train-ring-${i}`,
    stroke: "#6E675E",
    strokeWidth: 1.2,
    roughness: 1.5,
  }),
}));

const PLAY_RING = roughEllipse(7, 7, 16, 16, {
  seed: "b5-train-playhead",
  stroke: "#C8462F",
  strokeWidth: 1.6,
  roughness: 1.5,
});

const BAR_RING = roughEllipse(50, 14, 96, 22, {
  seed: "b5-train-circle",
  stroke: "#C8462F",
  strokeWidth: 1.6,
  roughness: 1.8,
});

const TICK_STAMP = roughEllipse(28, 28, 46, 46, {
  seed: "b5-train-tick",
  stroke: "#275A3A",
  strokeWidth: 2.4,
  fill: "#BFE3C6",
});

const HIST_ARROW = roughArrow(24, 4, 4, 15, {
  seed: "b5-train-hist-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.5,
});

const PROSE =
  "Press play on the real run. The loss starts at 5.559, falls steeply, and settles at 0.089 by step 1,500. Early on, the blank the cat sat on the [MASK] gets filled with fence; from step 150 onward it answers mat at every checkpoint. The final odds give mat 0.998. Scrub the steps and read the exercise book.";

const PROVENANCE =
  "lab recipe (not the paper's): AdamW · peak 3e-3 · 30-step warmup · cosine to 10% · batch 16 · clip 1.0 · MLM-only";

const TRAIN_CODE = `import numpy as np

x = np.array([101, 1996, 4937, 2938, 2006, 1996, 103, 102])       # [CLS] the cat sat on the [MASK] [SEP]
y = np.array([-100, -100, -100, -100, -100, -100, 13523, -100])   # real word only at the blank
print("x", x.tolist())
print("y", y.tolist())
print("loss positions", np.flatnonzero(y != -100).tolist())`;

const TRAIN_OUT = `x [101, 1996, 4937, 2938, 2006, 1996, 103, 102]
y [-100, -100, -100, -100, -100, -100, 13523, -100]
loss positions [6]`;

const BATCH_X = [101, 1996, 4937, 2938, 2006, 1996, 103, 102];
const BATCH_Y = [-100, -100, -100, -100, -100, -100, 13523, -100];
const CHIPS = ["[MASK]", "[PAD]", "mat", "-100"] as const;
type Chip = (typeof CHIPS)[number];

const CHIP_FEEDBACK: Record<Chip, string> = {
  mat: "Yes — slot 6 is the masked slot; its label stays mat (id 13,523), so only that slot pays.",
  "[MASK]": "[MASK] is the input at slot 6. The label is the original word it hides.",
  "[PAD]": "There is no pad in this 8-slot batch; pads would be ignored with label -100 anyway.",
  "-100":
    "-100 is the ignore label. It sits on the 7 slots that don't pay — look for the single non-ignored label at slot 6.",
};

const CHIP_REVEAL =
  "Slot 6 pays: input [MASK] (id 103), label mat (id 13,523). Everything else is -100, ignored by the loss.";

type RoughPath = ReturnType<typeof roughEllipse>[number];

function RoughPaths({ paths }: { paths: RoughPath[] }) {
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

function TickMark({ className }: { className: string }) {
  return (
    <svg className={className} viewBox="0 0 18 14" aria-hidden="true" focusable="false">
      <path
        d="M2 7.5 L6.8 12 L16 2.2"
        fill="none"
        stroke="#C8462F"
        strokeWidth="2.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export default function Ch5_3Train() {
  const [step, setStep] = useState(TOTAL_STEPS);
  const [playing, setPlaying] = useState(false);
  const [checkPick, setCheckPick] = useState<Chip | null>(null);
  const [status, setStatus] = useState("");
  const reduced = usePrefersReducedMotion();

  const pt = nearestLoss(LOSS_STEPS, step);
  const loss = pt[1];
  const activeCp = checkpointFor(RUN.checkpoints, step);
  const activeLoss = activeCp.step === LAST_CP.step ? RUN.final_loss : activeCp.loss;

  useEffect(() => {
    if (!playing || reduced) return;
    const id = window.setInterval(() => {
      setStep((s) => Math.min(TOTAL_STEPS, s + 10));
    }, 120);
    return () => window.clearInterval(id);
  }, [playing, reduced]);

  useEffect(() => {
    if (playing && step >= TOTAL_STEPS) setPlaying(false);
  }, [playing, step]);

  useEffect(() => {
    if (reduced && playing) setPlaying(false);
  }, [reduced, playing]);

  const togglePlay = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (step >= TOTAL_STEPS) setStep(0);
    setPlaying(true);
  };

  const pickCheckpoint = (cpStep: number) => {
    setStep(cpStep);
    setPlaying(false);
  };

  const px = stepX(pt[0]);
  const py = lossY(pt[1]);
  const tagLeft = px > 176;
  const tagBelow = py < 60;

  const yTicks: number[] = [];
  for (let v = 0; v <= Y_MAX; v += 2) yTicks.push(v);
  const xMidStep = Math.round(TOTAL_STEPS / 2);
  const xMid = stepX(xMidStep);

  const chartAria = `Loss curve from step ${fmt(FIRST_STEP)} to step ${fmt(TOTAL_STEPS)}: loss ${fmtLoss(loss)} at step ${fmt(step)}, checkpoint ${fmt(activeCp.step)}.`;

  const missNote = `step ${fmt(FIRST_CP.step)}: missed (${FIRST_CP.fill.prediction} ≠ ${FIRST_CP.fill.target})`;

  const onCheck = (chip: Chip) => {
    setCheckPick(chip);
    setStatus(`${CHIP_FEEDBACK[chip]} ${CHIP_REVEAL}`);
  };

  const checkCorrect = checkPick === "mat";

  return (
    <div className="b5-train">
      <p className="b5-sr" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </p>

      <p className="b5-train-prose">{PROSE}</p>

      <div className="b5-train-book">
        <span className="b5-train-label">the real run</span>
        <div className="b5-train-stamp">
          <p className="b5-train-stampline">Tiny BERT · {fmt(RUN.config.params)} numbers</p>
          <p className="b5-train-stampline b5-train-stampmeta">
            {fmt(RUN.config.n_layers)} layers · {fmt(RUN.config.hidden_size)} wide · {fmt(RUN.config.n_heads)}{" "}
            heads · vocab {fmt(RUN.config.vocab_size)}
          </p>
        </div>

        <div className="b5-train-spread">
          <div className="b5-train-page b5-train-page-left">
            <h3 className="b5-train-charttitle">loss · Tiny BERT lab run</h3>

            <div className="b5-train-chartwrap">
              <svg
                className="b5-train-chart"
                viewBox={`0 0 ${CHART_W} ${CHART_H}`}
                role="img"
                aria-label={chartAria}
              >
                <line className="b5-train-axis" x1={X0} y1={Y0} x2={X0} y2={Y1} stroke="#23201C" strokeWidth="1.4" />
                <line className="b5-train-axis" x1={X0} y1={Y1} x2={X1} y2={Y1} stroke="#23201C" strokeWidth="1.4" />

                {yTicks.map((v) => {
                  const y = lossY(v);
                  return (
                    <g key={`y${v}`}>
                      <line x1={X0 - 4} y1={y} x2={X0} y2={y} stroke="#23201C" strokeWidth="1" />
                      <text x={X0 - 6} y={y + 3} textAnchor="end" className="b5-train-axistext">
                        {fmt(v)}
                      </text>
                    </g>
                  );
                })}
                <text
                  x="11"
                  y={(Y0 + Y1) / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 11 ${(Y0 + Y1) / 2})`}
                  className="b5-train-axistext b5-train-axislabel"
                >
                  loss
                </text>

                {[0, xMidStep, TOTAL_STEPS].map((s, i) => {
                  const x = i === 0 ? X0 : i === 1 ? xMid : X1;
                  return (
                    <g key={`x${s}`}>
                      <line x1={x} y1={Y1} x2={x} y2={Y1 + 4} stroke="#23201C" strokeWidth="1" />
                      <text x={x} y={Y1 + 15} textAnchor="middle" className="b5-train-axistext">
                        {fmt(s)}
                      </text>
                    </g>
                  );
                })}
                <text x={X1} y={CHART_H - 4} textAnchor="end" className="b5-train-axistext b5-train-axislabel">
                  step
                </text>

                <polyline
                  className="b5-train-curve-ghost"
                  pathLength={1}
                  points={CURVE_POINTS}
                  transform="translate(0.7 0.8)"
                  fill="none"
                  stroke="#C8462F"
                  strokeWidth="1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  opacity="0.45"
                />
                <polyline
                  className="b5-train-curve"
                  pathLength={1}
                  points={CURVE_POINTS}
                  fill="none"
                  stroke="#C8462F"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />

                {CP_RINGS.map(({ cp, i, paths }) => (
                  <g
                    key={cp.step}
                    className="b5-train-ring"
                    style={{ "--b5-train-i": i } as CSSProperties}
                  >
                    <RoughPaths paths={paths} />
                  </g>
                ))}

                <g
                  className="b5-train-playhead"
                  style={{
                    transform: `translate(${(px - 7).toFixed(2)}px, ${(py - 7).toFixed(2)}px)`,
                  }}
                >
                  <line
                    x1={7}
                    y1={7}
                    x2={7}
                    y2={(7 + (Y1 - py)).toFixed(2)}
                    stroke="#6E675E"
                    strokeWidth="1.2"
                    strokeDasharray="3 3"
                  />
                  <RoughPaths paths={PLAY_RING} />
                  <circle cx="7" cy="7" r="3.3" fill="#C8462F" />
                </g>
              </svg>
              <span
                className={`b5-train-playtag${tagLeft ? " b5-is-left" : ""}${tagBelow ? " b5-is-below" : ""}`}
                style={{ left: `${(px / CHART_W) * 100}%`, top: `${(py / CHART_H) * 100}%` }}
              >
                step {fmt(step)} · loss {fmtLoss(loss)}
              </span>
            </div>

            <p className="b5-train-legend">loss = mean over masked slots</p>

            <div className="b5-train-controls">
              {!reduced && (
                <button type="button" className="b5-train-play doodle-btn" onClick={togglePlay}>
                  {playing ? "Pause" : "Play"}
                </button>
              )}
              <div className="b5-train-stepctl">
                <Slider
                  id="b5-train-step"
                  label="Step"
                  min={0}
                  max={TOTAL_STEPS}
                  step={10}
                  value={step}
                  onChange={(v) => {
                    setStep(Number(v));
                    setPlaying(false);
                  }}
                  minLabel="0"
                  maxLabel={fmt(TOTAL_STEPS)}
                  valueText={`step ${fmt(step)}, loss ${fmtLoss(loss)}`}
                />
              </div>
            </div>
          </div>

          <div className="b5-train-page b5-train-page-right">
            <div className="b5-train-cps">
              {RUN.checkpoints.map((cp) => (
                <button
                  key={cp.step}
                  type="button"
                  className="b5-train-cp"
                  aria-pressed={activeCp.step === cp.step}
                  aria-label={`Step ${fmt(cp.step)}, loss ${fmtLoss(cp.loss)}`}
                  onClick={() => pickCheckpoint(cp.step)}
                >
                  <span className="b5-train-cp-step">Step {fmt(cp.step)}</span>
                  <span className="b5-train-cp-loss">{fmtLoss(cp.loss)}</span>
                </button>
              ))}
            </div>

            <h4 className="b5-train-h">checkpoint</h4>
            <div key={activeCp.step} className="b5-train-cpdetail">
              <p className="b5-train-cpstep">Step {fmt(activeCp.step)}</p>
              <div className="b5-train-kv">
                <span className="b5-train-k">loss</span>
                <span className="b5-train-v b5-train-lossval">{fmtLoss(activeLoss)}</span>
              </div>
              <div className="b5-train-kv">
                <span className="b5-train-k">sample</span>
                <span className="b5-train-v b5-train-sample">{activeCp.sample}</span>
              </div>

              <h5 className="b5-train-h b5-train-h-fill">fill the blank</h5>
              <p className="b5-train-masked">{activeCp.fill.masked}</p>
              <div className="b5-train-fillrow">
                <div className="b5-train-kv">
                  <span className="b5-train-k">prediction</span>
                  <span className="b5-train-v b5-train-pred">
                    {activeCp.fill.prediction}
                    {activeCp.fill.prediction === activeCp.fill.target && (
                      <TickMark className="b5-train-tick" />
                    )}
                  </span>
                </div>
                <div className="b5-train-kv">
                  <span className="b5-train-k">target</span>
                  <span className="b5-train-v">{activeCp.fill.target}</span>
                </div>
              </div>
            </div>

            <h4 className="b5-train-h">prediction history</h4>
            <div className="b5-train-hist">
              {RUN.checkpoints.map((cp) => {
                const ok = cp.fill.prediction === cp.fill.target;
                return (
                  <div key={cp.step} className={`b5-train-histcell${ok ? " b5-is-ok" : " b5-is-miss"}`}>
                    <span className="b5-train-histstep">{fmt(cp.step)}</span>
                    <span className="b5-train-histpred">
                      {cp.fill.prediction}
                      {ok && <TickMark className="b5-train-histtick" />}
                    </span>
                  </div>
                );
              })}
            </div>
            <div className="b5-train-histnote">
              <svg viewBox="0 0 28 20" aria-hidden="true" focusable="false">
                <RoughPaths paths={HIST_ARROW} />
              </svg>
              <MarginNote tone="pencil">{missNote}</MarginNote>
            </div>

            <section className="b5-train-final" aria-label={`final fill test at step ${fmt(LAST_CP.step)}`}>
              <h4 className="b5-train-h">final fill_test · step {fmt(LAST_CP.step)}</h4>
              <div className="b5-train-finalhead">
                <p className="b5-train-masked">{RUN.fill_test.masked}</p>
                <p className="b5-train-finaltarget">
                  <span className="b5-train-k">target</span>{" "}
                  <span className="b5-train-v">{RUN.fill_test.target}</span>
                </p>
              </div>
              <ul className="b5-train-bars">
                {RUN.fill_test.candidates.map((cand, i) => {
                  const p = RUN.fill_test.probs[i];
                  const circled = cand === RUN.fill_test.target;
                  return (
                    <li key={cand} className={`b5-train-bar${circled ? " b5-is-circled" : ""}`}>
                      <span className="b5-train-barlabel">{cand}</span>
                      <span className="b5-train-bartrack" aria-hidden="true">
                        <span className="b5-train-barfill" style={{ width: `${p * 100}%` }} />
                      </span>
                      <span className="b5-train-barnum">{fmtProb(p)}</span>
                      {circled && (
                        <svg
                          className="b5-train-barring"
                          viewBox="0 0 100 28"
                          preserveAspectRatio="none"
                          aria-hidden="true"
                          focusable="false"
                        >
                          <RoughPaths paths={BAR_RING} />
                        </svg>
                      )}
                    </li>
                  );
                })}
              </ul>
            </section>
          </div>
        </div>

        <p className="b5-train-prov">{PROVENANCE}</p>
      </div>

      <section className="b5-train-check" aria-label="Check yourself">
        <p className="b5-train-prompt">
          This 8-slot batch has one counted slot. Tap the chip that labels that slot.
        </p>
        <div className="b5-train-preslip">
          <div
            className="b5-train-batch"
            role="group"
            aria-label={`x = [${BATCH_X.join(", ")}], y = [${BATCH_Y.join(", ")}]`}
          >
            {[0, 4].map((start) => (
              <div key={start} className="b5-train-batchblock">
                <div className="b5-train-batchrow">
                  <span className="b5-train-baxis" aria-hidden="true">
                    x =
                  </span>
                  {BATCH_X.slice(start, start + 4).map((v, j) => (
                    <span
                      key={`x${start + j}`}
                      className={`b5-train-bcell${start + j === 6 ? " b5-is-slot6" : ""}`}
                    >
                      {v}
                    </span>
                  ))}
                </div>
                <div className="b5-train-batchrow">
                  <span className="b5-train-baxis" aria-hidden="true">
                    y =
                  </span>
                  {BATCH_Y.slice(start, start + 4).map((v, j) => (
                    <span
                      key={`y${start + j}`}
                      className={`b5-train-bcell${start + j === 6 ? " b5-is-slot6" : ""}`}
                    >
                      {v}
                    </span>
                  ))}
                </div>
                {start === 4 && (
                  <>
                    <svg
                      className="b5-train-bracket"
                      viewBox="0 0 10 44"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      <path
                        d="M9 1 C4.5 2 3.2 6 3.2 10 L3.2 34 C3.2 38 4.5 42 9 43"
                        fill="none"
                        stroke="#23201C"
                        strokeWidth="1.7"
                        strokeLinecap="round"
                      />
                    </svg>
                    <span className="b5-train-slot6tag" aria-hidden="true">
                      slot 6
                    </span>
                  </>
                )}
              </div>
            ))}
          </div>

          <div className="b5-train-chips">
            {CHIPS.map((chip) => (
              <button key={chip} type="button" className="b5-train-chip" onClick={() => onCheck(chip)}>
                <span className="b5-train-chiplabel">{chip}</span>
                {checkCorrect && chip === "mat" && (
                  <svg className="b5-train-tickstamp" viewBox="0 0 56 56" aria-hidden="true" focusable="false">
                    <Sketch paths={TICK_STAMP} />
                    <path
                      d="M16 29 L24.5 38 L41 17"
                      fill="none"
                      stroke="#275A3A"
                      strokeWidth="3.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                )}
              </button>
            ))}
          </div>
        </div>
        {checkPick !== null && (
          <div className="b5-train-feedbackwrap">
            <p className={`b5-train-feedback ${checkCorrect ? "b5-is-good" : "b5-is-nudge"}`}>
              {CHIP_FEEDBACK[checkPick]}
            </p>
            <p className={`b5-train-reveal ${checkCorrect ? "b5-is-ink" : "b5-is-pencil"}`}>{CHIP_REVEAL}</p>
          </div>
        )}
      </section>

      <CodeBlock code={TRAIN_CODE} label="train_batch.py" output={TRAIN_OUT} className="b5-train-code" />
    </div>
  );
}
