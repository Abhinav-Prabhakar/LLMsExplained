import { Fragment, useEffect, useState } from "react";
import tinyRun from "../../lab/tinyRun.json";
import { PROMPT, fmt } from "../../data";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughRect } from "../../../lib/rough";
import {
  currentCpIndex,
  fmtLoss,
  fmtProb,
  lossTickLabels,
  SLIP_ROWS,
  Tick,
  topIndex,
} from "./parts";
import "./lesson.css";

const lossSteps = tinyRun.loss_steps as [number, number][];
const checkpoints = tinyRun.checkpoints as { step: number; loss: number; sample: string }[];
const next = tinyRun.next_token as { candidates: string[]; probs: number[] };

const maxLoss = Math.max(...lossSteps.map(([, l]) => l));
const firstStep = lossSteps[0][0];
const lastStep = lossSteps[lossSteps.length - 1][0];
const LAST_IDX = lossSteps.length - 1;
const lastCp = checkpoints[checkpoints.length - 1];
const topIdx = topIndex(next.probs);
const yTicks = lossTickLabels(lossSteps);

const PLOT_L = 56;
const PLOT_R = 14;
const PLOT_T = 32;
const PLOT_B = 34;
const PLOT_W = 560 - PLOT_L - PLOT_R;
const PLOT_H = 240 - PLOT_T - PLOT_B;
const BASE_Y = PLOT_T + PLOT_H;

function xFor(step: number): number {
  return PLOT_L + ((step - firstStep) / (lastStep - firstStep || 1)) * PLOT_W;
}

function yFor(loss: number): number {
  return PLOT_T + (1 - loss / (maxLoss || 1)) * PLOT_H;
}

const CURVE_POINTS = lossSteps
  .map(([s, l]) => `${xFor(s).toFixed(1)},${yFor(l).toFixed(1)}`)
  .join(" ");

const FRAME_PATHS = roughRect(3, 3, 554, 234, {
  seed: "gm5-53-curveframe",
  stroke: "#8a6a3a",
  strokeWidth: 2.1,
  roughness: 1.4,
});

const NUDGES: Record<string, string> = {
  x: "x is the input row: 25 bytes. Each slot's target sits one position later, in y.",
  step: "step counts training updates; it is not a row of bytes.",
  loss: "loss is one surprise number; it is not a row of bytes.",
};

const TRAIN_PY = `import numpy as np

text = "the glassblower shaped the"
ids = np.array(list(text.encode()), dtype=int)      # raw-byte lab vocab
x, y = ids[:-1], ids[1:]                            # one-slot shift
print(x.shape, y.shape, len(ids))
print("x", list(text[:-1].encode()[:6]), "y", list(text[1:][:6].encode()))
print("slot 2:", repr(chr(x[2])), "targets", repr(chr(y[2])), "= x[3]", repr(chr(x[3])))
print(bool(np.array_equal(y[:-1], x[1:])))`;

const TRAIN_OUT = `(25,) (25,) 26
x [116, 104, 101, 32, 103, 108] y [104, 101, 32, 103, 108, 97]
slot 2: 'e' targets ' ' = x[3] ' '
True`;

export default function Ch5_3Train() {
  const reduced = usePrefersReducedMotion();
  const [idx, setIdx] = useState(0);
  const [pinned, setPinned] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [checkPick, setCheckPick] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [checkSeq, setCheckSeq] = useState(0);
  const [status, setStatus] = useState(
    `Step ${lossSteps[0][0]}, loss ${fmtLoss(lossSteps[0][1])}. Pinned checkpoint step ${checkpoints[0].step}, loss ${fmtLoss(checkpoints[0].loss)}.`
  );
  const [statusSeq, setStatusSeq] = useState(0);

  const cur = lossSteps[idx];
  const step = cur[0];
  const loss = cur[1];
  const pinnedCp = checkpoints[pinned];
  const currentCp = currentCpIndex(checkpoints, step);

  const announce = (text: string) => {
    setStatus(text);
    setStatusSeq((s) => s + 1);
  };

  useEffect(() => {
    if (reduced) {
      if (playing) setPlaying(false);
      return;
    }
    if (!playing) return;
    const timer = window.setInterval(() => {
      setIdx((prev) => (prev < LAST_IDX ? prev + 1 : prev));
    }, 140);
    return () => window.clearInterval(timer);
  }, [playing, reduced]);

  useEffect(() => {
    if (!playing || idx < LAST_IDX) return;
    setPlaying(false);
    const [s, l] = lossSteps[LAST_IDX];
    announce(`Run finished at step ${s}, loss ${fmtLoss(l)}.`);
  }, [idx, playing]);

  const moveTo = (target: number) => {
    const clamped = Math.max(0, Math.min(LAST_IDX, target));
    setPlaying(false);
    setIdx(clamped);
    const [s, l] = lossSteps[clamped];
    announce(`Step ${s}, loss ${fmtLoss(l)}.`);
  };

  const onScrub = (raw: number) => {
    moveTo(Math.round(raw));
  };

  const togglePlay = () => {
    if (playing) {
      setPlaying(false);
      announce(`Paused at step ${step}, loss ${fmtLoss(loss)}.`);
    } else {
      setPlaying(true);
    }
  };

  const pinPane = (i: number) => {
    const cp = checkpoints[i];
    setPinned(i);
    announce(
      `Pinned checkpoint step ${cp.step}, loss ${fmtLoss(cp.loss)}: ${cp.sample}`
    );
  };

  const pickRow = (label: string) => {
    setCheckPick(label);
    if (label === "y") {
      setSolved(true);
    } else if (!solved) {
      setFeedback(NUDGES[label]);
    }
    setCheckSeq((s) => s + 1);
  };

  const phX = xFor(step);
  const phY = yFor(loss);

  return (
    <div className="gm5-scene gm5-3">
      <p className="gm5-handline">Scrub the run. Pin a sample pane.</p>

      <div className="gm5-3-curvebox">
        <svg
          className="gm5-3-curvesvg"
          viewBox="0 0 560 240"
          preserveAspectRatio="none"
          role="img"
          aria-label={`Loss curve from step ${firstStep} to step ${lastStep}; playhead at step ${step}, loss ${fmtLoss(loss)}`}
        >
          <defs>
            <linearGradient id="gm5-3-backlight" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="rgba(246, 214, 74, 0.16)" />
              <stop offset="0.55" stopColor="rgba(255, 248, 225, 0.58)" />
              <stop offset="1" stopColor="rgba(196, 222, 220, 0.42)" />
            </linearGradient>
          </defs>
          <rect x="8" y="8" width="544" height="224" rx="4" fill="url(#gm5-3-backlight)" />
          <path d="M 22 68 C 160 42 360 58 540 44" className="gm5-3-streak" />
          {FRAME_PATHS.map((path, i) => (
            <path
              key={`frame-${i}`}
              d={path.d}
              fill="none"
              stroke={path.stroke}
              strokeWidth={path.strokeWidth}
              vectorEffect="non-scaling-stroke"
            />
          ))}

          {/* etched axes and ticks */}
          <line x1={PLOT_L} y1={PLOT_T} x2={PLOT_L} y2={BASE_Y} className="gm5-3-axis" />
          <line x1={PLOT_L} y1={BASE_Y} x2={560 - PLOT_R} y2={BASE_Y} className="gm5-3-axis" />
          <line x1={PLOT_L} y1={PLOT_T + PLOT_H / 2} x2={560 - PLOT_R} y2={PLOT_T + PLOT_H / 2} className="gm5-3-gridline gm5-3-grid-mid" />
          <line x1={PLOT_L} y1={PLOT_T} x2={560 - PLOT_R} y2={PLOT_T} className="gm5-3-gridline" />
          <line x1={xFor(firstStep)} y1={BASE_Y} x2={xFor(firstStep)} y2={BASE_Y + 5} className="gm5-3-axistick" />
          <line x1={xFor(lastStep)} y1={BASE_Y} x2={xFor(lastStep)} y2={BASE_Y + 5} className="gm5-3-axistick" />

          {/* all run points */}
          <polyline points={CURVE_POINTS} className="gm5-3-curve" />

          {/* playhead line, dot and rail pointer */}
          <g
            className="gm5-3-phline"
            style={{ transform: `translateX(${phX.toFixed(2)}px)` }}
          >
            <line x1="0" y1={PLOT_T} x2="0" y2={BASE_Y} />
          </g>
          <g
            className="gm5-3-phdot"
            style={{ transform: `translate(${phX.toFixed(2)}px, ${phY.toFixed(2)}px)` }}
          >
            <circle r="4.4" />
          </g>
          <g
            className="gm5-3-railpointer"
            style={{ transform: `translateX(${phX.toFixed(2)}px)` }}
          >
            <path d="M -7 228 L 7 228 L 0 217 Z" />
          </g>
        </svg>

        <div className="gm5-3-playlabel-wrap">
          <span key={idx} className="gm5-3-playlabel">
            loss {fmtLoss(loss)} · step {step}
          </span>
        </div>

        <div className="gm5-3-ytick gm5-3-ytick-max" style={{ top: `${(PLOT_T / 240) * 100}%` }}>
          {yTicks[0]}
        </div>
        <div className="gm5-3-ytick gm5-3-ytick-mid" style={{ top: `${((PLOT_T + PLOT_H / 2) / 240) * 100}%` }}>
          {yTicks[1]}
        </div>
        <div className="gm5-3-ytick gm5-3-ytick-zero" style={{ top: `${(BASE_Y / 240) * 100}%` }}>
          {yTicks[2]}
        </div>
        <div className="gm5-3-xtick gm5-3-xtick-first" style={{ left: `${(xFor(firstStep) / 560) * 100}%` }}>
          {firstStep}
        </div>
        <div className="gm5-3-xtick gm5-3-xtick-last" style={{ left: `${(xFor(lastStep) / 560) * 100}%` }}>
          {lastStep}
        </div>
      </div>

      <div className="gm5-3-controls">
        <div className="gm5-3-scrubber">
          <Slider
            id="gm5-53-idx"
            label="Run progress"
            min={0}
            max={LAST_IDX}
            step={1}
            value={idx}
            onChange={onScrub}
            minLabel={`step ${firstStep}`}
            maxLabel={`step ${lastStep}`}
            valueText={`step ${step}, loss ${fmtLoss(loss)}`}
          />
        </div>
        <div className="gm5-3-buttons">
          <button
            type="button"
            className="doodle-btn gm5-3-ctrlbtn"
            disabled={idx === 0}
            onClick={() => moveTo(idx - 1)}
          >
            Back
          </button>
          <button
            type="button"
            className="doodle-btn gm5-3-ctrlbtn"
            disabled={idx === LAST_IDX}
            onClick={() => moveTo(idx + 1)}
          >
            Step
          </button>
          {!reduced ? (
            <button
              type="button"
              className="doodle-btn gm5-3-ctrlbtn gm5-3-playbtn"
              aria-pressed={playing}
              onClick={togglePlay}
            >
              {playing ? "Pause" : "Play"}
            </button>
          ) : (
            <span className="gm5-3-reducednote">reduced motion: step by hand</span>
          )}
        </div>
      </div>

      <section className="gm5-3-rack" aria-label="Checkpoint sample panes">
        <div className="gm5-3-rackrail" aria-hidden="true" />
        <p className="gm5-3-rackhead">Tiny Gemma · {fmt(tinyRun.config.params)} parameters</p>
        <div className="gm5-3-panes">
          {checkpoints.map((cp, i) => {
            const isPinned = pinned === i;
            const isCurrent = currentCp === i;
            return (
              <button
                key={`${cp.step}-${i}`}
                type="button"
                className={`gm5-3-pane${isPinned ? " gm5-3-is-pinned" : ""}${
                  isCurrent ? " gm5-3-is-current" : ""
                }`}
                aria-pressed={isPinned}
                aria-label={`Pin sample pane at step ${cp.step}, loss ${fmtLoss(cp.loss)}`}
                onClick={() => pinPane(i)}
              >
                <span className="gm5-3-hook" aria-hidden="true" />
                <span className="gm5-3-panehead">
                  <span className="gm5-3-panemeta">
                    <span className="gm5-3-panestep">step {cp.step}</span>
                    <span className="gm5-3-paneloss">loss {fmtLoss(cp.loss)}</span>
                  </span>
                  <span className="gm5-3-panetags">
                    {isPinned && <span className="gm5-3-pintag">pinned</span>}
                    {isCurrent && <span className="gm5-3-curtag">at playhead</span>}
                  </span>
                </span>
                <span className="gm5-3-panesample">{cp.sample}</span>
              </button>
            );
          })}
        </div>
      </section>

      <div className="gm5-3-pinned">
        <p className="gm5-3-pinnedhead">
          pinned · step {pinnedCp.step} · loss {fmtLoss(pinnedCp.loss)}
        </p>
        <p className="gm5-3-promptline">{`prompt: "${tinyRun.prompt}"`}</p>
        <div className="gm5-3-pinnedsample">{pinnedCp.sample}</div>
        <p className="gm5-3-pencilnote">tap a pane to pin it</p>
      </div>

      <section className="gm5-3-final" aria-label="Final next-token odds">
        <div className="gm5-3-finalhead">
          <p className="gm5-3-finaltitle">
            trained Tiny Gemma · step {lastCp.step} · final loss {fmtLoss(tinyRun.final_loss)}
          </p>
          <p className="gm5-3-promptline">{`prompt: "${tinyRun.prompt}"`}</p>
        </div>
        <div className="gm5-3-bars">
          {next.candidates.map((cand, k) => {
            const p = next.probs[k];
            const isTop = k === topIdx;
            return (
              <div
                key={cand}
                className={`gm5-3-bar${isTop ? " gm5-3-is-top" : ""}`}
              >
                <span className="gm5-3-barlabelwrap">
                  <span className="gm5-3-barlabel">{`"${cand}"`}</span>
                  {isTop && <span className="gm5-3-toptag">top</span>}
                </span>
                <span className="gm5-3-bartrack">
                  <span
                    className="gm5-3-barfill"
                    style={{ width: `${(p * 100).toFixed(1)}%` }}
                  />
                </span>
                <span className="gm5-3-barval">{fmtProb(p)}</span>
              </div>
            );
          })}
        </div>
        <p className="gm5-3-pencilnote">real run · softmax of next_token.logits</p>
      </section>

      <div className="gm5-3-slipwrap">
        <div className="gm5-3-slip">
          <span className="gm5-3-tape gm5-3-tape-a" aria-hidden="true" />
          <span className="gm5-3-tape gm5-3-tape-b" aria-hidden="true" />
          <div className="gm5-3-sliphead">
            <span className="gm5-3-sliptitle">toy batch slip</span>
            <span className="gm5-3-pencilnote">fixed slip · not the run above</span>
          </div>
          <p className="gm5-3-promptline">{`prompt: "${PROMPT}"`}</p>
          <p className="gm5-3-checkprompt">
            On the toy batch slip, which row holds the targets for next-token training?
          </p>
          <div className="gm5-3-sliprows" role="group" aria-label="Toy batch slip rows">
            {SLIP_ROWS.map((row) => {
              const isRight = solved && row.label === "y";
              const isMiss = !solved && checkPick === row.label && row.label !== "y";
              const innerKey = isMiss ? `miss-${checkSeq}` : "rest";
              return (
                <Fragment key={row.label}>
                  <div className={`gm5-3-sliprow${isRight ? " gm5-3-is-right" : ""}`}>
                    <button
                      type="button"
                      className="gm5-3-rowlabel"
                      aria-pressed={isRight}
                      onClick={() => pickRow(row.label)}
                    >
                      <span
                        key={innerKey}
                        className={`gm5-3-rowlabelinner${isMiss ? " gm5-3-is-miss" : ""}`}
                      >
                        {row.label}
                      </span>
                      {isRight && <Tick className="gm5-3-rowtick" />}
                    </button>
                    <span className="gm5-3-slipval">{row.value}</span>
                  </div>
                  {row.label === "x" && (
                    <div className="gm5-3-shift" aria-hidden="true">
                      <svg viewBox="0 0 72 16" focusable="false">
                        <path d="M4 8 L62 8 M54 3 L63 8 L54 13" />
                      </svg>
                      <span>+1 byte</span>
                    </div>
                  )}
                </Fragment>
              );
            })}
          </div>
          <div className="gm5-3-checklive" aria-live="polite" aria-atomic="true">
            {solved ? (
              <p key={checkSeq} className="gm5-3-reveal">
                <Py>y</Py> holds the targets. <Py>x, y = ids[:-1], ids[1:]</Py>: with{" "}
                <Py>{`x[2] = 'e'`}</Py> the target is <Py>{`y[2] = ' '`}</Py>, which is{" "}
                <Py>x[3]</Py>. <Py>y[:-1] == x[1:]</Py> is True.
              </p>
            ) : feedback ? (
              <p key={checkSeq} className="gm5-3-nudge">
                {feedback}
              </p>
            ) : null}
          </div>
        </div>
      </div>

      <div className="gm5-sr" aria-live="polite" aria-atomic="true">
        <p key={statusSeq}>{status}</p>
      </div>

      <div className="gm5-prose">
        <p>
          Each point on the wide pane is a step&apos;s loss from the run file. The first sample is noise;
          by the last checkpoint the model writes a glassworks line and puts most of its odds on &apos;
          lens&apos;.
        </p>
        <p>
          The final pane shows the trained model&apos;s own next-token odds, not the hand-worked table. The
          toy batch slip below is fixed: inputs in x, targets in y, each target one byte later.
        </p>
      </div>

      <CodeBlock code={TRAIN_PY} label="train_batch.py" output={TRAIN_OUT} className="gm5-code" />
      <p className="gm5-code-note">
        <Py>ids = np.array(list(text.encode()), dtype=int)</Py> — "the raw-byte lab vocabulary: one id
        per byte, 26 ids for the prompt"; <Py>x, y = ids[:-1], ids[1:]</Py> — "one-slot shift: each
        input slot&apos;s target is the next byte, so <Py>{`y[2] = ' ' = x[3]`}</Py> and{" "}
        <Py>y[:-1] == x[1:]</Py>".
      </p>

      <p className="gm5-bridge">Next: how those odds become one emitted token.</p>
    </div>
  );
}
