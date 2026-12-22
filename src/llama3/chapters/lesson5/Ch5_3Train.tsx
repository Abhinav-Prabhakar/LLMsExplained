import { useEffect, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { RoughBox, Sketch } from "../../../components/Doodle";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { fmt } from "../../data";
import tinyRun from "../../lab/tinyRun.json";
import {
  MintTick,
  PointNote,
  activeCheckpoint,
  batchWindow,
  byteLength,
  checkpointIndices,
  clamp,
  fmtLoss,
  renderSample,
  useRangeRelease,
} from "./parts";
import "./lesson.css";

const BATCH_CODE = `# batch.py — one strip of bytes becomes inputs x and shifted targets y
import numpy as np

ids = np.frombuffer(b"the harbor", dtype=np.uint8)[None, :]   # (B, T+1) = (1, 10)
x = ids[:, :-1]                                               # (B, T) = (1, 9)
y = ids[:, 1:]                                                # (1, 9): y[i] = x[i+1]

glyph = lambda b: "␣" if int(b) == 32 else chr(int(b))        # space shows as ␣
row = lambda a: " ".join(glyph(b) for b in a)

print("ids", ids.shape, "x", x.shape, "y", y.shape)
print("x:", row(x[0]))
print("y:", row(y[0]))
print(f"x[2] = {glyph(x[0, 2])} -> y[2] = {glyph(y[0, 2])} = x[3]")`;

const BATCH_OUT = `ids (1, 10) x (1, 9) y (1, 9)
x: t h e ␣ h a r b o
y: h e ␣ h a r b o r
x[2] = e -> y[2] = ␣ = x[3]`;

const TOY = ["t", "h", "e", "␣", "h", "a", "r", "b", "o", "r"];
const TOY_X = TOY.slice(0, 9);
const TOY_Y = TOY.slice(1, 10);

const CHECK_CORRECT = "Right: after e comes the space ␣, so y[2] = ␣ = x[3].";
const CHECK_NUDGE: Record<number, string> = {
  0: "Too early: x[2] predicts y[2], not y[0].",
  1: "y[2] is the next byte, not e itself.",
  3: "One slot too far: ␣ comes before h.",
  4: "Too far right: stay under e in column 2.",
  5: "Targets line up under inputs: find column 2.",
  6: "Look under e in the y strip: slot 2.",
  7: "Same column as x[2]: y[2], not y[7].",
  8: "Last cell is for x[8]; x[2] needs y[2].",
};
const CHECK_REVEAL = "y[2] = ␣ = x[3]";

/* ---------- barograph chart geometry (viewBox 0 0 500 184) ---------- */
const CW = 500;
const CH = 184;
const PADL = 38;
const PADR = 26;
const PADT = 26;
const PADB = 42;
const PLOTW = CW - PADL - PADR;
const PLOTH = CH - PADT - PADB;

const DRUM_SHELL = [
  ...roughLine(2, 12, 42, 12, { seed: "ll5-train-drum-top", stroke: "#23201c", strokeWidth: 1.8, roughness: 1 }),
  ...roughLine(2, 178, 42, 178, { seed: "ll5-train-drum-bottom", stroke: "#23201c", strokeWidth: 1.8, roughness: 1 }),
  ...roughLine(4, 40, 40, 40, { seed: "ll5-train-drum-rule-1", stroke: "#6e675e", strokeWidth: 1, roughness: 0.8 }),
  ...roughLine(4, 90, 40, 90, { seed: "ll5-train-drum-rule-2", stroke: "#6e675e", strokeWidth: 1, roughness: 0.8 }),
  ...roughLine(4, 140, 40, 140, { seed: "ll5-train-drum-rule-3", stroke: "#6e675e", strokeWidth: 1, roughness: 0.8 }),
];

const FORECAST_RING = roughEllipse(84, 22, 160, 38, {
  seed: "ll5-train-forecast-ring",
  stroke: "#c8462f",
  strokeWidth: 2.4,
  roughness: 2.2,
});

function xScale(step: number, totalSteps: number) {
  return PADL + (step / Math.max(1, totalSteps)) * PLOTW;
}
function yScale(loss: number, yMax: number) {
  return PADT + (1 - loss / yMax) * PLOTH;
}

export default function Ch5_3Train() {
  const reduced = usePrefersReducedMotion();
  const N = tinyRun.loss_steps.length;
  const config = tinyRun.config;
  const checkpoints = tinyRun.checkpoints;

  const [playIdx, setPlayIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showBatch, setShowBatch] = useState(false);
  const [check, setCheck] = useState<{ pick: number | null; correct: boolean }>({
    pick: null,
    correct: false,
  });
  const [status, setStatus] = useState({ text: "", tick: 0 });
  const [newReading, setNewReading] = useState(false);
  const [visible, setVisible] = useState(16);

  const rootRef = useRef<HTMLDivElement>(null);
  const scrubWrapRef = useRef<HTMLDivElement>(null);
  const scrubInputRef = useRef<HTMLInputElement>(null);
  const playingRef = useRef(false);
  playingRef.current = playing;

  const step = tinyRun.loss_steps[playIdx][0];
  const loss = tinyRun.loss_steps[playIdx][1];
  const totalSteps = tinyRun.loss_steps[N - 1][0];
  const midStep = tinyRun.loss_steps[Math.floor(N / 2)][0];
  const maxLoss = Math.max(
    ...tinyRun.loss_steps.map((p) => p[1]),
    ...checkpoints.map((c) => c.loss),
    tinyRun.final_loss
  );
  const yMax = Math.ceil(maxLoss);
  const cp = activeCheckpoint(checkpoints, step);
  const cpStep = cp ? cp.step : 0;

  const rate = Math.max(2, Math.round(N / 12));
  const announce = (text: string) => setStatus((s) => ({ text, tick: s.tick + 1 }));

  /* measure container for the live-batch cell count */
  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.clientWidth;
      setVisible(w >= 608 ? 16 : w >= 480 ? 12 : w >= 350 ? 8 : 6);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  /* playback interval (motion allowed only) */
  useEffect(() => {
    if (!playing || reduced) return;
    const id = window.setInterval(() => {
      setPlayIdx((i) => Math.min(N - 1, i + 1));
    }, 1000 / rate);
    return () => window.clearInterval(id);
  }, [playing, reduced, N, rate]);

  useEffect(() => {
    if (reduced) setPlaying(false);
  }, [reduced]);

  useEffect(() => {
    if (playing && playIdx >= N - 1) setPlaying(false);
  }, [playing, playIdx, N]);

  /* checkpoint stamp + playback announcements */
  const prevCpRef = useRef(cpStep);
  useEffect(() => {
    if (prevCpRef.current === cpStep) return;
    prevCpRef.current = cpStep;
    if (playingRef.current && cp) {
      announce(`Step ${cp.step}, loss ${fmtLoss(cp.loss)}`);
    }
    if (reduced) {
      setNewReading(false);
      return;
    }
    setNewReading(true);
    const t = window.setTimeout(() => setNewReading(false), 800);
    return () => window.clearTimeout(t);
  }, [cpStep, reduced, cp]);

  useEffect(() => {
    if (!reduced) return;
    setNewReading(false);
  }, [reduced]);

  /* announce scrubber release only */
  useRangeRelease(scrubWrapRef, () => {
    const idx = clamp(Number(scrubInputRef.current?.value ?? playIdx), 0, N - 1);
    const [s, l] = tinyRun.loss_steps[idx];
    announce(`Step ${s}, loss ${fmtLoss(l)}`);
  });

  const move = (dir: -1 | 1) => {
    const idx = clamp(playIdx + dir, 0, N - 1);
    setPlayIdx(idx);
    setPlaying(false);
    const [s, l] = tinyRun.loss_steps[idx];
    announce(`Step ${s}, loss ${fmtLoss(l)}`);
  };

  const togglePlay = () => {
    if (playIdx >= N - 1 && !playing) {
      setPlayIdx(0);
      setPlaying(true);
      return;
    }
    setPlaying((p) => !p);
  };

  const playLabel = playIdx >= N - 1 ? "Again" : playing ? "Pause" : "Play";

  const toggleBatch = (next: boolean) => {
    setShowBatch(next);
    announce(next ? "live batch on" : "live batch off");
  };

  const chooseToy = (i: number) => {
    const correct = i === 2;
    setCheck({ pick: i, correct });
    const fb = correct ? CHECK_CORRECT : CHECK_NUDGE[i];
    announce(`${fb} ${CHECK_REVEAL}`);
  };

  const byteCount = byteLength(tinyRun.corpus);
  const visibleCaption = `${visible} of ${config.block_size} bytes shown`;
  const batch = batchWindow(tinyRun.corpus, playIdx, N, config.block_size, visible);
  const checkpointTicks = checkpointIndices(tinyRun.loss_steps as [number, number][], checkpoints);

  const xNow = xScale(step, totalSteps);
  const yNow = yScale(loss, yMax);
  const xEnd = xScale(totalSteps, totalSteps);
  const yEnd = yScale(tinyRun.loss_steps[N - 1][1], yMax);
  const curvePoints = tinyRun.loss_steps
    .map(([s, l]) => `${xScale(s, totalSteps).toFixed(2)},${yScale(l, yMax).toFixed(2)}`)
    .join(" ");

  const pivotX = CW * 0.52;
  const pivotY = PADT - 12;
  const armDx = xNow - pivotX;
  const armDy = yNow - pivotY;
  const armLen = Math.hypot(armDx, armDy);
  const armAngle = (Math.atan2(armDy, armDx) * 180) / Math.PI;

  const tagText = `step ${step} · loss ${fmtLoss(loss)}`;
  const tagFlip = xNow > CW * 0.5;

  const xTicks = [tinyRun.loss_steps[0][0], midStep, totalSteps];
  const yTickVals: number[] = [];
  for (let v = 0; v <= yMax; v += 2) yTickVals.push(v);

  const probsSum = tinyRun.next_token.probs.reduce((a, b) => a + b, 0).toFixed(6);

  return (
    <div className="ll5-root ll5-train" ref={rootRef}>
      <div className="ll5-prose">
        <p>
          The real lab run: the {fmt(config.params)}-parameter Tiny Llama from Lessons 2–4, trained on
          raw harbor bytes with this lesson&apos;s loss, backprop and AdamW clock.
        </p>
      </div>

      <section className="ll5-train-scene" aria-label="Tiny Llama training run barograph">
        <div className="ll5-train-plaque">
          <p className="ll5-train-plaquehead">Tiny Llama · {fmt(config.params)} numbers</p>
          <div className="ll5-train-stamps">
            <span className="ll5-train-stamp">vocab {config.vocab_size}</span>
            <span className="ll5-train-stamp">block {config.block_size}</span>
            <span className="ll5-train-stamp">d_model {config.d_model}</span>
            <span className="ll5-train-stamp">layers {config.n_layers}</span>
            <span className="ll5-train-stamp">
              heads {config.n_heads} · KV {config.n_kv_heads}
            </span>
            <span className="ll5-train-stamp">hidden {config.hidden_size}</span>
            <span className="ll5-train-stamp">RoPE θ {config.rope_theta}</span>
            <span className="ll5-train-stamp">raw bytes · vocab {config.vocab_size}</span>
          </div>
          <p className="ll5-train-corpus">
            trained on · harbor verse · {fmt(byteCount)} bytes
          </p>
        </div>

        <RoughBox seed="ll5-train-barograph" className="ll5-train-barograph">
          <div className="ll5-train-baro-in">
            <div className="ll5-train-drum" aria-hidden="true">
              <svg className="ll5-train-drumsvg" viewBox="0 0 44 190" preserveAspectRatio="xMidYMid meet">
                <rect x="2" y="10" width="40" height="170" rx="3" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.5" />
                <Sketch paths={DRUM_SHELL} />
              </svg>
              <span
                className="ll5-train-drumcap"
                style={{ transform: `rotate(${playIdx * 3}deg)` }}
              />
            </div>

            <div className="ll5-train-roll">
              <svg
                className="ll5-train-chart"
                viewBox={`0 0 ${CW} ${CH}`}
                role="img"
                aria-label={`loss curve, step ${step}, loss ${fmtLoss(loss)}`}
              >
                <rect x="0" y="0" width={CW} height={CH} fill="#fbf7ee" />
                {/* sprocket holes top and bottom */}
                {Array.from({ length: 31 }, (_, i) => (
                  <g key={i}>
                    <rect
                      x={6 + i * 16}
                      y="3"
                      width="6.5"
                      height="4.5"
                      rx="1.2"
                      fill="#ece3d0"
                      stroke="#6e675e"
                      strokeWidth="1"
                    />
                    <rect
                      x={6 + i * 16}
                      y="178"
                      width="6.5"
                      height="4"
                      rx="1.2"
                      fill="#ece3d0"
                      stroke="#6e675e"
                      strokeWidth="1"
                    />
                  </g>
                ))}

                {/* faint horizontal rules & y grid */}
                {[PADT, PADT + PLOTH * 0.33, PADT + PLOTH * 0.66, PADT + PLOTH].map((y, i) => (
                  <line
                    key={i}
                    x1={PADL}
                    y1={y}
                    x2={PADL + PLOTW}
                    y2={y}
                    stroke="rgba(110,103,94,0.28)"
                    strokeWidth="1"
                    strokeDasharray={i === 0 || i === 3 ? undefined : "2 4"}
                  />
                ))}

                {/* axes */}
                <line x1={PADL} y1={PADT} x2={PADL} y2={PADT + PLOTH} stroke="#23201c" strokeWidth="1.7" />
                <line
                  x1={PADL}
                  y1={PADT + PLOTH}
                  x2={PADL + PLOTW}
                  y2={PADT + PLOTH}
                  stroke="#23201c"
                  strokeWidth="1.7"
                />

                {/* y ticks */}
                {yTickVals.map((v) => {
                  const y = yScale(v, yMax);
                  return (
                    <g key={v}>
                      <line
                        x1={PADL - 4}
                        y1={y}
                        x2={PADL}
                        y2={y}
                        stroke="#23201c"
                        strokeWidth="1.3"
                      />
                      <text x={PADL - 7} y={y + 4} textAnchor="end" className="ll5-train-svgtext">
                        {fmtLoss(v)}
                      </text>
                    </g>
                  );
                })}
                <text x="5" y={PADT - 6} className="ll5-train-svgtext ll5-train-axisname">
                  loss
                </text>

                {/* x ticks */}
                {xTicks.map((s, i) => {
                  const x = xScale(s, totalSteps);
                  return (
                    <g key={s}>
                      <line
                        x1={x}
                        y1={PADT + PLOTH}
                        x2={x}
                        y2={PADT + PLOTH + 4}
                        stroke="#23201c"
                        strokeWidth="1.3"
                      />
                      <text
                        x={x}
                        y={PADT + PLOTH + 16}
                        textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
                        className="ll5-train-svgtext"
                      >
                        {s}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={CW - 6}
                  y={PADT + PLOTH + 28}
                  textAnchor="end"
                  className="ll5-train-svgtext ll5-train-axisname"
                >
                  step
                </text>

                {/* loss polyline (all 73 points) */}
                <polyline
                  className="ll5-train-curve"
                  points={curvePoints}
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  pathLength={1}
                />

                {/* checkpoint pins */}
                {checkpoints.map((c, i) => (
                  <g
                    key={c.step}
                    className="ll5-train-pin"
                    style={{ "--ll5-pin-delay": `${i * 60}ms` } as CSSProperties}
                  >
                    <circle
                      cx={xScale(c.step, totalSteps)}
                      cy={yScale(c.loss, yMax)}
                      r="4.6"
                      fill="#fbf7ee"
                      stroke="#23201c"
                      strokeWidth="1.7"
                    />
                    <circle
                      cx={xScale(c.step, totalSteps)}
                      cy={yScale(c.loss, yMax)}
                      r="1.8"
                      fill="#f6d64a"
                      stroke="#23201c"
                      strokeWidth="1"
                    />
                  </g>
                ))}

                {/* pen arm, pivot cap and playhead */}
                <g
                  className="ll5-train-arm"
                  style={{
                    transform: `translate(${pivotX}px, ${pivotY}px) rotate(${armAngle}deg) scaleX(${armLen})`,
                    transformOrigin: "0px 0px",
                  }}
                >
                  <line
                    x1="0"
                    y1="0"
                    x2="1"
                    y2="0"
                    stroke="#6e675e"
                    strokeWidth="2"
                    strokeLinecap="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </g>
                <circle cx={pivotX} cy={pivotY} r="5.2" fill="#f6d64a" stroke="#23201c" strokeWidth="1.6" />
                <circle cx={pivotX} cy={pivotY} r="1.8" fill="#23201c" />
                <g
                  className="ll5-train-pen"
                  style={{ transform: `translate(${xNow}px, ${yNow}px)` }}
                >
                  <line
                    x1="0"
                    y1="0"
                    x2="0"
                    y2={PADT + PLOTH - yNow}
                    stroke="#6e675e"
                    strokeWidth="1.5"
                    strokeDasharray="4 4"
                  />
                  <polygon points="0,1 -4.8,-9 4.8,-9" fill="#c8462f" stroke="#23201c" strokeWidth="1.1" />
                </g>

              </svg>
              <span
                className="ll5-train-pennant"
                style={{ left: `${(xEnd / CW) * 100}%`, top: `${(yEnd / CH) * 100}%` }}
              >
                final loss {fmtLoss(tinyRun.final_loss)}
              </span>
              <span className="ll5-train-trained">
                <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false">
                  <path
                    d="M4 10.5 L8 14.5 L16 5.5"
                    fill="none"
                    stroke="#23201c"
                    strokeWidth="2.4"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                trained
              </span>
              <span
                className={`ll5-train-pentag${tagFlip ? " ll5-is-flip" : ""}`}
                style={{
                  left: `${(xNow / CW) * 100}%`,
                  top: `max(22px, ${(yNow / CH) * 100}%)`,
                }}
              >
                {tagText}
              </span>
            </div>
          </div>
        </RoughBox>

        <div className="ll5-train-controls">
          <div className="ll5-train-ctrlbuttons">
            {!reduced && (
              <button
                type="button"
                className="ll5-train-btn ll5-train-play"
                onClick={togglePlay}
                aria-label={playLabel}
              >
                <svg className="ll5-train-btnicon" viewBox="0 0 20 20" aria-hidden="true" focusable="false">
                  {playing ? (
                    <>
                      <rect x="4" y="3.5" width="4.2" height="13" rx="1" fill="currentColor" />
                      <rect x="11.8" y="3.5" width="4.2" height="13" rx="1" fill="currentColor" />
                    </>
                  ) : playLabel === "Again" ? (
                    <>
                      <path
                        d="M15.8 10 A5.8 5.8 0 1 1 12.4 4.9"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.1"
                        strokeLinecap="round"
                      />
                      <polygon points="12.6,1.4 17.3,5.2 11.8,7.4" fill="currentColor" />
                    </>
                  ) : (
                    <polygon points="5,3 16,10 5,17" fill="currentColor" />
                  )}
                </svg>
                <span>{playLabel}</span>
              </button>
            )}
            <button
              type="button"
              className="ll5-train-btn"
              onClick={() => move(-1)}
              disabled={playIdx <= 0}
              aria-label="Prev"
            >
              <svg className="ll5-train-btnicon" viewBox="0 0 20 20" aria-hidden="true" focusable="false">
                <path
                  d="M12.5 3.8 L6 10 L12.5 16.2"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Prev</span>
            </button>
            <button
              type="button"
              className="ll5-train-btn"
              onClick={() => move(1)}
              disabled={playIdx >= N - 1}
              aria-label="Next"
            >
              <span>Next</span>
              <svg className="ll5-train-btnicon" viewBox="0 0 20 20" aria-hidden="true" focusable="false">
                <path
                  d="M7.5 3.8 L14 10 L7.5 16.2"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>
          </div>

          <div className="ll5-train-scrubwrap" ref={scrubWrapRef}>
            <input
              ref={scrubInputRef}
              type="range"
              className="ll5-train-scrubber"
              aria-label="timeline"
              min={0}
              max={N - 1}
              step={1}
              value={playIdx}
              aria-valuetext={`step ${step}, loss ${fmtLoss(loss)}`}
              onChange={(e) => {
                const idx = clamp(Number(e.target.value), 0, N - 1);
                setPlayIdx(idx);
                setPlaying(false);
              }}
            />
            <div className="ll5-train-scrubticks" aria-hidden="true">
              {checkpointTicks.map((idx) => (
                <span
                  key={idx}
                  className="ll5-train-scrubtick"
                  style={{ left: `${(idx / Math.max(1, N - 1)) * 100}%` }}
                />
              ))}
            </div>
          </div>

          <div className="ll5-train-togglerow">
            <span className="ll5-train-togglelabel">Show live batch</span>
            <Toggle
              id="ll5-train-batch"
              label="Show live batch"
              checked={showBatch}
              onChange={toggleBatch}
              offText="off"
              onText="on"
            />
          </div>
        </div>

        {showBatch && (
          <div className="ll5-train-batch">
            <span className="ll5-train-tape ll5-train-tape-a" aria-hidden="true" />
            <span className="ll5-train-tape ll5-train-tape-b" aria-hidden="true" />
            <p className="ll5-train-batchhead">live batch · window slides with the playhead</p>
            <p className="ll5-train-batchlabel">x · inputs ({visibleCaption})</p>
            <div className="ll5-train-batchline">
              <div
                className="ll5-train-batchcells"
                style={{ "--ll5-cells": visible } as CSSProperties}
              >
                {batch.xGlyphs.map((g, i) => (
                  <span key={i} className={`ll5-train-bcell${i === 0 ? " ll5-is-first" : ""}`}>
                    {g}
                  </span>
                ))}
              </div>
              <span className="ll5-train-batchmore">… {config.block_size} bytes per window</span>
            </div>
            <p className="ll5-train-batchlabel">y · targets = x shifted by one byte</p>
            <div
              className="ll5-train-batchcells"
              style={{ "--ll5-cells": visible } as CSSProperties}
            >
              {batch.yGlyphs.map((g, i) => (
                <span key={i} className={`ll5-train-bcell${i === 0 ? " ll5-is-first" : ""}`}>
                  {g}
                </span>
              ))}
            </div>
            <p className="ll5-train-batchpair">
              x[0] &quot;{batch.xGlyphs[0]}&quot; → y[0] &quot;{batch.yGlyphs[0]}&quot;
            </p>
          </div>
        )}

        <div className="ll5-train-slips">
          <div className="ll5-train-obs">
            <span className="ll5-train-tack ll5-train-tack-l" aria-hidden="true" />
            <span className="ll5-train-tack ll5-train-tack-r" aria-hidden="true" />
            <div className="ll5-train-obshead">
              <span className="ll5-train-sliphead">observation · prompt: &quot;{tinyRun.prompt}&quot;</span>
              {cp && (
                <span className="ll5-train-obsstamp">
                  step {cp.step} · loss {fmtLoss(cp.loss)}
                </span>
              )}
            </div>
            <div
              key={cp ? cp.step : "none"}
              className="ll5-train-obsbody"
              role="region"
              tabIndex={0}
              aria-label={`observation sample, step ${cp ? cp.step : 0}, loss ${fmtLoss(cp ? cp.loss : 0)}`}
            >
              {cp ? renderSample(cp.sample) : <p className="ll5-train-obsfb">(first observation at step 0)</p>}
            </div>
            {newReading && !reduced && (
              <span className="ll5-train-newreading" aria-hidden="true">
                new reading
              </span>
            )}
          </div>

          <div className="ll5-train-forecast">
            <span className="ll5-train-tack ll5-train-tack-c" aria-hidden="true" />
            <p className="ll5-train-sliphead">forecast · next_token</p>
            <p className="ll5-train-fprompt">&quot;{tinyRun.prompt}&quot; →</p>
            <div className="ll5-train-ftop">
              <svg className="ll5-train-fring" viewBox="0 0 168 44" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <Sketch paths={FORECAST_RING} />
              </svg>
              <span className="ll5-train-ftopflag">top</span>
              <span className="ll5-train-ftok">&quot;{tinyRun.next_token.candidates[0]}&quot;</span>
              <span className="ll5-train-fprob">{tinyRun.next_token.probs[0].toFixed(3)}</span>
            </div>
            <div className="ll5-train-frest">
              {tinyRun.next_token.candidates.slice(1).map((cand, i) => (
                <div key={cand} className="ll5-train-frow">
                  <span className="ll5-train-ftok">&quot;{cand}&quot;</span>
                  <span className="ll5-train-fprob">{tinyRun.next_token.probs[i + 1].toFixed(3)}</span>
                </div>
              ))}
            </div>
            <p className="ll5-train-fnote">
              <MarginNote tone="pencil">softmax sums to {probsSum}</MarginNote>
            </p>
            <p className="ll5-train-fnote">
              <MarginNote tone="pencil">the trained model&apos;s own odds</MarginNote>
            </p>
          </div>
        </div>

        <div className="ll5-train-check">
          <p className="ll5-train-checkprompt">
            Input slot x[2] holds e. Tap its target in the y strip.
          </p>
          <div className="ll5-train-toyslip">
            <span className="ll5-train-tape ll5-train-tape-a" aria-hidden="true" />
            <span className="ll5-train-tape ll5-train-tape-b" aria-hidden="true" />
            <p className="ll5-train-toyhead">fixed toy strip · your turn</p>
            <div className="ll5-train-toystrip">
              <span className="ll5-train-toyrowlabel ll5-train-toyrowlabel-x" aria-hidden="true">
                x
              </span>
              <span className="ll5-train-toyrowlabel ll5-train-toyrowlabel-y" aria-hidden="true">
                y
              </span>
              <div className="ll5-train-toygrid">
                {TOY_X.map((xGlyph, i) => {
                  const yGlyph = TOY_Y[i];
                  const spoken = yGlyph === "␣" ? "space" : yGlyph;
                  return (
                    <div
                      key={i}
                      className="ll5-train-toypair"
                      style={{ "--ll5-col": i + 1 } as CSSProperties}
                    >
                      <div className={`ll5-train-xcell${i === 2 ? " ll5-is-slot" : ""}`}>
                        <span className="ll5-train-toyglyph">{xGlyph}</span>
                        <span className="ll5-train-toyidx">{i}</span>
                        {i === 2 && <span className="ll5-train-xbracket">x[2]</span>}
                      </div>
                      <button
                        type="button"
                        className={`ll5-train-ycell${check.pick === i ? " ll5-is-picked" : ""}${
                          check.correct && i === 2 ? " ll5-is-solved" : ""
                        }`}
                        aria-label={`target y[${i}]: ${spoken}`}
                        aria-pressed={check.pick === i}
                        onClick={() => chooseToy(i)}
                      >
                        <span className="ll5-train-toyglyph">{yGlyph}</span>
                        <span className="ll5-train-toyidx">{i}</span>
                        {check.correct && i === 2 && <MintTick className="ll5-train-ytick" />}
                      </button>
                      {i === 2 && check.pick !== null && (
                        <svg
                          className={`ll5-train-toyarrow${check.correct ? " ll5-is-ink" : " ll5-is-pencil"}`}
                          viewBox="0 0 36 72"
                          aria-hidden="true"
                          focusable="false"
                        >
                          <path
                            d="M12 6 C 3 26, 29 42, 22 64"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2.2"
                            strokeLinecap="round"
                            pathLength={1}
                          />
                          <path
                            d="M22 64 L14 54 M22 64 L28 53"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2.2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            pathLength={1}
                          />
                        </svg>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
            {check.pick !== null && (
              <>
                {check.correct ? (
                  <p className="ll5-train-feedback ll5-is-good">
                    <MintTick className="ll5-train-fbtick" />
                    <span>{CHECK_CORRECT}</span>
                  </p>
                ) : (
                  <p className="ll5-train-feedback ll5-is-nudge">
                    <span>{CHECK_NUDGE[check.pick]}</span>
                  </p>
                )}
                <p className={`ll5-train-toyreveal${check.correct ? " ll5-is-ink" : " ll5-is-pencil"}`}>
                  {CHECK_REVEAL}
                </p>
              </>
            )}
          </div>
        </div>
      </section>

      <div className="ll5-prose ll5-prose-tight">
        <p>
          Scrub the timeline or tap through points. The pen arm falls from {fmtLoss(tinyRun.loss_steps[0][1])} to{" "}
          {fmtLoss(tinyRun.loss_steps[N - 1][1])}; the pinned readings turn from noise into{" "}
          &quot;the harbor at dawn was quiet&quot;.
        </p>
        <p>
          Switch on the live batch to watch a {config.block_size}-byte window slide through the harbor
          verse. The toy strip below never moves with the playhead.
        </p>
      </div>

      <p className="ll5-bridge">Trained, with real odds. Next: how to draw one token.</p>

      <PointNote>
        Point at <Py>x = ids[:, :-1]</Py> and <Py>y = ids[:, 1:]</Py> (the whole next-byte trick:{" "}
        <Py>y[i]</Py> is <Py>x[i + 1]</Py>, so every input byte predicts the byte that follows it;
        the same slices run on the lab&apos;s <Py>(B, {config.block_size})</Py> windows) and the last{" "}
        <Py>print</Py> line (for <Py>x[2] = e</Py>, the target is <Py>y[2] = ␣ = x[3]</Py>, the fixed
        check on the page).
      </PointNote>
      <CodeBlock
        code={BATCH_CODE}
        label="batch.py"
        highlightLines={[5, 6]}
        output={BATCH_OUT}
        className="ll5-code"
      />

      <p role="status" aria-live="polite" aria-atomic="true" className="ll5-sr-only">
        <span key={status.tick}>{status.text}</span>
      </p>
    </div>
  );
}
