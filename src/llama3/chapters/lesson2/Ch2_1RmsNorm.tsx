import { useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughEllipse } from "../../../lib/rough";
import { TINY } from "../../data";
import {
  NORM_X,
  Squiggle,
  Tick,
  fmt2,
  layerNormRow,
  rmsnormRow,
  rowStats,
  useRovingGroup,
} from "./parts";
import "./lesson.css";

const NORM_CODE = `import numpy as np
x = np.array([-1.9, 2.5, 3.3, 0.7, -1.5, 0.3, 0.1, 2.9])  # one toy row, 8 of 64 dims
g = 1.0

def rmsnorm(x, g, eps=1e-5):                # no mean subtraction, no beta
    return g * x / np.sqrt(np.mean(x ** 2) + eps)

def layer_norm(x, eps=1e-5):                # for comparison: centring left in
    return (x - x.mean()) / np.sqrt(x.var() + eps)

def stats(v):
    return f"mean={v.mean():.2f} rms={np.sqrt(np.mean(v**2)):.2f} std={v.std():.2f}"

nn, ln = rmsnorm(x, g), layer_norm(x)
print("before   ", stats(x))
print("rmsnorm  ", stats(nn))
print("layernorm", stats(ln))
print(nn.round(2))`;

const NORM_OUT = `before    mean=0.80 rms=2.00 std=1.83
rmsnorm   mean=0.40 rms=1.00 std=0.92
layernorm mean=0.00 rms=1.00 std=1.00
[-0.95  1.25  1.65  0.35 -0.75  0.15  0.05  1.45]`;

const EPS = TINY.eps;
const X = NORM_X;
const TP_IDS = [0, 1, 2, 3, 4, 5, 6, 7] as const;
const TRACE_W = 560;
const TRACE_H = 190;
const ZERO_Y = 96;
const Y_SCALE = 22.857;
const X_LEFT = 40;
const X_STEP = 68.571;

const TILES = [
  { label: "0.40", correct: true, nudge: "" },
  { label: "0.00", correct: false, nudge: "LayerNorm subtracts the mean. Dividing halves 0.8 to 0.40." },
  { label: "1.00", correct: false, nudge: "1.00 is the RMS. Dividing by 2 halves the mean." },
] as const;

const REVEAL =
  "Mean 0.40, RMS 1.00. Dividing every entry by 2 halves the mean too: 0.8 ÷ 2 = 0.40. LayerNorm would give mean 0.00 and std 1.00.";

type Mode = "rms" | "layer";

function modeName(mode: Mode): string {
  return mode === "rms" ? "RMSNorm" : "LayerNorm";
}

function modeMessage(mode: Mode, gamma: number, stats: { mean: number; rms: number; std: number }): string {
  return `${modeName(mode)}, gamma ${gamma.toFixed(1)}: mean ${fmt2(stats.mean)}, RMS ${fmt2(stats.rms)}, std ${fmt2(
    stats.std
  )}.`;
}

const DEFAULT_MSG = modeMessage("rms", 1, rowStats(rmsnormRow(X, 1, EPS)));

const KNOB_PATHS = roughEllipse(55, 55, 64, 64, {
  seed: "ll2-norm-arc",
  stroke: "#23201c",
  strokeWidth: 1.8,
  roughness: 1.5,
});

function rad(deg: number): number {
  return (deg * Math.PI) / 180;
}

function polar(cx: number, cy: number, r: number, deg: number): readonly [number, number] {
  const a = rad(deg);
  return [cx + r * Math.cos(a), cy - r * Math.sin(a)] as const;
}

const METER_MAX = 3;
function meterDeg(v: number): number {
  const clamped = Math.max(0, Math.min(METER_MAX, v));
  return 210 - (clamped / METER_MAX) * 240;
}

const TRACE_IN_POINTS = X.map((v, i) => `${X_LEFT + i * X_STEP},${ZERO_Y - v * Y_SCALE}`).join(" ");
const [METER_ARC_X0, METER_ARC_Y0] = polar(80, 88, 58, 210);
const [METER_ARC_X1, METER_ARC_Y1] = polar(80, 88, 58, -30);
const METER_ARC = `M ${METER_ARC_X0.toFixed(1)} ${METER_ARC_Y0.toFixed(1)} A 58 58 0 1 1 ${METER_ARC_X1.toFixed(
  1
)} ${METER_ARC_Y1.toFixed(1)}`;
const METER_SCALE = [0, 1, 2, 3].map((v) => {
  const a = meterDeg(v);
  const p1 = polar(80, 88, 51, a);
  const p2 = polar(80, 88, 59, a);
  const pl = polar(80, 88, 41, a);
  return { v, x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1], lx: pl[0], ly: pl[1] };
});
const GHOST_ANGLE = meterDeg(2);
const [GHOST_X1, GHOST_Y1] = polar(80, 88, 46, GHOST_ANGLE);
const [GHOST_X2, GHOST_Y2] = polar(80, 88, 62, GHOST_ANGLE);
const [GHOST_LX, GHOST_LY] = polar(80, 88, 72, GHOST_ANGLE);
const KNOB_ARC_X0 = polar(55, 55, 47, -120);
const KNOB_ARC_X1 = polar(55, 55, 47, 120);
const KNOB_LABELS = [
  { t: -120, text: "0.5", x: 14, y: 96 },
  { t: -40, text: "1.0", x: 28, y: 18 },
  { t: 120, text: "2.0", x: 97, y: 96 },
].map((d) => {
  const inner = polar(55, 55, 38, d.t);
  const outer = polar(55, 55, 44, d.t);
  return { ...d, x1: inner[0], y1: inner[1], x2: outer[0], y2: outer[1] };
});

export default function Ch2_1RmsNorm() {
  const [mode, setMode] = useState<Mode>("rms");
  const [gamma, setGamma] = useState(1);
  const [tp, setTp] = useState(0);
  const [liveMsg, setLiveMsg] = useState(DEFAULT_MSG);
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missPick, setMissPick] = useState<string | null>(null);
  const [hadMiss, setHadMiss] = useState(false);
  const statusRef = useRef<HTMLParagraphElement>(null);
  const solveByShow = useRef(false);

  const out = useMemo(
    () => (mode === "rms" ? rmsnormRow(X, gamma, EPS) : layerNormRow(X, gamma, EPS)),
    [mode, gamma]
  );
  const stats = useMemo(() => rowStats(out), [out]);

  const tpGroup = useRovingGroup<number>(TP_IDS, tp, (next) => pickTp(next));

  function changeMode(next: Mode) {
    setMode(next);
    const nextOut = next === "rms" ? rmsnormRow(X, gamma, EPS) : layerNormRow(X, gamma, EPS);
    setLiveMsg(modeMessage(next, gamma, rowStats(nextOut)));
  }

  function changeGamma(raw: number) {
    const next = Math.max(0.5, Math.min(2, Math.round(raw * 10) / 10));
    setGamma(next);
    const nextOut = mode === "rms" ? rmsnormRow(X, next, EPS) : layerNormRow(X, next, EPS);
    setLiveMsg(modeMessage(mode, next, rowStats(nextOut)));
  }

  function pickTp(next: number) {
    setTp(next);
    setLiveMsg(`TP ${next + 1}: in ${fmt2(X[next])}, out ${fmt2(out[next])}.`);
  }

  function pickTile(label: string, correct: boolean, nudge: string) {
    if (check === "solved") return;
    if (correct) {
      setCheck("solved");
      setLiveMsg(REVEAL);
      return;
    }
    setMissPick(label);
    setHadMiss(true);
    setCheck("miss");
    setLiveMsg(nudge);
  }

  function showMe() {
    solveByShow.current = true;
    setCheck("solved");
    setMissPick(null);
    setLiveMsg(REVEAL);
  }

  useEffect(() => {
    if (check === "solved" && solveByShow.current) {
      solveByShow.current = false;
      statusRef.current?.focus();
    }
  }, [check]);

  const needleRot = 90 - meterDeg(stats.rms);
  const gammaDeg = -120 + ((gamma - 0.5) / 1.5) * 240;
  const traceOutPoints = out.map((v, i) => `${X_LEFT + i * X_STEP},${ZERO_Y - v * Y_SCALE}`).join(" ");
  const probeX = X_LEFT + tp * X_STEP;
  const probeY = ZERO_Y - X[tp] * Y_SCALE;
  const statusClass = TILES.some((t) => t.nudge === liveMsg)
    ? " ll2-nudge"
    : liveMsg === REVEAL
      ? " ll2-reveal"
      : "";

  return (
    <div className="ll2-root ll2-norm">
      <div className="ll2-prose">
        <h2 className="ll2-subhead">Level, don&apos;t centre.</h2>
        <p>
          GPT-2&apos;s LayerNorm subtracts the row&apos;s mean first. Llama 3 deletes that subtraction
          and keeps no beta. RMSNorm just divides by the row&apos;s root-mean-square,{" "}
          <Py>sqrt(mean(x^2) + eps)</Py>, with <Py>eps = 1e-5</Py>.
        </p>
        <p>
          A learned gain <Py>g</Py> (64 numbers in Tiny Llama, 4,096 at 8B) rescales each dimension;
          here one gamma dial turns all 64 together. With no centring, the mean survives, divided by
          the same factor: 0.8 becomes 0.40.
        </p>
        <p className="ll2-bridge">Cleaner rows, fewer moving parts; next, positions.</p>
      </div>

      <section className="ll2-stage" aria-label="Compressor and trace">
        <div className="ll2-face">
          <span className="ll2-ear ll2-ear-left" aria-hidden="true">
            <span className="ll2-screw" />
          </span>
          <span className="ll2-ear ll2-ear-right" aria-hidden="true">
            <span className="ll2-screw" />
          </span>
          <span className="ll2-tape">eps = 1e-5</span>

          <div className="ll2-face-body">
            <div className="ll2-meter">
              <p className="ll2-meter-label">TENSION · RMS</p>
              <svg viewBox="0 0 160 150" className="ll2-meter-svg" aria-hidden="true" focusable="false">
                <path d={METER_ARC} fill="none" stroke="#23201c" strokeWidth="2.2" strokeLinecap="round" />
                {METER_SCALE.map((t) => (
                  <g key={t.v}>
                    <line x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} stroke="#23201c" strokeWidth="1.6" strokeLinecap="round" />
                    <text x={t.lx} y={t.ly} textAnchor="middle" dominantBaseline="middle" className="ll2-meter-tick">
                      {t.v}
                    </text>
                  </g>
                ))}
                <line
                  x1={GHOST_X1}
                  y1={GHOST_Y1}
                  x2={GHOST_X2}
                  y2={GHOST_Y2}
                  stroke="#6e675e"
                  strokeWidth="2"
                  strokeDasharray="3 2"
                  strokeLinecap="round"
                />
                <text x={GHOST_LX} y={GHOST_LY} textAnchor="middle" className="ll2-meter-ghost">
                  in 2.00
                </text>
                <g
                  className="ll2-needle"
                  style={{ transform: `rotate(${needleRot}deg)`, transformOrigin: "80px 92px" }}
                >
                  <line x1="80" y1="92" x2="80" y2="46" stroke="#a43b27" strokeWidth="2.8" strokeLinecap="round" />
                  <path d="M80 42 76 50 84 50 Z" fill="#a43b27" />
                </g>
                <circle cx="80" cy="92" r="4.2" fill="#23201c" />
              </svg>
              <div className="ll2-meter-stamp">
                <svg className="ll2-meter-arrow" viewBox="0 0 28 22" aria-hidden="true" focusable="false">
                  <path d="M23 18 C 17 17, 11 12, 7 5" fill="none" stroke="#2f5d8c" strokeWidth="1.7" strokeLinecap="round" />
                  <path d="M13 7 6 4 6 11" fill="none" stroke="#2f5d8c" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span>RMS {fmt2(stats.rms)}</span>
              </div>
            </div>

            <div className="ll2-mid">
              <div className="ll2-rocker" role="group" aria-label="Norm mode">
                <button
                  type="button"
                  aria-pressed={mode === "layer"}
                  aria-label="LayerNorm · subtract mean"
                  className={`ll2-mode-btn${mode === "layer" ? " ll2-active" : ""}`}
                  onClick={() => changeMode("layer")}
                >
                  <span className="ll2-mode-long">LayerNorm · subtract mean</span>
                  <span className="ll2-mode-short" aria-hidden="true">
                    LayerNorm
                  </span>
                  {mode === "layer" && <Underline />}
                </button>
                <button
                  type="button"
                  aria-pressed={mode === "rms"}
                  aria-label="RMSNorm · keep mean"
                  className={`ll2-mode-btn${mode === "rms" ? " ll2-active" : ""}`}
                  onClick={() => changeMode("rms")}
                >
                  <span className="ll2-mode-long">RMSNorm · keep mean</span>
                  <span className="ll2-mode-short" aria-hidden="true">
                    RMSNorm
                  </span>
                  {mode === "rms" && <Underline />}
                </button>
              </div>
              <div className="ll2-strike" aria-hidden="true">
                <span>− mean</span>
                <svg viewBox="0 0 52 18" focusable="false">
                  <path
                    d="M2 12 C 9 4, 15 5, 20 10 S 29 15, 34 8 S 43 3, 50 9"
                    fill="none"
                    stroke="#c8462f"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </svg>
              </div>

              <div className="ll2-dial">
                <div className="ll2-dial-head">
                  <label htmlFor="ll2-gamma" className="ll2-dial-label">
                    gamma γ
                  </label>
                  <output htmlFor="ll2-gamma" className="ll2-dial-value">
                    γ {gamma.toFixed(1)}
                  </output>
                </div>
                <div className="ll2-dial-row">
                  <div className="ll2-knob">
                    <svg viewBox="0 0 110 110" className="ll2-knob-svg" aria-hidden="true" focusable="false">
                      <path
                        d={`M ${KNOB_ARC_X0[0].toFixed(1)} ${KNOB_ARC_X0[1].toFixed(1)} A 47 47 0 1 1 ${KNOB_ARC_X1[0].toFixed(
                          1
                        )} ${KNOB_ARC_X1[1].toFixed(1)}`}
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.6"
                        strokeLinecap="round"
                      />
                      {KNOB_LABELS.map((k) => (
                        <g key={k.text}>
                          <line x1={k.x1} y1={k.y1} x2={k.x2} y2={k.y2} stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
                          <text x={k.x} y={k.y} textAnchor="middle" className="ll2-dial-tick">
                            {k.text}
                          </text>
                        </g>
                      ))}
                      <Sketch paths={KNOB_PATHS} />
                      <g
                        className="ll2-knob-pointer"
                        style={{ transform: `rotate(${gammaDeg}deg)`, transformOrigin: "55px 55px" }}
                      >
                        <line x1="55" y1="55" x2="55" y2="27" stroke="#23201c" strokeWidth="3.2" strokeLinecap="round" />
                        <circle cx="55" cy="25" r="3.4" fill="#c8462f" />
                      </g>
                      <circle cx="55" cy="55" r="5" fill="#23201c" />
                    </svg>
                    <input
                      id="ll2-gamma"
                      type="range"
                      min={0.5}
                      max={2}
                      step={0.1}
                      value={gamma}
                      aria-valuetext={`gamma ${gamma.toFixed(1)}`}
                      onChange={(e) => changeGamma(Number(e.target.value))}
                      className="ll2-gamma-range"
                    />
                  </div>
                  <div className="ll2-dial-notes">
                    <MarginNote tone="pencil" className="ll2-dial-note">
                      turns all 64 together
                    </MarginNote>
                    <p className="ll2-dial-real">real g: 64 entries; one dial here</p>
                  </div>
                </div>
              </div>
            </div>

            <div className="ll2-readouts">
              <span className="ll2-chip">
                <span className="ll2-chip-k">mean</span>
                <span className="ll2-chip-v">{fmt2(stats.mean)}</span>
              </span>
              <span className="ll2-chip">
                <span className="ll2-chip-k">RMS</span>
                <span className="ll2-chip-v">{fmt2(stats.rms)}</span>
              </span>
              <span className="ll2-chip">
                <span className="ll2-chip-k">std</span>
                <span className="ll2-chip-v">{fmt2(stats.std)}</span>
              </span>
              <MarginNote tone="pencil" className="ll2-mean-note">
                mean 0.8 -&gt; 0.40, divided by 2
              </MarginNote>
            </div>
          </div>
          <p className="ll2-footer-stamp">canon row, real RMSNorm</p>
        </div>

        <div className="ll2-trace-sheet">
          <div className="ll2-trace-legend">
            <span>input row (pencil) -&gt; output row (ink)</span>
            <span>8 of 64 dims shown</span>
          </div>
          <svg
            viewBox={`0 0 ${TRACE_W} ${TRACE_H}`}
            className="ll2-trace"
            aria-hidden="true"
            focusable="false"
          >
            <line x1="18" y1={ZERO_Y} x2="542" y2={ZERO_Y} stroke="#6e675e" strokeWidth="1.3" strokeDasharray="5 5" opacity="0.55" />
            <polyline
              points={TRACE_IN_POINTS}
              fill="none"
              stroke="#6e675e"
              strokeWidth="2"
              strokeDasharray="2.5 4.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            {X.map((v, i) => (
              <circle
                key={i}
                cx={X_LEFT + i * X_STEP}
                cy={ZERO_Y - v * Y_SCALE}
                r="4.4"
                fill="#fbf7ee"
                stroke="#6e675e"
                strokeWidth="1.8"
              />
            ))}
            <path d={`M ${traceOutPoints.replace(/ /g, " L ")}`} fill="none" className="ll2-trace-out" stroke="#2f5d8c" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
            {out.map((v, i) => (
              <circle key={i} cx={X_LEFT + i * X_STEP} cy={ZERO_Y - v * Y_SCALE} r="4.8" fill="#2f5d8c" />
            ))}
            <g className="ll2-probe-ring" style={{ transform: `translate(${probeX}px, ${probeY}px)` }}>
              <circle r="11.5" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeDasharray="3 2.5" />
              <line x1="0" y1="12" x2="0" y2={TRACE_H - probeY - 6} stroke="#2f5d8c" strokeWidth="1.7" strokeDasharray="3 3" strokeLinecap="round" />
              <path
                d={`M -4 ${TRACE_H - probeY - 12} L 0 ${TRACE_H - probeY - 4} L 4 ${TRACE_H - probeY - 12}`}
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </g>
          </svg>
          <div className="ll2-tp-row" role="group" aria-label="Test points">
            {TP_IDS.map((i) => (
              <button
                key={i}
                type="button"
                ref={tpGroup.setRef(i)}
                tabIndex={tpGroup.tabIndex(i)}
                aria-pressed={tp === i}
                className={`ll2-tp-btn${tp === i ? " ll2-active" : ""}`}
                onClick={() => pickTp(i)}
                onKeyDown={tpGroup.onKeyDown}
              >
                TP {i + 1}
              </button>
            ))}
          </div>
          <p className="ll2-tp-readout">
            TP {tp + 1} · in {fmt2(X[tp])} -&gt; out {fmt2(out[tp])}
          </p>
        </div>

        <section className="ll2-check" aria-label="Check yourself">
          <p className="ll2-check-prompt">
            A row has mean 0.8 and RMS 2.0. After RMSNorm with γ = 1, its new mean is ___.
          </p>
          <div className="ll2-tiles" role="group" aria-label="Label tiles">
            {TILES.map((tile) => (
              <button
                key={tile.label}
                type="button"
                className={`ll2-tile${check === "solved" && tile.correct ? " ll2-solved" : ""}${
                  check === "miss" && missPick === tile.label ? " ll2-miss" : ""
                }`}
                aria-describedby="ll2-t1-status"
                onClick={() => pickTile(tile.label, tile.correct, tile.nudge)}
              >
                <span className="ll2-tile-num">{tile.label}</span>
                {check === "solved" && tile.correct && (
                  <span className="ll2-stamped">
                    <Tick />
                    stamped
                  </span>
                )}
                {check === "miss" && missPick === tile.label && (
                  <Squiggle className="ll2-tile-squiggle" />
                )}
              </button>
            ))}
          </div>
          {hadMiss && check !== "solved" && (
            <button type="button" className="ll2-showme" onClick={showMe}>
              Show me
            </button>
          )}
          <p
            id="ll2-t1-status"
            role="status"
            aria-live="polite"
            ref={statusRef}
            tabIndex={-1}
            className={`ll2-status${statusClass}`}
          >
            {liveMsg}
          </p>
        </section>
      </section>

      <section className="ll2-code" aria-label="Python: RMSNorm and LayerNorm">
        <CodeBlock label="llama3/norm.py" code={NORM_CODE} output={NORM_OUT} highlightLines={[6, 9]} />
        <ul className="ll2-points">
          <li>
            <Py>return g * x / np.sqrt(np.mean(x ** 2) + eps)</Py> (no <Py>x - x.mean()</Py>, no beta;{" "}
            <Py>g</Py> multiplies after the division, so mean and scale both keep their sign and
            shrink together).
          </li>
          <li>
            the <Py>layernorm</Py> line <Py>(x - x.mean()) / np.sqrt(x.var() + eps)</Py> (the centring
            Llama 3 dropped: its <Py>mean</Py> prints <Py>0.00</Py> while <Py>rmsnorm</Py> prints{" "}
            <Py>0.40</Py>). The printed <Py>nn.round(2)</Py> row{" "}
            <Py>[-0.95  1.25  1.65  0.35 -0.75  0.15  0.05  1.45]</Py> is the same row drawn on the
            scope.
          </li>
        </ul>
      </section>
    </div>
  );
}

function Underline() {
  return (
    <svg className="ll2-mode-underline" viewBox="0 0 120 8" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <path d="M2 5 C 24 2, 52 7, 78 4 S 106 4, 118 5" fill="none" stroke="#c8462f" strokeWidth="2.4" strokeLinecap="round" />
    </svg>
  );
}
