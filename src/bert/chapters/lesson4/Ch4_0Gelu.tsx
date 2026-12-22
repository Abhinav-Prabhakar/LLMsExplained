import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughArrow, roughLine } from "../../../lib/rough";
import { fmt2, fmt3, gelu, relu, silu, Rough, TickStamp, type Cutter } from "./parts";
import "./lesson.css";

const GELU_CODE = `import math
import numpy as np

def gelu(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))

xs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("GELU:", np.round(gelu(xs), 3).tolist())

rng = np.random.default_rng(0)
x = rng.normal(0, 1, (5, 64))                     # (T, 64) Tiny token rows
W1, W2 = rng.normal(0, 0.1, (64, 256)), rng.normal(0, 0.1, (256, 64))
h = gelu(x @ W1)                                  # widen to 256
y = h @ W2                                        # narrow back to 64
print("FFN:", x.shape, "->", h.shape, "->", y.shape)`;

const GELU_OUT = `GELU: [-0.046, -0.159, 0.0, 0.841, 1.954]
FFN: (5, 64) -> (5, 256) -> (5, 64)`;

const CUTTERS: Cutter[] = ["GELU", "ReLU", "SiLU"];

const XS = [-2.4, -1.5, -0.8, -0.2, 0.3, 1.0, 1.8, 2.6];
const CLAY: Record<Cutter, number[]> = {
  GELU: [-0.02, -0.1, -0.169, -0.084, 0.185, 0.841, 1.735, 2.588],
  ReLU: [0, 0, 0, 0, 0.3, 1.0, 1.8, 2.6],
  SiLU: [-0.2, -0.274, -0.248, -0.09, 0.172, 0.731, 1.545, 2.42],
};

const N_EMPTY = "Look at the clay strip at x = \u22121: two cutters leave a small negative dent.";
const N_RELU =
  "ReLU cuts every negative to 0.000 \u2014 look at the clay strip at x = \u22121 (GELU \u22120.159, SiLU \u22120.269).";
const N_GELU = "One more: at x = \u22121, SiLU gives \u22120.269. Tap SiLU too.";
const N_SILU = "One more: at x = \u22121, GELU gives \u22120.159. Tap GELU too.";
const OK_LINE =
  "Yes \u2014 GELU and SiLU keep a small negative dent (x = \u22121: \u22120.159 and \u22120.269); ReLU cuts negatives to 0.000. BERT uses GELU.";
const REVEAL =
  "GELU and SiLU let a little negativity through; ReLU gives 0.000 for every x < 0. BERT uses GELU.";

const VW = 360;
const VH = 208;
const PL = 38;
const PR = 348;
const PT = 18;
const PB = 178;
const PH = PB - PT;
const XMIN = -3;
const XMAX = 3;
const YMIN = -0.5;
const YMAX = 3.0;

const px = (v: number) => PL + ((v - XMIN) / (XMAX - XMIN)) * (PR - PL);
const py = (v: number) => PT + ((YMAX - v) / (YMAX - YMIN)) * PH;

const SAMPLES = Array.from({ length: 121 }, (_, i) => (i === 120 ? 3 : -3 + i * 0.05));
const curvePath = (fn: (x: number) => number) =>
  SAMPLES.map((x, i) => `${i === 0 ? "M" : "L"}${px(x).toFixed(2)},${py(fn(x)).toFixed(2)}`).join(" ");
const GELU_PATH = curvePath(gelu);
const SILU_PATH = curvePath(silu);
const RELU_PATH = `M${px(-3)},${py(0)} L${px(0)},${py(0)} L${px(3)},${py(3)}`;
const CURVE_PATH: Record<Cutter, string> = { GELU: GELU_PATH, ReLU: RELU_PATH, SiLU: SILU_PATH };

const fmtX = (v: number) => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(1);

function clayShape(v: number) {
  const zero = 38;
  if (v > 5e-4) {
    const h = Math.min(38, Math.max(5, v * 12));
    return { d: `M7,${zero} Q7,${zero - h} 20,${zero - h} Q33,${zero - h} 33,${zero} Z`, fill: "#E4C48D" };
  }
  if (v < -5e-4) {
    const d = Math.min(14, Math.max(2, Math.abs(v) * 32));
    return { d: `M7,${zero} Q7,${zero + d} 20,${zero + d} Q33,${zero + d} 33,${zero} Z`, fill: "#C99C5F" };
  }
  return { d: `M8,${zero - 4} H32 Q34,${zero - 4} 34,${zero} Q34,${zero + 3} 32,${zero + 3} H8 Q6,${zero + 3} 6,${zero} Q6,${zero - 4} 8,${zero - 4} Z`, fill: "#D8B57A" };
}

function Swatch({ name }: { name: Cutter }) {
  return (
    <svg className={`b4-0-swatch b4-0-swatch-${name.toLowerCase()}`} viewBox="0 0 36 12" aria-hidden="true">
      {name === "GELU" && <path d="M2,8 C10,8 14,4 20,3 L34,2.5" fill="none" strokeWidth="2.4" />}
      {name === "ReLU" && <path d="M2,8 H18 V3 L34,2" fill="none" strokeWidth="2.2" strokeDasharray="10 5" />}
      {name === "SiLU" && <path d="M2,8 C8,6 12,11 18,6 C22,3 28,3 34,2.5" fill="none" strokeWidth="2.2" strokeDasharray="2 4" />}
    </svg>
  );
}

export default function Ch4_0Gelu() {
  const [cutter, setCutter] = useState<Cutter>("GELU");
  const [probe, setProbe] = useState(-1.0);
  const [picked, setPicked] = useState<Cutter[]>([]);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [feedbackKind, setFeedbackKind] = useState<"idle" | "nudge" | "ok">("idle");
  const [liveSeq, setLiveSeq] = useState(0);

  const pv = Math.round(probe * 100) / 100;
  const vals: Record<Cutter, number> = { GELU: gelu(pv), ReLU: relu(pv), SiLU: silu(pv) };
  const valueText = `x = ${fmt2(pv)}; GELU ${fmt3(vals.GELU)}, ReLU ${fmt3(vals.ReLU)}, SiLU ${fmt3(vals.SiLU)}`;
  const kx = px(pv);
  const tagX = Math.min(Math.max(kx, 40), VW - 40);

  const setCutterSafe = (name: Cutter) => setCutter(name);
  const setProbeSafe = (v: number) => setProbe(Math.round(v * 100) / 100);

  const togglePick = (name: Cutter) => {
    setPicked((prev) => (prev.includes(name) ? prev.filter((x) => x !== name) : [...prev, name]));
    if (!solved) {
      setFeedback("");
      setFeedbackKind("idle");
    }
  };

  const announce = (text: string, kind: "nudge" | "ok") => {
    setFeedback(text);
    setFeedbackKind(kind);
    setLiveSeq((n) => n + 1);
  };

  const onCheck = () => {
    if (solved) {
      announce(`${OK_LINE} ${REVEAL}`, "ok");
      return;
    }
    const has = (n: Cutter) => picked.includes(n);
    if (picked.length === 0) announce(N_EMPTY, "nudge");
    else if (has("ReLU")) announce(N_RELU, "nudge");
    else if (picked.length === 1 && has("GELU")) announce(N_GELU, "nudge");
    else if (picked.length === 1 && has("SiLU")) announce(N_SILU, "nudge");
    else {
      setSolved(true);
      setFeedbackKind("ok");
      announce(`${OK_LINE} ${REVEAL}`, "ok");
    }
  };

  const liveText = feedback;
  const curveLabel = `Activation curves with the ${cutter} cutter selected, probe at x = ${fmt2(pv)}: GELU ${fmt3(vals.GELU)}, ReLU ${fmt3(vals.ReLU)}, SiLU ${fmt3(vals.SiLU)}.`;

  const clayVals = CLAY[cutter];

  const stripPx = (v: number) => 14 + ((v + 3) / 6) * 220;
  const stripPy = (v: number) => 50 - ((v + 0.5) / 3.5) * 38;
  const stripCurve = (fn: (x: number) => number) =>
    SAMPLES.filter((_, i) => i % 4 === 0)
      .map((x, i) => `${i === 0 ? "M" : "L"}${stripPx(x).toFixed(1)},${stripPy(fn(x)).toFixed(1)}`)
      .join(" ");
  const stripPaths: Record<Cutter, string> = {
    GELU: stripCurve(gelu),
    ReLU: `M${stripPx(-3)},${stripPy(0)} L${stripPx(0)},${stripPy(0)} L${stripPx(3)},${stripPy(3)}`,
    SiLU: stripCurve(silu),
  };

  return (
    <div className="b4-root b4-0">
      <p className="b4-prose">
        Inside each encoder layer, after attention and its LayerNorm, sit two dense matrices. The first widens each
        768-number token to 3,072; GELU bends every number — negatives get a small dent, positives pass almost
        untouched; the second narrows back to 768. ReLU would chop negatives to zero. GELU&apos;s soft curve is one of
        BERT&apos;s switches.
      </p>

      <div className="b4-0-backboard">
        <span className="b4-0-tape-strip b4-0-tape-dims">768 → 3,072 → 768</span>
        <span className="b4-0-tape-strip b4-0-tape-shapes">(5, 64) → (5, 256) → (5, 64)</span>
      </div>

      <div className="b4-0-upper">
        <div className="b4-0-easel">
          <svg className="b4-0-easel-svg" viewBox="0 0 360 300" aria-hidden="true" focusable="false">
            <Rough
              paths={[
                ...roughLine(42, 226, 18, 292, { seed: "b4-0-card-l", stroke: "#8a6a3f", strokeWidth: 5, roughness: 1.2 }),
                ...roughLine(318, 226, 342, 292, { seed: "b4-0-card-r", stroke: "#8a6a3f", strokeWidth: 5, roughness: 1.2 }),
                ...roughLine(40, 250, 320, 250, { seed: "b4-0-card-bar", stroke: "#8a6a3f", strokeWidth: 4, roughness: 1.1 }),
              ]}
            />
          </svg>
          <div className="b4-0-card">
            <div className="b4-0-legend" role="list" aria-label="Curve legend">
              {CUTTERS.map((name) => (
                <span
                  key={name}
                  role="listitem"
                  className={`b4-0-legend-item${cutter === name ? " is-selected" : ""}`}
                >
                  <Swatch name={name} />
                  <span className="b4-0-legend-name">{name}</span>
                  {cutter === name && <span className="b4-0-legend-sel">selected</span>}
                </span>
              ))}
            </div>
            <svg
              className="b4-0-curve-svg"
              viewBox={`0 0 ${VW} ${VH}`}
              role="img"
              aria-label={curveLabel}
            >
              <g className="b4-0-gridlines" aria-hidden="true">
                {[1, 2, 3].map((t) => (
                  <line key={`h${t}`} x1={PL} y1={py(t)} x2={PR} y2={py(t)} />
                ))}
                {[-2, -1, 1, 2].map((t) => (
                  <line key={`v${t}`} x1={px(t)} y1={PT} x2={px(t)} y2={PB} />
                ))}
              </g>
              <Rough
                paths={[
                  ...roughLine(PL, PB, PR, PB, { seed: "b4-0-axis", stroke: "#6e675e", strokeWidth: 1.4, roughness: 0.9 }),
                  ...roughLine(PL, PT, PL, PB, { seed: "b4-0-axis-y", stroke: "#6e675e", strokeWidth: 1.4, roughness: 0.9 }),
                ]}
              />
              <line className="b4-0-zero" x1={PL} y1={py(0)} x2={PR} y2={py(0)} />
              <g className="b4-0-axis-text" aria-hidden="true">
                {[-3, -2, -1, 0, 1, 2, 3].map((t) => (
                  <g key={`xt${t}`}>
                    <line className="b4-0-tickmark" x1={px(t)} y1={PB} x2={px(t)} y2={PB + 4} />
                    <text x={px(t)} y={PB + 16} textAnchor="middle">
                      {t < 0 ? `\u2212${Math.abs(t)}` : t}
                    </text>
                  </g>
                ))}
                {[0, 1, 2, 3].map((t) => (
                  <g key={`yt${t}`}>
                    <line className="b4-0-tickmark" x1={PL - 4} y1={py(t)} x2={PL} y2={py(t)} />
                    <text x={PL - 8} y={py(t) + 3.5} textAnchor="end">
                      {t}
                    </text>
                  </g>
                ))}
              </g>

              <defs>
                <clipPath id="b4-0-plot-clip">
                  <rect x={PL - 2} y={PT - 4} width={PR - PL + 4} height={PH + 16} />
                </clipPath>
              </defs>

              <g className="b4-0-curves" clipPath="url(#b4-0-plot-clip)" aria-hidden="true">
                <path className="b4-0-underlay" d={CURVE_PATH[cutter]} fill="none" />
                {CUTTERS.map((name) => (
                  <path
                    key={name}
                    className={`b4-0-curve b4-0-curve-${name.toLowerCase()}${cutter === name ? " is-selected" : ""}`}
                    d={CURVE_PATH[name]}
                    fill="none"
                  />
                ))}
              </g>

              <g aria-hidden="true">
                <Rough
                  paths={roughArrow(px(-2.1), py(1.72), px(-0.88), py(0.08), {
                    seed: "b4-0-arrow-neg",
                    stroke: "#6e675e",
                    strokeWidth: 1.3,
                    roughness: 1.2,
                  })}
                />
                <text className="b4-0-svg-note" x={px(-2.92)} y={py(2.16)}>
                  negatives keep a dent
                </text>
              </g>

              <g className="b4-0-proberule" aria-hidden="true">
                <line x1={kx} y1={PT} x2={kx} y2={PB} />
                <circle
                  className={cutter === "GELU" ? "is-selected" : ""}
                  cx={kx}
                  cy={py(vals.GELU)}
                  r={cutter === "GELU" ? 5 : 3.4}
                />
                <circle
                  className={cutter === "ReLU" ? "is-selected" : ""}
                  cx={kx}
                  cy={py(vals.ReLU)}
                  r={cutter === "ReLU" ? 5 : 3.4}
                />
                <circle
                  className={cutter === "SiLU" ? "is-selected" : ""}
                  cx={kx}
                  cy={py(vals.SiLU)}
                  r={cutter === "SiLU" ? 5 : 3.4}
                />
                <g className="b4-0-probe-tag" style={{ transform: `translate(${tagX}px, 2px)` }}>
                  <rect x={-32} y={0} width={64} height={17} rx={3} />
                  <text x={0} y={12.5} textAnchor="middle">
                    x = {fmt2(pv)}
                  </text>
                </g>
              </g>
            </svg>
          </div>
        </div>

        <div className="b4-0-probe-panel">
          <div className="b4-0-probe-wrap">
            <div className="b4-0-mono-x">x = {fmt2(pv)}</div>
            <Slider
              id="b4-0-probe"
              label="Curve probe"
              min={-3}
              max={3}
              step={0.05}
              value={pv}
              onChange={setProbeSafe}
              minLabel="−3"
              maxLabel="3"
              valueText={valueText}
            />
          </div>
          <div className="b4-0-readouts" role="list" aria-label="Activation values at the probe">
            {CUTTERS.map((name) => (
              <div key={name} role="listitem" className="b4-0-readout">
                <Swatch name={name} />
                <span className="b4-0-readout-text">
                  {name} {fmt3(vals[name])}
                </span>
              </div>
            ))}
          </div>
          <div className="b4-0-notes">
            <span className="b4-0-note">GELU is exact erf here</span>
            <span className="b4-0-note">tanh approximation agrees to ~0.001</span>
          </div>
        </div>

        <div className="b4-0-strip280">
          <svg className="b4-0-strip-svg" viewBox="0 0 248 64" role="img" aria-label={curveLabel}>
            <line className="b4-0-strip-axis" x1={14} y1={50} x2={234} y2={50} />
            <line className="b4-0-strip-zero" x1={14} y1={stripPy(0)} x2={234} y2={stripPy(0)} />
            <path className="b4-0-strip-curve b4-0-curve-gelu" d={stripPaths.GELU} fill="none" />
            <path className="b4-0-strip-curve b4-0-curve-relu" d={stripPaths.ReLU} fill="none" />
            <path className="b4-0-strip-curve b4-0-curve-silu" d={stripPaths.SiLU} fill="none" />
            <line
              className="b4-0-strip-pin"
              x1={stripPx(pv)}
              y1={6}
              x2={stripPx(pv)}
              y2={56}
            />
            <circle cx={stripPx(pv)} cy={stripPy(vals[cutter])} r={4.6} className="b4-0-strip-dot" />
            <text x={14} y={62} className="b4-0-strip-lbl">−3</text>
            <text x={124} y={62} className="b4-0-strip-lbl" textAnchor="middle">0</text>
            <text x={234} y={62} className="b4-0-strip-lbl" textAnchor="end">3</text>
          </svg>
          <div className="b4-0-chips">
            {CUTTERS.map((name) => (
              <span key={name} className="b4-0-chip">
                <Swatch name={name} />
                <span>
                  {name} {fmt3(vals[name])}
                </span>
              </span>
            ))}
          </div>
        </div>
      </div>

      <div className="b4-0-bench">
        <svg className="b4-0-bench-svg" viewBox="0 0 608 26" preserveAspectRatio="none" aria-hidden="true">
          <Rough
            paths={[
              ...roughLine(4, 8, 604, 6, { seed: "b4-0-bench", stroke: "#8a6a3f", strokeWidth: 2, roughness: 1.2 }),
              ...roughLine(4, 19, 604, 20, { seed: "b4-0-bench-2", stroke: "#8a6a3f", strokeWidth: 1.8, roughness: 1.3 }),
            ]}
          />
        </svg>
        <div className="b4-0-bench-inner">
          <div className="b4-0-cutters" role="group" aria-label="Choose a cutter">
            {CUTTERS.map((name) => (
              <button
                key={name}
                type="button"
                className={`b4-0-cutter${cutter === name ? " is-selected" : ""}`}
                aria-pressed={cutter === name}
                onClick={() => setCutterSafe(name)}
              >
                <svg className="b4-0-cutter-svg" viewBox="0 0 72 56" aria-hidden="true" focusable="false">
                  <rect className="b4-0-cutter-handle" x={13} y={36} width={46} height={15} rx={4} />
                  {name === "GELU" && (
                    <>
                      <path className="b4-0-cutter-blade" d="M14,40 L14,26 C14,10 24,5 36,5 C48,5 58,10 58,26 L58,40 Z" />
                      <path className="b4-0-cutter-cut" d="M22,37 L22,26 C22,16 28,13 36,13 C44,13 50,16 50,26 L50,37" />
                    </>
                  )}
                  {name === "ReLU" && (
                    <>
                      <path className="b4-0-cutter-blade" d="M12,40 L12,18 L36,18 L36,8 L60,8 L60,40 Z" />
                      <path className="b4-0-cutter-cut" d="M20,36 L20,25 L44,25 L44,15 L52,15 L52,36" />
                    </>
                  )}
                  {name === "SiLU" && (
                    <>
                      <path
                        className="b4-0-cutter-blade"
                        d="M13,40 C13,26 25,28 25,20 C25,12 37,10 40,14 C45,20 46,28 58,26 L58,40 Z"
                      />
                      <path
                        className="b4-0-cutter-cut"
                        d="M21,36 C21,28 31,29 31,22 C31,17 38,16 41,19 C45,24 48,33 51,35"
                      />
                    </>
                  )}
                </svg>
                <span className="b4-0-cutter-name">{name}</span>
              </button>
            ))}
          </div>

          <div className="b4-0-sheet">
            <div className="b4-0-sheet-label">8 pre-activations</div>
            <div className="b4-0-clay" role="list" aria-label="Clay strip of eight pre-activations">
              {XS.map((x, i) => {
                const v = clayVals[i];
                const shape = clayShape(v);
                return (
                  <div className="b4-0-clay-cell" role="listitem" key={`${cutter}-${x}`}>
                    <span className="b4-0-clay-x">{fmtX(x)}</span>
                    <svg className="b4-0-clay-svg" viewBox="0 0 40 58" aria-hidden="true" focusable="false">
                      <line className="b4-0-clay-zero" x1={4} y1={38} x2={36} y2={38} />
                      <path
                        className="b4-0-clay-path"
                        d={shape.d}
                        style={{ fill: shape.fill }}
                        stroke="#5a4a33"
                        strokeWidth={1.3}
                      />
                      {Math.abs(v) <= 5e-4 && (
                        <line className="b4-0-clay-scrape" x1={15} y1={35} x2={24} y2={32} />
                      )}
                    </svg>
                    <span className="b4-0-clay-val">{fmt3(v)}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      <div className="b4-0-check">
        <p className="b4-0-prompt">Tap every activation that lets a negative input through with a non-zero output.</p>
        <div
          className="b4-0-check-row"
          role="group"
          aria-label="Tap every activation that lets a negative input through with a non-zero output."
        >
          <div className="b4-0-tags">
            {CUTTERS.map((name) => (
              <button
                key={name}
                type="button"
                className={`b4-0-tag${picked.includes(name) ? " is-picked" : ""}`}
                aria-pressed={picked.includes(name)}
                onClick={() => togglePick(name)}
              >
                {name}
              </button>
            ))}
          </div>
          <button type="button" className="b4-0-check-btn" onClick={onCheck}>
            Check
          </button>
          {solved && <TickStamp className="b4-0-check-tick" />}
        </div>
        <div className="b4-0-feedback">
          {feedbackKind === "ok" && feedback ? (
            <>
              <p className="b4-0-feedback-line">{OK_LINE}</p>
              <p className="b4-0-feedback-line">{REVEAL}</p>
            </>
          ) : feedback ? (
            <p className="b4-0-feedback-line">{feedback}</p>
          ) : null}
        </div>
        <div className="b4-live" role="status" aria-live="polite">
          {liveText ? <span key={liveSeq}>{liveText}</span> : null}
        </div>
      </div>

      <div className="b4-0-code">
        <p className="b4-point">
          Point at <Py>0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))</Py> — exact GELU via <Py>math.erf</Py>, not the tanh
          approximation; and <Py>h = gelu(x @ W1)</Py>, <Py>y = h @ W2</Py> — widen 64 → 256, bend, narrow 256 → 64,
          one token row at a time (this is not attention over other tokens).
        </p>
        <CodeBlock code={GELU_CODE} label="gelu.py" highlightLines={[6, 14, 15]} output={GELU_OUT} />
      </div>
    </div>
  );
}
