import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Toggle } from "../../../components/Toggle";
import { Slider } from "../../../components/Slider";
import { roughArrow, roughEllipse, roughLine } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { ROUTER } from "../../data";
import { clamp, gateStats, round1, softmax2 } from "./parts";
import "./lesson.css";

const Z0_DEFAULT: number = ROUTER.logits[0];
const Z2: number = ROUTER.logits[2];
const Z_MIN = 0.5;
const Z_MAX = 4.0;

const L = 44;
const R = 332;
const T = 26;
const B = 186;
const xOf = (z: number) => L + ((z - Z_MIN) / (Z_MAX - Z_MIN)) * (R - L);
const yOf = (g: number) => B - g * (B - T);

const CURVE = Array.from({ length: 48 }, (_, i) => {
  const z = Z_MIN + ((Z_MAX - Z_MIN) * i) / 47;
  const g = softmax2(z, Z2)[0];
  return { x: xOf(z), y: yOf(g) };
});
const CURVE_POINTS = CURVE.map((p) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
const CURVE_END = CURVE[CURVE.length - 1];

const AXIS_X = roughLine(L, B, R + 4, B, {
  seed: "mx5-1-axis-x",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});
const AXIS_Y = roughLine(L, B, L, T - 5, {
  seed: "mx5-1-axis-y",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});

const Y_TICKS = [
  { g: 0, label: "0" },
  { g: 0.5, label: "0.5" },
  { g: 1, label: "1" },
].map((tk, i) => ({
  ...tk,
  y: yOf(tk.g),
  path: roughLine(L - 6, yOf(tk.g), L, yOf(tk.g), {
    seed: `mx5-1-ytick-${i}`,
    stroke: "#6E675E",
    strokeWidth: 1.5,
  }),
}));

const X_TICKS = [
  { z: Z_MIN, label: "0.5" },
  { z: Z0_DEFAULT, label: "2.1" },
  { z: Z_MAX, label: "4.0" },
].map((tk, i) => ({
  ...tk,
  x: xOf(tk.z),
  path: roughLine(xOf(tk.z), B, xOf(tk.z), B + 6, {
    seed: `mx5-1-xtick-${i}`,
    stroke: "#6E675E",
    strokeWidth: 1.5,
  }),
}));

const ANCHOR_POST = roughLine(CURVE_END.x + 1, CURVE_END.y + 2, CURVE_END.x + 1, CURVE_END.y + 30, {
  seed: "mx5-1-anchor",
  stroke: "#23201C",
  strokeWidth: 2,
});
const ANCHOR_BAR = roughLine(CURVE_END.x - 5, CURVE_END.y + 8, CURVE_END.x + 7, CURVE_END.y + 8, {
  seed: "mx5-1-anchor-bar",
  stroke: "#23201C",
  strokeWidth: 2,
});
const FLAG_POLE = roughLine(L, CURVE[0].y, L, CURVE[0].y - 28, {
  seed: "mx5-1-flag",
  stroke: "#23201C",
  strokeWidth: 1.8,
});

const SLIP_CIRCLE = roughEllipse(48, 25, 88, 41, {
  seed: "mx5-1-slip-a",
  stroke: "#D4AC1E",
  strokeWidth: 2.6,
  roughness: 2.1,
});
const SLIP_UNDER_B = roughLine(9, 42, 87, 41, {
  seed: "mx5-1-slip-b",
  stroke: "#6E675E",
  strokeWidth: 1.6,
  roughness: 1.4,
});
const SLIP_UNDER_C = roughLine(9, 42, 87, 41, {
  seed: "mx5-1-slip-c",
  stroke: "#6E675E",
  strokeWidth: 1.6,
  roughness: 1.4,
});

const SLIPS = [
  { id: "s", label: "0.235" },
  { id: "g", label: "0.622" },
  { id: "o", label: "0.378" },
] as const;

const REVEAL_S = "0.235 = g(1−g) = 0.622 × 0.378. The cross-logit slope dg0/dz2 is −0.235.";
const NUDGE_G = "That's the gate itself; the slope is smaller: g(1−g).";
const NUDGE_O = "That's the other gate's value. Multiply g by (1−g), not take 1−g.";

const GATE_PY = `import numpy as np

def softmax2(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z = np.array([2.1, 1.6])                     # selected top-2 router logits
g = softmax2(z)
eps = 1e-5
fd = (softmax2(z + [eps, 0])[0] - softmax2(z - [eps, 0])[0]) / (2 * eps)
print("gates:", np.round(g, 4).tolist())
print("dg0/dz0:", round(float(g[0] * (1 - g[0])), 4), "finite diff:", round(float(fd), 4))
print("dg0/dz2:", round(float(-g[0] * g[1]), 4))`;

const GATE_OUT = `gates: [0.6225, 0.3775]
dg0/dz0: 0.235 finite diff: 0.235
dg0/dz2: -0.235`;

function Tick({ className = "" }: { className?: string }) {
  return (
    <svg className={`mx5-tick ${className}`.trim()} viewBox="0 0 20 18" aria-hidden="true" focusable="false">
      <path className="mx5-tick-halo" d="M3 10 L8 15 L17 3" />
      <path className="mx5-tick-line" d="M3 10 L8 15 L17 3" />
    </svg>
  );
}

export default function Ch5_1GateGrad() {
  const reduced = usePrefersReducedMotion();
  const [z0, setZ0] = useState<number>(Z0_DEFAULT);
  const [dispZ0, setDispZ0] = useState<number>(Z0_DEFAULT);
  const [showFinite, setShowFinite] = useState(false);
  const [checkPick, setCheckPick] = useState<"s" | "g" | "o" | null>(null);
  const [checkSeq, setCheckSeq] = useState(0);
  const dispRef = useRef<number>(Z0_DEFAULT);

  const stats = gateStats(z0, Z2);
  const shownZ = reduced ? z0 : dispZ0;
  const disp = gateStats(shownZ, Z2);

  useEffect(() => {
    if (reduced) {
      dispRef.current = z0;
      setDispZ0(z0);
      return;
    }
    const from = dispRef.current;
    const to = z0;
    if (Math.abs(from - to) < 1e-9) return;
    let raf = 0;
    const start = performance.now();
    const dur = 200;
    const step = (now: number) => {
      const k = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - k, 3);
      const v = from + (to - from) * eased;
      dispRef.current = v;
      setDispZ0(v);
      if (k < 1) raf = window.requestAnimationFrame(step);
      else dispRef.current = to;
    };
    raf = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(raf);
  }, [z0, reduced]);

  const setZ = (v: number) => setZ0(clamp(round1(v), Z_MIN, Z_MAX));
  const solved = checkPick === "s";
  const feedback =
    checkPick === "s" ? REVEAL_S : checkPick === "g" ? NUDGE_G : checkPick === "o" ? NUDGE_O : null;

  const qBase = `z0 ${z0.toFixed(1)}: g0 ${stats.g0.toFixed(4)}, g2 ${stats.g2.toFixed(4)}; dg0/dz0 ${stats.d0.toFixed(
    4
  )}, dg0/dz2 ${stats.dCross.toFixed(4)}`;
  const liveReadout = showFinite ? `${qBase}; finite difference ${stats.fd.toFixed(4)}` : qBase;

  // Geometry at the tweened z0 so the knot and triangle glide smoothly.
  const K = { x: xOf(shownZ), y: yOf(disp.g0) };
  const runDir = shownZ <= 3 ? 1 : -1;
  const pxPerZ = (R - L) / (Z_MAX - Z_MIN);
  const V = { x: K.x + runDir * pxPerZ, y: K.y };
  const dyRise = -disp.d0 * runDir * (B - T);
  const Tp = { x: V.x, y: V.y + dyRise };
  const rise = disp.d0 * runDir;
  const dirY = Math.sign(dyRise) || 1;
  const sq = {
    ax: V.x - runDir * 7,
    ay: V.y + dirY * 7,
  };
  const tangentZ1 = clamp(shownZ - 0.9, Z_MIN, Z_MAX);
  const tangentZ2 = clamp(shownZ + 0.9, Z_MIN, Z_MAX);
  const tangentG1 = disp.g0 + disp.d0 * (tangentZ1 - shownZ);
  const tangentG2 = disp.g0 + disp.d0 * (tangentZ2 - shownZ);

  const knotRing = roughEllipse(K.x, K.y, 20, 20, {
    seed: "mx5-1-knot",
    stroke: "#C8462F",
    strokeWidth: 2.4,
    roughness: 1.2,
  });
  const pushArrow = roughArrow(K.x - runDir * 36, K.y + 30, K.x - runDir * 9, K.y + 8, {
    seed: "mx5-1-push",
    stroke: "#6E675E",
    strokeWidth: 1.6,
  });

  const knotText = `knot · g0 ${disp.g0.toFixed(4)}`;
  const knotTag = {
    x: clamp(K.x, 84, 270),
    y: clamp(K.y - 24, 42, 170),
    w: knotText.length * 6.3 + 14,
  };
  const runLabelX = (K.x + V.x) / 2;
  const runLabelY = K.y + (dyRise > 0 ? -9 : 17);
  const riseLabelY = (V.y + Tp.y) / 2 + 4;
  const scratchX = runDir > 0 ? clamp(V.x, 74, 330) : clamp(V.x, 74, 236);
  const scratchY = K.y + 30;
  const pushX = clamp(K.x - runDir * 36, 64, 296);
  const pushY = clamp(K.y + 44, 46, 178);

  const pickCheck = (id: "s" | "g" | "o") => {
    setCheckPick(id);
    setCheckSeq((s) => s + 1);
  };

  return (
    <div className="mx5-scene mx5-1">
      <div className="mx5-prose">
        <p>
          Two logits survive the top-2 cut, so the gate is a two-way softmax. With z2 fixed at 1.6, raising z0 climbs
          the S-curve.
        </p>
      </div>

      <div className="mx5-1-board">
        <div className="mx5-1-trackwrap">
          <div className="mx5-1-track">
            <svg
              className="mx5-1-svg"
              viewBox="0 0 360 240"
              preserveAspectRatio="xMidYMid meet"
              role="img"
              aria-label={`Tug-of-war S-curve: at z0 ${z0.toFixed(1)}, gate g0 is ${stats.g0.toFixed(
                4
              )}, slope dg0/dz0 is ${stats.d0.toFixed(4)}.`}
            >
              <ellipse className="mx5-1-smudge" cx="120" cy="120" rx="62" ry="18" />
              <ellipse className="mx5-1-smudge" cx="242" cy="72" rx="48" ry="14" />

              {AXIS_X.map((p, i) => (
                <path key={`ax${i}`} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              {AXIS_Y.map((p, i) => (
                <path key={`ay${i}`} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              {Y_TICKS.map((tk) => (
                <g key={tk.label}>
                  {tk.path.map((p, i) => (
                    <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
                  ))}
                  <text className="mx5-1-ticklab" x={L - 10} y={tk.y + 4} textAnchor="end">
                    {tk.label}
                  </text>
                </g>
              ))}
              {X_TICKS.map((tk) => (
                <g key={tk.label}>
                  {tk.path.map((p, i) => (
                    <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
                  ))}
                  <text className="mx5-1-ticklab" x={tk.x} y={B + 20} textAnchor="middle">
                    {tk.label}
                  </text>
                </g>
              ))}
              <text className="mx5-1-axislab" x={L} y={15} textAnchor="middle">
                g0
              </text>
              <text className="mx5-1-axislab" x={R + 2} y={228} textAnchor="end">
                z0
              </text>

              <circle className="mx5-1-unchosen" cx="76" cy="70" r="15" />
              <text className="mx5-1-note-text" x="56" y="42">
                unchosen: 0 from CE
              </text>

              <polyline className="mx5-1-rope-shadow" points={CURVE_POINTS} />
              <polyline className="mx5-1-rope" points={CURVE_POINTS} />
              <polyline className="mx5-1-rope-twist" points={CURVE_POINTS} />
              <polyline className="mx5-1-curve-dust" points={CURVE_POINTS} />
              <polyline className="mx5-1-curve" points={CURVE_POINTS} />

              {FLAG_POLE.map((p, i) => (
                <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              <path
                className="mx5-1-flagcloth"
                d={`M ${L} ${CURVE[0].y - 28} L ${L + 22} ${CURVE[0].y - 22} L ${L} ${CURVE[0].y - 16} Z`}
              />
              <text className="mx5-1-note-text" x={L + 4} y={CURVE[0].y - 34}>
                pull z0
              </text>

              {ANCHOR_POST.map((p, i) => (
                <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              {ANCHOR_BAR.map((p, i) => (
                <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              <text className="mx5-1-note-text" x={CURVE_END.x + 2} y={CURVE_END.y + 46} textAnchor="end">
                pull z2 = 1.6
              </text>

              <line
                className="mx5-1-tangent"
                x1={xOf(tangentZ1)}
                y1={yOf(tangentG1)}
                x2={xOf(tangentZ2)}
                y2={yOf(tangentG2)}
              />
              <path
                className="mx5-1-triangle"
                d={`M ${K.x.toFixed(2)} ${K.y.toFixed(2)} L ${V.x.toFixed(2)} ${V.y.toFixed(2)} L ${Tp.x.toFixed(
                  2
                )} ${Tp.y.toFixed(2)}`}
              />
              <path
                className="mx5-1-square"
                d={`M ${sq.ax.toFixed(2)} ${V.y.toFixed(2)} L ${sq.ax.toFixed(2)} ${sq.ay.toFixed(2)} L ${V.x.toFixed(
                  2
                )} ${sq.ay.toFixed(2)}`}
              />
              <text className="mx5-1-leglab" x={runLabelX} y={runLabelY} textAnchor="middle">
                run {runDir.toFixed(1)}
              </text>
              <text
                className="mx5-1-leglab"
                x={V.x - runDir * 6}
                y={riseLabelY}
                textAnchor={runDir > 0 ? "end" : "start"}
              >
                rise {rise.toFixed(3)}
              </text>
              <text
                className="mx5-1-leglab"
                x={scratchX}
                y={scratchY}
                textAnchor={runDir > 0 ? "end" : "start"}
              >
                rise / run = {disp.d0.toFixed(3)}
              </text>

              {pushArrow.map((p, i) => (
                <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              <text
                className="mx5-1-note-text"
                x={pushX}
                y={pushY}
                textAnchor={runDir > 0 ? "end" : "start"}
              >
                push hard logit down
              </text>

              <rect
                className="mx5-1-knot-tagbg"
                x={knotTag.x - knotTag.w / 2}
                y={knotTag.y - 14}
                width={knotTag.w}
                height={19}
                rx={3}
              />
              <text className="mx5-1-knot-tag" x={knotTag.x} y={knotTag.y} textAnchor="middle">
                {knotText}
              </text>

              {knotRing.map((p, i) => (
                <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />
              ))}
              <circle className="mx5-1-knot-dot" cx={K.x} cy={K.y} r="3.4" />
            </svg>
          </div>
          <div className="mx5-prose mx5-1-p2">
            <p>
              At the knot, slope <code className="mx5-inline">g0(1 − g0) = 0.235</code>: a small z0 push moves g0 by
              0.235 times the push; a z2 push gives −0.235.
            </p>
          </div>
        </div>

        <div className="mx5-1-side">
          <div className="mx5-1-readouts" role="group" aria-label="Gate readouts">
            <div className="mx5-1-read">
              <span className="mx5-1-rlab">g0</span>
              <span className="mx5-1-rval">{stats.g0.toFixed(4)}</span>
            </div>
            <div className="mx5-1-read">
              <span className="mx5-1-rlab">g2</span>
              <span className="mx5-1-rval">{stats.g2.toFixed(4)}</span>
            </div>
            <div className="mx5-1-read">
              <span className="mx5-1-rlab">dg0/dz0</span>
              <span className="mx5-1-rval">{stats.d0.toFixed(4)}</span>
            </div>
            <div className="mx5-1-read">
              <span className="mx5-1-rlab">dg0/dz2</span>
              <span className="mx5-1-rval">{stats.dCross.toFixed(4)}</span>
            </div>
          </div>

          {showFinite && (
            <div className="mx5-1-finite">
              <p className="mx5-1-fineline">
                ε = 1e-5: (g0(z0 + ε) − g0(z0 − ε)) / 2ε = {stats.fd.toFixed(4)}
              </p>
              <p className="mx5-1-fineline">matches g0(1 − g0) = {stats.d0.toFixed(4)}</p>
              <span className="mx5-1-stamp">checked</span>
            </div>
          )}
        </div>

        <div className="mx5-1-checks">
          <div className="mx5-prose">
            <p>
              Gradient descent moves the other way, nudging an over-blamed gate down. Unchosen logits sit outside this
              softmax: from this token's cross-entropy, zero gradient.
            </p>
          </div>
          <p className="mx5-1-q">g = 0.622. How fast does g change when z0 rises slightly?</p>
          <div className="mx5-1-slips" role="group" aria-label="Check readings">
            {SLIPS.map((s) => {
              const picked = checkPick === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`mx5-1-slip${picked ? " mx5-is-picked" : ""}${picked && solved ? " mx5-is-right" : ""}`}
                  aria-pressed={picked}
                  onClick={() => pickCheck(s.id)}
                >
                  <span>{s.label}</span>
                  {solved && s.id === "s" && <Tick className="mx5-1-sliptick" />}
                  {solved && s.id === "s" && (
                    <svg
                      className="mx5-1-slipmark"
                      viewBox="0 0 96 50"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      {SLIP_CIRCLE.map((p, i) => (
                        <path
                          key={i}
                          d={p.d}
                          fill="none"
                          stroke={p.stroke}
                          strokeWidth={p.strokeWidth}
                          vectorEffect="non-scaling-stroke"
                        />
                      ))}
                    </svg>
                  )}
                  {picked && !solved && s.id === "g" && (
                    <svg
                      className="mx5-1-slipmark"
                      viewBox="0 0 96 50"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      {SLIP_UNDER_B.map((p, i) => (
                        <path
                          key={i}
                          d={p.d}
                          fill="none"
                          stroke={p.stroke}
                          strokeWidth={p.strokeWidth}
                          vectorEffect="non-scaling-stroke"
                        />
                      ))}
                    </svg>
                  )}
                  {picked && !solved && s.id === "o" && (
                    <svg
                      className="mx5-1-slipmark"
                      viewBox="0 0 96 50"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      {SLIP_UNDER_C.map((p, i) => (
                        <path
                          key={i}
                          d={p.d}
                          fill="none"
                          stroke={p.stroke}
                          strokeWidth={p.strokeWidth}
                          vectorEffect="non-scaling-stroke"
                        />
                      ))}
                    </svg>
                  )}
                </button>
              );
            })}
          </div>
          <div className="mx5-1-live" aria-live="polite" aria-atomic="false">
            <span className="mx5-sr" key={liveReadout}>
              {liveReadout}
            </span>
            {feedback && (
              <p
                key={checkSeq}
                className={`g-feedback mx5-1-fb ${solved ? "g-feedback-good" : "g-feedback-nudge"}`}
              >
                {feedback}
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="mx5-1-controls">
        <div className="mx5-1-sliderrow">
          <button
            type="button"
            className="doodle-btn mx5-1-stepbtn mx5-1-minus"
            disabled={z0 <= Z_MIN + 1e-6}
            onClick={() => setZ(z0 - 0.1)}
          >
            -0.1
          </button>
          <div className="mx5-1-sliderbox">
            <Slider
              id="mx5-z0"
              label="z0 · expert 0's router logit"
              min={Z_MIN}
              max={Z_MAX}
              step={0.1}
              value={z0}
              onChange={setZ}
              minLabel="0.5"
              maxLabel="4.0"
              valueText={`z0 ${z0.toFixed(1)}`}
            />
          </div>
          <button
            type="button"
            className="doodle-btn mx5-1-stepbtn mx5-1-plus"
            disabled={z0 >= Z_MAX - 1e-6}
            onClick={() => setZ(z0 + 0.1)}
          >
            +0.1
          </button>
        </div>
        <div className="mx5-1-auxrow">
          <span className="mx5-1-z2">z2 = {Z2.toFixed(1)}</span>
          <button type="button" className="mx5-textbtn" onClick={() => setZ(Z0_DEFAULT)}>
            Reset to {Z0_DEFAULT.toFixed(1)}
          </button>
          <div className="mx5-1-toggle">
            <span className="mx5-toggle-label">Finite-difference check (ε=1e-5)</span>
            <Toggle
              id="mx5-1-finite-toggle"
              label="Finite-difference check (ε=1e-5)"
              checked={showFinite}
              onChange={setShowFinite}
              offText="off"
              onText="on"
            />
          </div>
        </div>
      </div>

      <CodeBlock code={GATE_PY} label="gate_grad.py" output={GATE_OUT} className="mx5-code" />
      <p className="mx5-bridge">Next: AdamW steps every weight while load is watched.</p>
    </div>
  );
}
