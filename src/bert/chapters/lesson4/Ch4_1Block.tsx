import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughEllipse, roughLine } from "../../../lib/rough";
import { Rough, TickStamp } from "./parts";
import "./lesson.css";

const BLOCK_CODE = `import math
import numpy as np

def gelu(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0)))

def layernorm(x, g, b, eps=1e-12):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def block(x, p, H=2):
    B, T, C = x.shape
    D = C // H
    q = (x @ p["Wq"]).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    k = (x @ p["Wk"]).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    v = (x @ p["Wv"]).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    m = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    x = layernorm(x + m @ p["Wo"], p["g1"], p["b1"])               # attention + add + LN
    h = gelu(x @ p["W1"] + p["c1"])
    x = layernorm(x + h @ p["W2"] + p["c2"], p["g2"], p["b2"])    # FFN + add + LN
    return x

rng = np.random.default_rng(0)
B, T, C, I = 2, 4, 16, 32
x = rng.normal(0, 1, (B, T, C))
mat = lambda n, m: rng.normal(0, 0.2, (n, m))
p = dict(Wq=mat(C, C), Wk=mat(C, C), Wv=mat(C, C), Wo=mat(C, C), W1=mat(C, I), c1=np.zeros(I),
         W2=mat(I, C), c2=np.zeros(C), g1=np.ones(C), b1=np.zeros(C), g2=np.ones(C), b2=np.zeros(C))
for _ in range(2):
    x = block(x, p)
rows = x.reshape(-1, C)
print(x.shape, "| max |mean|", round(float(abs(rows.mean(1)).max()), 3), "| std", round(float(rows.std(1).min()), 3), round(float(rows.std(1).max()), 3))`;

const BLOCK_OUT = `(2, 4, 16) | max |mean| 0.0 | std 1.0 1.0`;

const SHUFFLED_STRIPS = [
  "mix: attn @ v",
  "LayerNorm: clamp the sum",
  "score: q @ kᵀ / √d",
  "add: x + attn_out",
  "softmax: rows sum to 1",
];
const CORRECT_ORDER = [
  "score: q @ kᵀ / √d",
  "softmax: rows sum to 1",
  "mix: attn @ v",
  "add: x + attn_out",
  "LayerNorm: clamp the sum",
];
const NUDGES = [
  "Start with the dot products: q meets kᵀ and divides by √d.",
  "Scores are raw numbers. Softmax turns each row into weights that sum to 1.",
  "Now the weights mix the values: attn @ v.",
  "The sublayer isn't done until its output is added back to x.",
  "Post-LN is last: add first, then normalise.",
];
const RESULT =
  "score → softmax → mix → add → LayerNorm. Add first, clamp second — that's post-LN.";

const ACT_LABELS = ["Act 1 · attention → add → LayerNorm", "Act 2 · feed-forward → add → LayerNorm"];
const STAGES = ["x (B,T,C)", "x + attn_out → LayerNorm", "x + FFN(x) → LayerNorm"];
const SACKS = ["x (B,T,C)", "attn_out (B,T,C)", "h (B,T,C)", "x + sub (B,T,C)"];

type Pt = { x: number; y: number };
function cubic(p0: Pt, p1: Pt, p2: Pt, p3: Pt, t: number): Pt {
  const u = 1 - t;
  return {
    x: u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x,
    y: u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y,
  };
}
function cubicAngle(p0: Pt, p1: Pt, p2: Pt, p3: Pt, t: number) {
  const u = 1 - t;
  const dx = 3 * u * u * (p1.x - p0.x) + 6 * u * t * (p2.x - p1.x) + 3 * t * t * (p3.x - p2.x);
  const dy = 3 * u * u * (p1.y - p0.y) + 6 * u * t * (p2.y - p1.y) + 3 * t * t * (p3.y - p2.y);
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

const INLET: [Pt, Pt, Pt, Pt] = [
  { x: 62, y: 48 },
  { x: 62, y: 96 },
  { x: 96, y: 126 },
  { x: 126, y: 178 },
];
const OUTLET: [Pt, Pt, Pt, Pt] = [
  { x: 274, y: 178 },
  { x: 330, y: 178 },
  { x: 360, y: 246 },
  { x: 388, y: 292 },
];
const BYPASS: [Pt, Pt, Pt, Pt] = [
  { x: 83, y: 112 },
  { x: 30, y: -20 },
  { x: 340, y: -40 },
  { x: 354, y: 233 },
];

const INLET_D = `M${INLET[0].x} ${INLET[0].y} C${INLET[1].x} ${INLET[1].y} ${INLET[2].x} ${INLET[2].y} ${INLET[3].x} ${INLET[3].y}`;
const OUTLET_D = `M${OUTLET[0].x} ${OUTLET[0].y} C${OUTLET[1].x} ${OUTLET[1].y} ${OUTLET[2].x} ${OUTLET[2].y} ${OUTLET[3].x} ${OUTLET[3].y}`;
const BYPASS_D = `M${BYPASS[0].x} ${BYPASS[0].y} C${BYPASS[1].x} ${BYPASS[1].y} ${BYPASS[2].x} ${BYPASS[2].y} ${BYPASS[3].x} ${BYPASS[3].y}`;

function ChannelArrow({ p, angle, color = "#2f5d8c" }: { p: Pt; angle: number; color?: string }) {
  return (
    <path
      d="M4,0 L-5,-4 L-5,4 Z"
      fill={color}
      transform={`translate(${p.x.toFixed(1)} ${p.y.toFixed(1)}) rotate(${angle.toFixed(1)})`}
    />
  );
}

function Grooves({ cx, cy }: { cx: number; cy: number }) {
  return (
    <>
      {Array.from({ length: 8 }, (_, i) => {
        const a = (i * Math.PI) / 4;
        return (
          <line
            key={i}
            className="b4-1-groove"
            x1={cx + Math.cos(a) * 15}
            y1={cy + Math.sin(a) * 15}
            x2={cx + Math.cos(a) * 45}
            y2={cy + Math.sin(a) * 45}
          />
        );
      })}
      <circle className="b4-1-groove" cx={cx} cy={cy} r={17} fill="none" />
    </>
  );
}

export default function Ch4_1Block() {
  const [act, setAct] = useState<0 | 1 | 2>(0);
  const [shortcut, setShortcut] = useState(true);
  const [rot1, setRot1] = useState(0);
  const [rot2, setRot2] = useState(0);
  const [pulseKey, setPulseKey] = useState(0);
  const [order, setOrder] = useState<string[]>([]);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [feedbackKind, setFeedbackKind] = useState<"idle" | "nudge" | "placed" | "ok">("idle");
  const [liveSeq, setLiveSeq] = useState(0);
  const stripRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const stampRef = useRef<HTMLButtonElement>(null);
  const shouldFocusNext = useRef(false);

  useEffect(() => {
    if (!shouldFocusNext.current) return;
    shouldFocusNext.current = false;
    if (order.length >= 5) {
      stampRef.current?.focus({ preventScroll: true });
      return;
    }
    const next = SHUFFLED_STRIPS.find((s) => !order.includes(s));
    if (next) stripRefs.current[next]?.focus({ preventScroll: true });
  }, [order]);

  const stone1Inked = act >= 1;
  const stone2Inked = act === 2;
  const gaugeText = shortcut ? "1.0" : "0.0002";
  const shortcutText = shortcut ? "Open" : "Closed";

  const announce = (text: string, kind: "nudge" | "placed" | "ok") => {
    setFeedback(text);
    setFeedbackKind(kind);
    setLiveSeq((n) => n + 1);
  };

  const onCrank = () => {
    const next = ((act + 1) % 3) as 0 | 1 | 2;
    setAct(next);
    setPulseKey((k) => k + 1);
    if (next === 1) setRot1((r) => r + 90);
    if (next === 2) setRot2((r) => r + 90);
  };

  const placeStrip = (strip: string) => {
    const step = order.length;
    if (solved || step >= 5) return;
    if (strip !== CORRECT_ORDER[step]) {
      announce(NUDGES[step], "nudge");
      return;
    }
    const nextOrder = [...order, strip];
    shouldFocusNext.current = true;
    setOrder(nextOrder);
    if (nextOrder.length === 5) {
      setSolved(true);
      announce(RESULT, "ok");
    } else {
      announce(`Placed ${step + 1} of 5: ${strip}.`, "placed");
    }
  };

  const onStamp = () => {
    if (order.length === 5) {
      setSolved(true);
      announce(RESULT, "ok");
    } else {
      announce(NUDGES[order.length], "nudge");
    }
  };

  const onClear = () => {
    setOrder([]);
    setSolved(false);
    setFeedback("");
    setFeedbackKind("idle");
    setLiveSeq((n) => n + 1);
  };

  const gaugeLabel = `depth after 12 sublayer passes: ${gaugeText}; shortcut ${shortcutText}`;
  const millLabel = `Two-mill watermill with a shortcut millrace. Stone 1 is ${
    stone1Inked ? "inked" : "idle"
  }, Stone 2 is ${stone2Inked ? "inked" : "idle"}. Shortcut ${shortcutText}. ${gaugeLabel}. Act ${act} of 2, stage ${STAGES[act]}.`;

  const pulseD = act === 1 ? INLET_D : act === 2 ? OUTLET_D : null;
  const bypassArrow1 = cubic(...BYPASS, 0.26);
  const bypassArrow2 = cubic(...BYPASS, 0.74);
  const gatePt = cubic(...BYPASS, 0.46);
  const inletArrow = cubic(...INLET, 0.72);
  const outletArrow = cubic(...OUTLET, 0.84);

  const sackInked = [true, act >= 1, act === 2, act >= 1];

  return (
    <div className={`b4-root b4-1${shortcut ? " is-open" : " is-closed"}`}>
      <p className="b4-prose">
        Every BERT layer is two sublayers with the same rhythm. First attention looks around and mixes; its result is
        added to x and the sum is clamped by LayerNorm. Then the feed-forward block bends each token on its own, adds
        that back, and clamps again. Skip the add and a 0.5 signal shrinks to 0.0002 after twelve sublayer passes.
      </p>

      <div className="b4-1-millrow">
        <div className="b4-1-mill">
          <div className="b4-1-canvas">
            <svg className="b4-1-svg" viewBox="0 0 400 315" role="img" aria-label={millLabel}>
              {/* timber frame */}
              <g aria-hidden="true">
                <rect x="16" y="40" width="10" height="248" rx="2" fill="#E3CDA4" stroke="#5a4a33" strokeWidth="1.5" />
                <rect x="374" y="40" width="10" height="248" rx="2" fill="#E3CDA4" stroke="#5a4a33" strokeWidth="1.5" />
                <rect x="14" y="40" width="372" height="12" rx="2" fill="#E3CDA4" stroke="#5a4a33" strokeWidth="1.5" />
                <rect x="24" y="62" width="352" height="12" rx="3" fill="#D9B78A" stroke="#5a4a33" strokeWidth="1.5" />
                <Rough
                  paths={[
                    ...roughLine(22, 46, 368, 46, { seed: "b4-1-frame", stroke: "#5a4a33", strokeWidth: 1, roughness: 1.4 }),
                    ...roughLine(30, 70, 366, 68, { seed: "b4-1-frame-axle", stroke: "#5a4a33", strokeWidth: 1, roughness: 1.4 }),
                    ...roughLine(28, 120, 56, 46, { seed: "b4-1-frame-bl", stroke: "#8a6a3f", strokeWidth: 2, roughness: 1.3 }),
                    ...roughLine(372, 120, 344, 46, { seed: "b4-1-frame-br", stroke: "#8a6a3f", strokeWidth: 2, roughness: 1.3 }),
                  ]}
                />
              </g>

              {/* millrace and bypass */}
              <g aria-hidden="true">
                <path className="b4-1-race-ribbon" d={INLET_D} fill="none" />
                <path className="b4-1-race-ribbon" d={`M126 178 L274 178`} fill="none" />
                <path className="b4-1-race-ribbon" d={OUTLET_D} fill="none" />
                <path className="b4-1-race-center" d={INLET_D} fill="none" />
                <path className="b4-1-race-center" d={OUTLET_D} fill="none" />
                <ChannelArrow p={inletArrow} angle={cubicAngle(...INLET, 0.72)} />
                <ChannelArrow p={{ x: 200, y: 178 }} angle={0} />
                <ChannelArrow p={outletArrow} angle={cubicAngle(...OUTLET, 0.84)} />
                <ChannelArrow p={{ x: 388, y: 292 }} angle={cubicAngle(...OUTLET, 1)} />

                <g className={`b4-1-bypass${shortcut ? " is-open" : " is-closed"}`}>
                  <path className="b4-1-bypass-dry" d={BYPASS_D} fill="none" />
                  <path className="b4-1-bypass-ribbon" d={BYPASS_D} fill="none" />
                  <path className="b4-1-bypass-center" d={BYPASS_D} fill="none" />
                  <g className="b4-1-bypass-arrows">
                    <ChannelArrow p={bypassArrow1} angle={cubicAngle(...BYPASS, 0.26)} />
                    <ChannelArrow p={bypassArrow2} angle={cubicAngle(...BYPASS, 0.74)} />
                  </g>
                  <circle cx={BYPASS[0].x} cy={BYPASS[0].y} r={4} className="b4-1-junction" />
                </g>

                <g
                  className={`b4-1-gate${shortcut ? " is-open" : " is-closed"}`}
                  style={{ transformOrigin: `${gatePt.x.toFixed(1)}px ${gatePt.y.toFixed(1)}px` }}
                >
                  <rect
                    x={gatePt.x - 9}
                    y={gatePt.y - 14}
                    width={18}
                    height={46}
                    rx={3}
                    fill="#D9B78A"
                    stroke="#5a4a33"
                    strokeWidth="1.8"
                  />
                  <line x1={gatePt.x - 5} y1={gatePt.y - 5} x2={gatePt.x + 5} y2={gatePt.y - 5} stroke="#8a6a3f" strokeWidth="1.2" />
                  <line x1={gatePt.x - 5} y1={gatePt.y + 9} x2={gatePt.x + 5} y2={gatePt.y + 9} stroke="#8a6a3f" strokeWidth="1.2" />
                  <line x1={gatePt.x - 5} y1={gatePt.y + 23} x2={gatePt.x + 5} y2={gatePt.y + 23} stroke="#8a6a3f" strokeWidth="1.2" />
                  <circle cx={gatePt.x} cy={gatePt.y + 2} r={4.2} fill="#E8CF8C" stroke="#5a4a33" strokeWidth="1.5" />
                </g>

                {/* stones */}
                <g className={`b4-1-stone${stone1Inked ? " is-inked" : " is-pencil"}`} aria-hidden="true">
                  <circle cx={126} cy={178} r={52} fill="#F3EAD8" />
                  <Rough
                    paths={roughEllipse(126, 178, 104, 104, {
                      seed: "b4-1-stone-1",
                      stroke: stone1Inked ? "#23201c" : "#8f887c",
                      strokeWidth: stone1Inked ? 2.4 : 1.7,
                      roughness: 1.5,
                    })}
                  />
                  <g className="b4-1-grooves" style={{ transform: `rotate(${rot1}deg)`, transformOrigin: "126px 178px" }}>
                    <Grooves cx={126} cy={178} />
                  </g>
                  {stone1Inked && (
                    <g className="b4-1-ticks">
                      {Array.from({ length: 8 }, (_, i) => {
                        const a = (i * Math.PI) / 4 + Math.PI / 8;
                        return (
                          <line
                            key={i}
                            x1={126 + Math.cos(a) * 56}
                            y1={178 + Math.sin(a) * 56}
                            x2={126 + Math.cos(a) * 62}
                            y2={178 + Math.sin(a) * 62}
                          />
                        );
                      })}
                    </g>
                  )}
                  <circle cx={126} cy={178} r={5} fill="#F3EAD8" stroke="#23201c" strokeWidth="1.4" />
                  <text className="b4-1-stone-plate" x={126} y={254} textAnchor="middle">
                    Stone 1 · attention
                  </text>
                </g>

                <g className={`b4-1-stone${stone2Inked ? " is-inked" : " is-pencil"}`} aria-hidden="true">
                  <circle cx={274} cy={178} r={52} fill="#F3EAD8" />
                  <Rough
                    paths={roughEllipse(274, 178, 104, 104, {
                      seed: "b4-1-stone-2",
                      stroke: stone2Inked ? "#23201c" : "#8f887c",
                      strokeWidth: stone2Inked ? 2.4 : 1.7,
                      roughness: 1.5,
                    })}
                  />
                  <g className="b4-1-grooves" style={{ transform: `rotate(${rot2}deg)`, transformOrigin: "274px 178px" }}>
                    <Grooves cx={274} cy={178} />
                  </g>
                  {stone2Inked && (
                    <g className="b4-1-ticks">
                      {Array.from({ length: 8 }, (_, i) => {
                        const a = (i * Math.PI) / 4 + Math.PI / 8;
                        return (
                          <line
                            key={i}
                            x1={274 + Math.cos(a) * 56}
                            y1={178 + Math.sin(a) * 56}
                            x2={274 + Math.cos(a) * 62}
                            y2={178 + Math.sin(a) * 62}
                          />
                        );
                      })}
                    </g>
                  )}
                  <circle cx={274} cy={178} r={5} fill="#F3EAD8" stroke="#23201c" strokeWidth="1.4" />
                  <text className="b4-1-stone-plate" x={274} y={254} textAnchor="middle">
                    Stone 2 · feed-forward
                  </text>
                </g>

                {/* plus junction */}
                <g className="b4-1-plus">
                  <circle cx={354} cy={233} r={11} fill="#FBF7EE" stroke="#23201c" strokeWidth="2.2" />
                  <line x1={348} y1={233} x2={360} y2={233} stroke="#23201c" strokeWidth="2" />
                  <line x1={354} y1={227} x2={354} y2={239} stroke="#23201c" strokeWidth="2" />
                </g>

                {/* stencil sack tags */}
                <text className={`b4-1-svg-tag${true ? " is-inked" : ""}`} x={8} y={24}>
                  x (B,T,C)
                </text>
                <text className={`b4-1-svg-tag${act >= 1 ? " is-inked" : " is-pencil"}`} x={200} y={112} textAnchor="middle">
                  attn_out (B,T,C)
                </text>
                <text className={`b4-1-svg-tag${act === 2 ? " is-inked" : " is-pencil"}`} x={392} y={310} textAnchor="end">
                  h (B,T,C)
                </text>
                <text className={`b4-1-svg-tag${act >= 1 ? " is-inked" : " is-pencil"}`} x={196} y={308}>
                  x + sub (B,T,C)
                </text>

                {pulseD && (
                  <path
                    key={pulseKey}
                    className="b4-1-pulse"
                    d={pulseD}
                    pathLength={1}
                    fill="none"
                  />
                )}
              </g>
            </svg>
            {act === 2 && <span className="b4-1-layer-done">Layer done</span>}
          </div>
        </div>

        <div className="b4-1-side">
          <div className="b4-1-gauge">
            <div className="b4-1-gauge-title">depth after 12 sublayer passes</div>
            <svg className="b4-1-gauge-v" viewBox="0 0 132 176" aria-hidden="true" focusable="false">
              <rect x="46" y="16" width="38" height="144" rx="12" fill="#EEF5FA" stroke="#23201c" strokeWidth="1.8" />
              <rect
                className="b4-1-gauge-water"
                x="49"
                y="19"
                width="32"
                height="138"
                rx="9"
                fill="#9FC1DD"
                style={{
                  transform: shortcut ? "scaleY(1)" : "scaleY(0.03)",
                  transformOrigin: "65px 157px",
                }}
              />
              {[0, 0.5, 1].map((t) => {
                const y = 154 - t * 124;
                return (
                  <g key={t}>
                    <line x1="34" y1={y} x2="46" y2={y} stroke="#23201c" strokeWidth="1.6" />
                    <text className="b4-1-gauge-tick" x="29" y={y + 3.5} textAnchor="end">
                      {t === 0 ? "0" : t === 0.5 ? "0.5" : "1.0"}
                    </text>
                  </g>
                );
              })}
              <g className={`b4-1-gauge-needle b4-1-needle-high${shortcut ? " is-active" : ""}`}>
                <line x1="80" y1="30" x2="98" y2="30" stroke="#23201c" strokeWidth="2.4" />
                <circle cx="82" cy="30" r="4.5" fill={shortcut ? "#F6D64A" : "#FBF7EE"} stroke="#23201c" strokeWidth="1.6" />
              </g>
              <g className={`b4-1-gauge-needle b4-1-needle-low${shortcut ? "" : " is-active"}`}>
                <line x1="80" y1="152" x2="98" y2="152" stroke="#23201c" strokeWidth="2.4" />
                <circle cx="82" cy="152" r="4.5" fill={shortcut ? "#FBF7EE" : "#F6D64A"} stroke="#23201c" strokeWidth="1.6" />
              </g>
              <text className={`b4-1-gauge-mark${shortcut ? " is-active" : ""}`} x="102" y="34">
                1.0
              </text>
              <text className={`b4-1-gauge-mark${shortcut ? "" : " is-active"}`} x="100" y="155">
                0.0002
              </text>
            </svg>
            <svg className="b4-1-gauge-h" viewBox="0 0 300 78" aria-hidden="true" focusable="false">
              <rect x="18" y="18" width="264" height="22" rx="9" fill="#EEF5FA" stroke="#23201c" strokeWidth="1.8" />
              <rect
                className="b4-1-gauge-water"
                x="21"
                y="21"
                width="258"
                height="16"
                rx="7"
                fill="#9FC1DD"
                style={{
                  transform: shortcut ? "scaleX(1)" : "scaleX(0.015)",
                  transformOrigin: "21px 29px",
                }}
              />
              {[0, 0.5, 1].map((t) => {
                const x = 20 + t * 258;
                return (
                  <g key={t}>
                    <line x1={x} y1="40" x2={x} y2="48" stroke="#23201c" strokeWidth="1.6" />
                    <text className="b4-1-gauge-tick" x={x} y="60" textAnchor="middle">
                      {t === 0 ? "0" : t === 0.5 ? "0.5" : "1.0"}
                    </text>
                  </g>
                );
              })}
              <g className={`b4-1-gauge-needle b4-1-needle-low${shortcut ? "" : " is-active"}`}>
                <line x1="22" y1="8" x2="22" y2="42" stroke="#23201c" strokeWidth="2.4" />
                <circle cx="22" cy="8" r="4.5" fill={shortcut ? "#FBF7EE" : "#F6D64A"} stroke="#23201c" strokeWidth="1.6" />
              </g>
              <g className={`b4-1-gauge-needle b4-1-needle-high${shortcut ? " is-active" : ""}`}>
                <line x1="278" y1="8" x2="278" y2="42" stroke="#23201c" strokeWidth="2.4" />
                <circle cx="278" cy="8" r="4.5" fill={shortcut ? "#F6D64A" : "#FBF7EE"} stroke="#23201c" strokeWidth="1.6" />
              </g>
              <text className={`b4-1-gauge-mark${shortcut ? "" : " is-active"}`} x="16" y="74">
                0.0002
              </text>
              <text className={`b4-1-gauge-mark${shortcut ? " is-active" : ""}`} x="284" y="74" textAnchor="end">
                1.0
              </text>
            </svg>
            <div className="b4-1-gauge-readout">{gaugeText}</div>
            <div className="b4-1-gauge-note">toy gauge: each pass halves the signal without the add</div>
          </div>
        </div>

        <div className="b4-1-controls">
          <div className="b4-1-crank-wrap">
            <button type="button" className="b4-1-crank" aria-label="Turn crank" onClick={onCrank}>
              <svg viewBox="0 0 52 52" aria-hidden="true" focusable="false">
                <circle cx="26" cy="26" r="19" fill="#E3CDA4" stroke="#23201c" strokeWidth="2" />
                <circle cx="26" cy="26" r="13" fill="none" stroke="#8a6a3f" strokeWidth="1.2" strokeDasharray="3 3" />
                <path d="M26 26 L38 15" stroke="#5a4a33" strokeWidth="4.5" strokeLinecap="round" />
                <circle cx="39" cy="14" r="4.6" fill="#D9B78A" stroke="#23201c" strokeWidth="1.6" />
                <circle cx="26" cy="26" r="3.2" fill="#FBF7EE" stroke="#23201c" strokeWidth="1.4" />
                <path
                  d="M11 37 A18 18 0 0 1 15 12"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.4"
                  strokeLinecap="round"
                />
                <path d="M11 37 L8 31 M11 37 L17 35" fill="none" stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" />
              </svg>
            </button>
            <span className="b4-1-crank-label">Turn crank</span>
          </div>

          <div className="b4-1-switch">
            <span className="b4-1-switch-label">Shortcut</span>
            <Toggle
              id="b4-1-shortcut"
              label="Shortcut"
              checked={shortcut}
              onChange={setShortcut}
              offText="Closed"
              onText="Open"
            />
          </div>
        </div>
      </div>

      <div className="b4-1-sacks" role="list" aria-label="Shape sacks">
        {SACKS.map((label, i) => (
          <span key={label} role="listitem" className={`b4-1-sack${sackInked[i] ? " is-inked" : " is-pencil"}`}>
            <ShapeTag tone={sackInked[i] ? "blue" : "plain"}>{label}</ShapeTag>
          </span>
        ))}
      </div>

      <div className="b4-1-acts">
        {ACT_LABELS.map((label, i) => (
          <span key={label} className={`b4-1-act${act === i + 1 ? " is-active" : ""}`}>
            <span className="b4-1-act-dot" aria-hidden="true" />
            {label}
          </span>
        ))}
      </div>
      <div className="b4-1-note-row">
        <MarginNote tone="pencil" className="b4-1-margin">
          add first, clamp second
        </MarginNote>
        <svg className="b4-1-note-arrow" viewBox="0 0 64 24" aria-hidden="true" focusable="false">
          <Rough
            paths={roughArrow(60, 20, 6, 5, {
              seed: "b4-1-note-arrow",
              stroke: "#6e675e",
              strokeWidth: 1.5,
              roughness: 1.3,
            })}
          />
        </svg>
      </div>
      <div className="b4-1-stage">{STAGES[act]}</div>

      <div className="b4-1-check">
        <p className="b4-1-prompt">
          Put one attention sublayer in order. Tap the strips in sequence, then press Stamp order.
        </p>

        <div className="b4-1-rail-wrap">
          <span className="b4-1-rail-label">order rail</span>
          <ol className="b4-1-rail" aria-label="Order rail">
            {[0, 1, 2, 3, 4].map((i) => (
              <li key={i} className={`b4-1-slot${order[i] ? " is-filled" : ""}`}>
                <span className="b4-1-slot-num">{i + 1}</span>
                <span className="b4-1-slot-text">{order[i] ?? ""}</span>
              </li>
            ))}
          </ol>
        </div>

        <div
          className="b4-1-desk"
          role="group"
          aria-label="Put one attention sublayer in order. Tap the strips in sequence, then press Stamp order."
        >
          {SHUFFLED_STRIPS.filter((s) => !order.includes(s)).map((strip) => (
            <button
              key={strip}
              type="button"
              className="b4-1-strip"
              ref={(el) => {
                stripRefs.current[strip] = el;
              }}
              onClick={() => placeStrip(strip)}
            >
              {strip}
            </button>
          ))}
        </div>

        <div className="b4-1-check-actions">
          <button type="button" className="b4-1-clear" onClick={onClear}>
            Clear
          </button>
          <button type="button" className="b4-1-stamp-btn" ref={stampRef} onClick={onStamp}>
            Stamp order
          </button>
          {solved && <TickStamp className="b4-1-stamp" />}
        </div>
        <div className={`b4-1-feedback${feedbackKind === "ok" ? " is-ok" : feedbackKind === "idle" ? "" : " is-nudge"}`}>
          {feedback}
        </div>
        <div className="b4-live" role="status" aria-live="polite">
          {feedback && liveSeq > 0 ? <span key={liveSeq}>{feedback}</span> : null}
        </div>
      </div>

      <div className="b4-1-code">
        <p className="b4-point">
          Point at <Py>x = layernorm(x + m @ p["Wo"], p["g1"], p["b1"])</Py> — attention output is added back to{" "}
          <Py>x</Py> first, then LayerNorm clamps the sum (post-LN), and the FFN line repeats the same add-then-LN
          rhythm with biases <Py>c1</Py>, <Py>c2</Py>; and <Py>for _ in range(2)</Py> — two whole blocks (four sublayer
          passes) leave every one of the 8 output rows with mean 0 and std 1. Projection biases{" "}
          <Py>bq, bk, bv, bo</Py> are omitted in this teaching snippet; they are present in every parameter count.
          LayerNorm here uses <Py>eps=1e-12</Py> (real BERT); the Tiny lab&apos;s <Py>1e-5</Py> is a lab detail.
        </p>
        <CodeBlock code={BLOCK_CODE} label="block.py" highlightLines={[20, 22, 31]} output={BLOCK_OUT} />
      </div>
    </div>
  );
}
