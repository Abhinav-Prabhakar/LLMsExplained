import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  adamwStep,
  fmtW,
  LAB_RECIPE,
  LR_READINGS,
  LR_STEPS,
  STOPS,
  Tick,
} from "./parts";
import "./lesson.css";

const BASE_PATHS = roughEllipse(120, 221, 178, 30, {
  seed: "gm5-52-base",
  stroke: "#6b4a2a",
  strokeWidth: 1.7,
  roughness: 1.2,
});

const SPINDLE_PATHS = roughLine(120, 48, 120, 204, {
  seed: "gm5-52-spindle",
  stroke: "#7c5c2c",
  strokeWidth: 1.6,
  roughness: 1,
});

const ARM_LEFT = roughLine(120, 66, 120, 148, {
  seed: "gm5-52-arm-a",
  stroke: "#2f5d8c",
  strokeWidth: 2.2,
  roughness: 0.9,
});

const ARM_RIGHT = roughLine(120, 66, 120, 148, {
  seed: "gm5-52-arm-b",
  stroke: "#2f5d8c",
  strokeWidth: 2.2,
  roughness: 0.9,
});

const BALL_M = roughEllipse(120, 148, 30, 30, {
  seed: "gm5-52-ball-m",
  stroke: "#6e5a36",
  strokeWidth: 1.4,
  roughness: 1.1,
});

const BALL_V = roughEllipse(120, 148, 30, 30, {
  seed: "gm5-52-ball-v",
  stroke: "#6e5a36",
  strokeWidth: 1.4,
  roughness: 1.1,
});

const CARD_PATHS = roughRect(4, 4, 292, 214, {
  seed: "gm5-52-card",
  stroke: "#8a6a3a",
  strokeWidth: 1.4,
  roughness: 1.3,
});

const CLIP_PATHS = [
  ...roughRect(17, 6, 26, 16, {
    seed: "gm5-52-clip",
    stroke: "#6e5a36",
    strokeWidth: 1.4,
    roughness: 1.1,
  }),
  ...roughLine(30, 14, 30, 30, {
    seed: "gm5-52-clip-lever",
    stroke: "#6e5a36",
    strokeWidth: 1.5,
    roughness: 1,
  }),
];

const CARD_LINES = [
  `warmup ${LAB_RECIPE.warm} → peak 3e-3`,
  `total ${LAB_RECIPE.total} → cosine to 10% floor`,
  `AdamW: b1 ${LAB_RECIPE.b1} · b2 ${LAB_RECIPE.b2} · eps 1e-8`,
];
const STEP_LINE = `step ${LR_STEPS.join(" · ")}`;
const LR_LINE = `lr ${LR_READINGS.map((v) => (v === 0 ? "0.0" : String(v))).join(" · ")}`;

const FIRST_PASS_W = fmtW(adamwStep(0.5, 0.8, 0.05, 0.01));
const GOAL_MET_LINE = `Goal met: next w ${FIRST_PASS_W} is below 0.45, first at lr 0.050 with wd 0.01.`;
const REVEAL =
  "At lr 0.050 the step from w = 0.50 lands at 0.44975: the hub brake trims 0.00025 and the adaptive step takes 0.050. The stop just below, lr 0.049, lands at 0.450755 — still above 0.45.";

const PROMPT_LINE =
  "Goal: one AdamW step from w = 0.50, g = 0.80, fresh ledgers, wd 0.01 must land w below 0.45. Move the throttle.";

const ADAMW_PY = `import math

def lr_at(step, peak=3e-3, warm=50, total=800, floor=0.1):
    if step < warm:
        return peak * step / warm
    prog = (step - warm) / (total - warm)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog)))

def adamw(w, g, lr, wd, m=0.0, v=0.0, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mhat, vhat = m / (1 - b1 ** t), v / (1 - b2 ** t)
    return w - lr * wd * w - lr * mhat / (math.sqrt(vhat) + eps)

print([round(lr_at(s), 5) for s in [0, 25, 50, 400, 800]])
for lr in [0.01, 0.05, 0.10]:
    print(lr, round(adamw(0.50, 0.80, lr, 0.01), 5))`;

const ADAMW_OUT = `[0.0, 0.0015, 0.003, 0.00179, 0.0003]
0.01 0.48995
0.05 0.44975
0.1 0.3995`;

function currentLine(lr: number, wd: number, nextW: number): string {
  if (Math.abs(wd - 0.01) >= 1e-9) {
    return `lr ${lr.toFixed(3)}, wd ${wd.toFixed(2)}: next w ${fmtW(nextW)}. Goal needs wd 0.01.`;
  }
  if (Math.abs(lr - 0.049) < 1e-9) {
    return `lr 0.049, wd 0.01: next w ${fmtW(nextW)}. So close, still above 0.45.`;
  }
  return `lr ${lr.toFixed(3)}, wd 0.01: next w ${fmtW(nextW)}, still above 0.45.`;
}

function goalNote(lr: number, wd: number, nextW: number): { text: string; hand: boolean } {
  if (Math.abs(wd - 0.01) >= 1e-9) {
    return { text: "the goal holds wd at 0.01", hand: true };
  }
  if (Math.abs(lr - 0.049) < 1e-9) {
    return { text: "so close: 0.450755 is still above 0.45", hand: true };
  }
  return { text: `next w ${fmtW(nextW)} is still above 0.45`, hand: false };
}

export default function Ch5_2AdamW() {
  const reduced = usePrefersReducedMotion();
  const [lrIdx, setLrIdx] = useState(0);
  const [wd, setWd] = useState(0.01);
  const [passed, setPassed] = useState(false);
  const [swingSeq, setSwingSeq] = useState(0);
  const [tapeSeq, setTapeSeq] = useState(0);
  const [status, setStatus] = useState(
    "lr 0.010, wd 0.01: next w 0.48995. Goal: land below 0.45."
  );
  const [statusSeq, setStatusSeq] = useState(0);

  const lr = STOPS[lrIdx];
  const nextW = adamwStep(0.5, 0.8, lr, wd);
  const met = Math.abs(wd - 0.01) < 1e-9 && nextW < 0.45;
  const angle = 12 + 26 * ((lr - 0.010) / 0.090);
  const progress = (lr - 0.010) / 0.090;
  const collarOffset = -22 * progress;
  const padW = 8 + (wd / 0.05) * 24;
  const padX = 99 - padW;
  const hatchCount = Math.round(wd / 0.001);
  const note = goalNote(lr, wd, nextW);
  const trim = (lr * wd * 0.5).toFixed(5);

  const announce = (text: string) => {
    setStatus(text);
    setStatusSeq((s) => s + 1);
  };

  const onLrChange = (raw: number) => {
    const nextIdx = Math.min(STOPS.length - 1, Math.max(0, Math.round(raw)));
    const nextLr = STOPS[nextIdx];
    const w = adamwStep(0.5, 0.8, nextLr, wd);
    const nextMet = Math.abs(wd - 0.01) < 1e-9 && w < 0.45;
    setLrIdx(nextIdx);
    if (nextMet) setPassed(true);
    if (nextMet) {
      announce(GOAL_MET_LINE);
    } else if (passed) {
      announce(`${currentLine(nextLr, wd, w)} ${GOAL_MET_LINE}`);
    } else {
      announce(currentLine(nextLr, wd, w));
    }
  };

  const onWdChange = (value: number) => {
    const nextWd = Math.min(0.05, Math.max(0, value));
    const w = adamwStep(0.5, 0.8, lr, nextWd);
    const nextMet = Math.abs(nextWd - 0.01) < 1e-9 && w < 0.45;
    setWd(nextWd);
    if (nextMet) setPassed(true);
    if (nextMet) {
      announce(GOAL_MET_LINE);
    } else if (passed) {
      announce(`${currentLine(lr, nextWd, w)} ${GOAL_MET_LINE}`);
    } else {
      announce(currentLine(lr, nextWd, w));
    }
  };

  const onStep = () => {
    if (met) setPassed(true);
    if (!reduced) {
      setSwingSeq((s) => s + 1);
      setTapeSeq((t) => t + 1);
    }
    if (met) {
      announce(GOAL_MET_LINE);
    } else if (passed) {
      announce(`One step: next w ${fmtW(nextW)}. ${GOAL_MET_LINE}`);
    } else {
      announce(`One step: next w ${fmtW(nextW)}.`);
    }
  };

  return (
    <div className="gm5-scene gm5-2">
      <p className="gm5-handline">Throttle opens the balls; brake trims w.</p>

      <div className="gm5-2-top">
        <div className="gm5-2-stand">
          <svg
            className="gm5-2-govsvg"
            viewBox="0 0 240 252"
            role="img"
            aria-label={`Flyball governor: learning rate ${lr.toFixed(3)}, weight decay ${wd.toFixed(2)}`}
          >
            <defs>
              <linearGradient id="gm5-2-brass" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor="#f0d489" />
                <stop offset="0.55" stopColor="#bd9349" />
                <stop offset="1" stopColor="#8a682f" />
              </linearGradient>
              <linearGradient id="gm5-2-wood" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="#d9b985" />
                <stop offset="1" stopColor="#b48a53" />
              </linearGradient>
            </defs>
            <ellipse cx="120" cy="232" rx="94" ry="10" fill="rgba(35,32,28,0.10)" />
            <ellipse cx="120" cy="221" rx="90" ry="16" fill="url(#gm5-2-wood)" />
            {BASE_PATHS.map((path, i) => (
              <path
                key={`base-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}

            {/* spindle */}
            <line x1="120" y1="48" x2="120" y2="204" className="gm5-2-spindleline" />
            {SPINDLE_PATHS.map((path, i) => (
              <path
                key={`spindle-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            <circle cx="120" cy="48" r="7" fill="url(#gm5-2-brass)" stroke="#6e5a36" strokeWidth="1.4" />
            <circle cx="120" cy="48" r="2.2" fill="#5c4a2c" />

            {/* sliding collar */}
            <g
              className="gm5-2-collar"
              style={{ transform: `translateY(${collarOffset.toFixed(2)}px)` }}
            >
              <rect x="105" y="131" width="30" height="13" rx="3.5" fill="url(#gm5-2-brass)" stroke="#6e5a36" strokeWidth="1.3" />
              <line x1="111" y1="137.5" x2="129" y2="137.5" className="gm5-2-collargroove" />
            </g>

            {/* throttle arc */}
            <path d="M 66 58 Q 120 24 174 58" className="gm5-2-throttlearc" />
            <text x="120" y="30" textAnchor="middle" className="gm5-2-throttlelabel">
              throttle
            </text>

            {/* arms + balls */}
            <g key={swingSeq} className={swingSeq > 0 ? "gm5-2-swingwrap gm5-2-is-swinging" : "gm5-2-swingwrap"}>
              <g
                className="gm5-2-arm"
                style={{
                  transform: `rotate(${angle.toFixed(2)}deg)`,
                  transformOrigin: "120px 66px",
                }}
              >
                {ARM_LEFT.map((path, i) => (
                  <path
                    key={`al-${i}`}
                    d={path.d}
                    fill="none"
                    stroke={path.stroke}
                    strokeWidth={path.strokeWidth}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                <circle cx="120" cy="148" r="15" fill="url(#gm5-2-brass)" />
                {BALL_M.map((path, i) => (
                  <path
                    key={`bm-${i}`}
                    d={path.d}
                    fill="none"
                    stroke={path.stroke}
                    strokeWidth={path.strokeWidth}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                <text x="120" y="154" textAnchor="middle" className="gm5-2-balllabel">
                  m
                </text>
              </g>
              <g
                className="gm5-2-arm"
                style={{
                  transform: `rotate(${(-angle).toFixed(2)}deg)`,
                  transformOrigin: "120px 66px",
                }}
              >
                {ARM_RIGHT.map((path, i) => (
                  <path
                    key={`ar-${i}`}
                    d={path.d}
                    fill="none"
                    stroke={path.stroke}
                    strokeWidth={path.strokeWidth}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                <circle cx="120" cy="148" r="15" fill="url(#gm5-2-brass)" />
                {BALL_V.map((path, i) => (
                  <path
                    key={`bv-${i}`}
                    d={path.d}
                    fill="none"
                    stroke={path.stroke}
                    strokeWidth={path.strokeWidth}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                <text x="120" y="154" textAnchor="middle" className="gm5-2-balllabel">
                  v
                </text>
              </g>
            </g>
            <circle cx="120" cy="66" r="4.5" fill="url(#gm5-2-brass)" stroke="#6e5a36" strokeWidth="1.2" />

            {/* hub + brake pad */}
            <rect x="105" y="186" width="30" height="20" rx="4" fill="url(#gm5-2-brass)" stroke="#6e5a36" strokeWidth="1.4" />
            <ellipse cx="120" cy="196" rx="8" ry="4" fill="rgba(255,248,228,0.45)" />
            <rect x={padX} y="185" width={padW} height="22" rx="2.5" fill="#9a6a41" stroke="#5c3b22" strokeWidth="1.3" />
            {Array.from({ length: hatchCount }, (_, i) => {
              const x = padX + 1 + ((i + 0.5) / Math.max(hatchCount, 1)) * (padW - 2);
              return (
                <line
                  key={`hatch-${i}`}
                  x1={x}
                  y1="187"
                  x2={x - 3.5}
                  y2="205"
                  className="gm5-2-hatch"
                />
              );
            })}
            <line x1={padX + padW + 1} y1="196" x2="103" y2="196" className="gm5-2-brakearrow" />
            <path d="M 99 193 L 104 196 L 99 199" className="gm5-2-brakearrow" />
            <text x="18" y="181" className="gm5-2-brakelabel">
              brake = wd
            </text>
          </svg>
        </div>

        <div className="gm5-2-cardwrap">
          <article className="gm5-2-card" aria-label="Lab recipe card">
            <svg className="gm5-2-cardframe" viewBox="0 0 300 222" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              {CARD_PATHS.map((path, i) => (
                <path
                  key={`card-${i}`}
                  d={path.d}
                  fill="none"
                  stroke={path.stroke}
                  strokeWidth={path.strokeWidth}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            <svg className="gm5-2-clip" viewBox="0 0 60 34" aria-hidden="true" focusable="false">
              {CLIP_PATHS.map((path, i) => (
                <path
                  key={`clip-${i}`}
                  d={path.d}
                  fill={i === 0 ? "url(#gm5-2-brass)" : "none"}
                  stroke={path.stroke}
                  strokeWidth={path.strokeWidth}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            <h3 className="gm5-2-cardhead">lab recipe</h3>
            <p className="gm5-2-warn">
              <span className="gm5-2-redline">not a reported Gemma 2 setting</span>
            </p>
            <div className="gm5-2-cardlines">
              {CARD_LINES.map((line) => (
                <span key={line} className="gm5-2-cardline">
                  {line}
                </span>
              ))}
            </div>
            <div className="gm5-2-cardtable">
              <span className="gm5-2-cardline">{STEP_LINE}</span>
              <span className="gm5-2-cardline">{LR_LINE}</span>
            </div>
          </article>
        </div>
      </div>

      <div className="gm5-2-controls">
        <div className="gm5-2-slider">
          <Slider
            id="gm5-52-lr"
            label="Throttle · learning rate"
            min={0}
            max={STOPS.length - 1}
            step={1}
            value={lrIdx}
            onChange={onLrChange}
            minLabel="0.010"
            maxLabel="0.100"
            valueText={`lr ${lr.toFixed(3)}`}
          />
        </div>
        <div className="gm5-2-slider">
          <Slider
            id="gm5-52-wd"
            label="Brake · weight decay"
            min={0}
            max={0.05}
            step={0.001}
            value={wd}
            onChange={onWdChange}
            minLabel="0.00"
            maxLabel="0.05"
            valueText={`wd ${wd.toFixed(2)}`}
          />
        </div>
        <button type="button" className="doodle-btn gm5-2-stepbtn" onClick={onStep}>
          Step once
        </button>
      </div>

      <div className="gm5-2-tapewrap">
        <div key={tapeSeq} className={`gm5-2-tape${tapeSeq > 0 ? " gm5-2-tapedrop" : ""}`}>
          <div className="gm5-2-tapelines">
            <span className="gm5-2-tapeline">
              lr {lr.toFixed(3)} · wd {wd.toFixed(2)}
            </span>
            <span className="gm5-2-tapeline gm5-2-tapenext">next w {fmtW(nextW)}</span>
            <span className="gm5-2-tapeline">
              mhat 0.800 · sqrt(vhat) 0.800 · brake trim {trim}
            </span>
          </div>
        </div>
      </div>

      <div className="gm5-2-goal">
        <p className="gm5-2-prompt">{PROMPT_LINE}</p>
        {passed ? (
          <div className="gm5-2-passed">
            <div className="gm5-2-stamp">
              <Tick className="gm5-2-stamptick" />
              <span>below 0.45</span>
            </div>
            <p className="gm5-2-reveal">{REVEAL}</p>
          </div>
        ) : (
          <p className={`gm5-2-goalnote${note.hand ? " gm5-2-handnote" : ""}`}>{note.text}</p>
        )}
      </div>

      <div className="gm5-sr" aria-live="polite" aria-atomic="true">
        <p key={statusSeq}>{status}</p>
      </div>

      <div className="gm5-prose">
        <p>
          AdamW keeps two running ledgers per weight: m, a smoothed gradient, and v, a smoothed squared
          gradient. The brass balls open with the learning rate and steady the step.
        </p>
        <p>
          Weight decay is the hub brake: it trims every weight before the adaptive step. The lab&apos;s own
          recipe is warmup 50, total 800, peak 3e-3, cosine to a 10% floor; it is not a reported Gemma 2
          setting.
        </p>
      </div>

      <CodeBlock code={ADAMW_PY} label="adamw.py" output={ADAMW_OUT} className="gm5-code" />
      <p className="gm5-code-note">
        <Py>lr_at</Py> — "linear warmup to 3e-3 in 50 steps, then cosine down to a 10% floor at step 800
        — the lab&apos;s own recipe, not a reported Gemma 2 setting";{" "}
        <Py>return w - lr * wd * w - lr * mhat / (math.sqrt(vhat) + eps)</Py> — "decoupled weight decay
        trims w first, then the bias-corrected adaptive step moves it".
      </p>

      <p className="gm5-bridge">Next: press play on the Tiny Gemma run this recipe fires.</p>
    </div>
  );
}
