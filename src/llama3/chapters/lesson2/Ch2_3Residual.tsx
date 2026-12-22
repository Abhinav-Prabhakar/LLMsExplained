import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughArrow, roughEllipse, roughLine } from "../../../lib/rough";
import {
  RES_X0,
  Tick,
  cosTo,
  fmt2,
  resFeedback,
  resFormula,
  resVec,
  vecNorm,
  type ResMode,
  type ResStep,
} from "./parts";
import "./lesson.css";

const BLOCK_CODE = `import numpy as np

x0 = np.linspace(-1.0, 1.0, 64)             # starting stream row, (C=64,)
g1 = g2 = np.ones(64)                        # norm gains

def rmsnorm(x, g, eps=1e-5):
    return g * x / np.sqrt(np.mean(x ** 2) + eps)
def attn(x):                                 # toy attention edit
    return 0.20 * np.roll(x, 1) - 0.15 * x
def swiglu(x):                               # toy feed-forward edit
    return 0.20 * np.tanh(x) - 0.10 * np.roll(x, -1)

x = x0.copy()
print("start   ", round(float(np.linalg.norm(x)), 2))
x = x + attn(rmsnorm(x, g1))                 # read a clean copy, add the edit
print("+ attn  ", round(float(np.linalg.norm(x)), 2))
x = x + swiglu(rmsnorm(x, g2))
print("+ swiglu", round(float(np.linalg.norm(x)), 2))`;

const BLOCK_OUT = `start    4.69
+ attn   4.99
+ swiglu 5.31`;

const STRIPS = [
  {
    n: 1,
    expr: "attn(rmsnorm(x, g1))",
    correct: true,
    nudge: "",
  },
  {
    n: 2,
    expr: "rmsnorm(x, g1)",
    correct: false,
    nudge: "That is the clean copy, not the edit attention returns.",
  },
  {
    n: 3,
    expr: "x",
    correct: false,
    nudge: "That doubles the line to 2x and adds no edit.",
  },
] as const;

const REVEAL =
  "Strip 1: attn(rmsnorm(x, g1)). The norm makes a clean copy to read, attention writes the edit, and the add clips it onto the original line.";

const STEPS: readonly ResStep[] = [0, 1, 2];

const CARABINER_1 = roughEllipse(18, 23, 20, 32, {
  seed: "ll2-carabiner-1",
  stroke: "#9a7b3f",
  strokeWidth: 2.4,
  roughness: 1.2,
});
const CARABINER_2 = roughEllipse(18, 23, 20, 32, {
  seed: "ll2-carabiner-2",
  stroke: "#9a7b3f",
  strokeWidth: 2.4,
  roughness: 1.2,
});
const DIAL_RIM = roughEllipse(80, 75, 132, 132, {
  seed: "ll2-dial-arc",
  stroke: "#9a7b3f",
  strokeWidth: 2.8,
  roughness: 1.4,
});
const KNOT_PATHS = [
  ...roughLine(2, 14, 18, 4, { seed: "ll2-rope", stroke: "#23201c", strokeWidth: 2.2, roughness: 2 }),
  ...roughLine(18, 4, 30, 16, { seed: "ll2-rope-b", stroke: "#23201c", strokeWidth: 2.2, roughness: 2 }),
  ...roughLine(30, 16, 14, 20, { seed: "ll2-rope-c", stroke: "#23201c", strokeWidth: 2.2, roughness: 2 }),
  ...roughLine(14, 20, 18, 4, { seed: "ll2-rope-d", stroke: "#23201c", strokeWidth: 2.2, roughness: 2 }),
];
const ROPE_ARROW_PATHS = roughArrow(56, 6, 8, 34, {
  seed: "ll2-rope-arrow",
  stroke: "#6e675e",
  strokeWidth: 1.8,
  roughness: 1.6,
});

function HealthDial({ value }: { value: number }) {
  const degFor = (v: number) => 210 - Math.max(0, Math.min(1, v)) * 240;
  const pol = (cx: number, cy: number, r: number, deg: number): readonly [number, number] => {
    const a = (deg * Math.PI) / 180;
    return [cx + r * Math.cos(a), cy - r * Math.sin(a)] as const;
  };
  const ticks = [0, 0.5, 1].map((v) => {
    const a = degFor(v);
    const p1 = pol(80, 88, 51, a);
    const p2 = pol(80, 88, 59, a);
    const pl = pol(80, 88, 41, a);
    return { v, x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1], lx: pl[0], ly: pl[1], label: v.toFixed(2) };
  });
  const arcA = degFor(0);
  const arcB = degFor(1);
  const arcStart = pol(80, 88, 58, arcA);
  const arcEnd = pol(80, 88, 58, arcB);
  const ghostA = pol(80, 88, 45, arcB);
  const ghostB = pol(80, 88, 62, arcB);
  const needleRot = 90 - degFor(value);

  return (
    <div className="ll2-health-dial">
      <svg viewBox="0 0 160 150" className="ll2-health-svg" aria-hidden="true" focusable="false">
        <circle cx="80" cy="75" r="64" fill="#f4e9cf" opacity="0.7" />
        <Sketch paths={DIAL_RIM} />
        <path
          d={`M ${arcStart[0].toFixed(1)} ${arcStart[1].toFixed(1)} A 58 58 0 1 1 ${arcEnd[0].toFixed(
            1
          )} ${arcEnd[1].toFixed(1)}`}
          fill="none"
          stroke="#23201c"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        {ticks.map((t) => (
          <g key={t.v}>
            <line x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} stroke="#23201c" strokeWidth="1.6" strokeLinecap="round" />
            <text x={t.lx} y={t.ly} textAnchor="middle" dominantBaseline="middle" className="ll2-health-tick">
              {t.label}
            </text>
          </g>
        ))}
        <line
          x1={ghostA[0]}
          y1={ghostA[1]}
          x2={ghostB[0]}
          y2={ghostB[1]}
          stroke="#6e675e"
          strokeWidth="2"
          strokeDasharray="3 2"
          strokeLinecap="round"
        />
        <text x="141" y="136" textAnchor="end" className="ll2-health-ghost">
          start
        </text>
        <path
          d="M 104 132 C 112 134, 122 130, 129 123"
          fill="none"
          stroke="#2f5d8c"
          strokeWidth="1.7"
          strokeLinecap="round"
        />
        <path d="M 123 122 130 122 127 129" fill="none" stroke="#2f5d8c" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
        <g className="ll2-health-needle" style={{ transform: `rotate(${needleRot}deg)`, transformOrigin: "80px 92px" }}>
          <line x1="80" y1="92" x2="80" y2="45" stroke="#a43b27" strokeWidth="3" strokeLinecap="round" />
          <path d="M80 41 76 49 84 49 Z" fill="#a43b27" />
        </g>
        <circle cx="80" cy="92" r="4.4" fill="#23201c" />
      </svg>
      <p className="ll2-health-stamp">health {fmt2(value)}</p>
    </div>
  );
}

function Carabiner({ station, clipped }: { station: 1 | 2; clipped: boolean }) {
  return (
    <svg viewBox="0 0 36 48" className="ll2-carabiner" aria-hidden="true" focusable="false">
      <Sketch paths={station === 1 ? CARABINER_1 : CARABINER_2} />
      {clipped ? (
        <>
          <line x1="26" y1="9" x2="28" y2="37" stroke="#9a7b3f" strokeWidth="2.6" strokeLinecap="round" />
          <path d="M25 29 28 33 34 25" fill="none" stroke="#2f6b45" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
        </>
      ) : (
        <line x1="26" y1="9" x2="35" y2="20" stroke="#9a7b3f" strokeWidth="2.4" strokeLinecap="round" opacity="0.75" />
      )}
    </svg>
  );
}

export default function Ch2_3Residual() {
  const [mode, setMode] = useState<ResMode>("add");
  const [step, setStep] = useState<ResStep>(2);
  const [liveMsg, setLiveMsg] = useState(() => resFeedback("add", 2));
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missStrip, setMissStrip] = useState<number | null>(null);
  const [hadMiss, setHadMiss] = useState(false);
  const statusRef = useRef<HTMLParagraphElement>(null);
  const solveByShow = useRef(false);

  const vec = resVec(mode, step);
  const normStr = fmt2(vecNorm(vec));
  const health = cosTo(vec, RES_X0);
  const formula = resFormula(mode, step);
  const startNorm = fmt2(vecNorm(RES_X0));
  const statusClass = STRIPS.some((s) => s.nudge === liveMsg)
    ? " ll2-nudge"
    : liveMsg === REVEAL
      ? " ll2-reveal"
      : "";

  const isReplace = mode === "replace";
  const detached = isReplace && step >= 1;
  const clipped1 = step >= 1 && (!isReplace || step === 1);
  const clipped2 = step >= 2 && (!isReplace || step === 2);
  const ghostAnchor = detached;
  const ghostStation1 = isReplace && step === 2;
  const seg1Cut = isReplace && step === 1;
  const seg1Ghost = isReplace && step === 2;
  const seg2Cut = isReplace && step === 2;
  const replaceAtZero = isReplace && step === 0;

  function changeMode(next: ResMode) {
    setMode(next);
    setLiveMsg(resFeedback(next, step));
  }

  function goStep(raw: number) {
    const next = Math.max(0, Math.min(2, Math.round(raw))) as ResStep;
    setStep(next);
    setLiveMsg(resFeedback(mode, next));
  }

  function pressStrip(n: number, correct: boolean, nudge: string) {
    if (check === "solved") return;
    if (correct) {
      setCheck("solved");
      setMissStrip(null);
      setLiveMsg(REVEAL);
      return;
    }
    setHadMiss(true);
    setCheck("miss");
    setMissStrip(n);
    setLiveMsg(nudge);
  }

  function showMe() {
    solveByShow.current = true;
    setCheck("solved");
    setMissStrip(null);
    setLiveMsg(REVEAL);
  }

  useEffect(() => {
    if (check === "solved" && solveByShow.current) {
      solveByShow.current = false;
      statusRef.current?.focus();
    }
  }, [check]);

  return (
    <div className="ll2-root ll2-residual">
      <div className="ll2-prose">
        <h2 className="ll2-subhead">Keep the line.</h2>
        <p>
          Attention and SwiGLU never edit the rope. Each reads a clean copy,{" "}
          <Py>rmsnorm(x, g1)</Py> then <Py>rmsnorm(x, g2)</Py>, and writes its change from that copy.
        </p>
        <p>
          A plus clips the change onto the original line: <Py>x = x + attn(rmsnorm(x, g1))</Py>. The
          original stays underneath, so the norm only edges from 4.69 to 5.31 and health holds at
          0.99.
        </p>
        <p>Replace cuts the line: after one swap, norm 0.72 and health 0.35.</p>
        <p className="ll2-bridge">
          Tiny Llama repeats this pair in layer 2, carrying one clean signal down.
        </p>
      </div>

      <section className="ll2-stage" aria-label="Breakwater rope and residual controls">
        <div className="ll2-res-grid">
          <div className={`ll2-rope-panel${ghostAnchor ? " ll2-cut-panel" : ""}`}>
            <div className="ll2-rope-arrow-note" aria-hidden="true">
              <MarginNote tone="pencil">clean copy read, edit clipped on</MarginNote>
              <svg viewBox="0 0 64 42" className="ll2-rope-arrow-svg" focusable="false">
                <Sketch paths={ROPE_ARROW_PATHS} />
              </svg>
            </div>

            <div className={`ll2-anchor-row${ghostAnchor ? " ll2-ghost" : ""}`}>
              <div className="ll2-anchor-gutter">
                <svg viewBox="0 0 40 40" className="ll2-anchor-ring" aria-hidden="true" focusable="false">
                  <circle cx="20" cy="20" r="13" fill="none" stroke="#9a7b3f" strokeWidth="4" />
                  <circle cx="20" cy="20" r="13" fill="none" stroke="#e2c171" strokeWidth="1.5" />
                  <circle cx="20" cy="34" r="4.5" fill="none" stroke="#9a7b3f" strokeWidth="2.4" />
                </svg>
              </div>
              <div className="ll2-anchor-tag">
                <span className="ll2-anchor-text">
                  start x0 · norm {startNorm}
                </span>
                {detached ? (
                  <span className="ll2-detached">DETACHED</span>
                ) : (
                  <span className="ll2-x0-note">x0 still on the line</span>
                )}
              </div>
            </div>

            {replaceAtZero && (
              <p className="ll2-replace-note">Nothing replaced yet. Step forward to see the drop.</p>
            )}

            <div className={`ll2-rope-seg${seg1Cut ? " ll2-cut" : seg1Ghost ? " ll2-ghost" : ""}`}>
              {seg1Cut ? (
                <>
                  <span className="ll2-rope-piece ll2-upper ll2-ghost" />
                  <span className="ll2-cut-mark" aria-hidden="true">
                    <svg viewBox="0 0 34 20" focusable="false">
                      <path d="M4 4 12 16 M12 16 16 8 M29 4 21 16 M21 16 17 8" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                    </svg>
                  </span>
                  <span className="ll2-rope-piece ll2-lower" />
                </>
              ) : (
                <span className="ll2-rope-piece" />
              )}
            </div>

            <div
              className={`ll2-station-row${ghostStation1 ? " ll2-ghost" : ""}${
                clipped1 ? " ll2-clipped" : ""
              }`}
            >
              <div className="ll2-carabiner-wrap">
                <Carabiner station={1} clipped={clipped1} />
              </div>
              <div className="ll2-station-body">
                <span className="ll2-station-label">station 1 · attention</span>
                <span className="ll2-woven-tag ll2-tag-blue">1 · attn(rmsnorm(x, g1))</span>
              </div>
            </div>

            <div className={`ll2-rope-seg${seg2Cut ? " ll2-cut" : ""}`}>
              {seg2Cut ? (
                <>
                  <span className="ll2-rope-piece ll2-upper ll2-ghost" />
                  <span className="ll2-cut-mark" aria-hidden="true">
                    <svg viewBox="0 0 34 20" focusable="false">
                      <path d="M4 4 12 16 M12 16 16 8 M29 4 21 16 M21 16 17 8" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                    </svg>
                  </span>
                  <span className="ll2-rope-piece ll2-lower" />
                </>
              ) : (
                <span className="ll2-rope-piece" />
              )}
            </div>

            <div className={`ll2-station-row${clipped2 ? " ll2-clipped" : ""}`}>
              <div className="ll2-carabiner-wrap">
                <Carabiner station={2} clipped={clipped2} />
              </div>
              <div className="ll2-station-body">
                <span className="ll2-station-label">station 2 · SwiGLU</span>
                <span className="ll2-woven-tag ll2-tag-red">2 · swiglu(rmsnorm(x, g2))</span>
              </div>
            </div>

            <div className="ll2-rope-seg">
              <span className="ll2-rope-piece" />
            </div>

            <div className="ll2-flag-row">
              <svg viewBox="0 0 34 24" className="ll2-knot" aria-hidden="true" focusable="false">
                <Sketch paths={KNOT_PATHS} />
              </svg>
              <div className="ll2-flag-body">
                <span className="ll2-finish">
                  <svg viewBox="0 0 22 22" className="ll2-finish-flag" aria-hidden="true" focusable="false">
                    <line x1="5" y1="3" x2="5" y2="20" stroke="#23201c" strokeWidth="1.8" strokeLinecap="round" />
                    <path d="M5 4 18 7 5 12 Z" fill="#c8462f" stroke="#a43b27" strokeWidth="1.2" strokeLinejoin="round" />
                  </svg>
                  <span>next layer -&gt;</span>
                </span>
                <span className="ll2-foot-flag">2 layers: this pair repeats once</span>
              </div>
            </div>
          </div>

          <div className="ll2-controls">
            <div className="ll2-mode-switch" role="group" aria-label="Residual mode">
              <button
                type="button"
                aria-pressed={mode === "add"}
                className={`ll2-mode-choice${mode === "add" ? " ll2-active" : ""}`}
                onClick={() => changeMode("add")}
              >
                Add to the line
              </button>
              <button
                type="button"
                aria-pressed={mode === "replace"}
                className={`ll2-mode-choice${mode === "replace" ? " ll2-active" : ""}`}
                onClick={() => changeMode("replace")}
              >
                Replace the line
              </button>
            </div>

            <div className="ll2-depth">
              <div className="ll2-depth-btns">
                <button
                  type="button"
                  className="ll2-depth-btn"
                  disabled={step === 0}
                  onClick={() => goStep(step - 1)}
                >
                  Back
                </button>
                <button
                  type="button"
                  className="ll2-depth-btn"
                  disabled={step === 2}
                  onClick={() => goStep(step + 1)}
                >
                  Next
                </button>
              </div>
              <div className="ll2-ticks" role="group" aria-label="Step">
                {STEPS.map((n) => (
                  <button
                    key={n}
                    type="button"
                    className={`ll2-step-tick${step === n ? " ll2-active" : ""}`}
                    aria-current={step === n ? "step" : undefined}
                    aria-label={`Step ${n}`}
                    onClick={() => goStep(n)}
                  >
                    {n}
                  </button>
                ))}
              </div>
              <span className="ll2-stepcount">step {step} of 2</span>
            </div>

            <div className="ll2-dial-readout">
              <div className="ll2-meter-wrap">
                <HealthDial value={health} />
                <p className="ll2-health-caption">health · cos(x, x0)</p>
              </div>
              <div className="ll2-res-readout">
                <p className="ll2-norm-readout">norm {normStr}</p>
                <p className="ll2-formula">{formula}</p>
              </div>
            </div>

            <p className="ll2-footer-stamp">illustrative edits, real residual rule</p>
          </div>
        </div>

        <section className="ll2-check" aria-label="Check yourself">
          <p className="ll2-check-prompt">
            One clip is missing: x = x + ___. Tap the strip that completes the line.
          </p>
          <div className="ll2-loop-row">
            <svg className="ll2-gear-loop" viewBox="0 0 42 54" aria-hidden="true" focusable="false">
              <path d="M12 4 C 4 16, 4 30, 12 42 M30 4 C 38 16, 38 30, 30 42" fill="none" stroke="#9a7b3f" strokeWidth="3" strokeLinecap="round" />
              <rect x="7" y="40" width="28" height="10" rx="4" fill="none" stroke="#9a7b3f" strokeWidth="2.6" />
            </svg>
            <div className="ll2-strips" role="group" aria-label="Cloth strips">
              {STRIPS.map((strip) => {
                const solvedThis = check === "solved" && strip.correct;
                const missThis = check === "miss" && missStrip === strip.n;
                return (
                  <button
                    key={strip.n}
                    type="button"
                    className={`ll2-strip${solvedThis ? " ll2-solved" : ""}${missThis ? " ll2-miss" : ""}`}
                    aria-describedby="ll2-t3-status"
                    onClick={() => pressStrip(strip.n, strip.correct, strip.nudge)}
                  >
                    <span className="ll2-strip-num">strip {strip.n}</span>
                    <span className="ll2-strip-expr">{strip.expr}</span>
                    {solvedThis && (
                      <span className="ll2-stamped">
                        <Tick />
                        stamped
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
          {hadMiss && check !== "solved" && (
            <button type="button" className="ll2-showme" onClick={showMe}>
              Show me
            </button>
          )}
          <p
            id="ll2-t3-status"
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

      <section className="ll2-code" aria-label="Python: pre-norm residual">
        <CodeBlock label="llama3/block.py" code={BLOCK_CODE} output={BLOCK_OUT} highlightLines={[15, 17]} />
        <div className="ll2-shapes">
          <ShapeTag>x (C=64,)</ShapeTag>
          <ShapeTag tone="mint">x0 start</ShapeTag>
          <ShapeTag tone="blue">g1, g2 (64,)</ShapeTag>
        </div>
        <ul className="ll2-points">
          <li>
            <Py>x = x + attn(rmsnorm(x, g1))</Py> (the <Py>rmsnorm</Py> call makes a clean copy for
            attention to read; <Py>x +</Py> adds the edit while keeping the original row, so the norm
            only edges 4.69 → 4.99)
          </li>
          <li>
            <Py>x = x + swiglu(rmsnorm(x, g2))</Py> (the second sublayer reads the updated stream
            through <Py>g2</Py> and adds into the same row; norm ends 5.31, cosine health 0.99, not
            overwritten).
          </li>
        </ul>
      </section>
    </div>
  );
}
