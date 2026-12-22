import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { fmt2, fmt3, lossOf, pplOf, Tick } from "./parts";
import "./lesson.css";

const PANE_X = 34;
const PANE_W = 348;
const SCALE_MAX = 4.7;
const TOP_RAIL = 36;
const BASELINE = 164;

const PANE_PATHS = roughRect(10, 6, 400, 220, {
  seed: "gm5-50-pane",
  stroke: "#9fb8b6",
  strokeWidth: 1.2,
  roughness: 1.1,
});

const RAIL_PATHS = roughLine(22, TOP_RAIL, 398, TOP_RAIL, {
  seed: "gm5-50-rail",
  stroke: "#8d6d3d",
  strokeWidth: 2.4,
  roughness: 1.2,
});

const SCRIBE_PATHS = roughEllipse(0, 0, 12, 12, {
  seed: "gm5-50-scribe",
  stroke: "#6e5a36",
  strokeWidth: 1.2,
  roughness: 1.1,
});

const TICK_VALUES = Array.from({ length: 10 }, (_, i) => i * 0.5);
const TAG_LABELS = ["0.223", "1.609", "2.996"] as const;
const CORRECT_TAG = "1.609";

const STRING_PATHS = TAG_LABELS.map((_, i) => [
  ...roughLine(40, 0, 39, 22, {
    seed: `gm5-50-string-${i}`,
    stroke: "#8a6a3a",
    strokeWidth: 1.4,
    roughness: 1.5,
  }),
  ...roughLine(36, 2, 43, 20, {
    seed: `gm5-50-string-${i}-b`,
    stroke: "#8a6a3a",
    strokeWidth: 1.1,
    roughness: 1.4,
  }),
]);

const CURVE_PTS = Array.from({ length: 26 }, (_, i) => {
  const p = 0.05 + (i / 25) * 0.95;
  const l = lossOf(p);
  const x = 300 + ((p - 0.05) / 0.95) * 78;
  const y = 152 - Math.min(1, l / 3.3) * 42;
  return `${x.toFixed(1)},${y.toFixed(1)}`;
}).join(" ");

const CURVE_DOT = (() => {
  const p = 0.2;
  const l = lossOf(p);
  const x = 300 + ((p - 0.05) / 0.95) * 78;
  const y = 152 - Math.min(1, l / 3.3) * 42;
  return { x, y };
})();

const NUDGE_LOW =
  "That's −ln 0.80, a likely answer. A 0.20 chance is slimmer, so the surprise is longer.";
const NUDGE_HIGH =
  "That's −ln 0.05, a rare answer. 0.20 is four times likelier, so the surprise is shorter.";
const REVEAL =
  "−ln 0.20 = 1.609. A one-in-five chance costs 1.609 of surprise; 0.05 costs 2.996 and 0.80 costs 0.223.";

const LOSS_PY = `import numpy as np

logits = np.array([3.1, 2.6, 2.0, 1.4, 0.8, 0.2])
z = logits - logits.max()
logp = z - np.log(np.exp(z).sum())
print(f"target log-prob {logp[0]:.6f}")
loss = -logp[0]
print(f"loss {loss:.3f}  ppl {np.exp(loss):.2f}")
for q in [0.90, 0.20]:
    print(f"p {q:.2f} -> loss {-np.log(q):.3f}")`;

const LOSS_OUT = `target log-prob -0.823020
loss 0.823  ppl 2.28
p 0.90 -> loss 0.105
p 0.20 -> loss 1.609`;

export default function Ch5_0Loss() {
  const [p, setP] = useState(0.439);
  const [status, setStatus] = useState(
    "p 0.439: loss 0.823, perplexity 2.28. Canonical odds for the lens."
  );
  const [statusSeq, setStatusSeq] = useState(0);
  const [checkPick, setCheckPick] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [checkSeq, setCheckSeq] = useState(0);
  const [swing, setSwing] = useState<{ tag: string; parity: number } | null>(null);

  const loss = lossOf(p);
  const ppl = pplOf(loss);
  const isCanonical = Math.abs(p - 0.439) < 1e-9;
  const frac = loss / SCALE_MAX;
  const scratchX = frac * PANE_W;
  const bracketOffset = PANE_W * (1 - frac);

  const onPChange = (v: number) => {
    const nextLoss = lossOf(v);
    const nextPpl = pplOf(nextLoss);
    setP(v);
    setStatus(`p ${v.toFixed(3)}: loss ${nextLoss.toFixed(3)}, perplexity ${nextPpl.toFixed(2)}.`);
    setStatusSeq((s) => s + 1);
  };

  const backToOdds = () => {
    setP(0.439);
    setStatus("p 0.439: loss 0.823, perplexity 2.28. Canonical odds for the lens.");
    setStatusSeq((s) => s + 1);
  };

  const pickTag = (label: string) => {
    setCheckPick(label);
    if (label === CORRECT_TAG) {
      setSolved(true);
      setFeedback(REVEAL);
    } else {
      setSwing({ tag: label, parity: (swing?.parity ?? 0) + 1 });
      if (!solved) {
        setFeedback(label === "0.223" ? NUDGE_LOW : NUDGE_HIGH);
      } else {
        setFeedback(REVEAL);
      }
    }
    setCheckSeq((s) => s + 1);
  };

  const lifted = solved ? true : checkPick === CORRECT_TAG;

  return (
    <div className="gm5-scene gm5-0">
      <p className="gm5-handline">Slide p. Watch the surprise scratch.</p>

      <div className="gm5-0-top">
        <div className="gm5-0-panebox">
          <svg
            className="gm5-0-panesvg"
            viewBox="0 0 420 240"
            role="img"
            aria-label={`Surprise scale: p ${p.toFixed(3)}, minus log p ${fmt3(loss)}`}
          >
            <defs>
              <linearGradient id="gm5-0-felt" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="#393430" />
                <stop offset="1" stopColor="#292521" />
              </linearGradient>
              <linearGradient id="gm5-0-brass" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="#e5c37b" />
                <stop offset="0.55" stopColor="#b78e47" />
                <stop offset="1" stopColor="#8a682f" />
              </linearGradient>
            </defs>
            <rect x="0" y="0" width="420" height="232" rx="12" fill="url(#gm5-0-felt)" />
            <rect x="10" y="6" width="400" height="220" rx="5" fill="rgba(196, 222, 220, 0.18)" />
            {PANE_PATHS.map((path, i) => (
              <path
                key={`pane-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}

            {/* top rail with the diamond scribe riding it */}
            {RAIL_PATHS.map((path, i) => (
              <path
                key={`rail-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}

            {/* baseline and etched ticks */}
            <line
              x1={PANE_X}
              y1={BASELINE}
              x2={PANE_X + PANE_W}
              y2={BASELINE}
              className="gm5-0-baseline"
            />
            {TICK_VALUES.map((v) => {
              const x = PANE_X + (v / SCALE_MAX) * PANE_W;
              const isHalf = Math.abs(v - Math.round(v)) > 1e-9;
              return (
                <line
                  key={`tick-${v}`}
                  x1={x}
                  y1={BASELINE}
                  x2={x}
                  y2={BASELINE + (isHalf ? 4 : 7)}
                  className={`gm5-0-tick${isHalf ? " gm5-0-tick-half" : ""}`}
                />
              );
            })}
            {/* canonical etched tick at 0.823 */}
            <line
              x1={PANE_X + (0.823 / SCALE_MAX) * PANE_W}
              y1={BASELINE - 7}
              x2={PANE_X + (0.823 / SCALE_MAX) * PANE_W}
              y2={BASELINE + 7}
              className="gm5-0-canontick"
            />

            {/* pencil length bracket under the baseline */}
            <line x1={PANE_X} y1="192" x2={PANE_X} y2="197" className="gm5-0-bracket" />
            <line
              x1={PANE_X}
              y1="192"
              x2={PANE_X + PANE_W}
              y2="192"
              className="gm5-0-bracket gm5-0-bracketline"
              strokeDasharray={PANE_W}
              strokeDashoffset={bracketOffset}
            />
            <g
              className="gm5-0-scratchg"
              style={{ transform: `translateX(${scratchX.toFixed(2)}px)` }}
            >
              <line
                x1={PANE_X}
                y1="197"
                x2={PANE_X}
                y2="192"
                className="gm5-0-bracket"
              />
              <line
                x1={PANE_X}
                y1={TOP_RAIL + 4}
                x2={PANE_X}
                y2={BASELINE}
                className="gm5-0-scratch"
              />
              <path
                d={`M ${PANE_X - 4} ${BASELINE - 8} L ${PANE_X} ${BASELINE - 1} L ${PANE_X + 4} ${BASELINE - 8}`}
                className="gm5-0-scratchhead"
              />
              <g transform={`translate(${PANE_X} ${TOP_RAIL})`}>
                <rect x="-9" y="-6" width="18" height="10" rx="2.5" fill="url(#gm5-0-brass)" stroke="#6e5a36" strokeWidth="1.2" />
                <circle r="5.4" fill="#d8b56b" stroke="#6e5a36" strokeWidth="1.3" />
                <circle r="1.5" fill="#5c4a2c" />
                {SCRIBE_PATHS.map((path, i) => (
                  <path
                    key={`scribe-${i}`}
                    d={path.d}
                    fill="none"
                    stroke={path.stroke}
                    strokeWidth={path.strokeWidth}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
              </g>
            </g>

            {/* small pencil sketch of -ln p in the lower-right corner */}
            <g className="gm5-0-sketch">
              <line x1="296" y1="152" x2="382" y2="152" className="gm5-0-sketchaxis" />
              <line x1="296" y1="152" x2="296" y2="108" className="gm5-0-sketchaxis" />
              <polyline points={CURVE_PTS} className="gm5-0-sketchcurve" />
              <circle cx={CURVE_DOT.x} cy={CURVE_DOT.y} r="2.2" className="gm5-0-sketchdot" />
              <text x={CURVE_DOT.x + 4} y={CURVE_DOT.y - 4} className="gm5-0-sketchtext">
                0.20
              </text>
              <text x="300" y="119" className="gm5-0-sketchtext">
                −ln p
              </text>
            </g>

            {/* pencil pin through the pane at the canonical stop */}
            {isCanonical && (
              <g>
                <line
                  x1={PANE_X + (0.823 / SCALE_MAX) * PANE_W}
                  y1="24"
                  x2={PANE_X + (0.823 / SCALE_MAX) * PANE_W}
                  y2={BASELINE - 8}
                  className="gm5-0-pin"
                />
                <circle
                  cx={PANE_X + (0.823 / SCALE_MAX) * PANE_W}
                  cy="24"
                  r="3.2"
                  fill="url(#gm5-0-brass)"
                  stroke="#6e5a36"
                  strokeWidth="1.1"
                />
              </g>
            )}
          </svg>

          {/* tick labels kept as HTML so they stay legible at 280px */}
          <div className="gm5-0-overlay" aria-hidden="true">
            {TICK_VALUES.map((v) => {
              const x = PANE_X + (v / SCALE_MAX) * PANE_W;
              const isHalf = Math.abs(v - Math.round(v)) > 1e-9;
              return (
                <span
                  key={`lab-${v}`}
                  className={`gm5-0-ticklab${isHalf ? " gm5-0-ticklab-half" : ""}`}
                  style={{ left: `${(x / 420) * 100}%`, top: `${(181 / 240) * 100}%` }}
                >
                  {v === 0 ? "0" : v.toFixed(1)}
                </span>
              );
            })}
            <span
              className="gm5-0-bracketlab"
              style={{ left: `${(PANE_X / 420) * 100}%`, top: `${(199 / 240) * 100}%` }}
            >
              −ln p = {fmt3(loss)}
            </span>
          </div>

          {isCanonical && (
            <div className="gm5-0-flag">
              <span className="gm5-0-flagpin" aria-hidden="true" />
              canonical p 0.439 · loss 0.823 · ppl 2.28
            </div>
          )}
        </div>

        <aside className="gm5-0-slip" aria-label="Loss readout">
          <div key={p} className="gm5-0-sliplines">
            <span className="gm5-0-slipline">p = {fmt3(p)}</span>
            <span className="gm5-0-slipline">−ln p = {fmt3(loss)}</span>
            <span className="gm5-0-slipline">ppl = {fmt2(ppl)}</span>
          </div>
          <span className="gm5-0-slipnote">ppl = e^loss</span>
        </aside>
      </div>

      <div className="gm5-0-controls">
        <div className="gm5-0-slider">
          <Slider
            id="gm5-50-p"
            label='Probability p given to " lens"'
            min={0.01}
            max={1}
            step={0.001}
            value={p}
            onChange={onPChange}
            minLabel="p 0.01"
            maxLabel="p 1.00"
            valueText={`p ${fmt3(p)}, loss ${fmt3(loss)}`}
          />
        </div>
        <button type="button" className="doodle-btn gm5-0-back" onClick={backToOdds}>
          Back to lens odds
        </button>
      </div>

      <div className="gm5-0-tagblock">
        <p className="gm5-0-prompt">A 0.20 chance gives which loss? Tap the hanging brass tag.</p>
        <div className="gm5-0-tagrail" aria-hidden="true" />
        <div className="gm5-0-tags">
          {TAG_LABELS.map((label, i) => {
            const isLifted = label === CORRECT_TAG && lifted;
            const isSwung = swing?.tag === label;
            const swingClass = isSwung
              ? swing.parity % 2 === 0
                ? " gm5-swing-a"
                : " gm5-swing-b"
              : "";
            return (
              <div
                key={label}
                className={`gm5-0-tagcell${isLifted ? " gm5-is-lifted" : ""}${swingClass}`}
              >
                <svg
                  className="gm5-0-string"
                  viewBox="0 0 80 24"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                  focusable="false"
                >
                  {STRING_PATHS[i].map((path, j) => (
                    <path
                      key={j}
                      d={path.d}
                      fill="none"
                      stroke={path.stroke}
                      strokeWidth={path.strokeWidth}
                      vectorEffect="non-scaling-stroke"
                    />
                  ))}
                </svg>
                <span className="gm5-0-tagstub" aria-hidden="true" />
                <button
                  type="button"
                  className="gm5-0-tag"
                  aria-pressed={isLifted}
                  aria-label={`Hanging tag ${label}`}
                  onClick={() => pickTag(label)}
                >
                  <span className="gm5-0-taghole" aria-hidden="true" />
                  <span className="gm5-0-tagnum">{label}</span>
                  {isLifted && <Tick className="gm5-0-tagtick" />}
                </button>
              </div>
            );
          })}
        </div>
        <div className="gm5-0-checklive" aria-live="polite" aria-atomic="true">
          {feedback && (
            <p
              key={checkSeq}
              className={`gm5-feedback${solved ? " gm5-feedback-good" : " gm5-feedback-nudge"}`}
            >
              {feedback}
            </p>
          )}
        </div>
      </div>

      <div className="gm5-sr" aria-live="polite" aria-atomic="true">
        <p key={statusSeq}>{status}</p>
      </div>

      <div className="gm5-prose">
        <p>
          Cross-entropy turns the chance given to the right token into one number: −ln p. A near-certain 0.90
          costs only 0.105. A slim 0.20 costs 1.609, and 0.05 costs 2.996.
        </p>
        <p>
          For the canonical six odds, the right lens got 0.439104: loss 0.823, perplexity 2.28. The untrained
          guess is already pointed at &apos; lens&apos; — it just is not sure yet.
        </p>
      </div>

      <CodeBlock code={LOSS_PY} label="loss.py" output={LOSS_OUT} className="gm5-code" />
      <p className="gm5-code-note">
        <Py>logp = z - np.log(np.exp(z).sum())</Py> — "log-softmax without underflow: the canonical logits
        are already after the 30·tanh cap, so no second softcap here"; <Py>loss = -logp[0]</Py> — "the target
        is index 0, &apos; lens&apos;; loss is minus its log-probability, and e^loss is perplexity".
      </p>

      <p className="gm5-bridge">Next: where that surprise comes from, step by step, backwards.</p>
    </div>
  );
}
