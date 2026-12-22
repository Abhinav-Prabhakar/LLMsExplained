import { useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { TINY } from "../../data";
import {
  PencilUnderline,
  SketchArrow,
  TickStamp,
  pad4,
  rmsNormRow,
} from "./parts";
import "./lesson.css";

const CODE = `import numpy as np

x = np.array([1e-4, 0.0])                          # a nearly silent row
for eps in (1e-5, 1e-6):
    y = x / np.sqrt((x**2).mean() + eps)          # no centring, just RMS + eps
    print(f"eps {eps:.0e}:", np.round(y, 4).tolist())
big = np.array([3.0, 4.0])
print("size 5 row:", np.round(big / np.sqrt((big**2).mean() + 1e-6), 4).tolist())`;

const OUT = `eps 1e-05: [0.0316, 0.0]
eps 1e-06: [0.0998, 0.0]
size 5 row: [0.8485, 1.1314]`;

const EPS_LOW = 1e-5;
const EPS_HIGH = TINY.eps;
const DIM_ROW: readonly [number, number] = [1e-4, 0];
const BIG_ROW: readonly [number, number] = [3, 4];

const CHECK_PROMPT = "Lift the paper sleeve that matches eps 1e-6 on [1e-4, 0].";

const CHECK_OPTIONS = [
  {
    label: "[0.0316, 0.0000]",
    nudge: "That's the eps 1e-5 sleeve. Smaller eps divides by less.",
  },
  { label: "[0.0998, 0.0000]", nudge: "" },
  { label: "[1.0000, 0.0000]", nudge: "1.0000 would need almost no eps. Try again." },
] as const;

const CORRECT_INDEX = 1;
const REVEAL = "At eps 1e-6 the dim row divides by less: [0.0998, 0.0000].";

const WHEEL_TICKS = Array.from({ length: 24 }, (_, i) => i);

export default function Ch2_1RmsNorm() {
  const [eps, setEps] = useState<number>(EPS_HIGH);
  const [gain, setGain] = useState(1);

  const [pick, setPick] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "idle" | "miss" | "hit"; text: string }>({
    kind: "idle",
    text: "",
  });
  const feedbackRef = useRef<HTMLParagraphElement>(null);

  const dimY = rmsNormRow(DIM_ROW, eps, gain);
  const bigY = rmsNormRow(BIG_ROW, eps, gain);
  const high = eps === EPS_HIGH;
  const collarY = high ? 126 : 158;
  const flameScale = Math.min(1.3, 0.68 + Math.hypot(dimY[0], dimY[1]) * 2.4);

  const leverAngle = high ? 30 : 150;
  const leverRad = (leverAngle * Math.PI) / 180;
  const leverX = 60 + 34 * Math.cos(leverRad);
  const leverY = 66 - 34 * Math.sin(leverRad);

  const wheelDeg = ((gain - 0.5) / 1.5) * 240 - 120;

  const reset = () => {
    setEps(EPS_HIGH);
    setGain(1);
  };

  const attempt = (index: number) => {
    setPick(index);
    if (index === CORRECT_INDEX) {
      setFeedback({ kind: "hit", text: REVEAL });
      feedbackRef.current?.focus();
    } else {
      setFeedback({ kind: "miss", text: CHECK_OPTIONS[index].nudge });
    }
  };

  return (
    <div className="qw2-1">
      <p className="qw2-prose">
        A row is a list of numbers. RMSNorm squares them, averages, takes the root, and divides
        every number by that size — no mean subtraction. Direction stays; scale resets. A little
        eps under the root keeps a nearly silent row from dividing by zero, and a learned gain g
        rescales each coordinate. Qwen 2.5 uses eps 1e-6.
      </p>

      <section className="qw2-1-scene" aria-label="RMSNorm hurricane lantern">
        <div className="qw2-1-top">
          <div className="qw2-1-lantern-col">
            <div className="qw2-1-beam" aria-hidden="true" />
            <svg
              className="qw2-1-lantern"
              viewBox="0 0 220 272"
              role="img"
              aria-label={`Hurricane lantern with its brass collar set ${
                high ? "high" : "low"
              } for eps ${high ? "1e-6" : "1e-5"}`}
            >
              <defs>
                <linearGradient id="qw2-1-brass" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stopColor="#f0d59b" />
                  <stop offset="0.5" stopColor="#cda45d" />
                  <stop offset="1" stopColor="#9c7637" />
                </linearGradient>
                <linearGradient id="qw2-1-glass" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor="rgba(235,246,248,0.86)" />
                  <stop offset="0.65" stopColor="rgba(214,229,233,0.52)" />
                  <stop offset="1" stopColor="rgba(203,220,224,0.72)" />
                </linearGradient>
                <linearGradient id="qw2-1-flame" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor="#fff3b8" />
                  <stop offset="0.55" stopColor="#f7c04a" />
                  <stop offset="1" stopColor="#d87a1f" />
                </linearGradient>
              </defs>

              <path
                d="M110 0 V20"
                stroke="#8a6a2f"
                strokeWidth="3"
                strokeLinecap="round"
                fill="none"
              />
              <circle cx="110" cy="28" r="7" fill="none" stroke="#8a6a2f" strokeWidth="3" />
              <ellipse
                cx="110"
                cy="43"
                rx="4.4"
                ry="7"
                fill="none"
                stroke="#8a6a2f"
                strokeWidth="2.6"
              />
              <ellipse
                cx="110"
                cy="55"
                rx="4.4"
                ry="7"
                fill="none"
                stroke="#8a6a2f"
                strokeWidth="2.6"
              />

              <path
                d="M82 74 C 88 60 98 54 110 54 C 122 54 132 60 138 74 Z"
                fill="url(#qw2-1-brass)"
                stroke="#6b5326"
                strokeWidth="2"
                strokeLinejoin="round"
              />
              <circle cx="100" cy="65" r="2.2" fill="#6b5326" opacity="0.7" />
              <circle cx="110" cy="62" r="2.2" fill="#6b5326" opacity="0.7" />
              <circle cx="120" cy="65" r="2.2" fill="#6b5326" opacity="0.7" />

              <path
                d="M80 74 C 66 86 66 108 70 122 L68 202 C 68 218 82 228 98 228 L122 228 C 138 228 152 218 152 202 L150 122 C 154 108 154 86 140 74 Z"
                fill="url(#qw2-1-glass)"
                stroke="#8fa2a6"
                strokeWidth="2.4"
                strokeLinejoin="round"
              />
              <path
                d="M84 98 C 80 122 80 170 84 204"
                fill="none"
                stroke="rgba(255,255,255,0.8)"
                strokeWidth="5"
                strokeLinecap="round"
              />

              <ellipse
                cx="110"
                cy="190"
                rx="27"
                ry="31"
                fill="rgba(246,190,74,0.2)"
              />
              <line
                x1="110"
                y1="222"
                x2="110"
                y2="206"
                stroke="#5b4526"
                strokeWidth="2.4"
              />
              <g
                transform={`translate(110 206) scale(${flameScale}) translate(-110 -206)`}
              >
                <path
                  d="M110 206 C 93 195 98 178 110 162 C 122 178 127 195 110 206 Z"
                  fill="url(#qw2-1-flame)"
                  stroke="#c77a1f"
                  strokeWidth="1.4"
                />
                <path
                  d="M110 203 C 102 196 105 187 110 179 C 115 187 118 196 110 203 Z"
                  fill="#fff5c8"
                />
              </g>

              <line
                x1="168"
                y1="104"
                x2="168"
                y2="206"
                stroke="#6b5326"
                strokeWidth="2.4"
                strokeLinecap="round"
              />
              <line x1="163" y1="126" x2="173" y2="126" stroke="#6b5326" strokeWidth="2.4" />
              <line x1="163" y1="158" x2="173" y2="158" stroke="#6b5326" strokeWidth="2.4" />

              <rect
                x="60"
                y={collarY}
                width="102"
                height="14"
                rx="7"
                fill="url(#qw2-1-brass)"
                stroke="#6b5326"
                strokeWidth="2"
              />
              <rect
                x="152"
                y={collarY - 4}
                width="14"
                height="22"
                rx="4"
                fill="url(#qw2-1-brass)"
                stroke="#6b5326"
                strokeWidth="1.8"
              />
              <circle cx="163" cy={collarY + 7} r="3" fill="#6b5326" />
              <circle cx="76" cy={collarY + 7} r="3.4" fill="#6b5326" opacity="0.75" />

              <path
                d="M64 228 H156 L150 248 C 148 256 140 260 130 260 H90 C 80 260 72 256 70 248 Z"
                fill="url(#qw2-1-brass)"
                stroke="#6b5326"
                strokeWidth="2"
                strokeLinejoin="round"
              />
              <rect x="76" y="259" width="18" height="6" rx="2.5" fill="#6b5326" />
              <rect x="126" y="259" width="18" height="6" rx="2.5" fill="#6b5326" />
            </svg>

            <p className="qw2-1-collarnote" aria-hidden="true">
              <SketchArrow className="qw2-1-collarnote-arrow" />
              <span>lower collar, more trim</span>
            </p>
            <p className="qw2-1-dimtag">dim row [1e-4, 0.0]</p>
          </div>

          <div className="qw2-1-controls">
            <div className="qw2-1-eps">
              <span className="qw2-1-ctl-label">eps</span>
              <svg className="qw2-1-quadrant" viewBox="0 0 120 76" aria-hidden="true">
                <path
                  d="M30.6 49 A 34 34 0 0 1 89.4 49 L60 66 Z"
                  fill="rgba(205,164,93,0.34)"
                  stroke="#8a6a2f"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
                <path
                  d="M30.6 49 A 34 34 0 0 1 89.4 49"
                  fill="none"
                  stroke="#6b5326"
                  strokeWidth="3.2"
                  strokeLinecap="round"
                />
                <circle cx="30.6" cy="49" r="3.4" fill="#6b5326" />
                <circle cx="89.4" cy="49" r="3.4" fill="#6b5326" />
                <line
                  x1="60"
                  y1="66"
                  x2={leverX}
                  y2={leverY}
                  stroke="#6b5326"
                  strokeWidth="4.4"
                  strokeLinecap="round"
                />
                <circle cx={leverX} cy={leverY} r="6" fill="#f6d64a" stroke="#6b5326" strokeWidth="2" />
                <circle cx="60" cy="66" r="5" fill="#6b5326" />
              </svg>
              <div className="qw2-1-toggle">
                <Toggle
                  id="qw2-1-eps"
                  label="eps"
                  checked={high}
                  onChange={(on) => setEps(on ? EPS_HIGH : EPS_LOW)}
                  offText="eps 1e-5"
                  onText="eps 1e-6"
                />
              </div>
              <span className="qw2-1-sticker">1e-6 on Tiny and 7B</span>
            </div>

            <div className="qw2-1-gain">
              <div className="qw2-1-wheelwrap">
                <svg className="qw2-1-wheel" viewBox="0 0 120 120" aria-hidden="true">
                  <defs>
                    <radialGradient id="qw2-1-wheelbrass" cx="38%" cy="32%" r="74%">
                      <stop offset="0" stopColor="#f2dba6" />
                      <stop offset="0.55" stopColor="#cba35d" />
                      <stop offset="1" stopColor="#967134" />
                    </radialGradient>
                  </defs>
                  <polygon points="60,2 56,10 64,10" fill="#6b5326" />
                  <circle
                    cx="60"
                    cy="60"
                    r="50"
                    fill="url(#qw2-1-wheelbrass)"
                    stroke="#6b5326"
                    strokeWidth="2.4"
                  />
                  {WHEEL_TICKS.map((i) => (
                    <line
                      key={i}
                      x1="60"
                      y1="10"
                      x2="60"
                      y2="16"
                      stroke="#6b5326"
                      strokeWidth="2"
                      transform={`rotate(${i * 15} 60 60)`}
                    />
                  ))}
                  <circle cx="60" cy="60" r="34" fill="rgba(251,247,238,0.35)" stroke="#6b5326" strokeWidth="1.6" />
                  <g transform={`rotate(${wheelDeg} 60 60)`}>
                    <line
                      x1="60"
                      y1="60"
                      x2="60"
                      y2="27"
                      stroke="#23201c"
                      strokeWidth="4"
                      strokeLinecap="round"
                    />
                    <circle cx="60" cy="27" r="4.4" fill="#f6d64a" stroke="#23201c" strokeWidth="1.8" />
                  </g>
                  <circle cx="60" cy="60" r="7" fill="#6b5326" />
                  <circle cx="60" cy="60" r="2.6" fill="#f2dba6" />
                </svg>
                <span className="qw2-1-gainnote">learned gain g rescales</span>
              </div>
              <div className="qw2-1-gain-slider">
                <Slider
                  id="qw2-1-gain"
                  label="gain g"
                  min={0.5}
                  max={2}
                  step={0.1}
                  value={gain}
                  onChange={(v) => setGain(Math.round(v * 10) / 10)}
                  minLabel="0.5"
                  maxLabel="2.0"
                  valueText={`${gain.toFixed(1)} ×`}
                />
              </div>
            </div>

            <button type="button" className="doodle-btn qw2-1-reset" onClick={reset}>
              Reset
            </button>
          </div>
        </div>

        <div className="qw2-1-panewrap">
          <div className="qw2-1-pane" role="group" aria-label="RMSNorm readout pane">
            <span className="qw2-1-panetape" aria-hidden="true" />
            <div className="qw2-1-panehead">
              <span className="qw2-1-panetitle">RMSNorm</span>
              <span className="qw2-1-formula">y = x / sqrt(mean(x²) + eps) * g</span>
            </div>
            <p className="qw2-1-nomean" aria-hidden="true">
              <PencilUnderline className="qw2-1-nomean-line" />
              <span>no mean centring</span>
            </p>
            <div className="qw2-1-pane-row">
              <span className="qw2-1-pane-label">dim row [1e-4, 0.0]</span>
              <span className="qw2-1-bracket">
                <span className="qw2-1-b1">[{pad4(dimY[0])},</span>{" "}
                <span className="qw2-1-b2">{pad4(dimY[1])}]</span>
              </span>
            </div>
            <div className="qw2-1-pane-row">
              <span className="qw2-1-pane-label">row [3.0, 4.0]</span>
              <span className="qw2-1-bracket">
                <span className="qw2-1-b1">[{pad4(bigY[0])},</span>{" "}
                <span className="qw2-1-b2">{pad4(bigY[1])}]</span>
              </span>
            </div>
          </div>
          <p className="qw2-1-bigtag">row [3.0, 4.0]</p>
        </div>

        <div className="qw2-1-check">
          <p className="qw2-1-check-prompt">{CHECK_PROMPT}</p>
          <div className="qw2-1-sleeves" role="group" aria-label="Choose a paper sleeve">
            {CHECK_OPTIONS.map((opt, i) => {
              const isPicked = pick === i;
              const isHit = feedback.kind === "hit" && pick === i;
              return (
                <button
                  key={opt.label}
                  type="button"
                  className={`qw2-1-sleeve${isPicked ? " is-picked" : ""}${
                    isHit ? " is-correct" : ""
                  }`}
                  aria-pressed={isPicked}
                  onClick={() => attempt(i)}
                >
                  <span className="qw2-1-pegs" aria-hidden="true">
                    <span />
                    <span />
                  </span>
                  <span className="qw2-1-sleeve-text">{opt.label}</span>
                  {isHit && <TickStamp className="qw2-1-sleeve-stamp" />}
                </button>
              );
            })}
          </div>
          <p
            ref={feedbackRef}
            tabIndex={-1}
            aria-live="polite"
            className={`qw2-1-feedback${
              feedback.kind === "miss"
                ? " is-miss"
                : feedback.kind === "hit"
                  ? " is-hit"
                  : ""
            }`}
          >
            {feedback.text}
          </p>
        </div>
      </section>

      <section className="qw2-code" aria-label="Python: RMSNorm and eps">
        <CodeBlock label="2.1_rmsnorm.py" code={CODE} output={OUT} />
      </section>
    </div>
  );
}
