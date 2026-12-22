import { useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { QWEN25_7B, fmt, ropeAngle } from "../../data";
import { TickStamp, angleText, wavelength } from "./parts";
import "./lesson.css";

const DIM = 64;
const MAX_SEAT = QWEN25_7B.block;
const QWEN_BASE = QWEN25_7B.ropeTheta;
const LOW_BASE = 10_000;
const DEFAULT_SEAT = 8192;
const DEFAULT_PAIR = 8;
const PRESETS = [0, 1, 8191, 131071] as const;
const TWO_PI = Math.PI * 2;

const CODE = `import numpy as np

def turns(pos, base, pair, dim=64):
    return pos * base ** (-2 * pair / dim)         # angle in radians

for base in (10_000, 1_000_000):
    wave = [round(2 * np.pi * base ** (2 * p / 64), 1) for p in (8, 16)]
    print(f"base {base:>9}: wavelength at pair 8, 16 = {wave}")
print("pair 8 at pos 8,192:")
for base in (10_000, 1_000_000):
    print(f"  base {base:>9}: angle = {turns(8192, base, 8):.2f} rad")`;

const OUT = `base     10000: wavelength at pair 8, 16 = [62.8, 628.3]
base   1000000: wavelength at pair 8, 16 = [198.7, 6283.2]
pair 8 at pos 8,192:
  base     10000: angle = 819.20 rad
  base   1000000: angle = 259.05 rad`;

const CHECK_PROMPT =
  "Turn the rosette dial to pair 8's angle at seat 8,192 under θ = 1,000,000.";

const DETENTS = [
  { label: "819.20 rad", nudge: "That's the θ = 10,000 spin. Bigger θ turns slower." },
  { label: "259.05 rad", nudge: "" },
  { label: "8,192.00 rad", nudge: "8,192 is the seat, not the turn." },
] as const;

const CORRECT_INDEX = 1;
const REVEAL = "At θ = 1,000,000 pair 8 turns 259.05 rad at seat 8,192.";

const LANTERNS = [
  { letter: "Q", tone: "q" },
  { letter: "K", tone: "k" },
] as const;

export default function Ch2_2RoPE() {
  const [seat, setSeat] = useState<number>(DEFAULT_SEAT);
  const [pair, setPair] = useState<number>(DEFAULT_PAIR);
  const [base, setBase] = useState<number>(QWEN_BASE);

  const [pick, setPick] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "idle" | "miss" | "hit"; text: string }>({
    kind: "idle",
    text: "",
  });
  const feedbackRef = useRef<HTMLParagraphElement>(null);

  const raw = ropeAngle(seat, pair, DIM, base);
  const wrapped = raw % TWO_PI;
  const angleValue = angleText(raw);
  const waveValue = wavelength(base, pair).toFixed(1);
  const frac = seat / MAX_SEAT;
  const leftPct = `${frac * 100}%`;

  const reset = () => {
    setSeat(DEFAULT_SEAT);
    setPair(DEFAULT_PAIR);
    setBase(QWEN_BASE);
  };

  const attempt = (index: number) => {
    setPick(index);
    if (index === CORRECT_INDEX) {
      setFeedback({ kind: "hit", text: REVEAL });
      feedbackRef.current?.focus();
    } else {
      setFeedback({ kind: "miss", text: DETENTS[index].nudge });
    }
  };

  const hit = feedback.kind === "hit";
  const checkAngle = hit ? ropeAngle(8192, 8, DIM, QWEN_BASE) % TWO_PI : 0;

  return (
    <div className="qw2-2">
      <p className="qw2-prose">
        Position lives in the angle. Cut each query and key vector into pairs; pair p at seat t
        turns by t × θ^(−2p/64) radians. At θ = 10,000, pair 8 spins 819.20 radians by seat 8,192.
        Raise θ to 1,000,000 and the same pair turns a gentler 259.05 radians; longer waves stay
        smooth across far seats.
      </p>

      <section className="qw2-2-scene" aria-label="RoPE swivel-hook pole">
        <div className="qw2-2-night">
          <span className="qw2-2-pole" aria-hidden="true" />
          <div className="qw2-2-track">
          <div className="qw2-2-hooks" style={{ left: leftPct }}>
            {LANTERNS.map((l) => (
              <div key={l.letter} className={`qw2-2-lantern qw2-2-${l.tone}`}>
                <svg className="qw2-2-swivel" viewBox="0 0 28 22" aria-hidden="true">
                  <path
                    d="M5 17 C 7 4 21 4 23 17"
                    fill="none"
                    stroke="#e7d9b0"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                  <path
                    d="M19 14 23 18 26 12"
                    fill="none"
                    stroke="#e7d9b0"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span className="qw2-2-hookring" aria-hidden="true" />
                <span className="qw2-2-pod">
                  <span className="qw2-2-letter">{l.letter}</span>
                </span>
                <span className="qw2-2-tassel" aria-hidden="true" />
              </div>
            ))}
            <div className="qw2-2-rosette-wrap">
              <svg className="qw2-2-rosette" viewBox="0 0 64 64" aria-hidden="true">
                <path
                  d="M9 41 A 27 27 0 0 1 46 13"
                  fill="none"
                  stroke="#d8d2bd"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeDasharray="4 3"
                />
                <path
                  d="M42 12 47 13 45 18"
                  fill="none"
                  stroke="#d8d2bd"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <g
                  className="qw2-2-rosette-turn"
                  style={{ transform: `rotate(${wrapped}rad)`, transformOrigin: "50% 50%" }}
                >
                  <ellipse
                    cx="32"
                    cy="32"
                    rx="9"
                    ry="15.5"
                    fill="#dbe8f5"
                    stroke="#2f5d8c"
                    strokeWidth="1.6"
                    transform="rotate(-45 32 32)"
                  />
                  <ellipse
                    cx="32"
                    cy="32"
                    rx="9"
                    ry="15.5"
                    fill="#f7ddd2"
                    stroke="#c8462f"
                    strokeWidth="1.6"
                    transform="rotate(45 32 32)"
                  />
                  <text
                    x="43.2"
                    y="21.8"
                    textAnchor="middle"
                    dominantBaseline="central"
                    fontFamily='"Patrick Hand", "Segoe Print", cursive'
                    fontSize="10"
                    fontWeight="700"
                    fill="#23466b"
                  >
                    Q
                  </text>
                  <text
                    x="20.8"
                    y="21.8"
                    textAnchor="middle"
                    dominantBaseline="central"
                    fontFamily='"Patrick Hand", "Segoe Print", cursive'
                    fontSize="10"
                    fontWeight="700"
                    fill="#8e2f1e"
                  >
                    K
                  </text>
                  <circle cx="32" cy="32" r="4.6" fill="#cda45d" stroke="#6b5326" strokeWidth="1.6" />
                  <circle cx="32" cy="32" r="1.4" fill="#6b5326" />
                </g>
              </svg>
            </div>
            <span className="qw2-2-rossnote" aria-hidden="true">
              same turn for Q and K
            </span>
          </div>
          <span className="qw2-2-pointer" style={{ left: leftPct }} aria-hidden="true" />
          </div>
          <div className="qw2-2-chalkends" aria-hidden="true">
            <span className="qw2-2-endnum">0</span>
            <span className="qw2-2-chalkarrow">
              <svg viewBox="0 0 44 10" focusable="false">
                <path
                  d="M3 5 H40 M34 1.5 40 5 34 8.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>seat 0 → seat 131,072</span>
            </span>
            <span className="qw2-2-endnum">{fmt(MAX_SEAT)}</span>
          </div>
        </div>

        <div className="qw2-2-readout" role="group" aria-label="RoPE angle and wavelength">
          <span className="qw2-2-tape" aria-hidden="true" />
          <span className="qw2-2-roitem">
            <span className="qw2-2-rolabel">angle</span>{" "}
            <strong className="qw2-2-roval">{angleValue} rad</strong>
          </span>
          <span className="qw2-2-rosplit" aria-hidden="true">
            ·
          </span>
          <span className="qw2-2-roitem">
            <span className="qw2-2-rolabel">wavelength</span>{" "}
            <strong className="qw2-2-roval">{waveValue}</strong>
          </span>
        </div>

        <div className="qw2-2-controls">
          <div className="qw2-2-seat-ctl">
            <div className="qw2-2-seat-slider">
              <Slider
                id="qw2-2-seat"
                label="seat"
                min={0}
                max={MAX_SEAT}
                step={1}
                value={seat}
                onChange={setSeat}
                minLabel={fmt(0)}
                maxLabel={fmt(MAX_SEAT)}
                valueText={fmt(seat)}
              />
            </div>
            <div className="qw2-2-presets" role="group" aria-label="Seat presets">
              {PRESETS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`qw2-2-preset${seat === p ? " is-on" : ""}`}
                  aria-pressed={seat === p}
                  onClick={() => setSeat(p)}
                >
                  {fmt(p)}
                </button>
              ))}
            </div>
          </div>

          <div className="qw2-2-pair-ctl">
            <div className="qw2-2-pair-head">
              <label htmlFor="qw2-2-pair" className="qw2-2-ctl-label">
                pair
              </label>
              <output htmlFor="qw2-2-pair" className="qw2-2-pair-val">
                {pair}
              </output>
            </div>
            <div className="qw2-2-pairticks" aria-hidden="true" />
            <input
              id="qw2-2-pair"
              type="range"
              min={0}
              max={31}
              step={1}
              value={pair}
              aria-valuetext={`pair ${pair}`}
              onChange={(e) => setPair(Number(e.target.value))}
            />
            <span className="qw2-2-pairnote">pairs 0–31 in dim 64</span>
          </div>

          <div className="qw2-2-base-ctl">
            <span className="qw2-2-ctl-label">base</span>
            <div className="qw2-2-toggle">
              <Toggle
                id="qw2-2-base"
                label="base"
                checked={base === QWEN_BASE}
                onChange={(on) => setBase(on ? QWEN_BASE : LOW_BASE)}
                offText="θ 10,000"
                onText="θ 1,000,000"
              />
            </div>
            <span className="qw2-2-basenote">θ 1,000,000, longer waves</span>
          </div>

          <div className="qw2-2-resetwrap">
            <button type="button" className="doodle-btn qw2-2-reset" onClick={reset}>
              Reset
            </button>
          </div>
        </div>

        <div className="qw2-2-check">
          <p className="qw2-2-check-prompt">{CHECK_PROMPT}</p>
          <div className="qw2-2-checkstage">
            <div className="qw2-2-checkrosette-wrap">
              <svg
                className="qw2-2-checkrosette"
                viewBox="0 0 80 80"
                aria-hidden="true"
                style={{ transform: `rotate(${checkAngle}rad)`, transformOrigin: "50% 50%" }}
              >
                <defs>
                  <radialGradient id="qw2-2-checkbrass" cx="36%" cy="30%" r="76%">
                    <stop offset="0" stopColor="#f2dba6" />
                    <stop offset="0.55" stopColor="#cba35d" />
                    <stop offset="1" stopColor="#967134" />
                  </radialGradient>
                </defs>
                <circle
                  cx="40"
                  cy="40"
                  r="36"
                  fill="url(#qw2-2-checkbrass)"
                  stroke="#6b5326"
                  strokeWidth="2.2"
                />
                <circle cx="40" cy="40" r="27" fill="#fbf7ee" stroke="#6b5326" strokeWidth="1.6" />
                <ellipse
                  cx="40"
                  cy="40"
                  rx="8.5"
                  ry="21"
                  fill="#dbe8f5"
                  stroke="#2f5d8c"
                  strokeWidth="1.6"
                  transform="rotate(-45 40 40)"
                />
                <ellipse
                  cx="40"
                  cy="40"
                  rx="8.5"
                  ry="21"
                  fill="#f7ddd2"
                  stroke="#c8462f"
                  strokeWidth="1.6"
                  transform="rotate(45 40 40)"
                />
                <circle cx="40" cy="40" r="5" fill="#cda45d" stroke="#6b5326" strokeWidth="1.6" />
                <circle cx="40" cy="40" r="1.6" fill="#6b5326" />
                <circle cx="40" cy="4" r="2.6" fill="#6b5326" />
              </svg>
              {hit && <TickStamp className="qw2-2-checkstamp" />}
            </div>
            <div className="qw2-2-detents" role="group" aria-label="Choose the rosette detent">
              {DETENTS.map((d, i) => {
                const isPicked = pick === i;
                const isHit = hit && pick === i;
                return (
                  <button
                    key={d.label}
                    type="button"
                    className={`qw2-2-detent${isPicked ? " is-picked" : ""}${
                      isHit ? " is-correct" : ""
                    }`}
                    aria-pressed={isPicked}
                    onClick={() => attempt(i)}
                  >
                    <span className="qw2-2-detent-notch" aria-hidden="true" />
                    <span>{d.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
          <p
            ref={feedbackRef}
            tabIndex={-1}
            aria-live="polite"
            className={`qw2-2-feedback${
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

      <section className="qw2-code" aria-label="Python: RoPE at theta one million">
        <CodeBlock label="2.2_rope.py" code={CODE} output={OUT} />
      </section>
    </div>
  );
}
