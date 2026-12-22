import { useMemo, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { MIXTRAL_8X7B, TINY } from "../../data";
import {
  fmt2,
  fmt4,
  layerNorm,
  mean,
  rmsNorm,
  rmsRow,
  RoughPaths,
  signed2,
  Squiggle,
  Tick,
  withCommas,
} from "./parts";
import "./lesson.css";

const XS = [
  [3, 4],
  [3, -4],
  [1, 1],
] as const;
const EPS = MIXTRAL_8X7B.rmsEps;
const EPS_LABEL = EPS.toExponential(0);
const RANGE = 2.5;

const CHECK_PROMPT = `For x = [3, 4], γ = 1, eps = ${EPS_LABEL}, which pair is the RMSNorm output?`;
const NUDGE =
  "That's LayerNorm: it subtracts the mean (3.5) first. RMSNorm never centres.";
const REVEAL =
  "[0.85, 1.13]: divide by RMS = √((9+16)/2 + 1e-5) ≈ 3.5355, keeping both values positive. LayerNorm would give [-1.00, 1.00].";

const JACKS = [
  { id: "A" as const, text: "[0.85, 1.13]" },
  { id: "B" as const, text: "[-1.00, 1.00]" },
];

const RMSNORM_CODE = `import numpy as np

x = np.array([3.0, 4.0])
eps = 1e-5
rms = x / np.sqrt((x**2).mean() + eps)               # no centring: signs survive
xc = x - x.mean()
ln = xc / np.sqrt((xc**2).mean() + eps)              # LayerNorm centres first
print("rms", round(float(np.sqrt((x**2).mean())), 4))
print("RMSNorm", rms.round(2).tolist(), "LayerNorm", ln.round(2).tolist())`;

const RMSNORM_OUT = `rms 3.5355
RMSNorm [0.85, 1.13] LayerNorm [-1.0, 1.0]`;

function feedbackFor(xi: number, centre: boolean, gamma: number): string {
  const row = XS[xi];
  const o = centre ? layerNorm(row, gamma, EPS) : rmsNorm(row, gamma, EPS);
  return `${centre ? "LayerNorm" : "RMSNorm"}: [${fmt2(o[0])}, ${fmt2(o[1])}], RMS ${fmt4(
    rmsRow(row)
  )}.`;
}

function needleDeg(v: number): number {
  const clamped = Math.max(-RANGE, Math.min(RANGE, v));
  return (clamped / RANGE) * 60;
}

export default function Ch2_1RmsNorm() {
  const [xIdx, setXIdx] = useState<0 | 1 | 2>(0);
  const [centre, setCentre] = useState(false);
  const [gamma, setGamma] = useState(1);
  const [check, setCheck] = useState<"idle" | "miss" | "solved" | "revealed">("idle");
  const [picked, setPicked] = useState<"A" | "B" | null>(null);
  const [liveMsg, setLiveMsg] = useState("RMSNorm: [0.85, 1.13], RMS 3.5355.");

  const art = useMemo(() => {
    const tickAngles = [-120, -80, -40, 0, 40, 80, 120];
    const major = new Set([-120, -40, 40, 120]);
    const knobTicks = tickAngles.flatMap((deg, k) => {
      const a = (deg * Math.PI) / 180;
      const r1 = major.has(deg) ? 44 : 47;
      const r2 = 52;
      return roughLine(
        84 + r1 * Math.sin(a),
        72 - r1 * Math.cos(a),
        84 + r2 * Math.sin(a),
        72 - r2 * Math.cos(a),
        {
          seed: `mx2-knob-arc-${k}`,
          stroke: "#23201c",
          strokeWidth: major.has(deg) ? 2 : 1.3,
          roughness: 1.1,
        }
      );
    });
    const vuTicks = [-60, -30, 0, 30, 60].flatMap((deg, k) => {
      const a = (deg * Math.PI) / 180;
      return roughLine(
        55 + 35 * Math.sin(a),
        60 - 35 * Math.cos(a),
        55 + 42 * Math.sin(a),
        60 - 42 * Math.cos(a),
        { seed: `mx2-vu-tick-${k}`, stroke: "#23201c", strokeWidth: 1.6, roughness: 0.8 }
      );
    });
    const speaker = [
      ...roughEllipse(50, 50, 76, 76, {
        seed: "mx2-speaker-ring",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.6,
      }),
      ...roughEllipse(50, 50, 34, 34, {
        seed: "mx2-speaker-cone",
        stroke: "#6e675e",
        strokeWidth: 1.3,
        roughness: 1.4,
      }),
    ];
    const jackRing = (id: string) =>
      roughEllipse(20, 20, 28, 28, {
        seed: `mx2-jack-${id}`,
        stroke: "#23201c",
        strokeWidth: 1.8,
        roughness: 1.2,
      });
    const rmsArrow = roughArrow(2, 12, 40, 6, {
      seed: "mx2-rms-arrow",
      stroke: "#6e675e",
      strokeWidth: 1.6,
      roughness: 1.4,
    });
    const subtractArrow = roughArrow(2, 14, 42, 5, {
      seed: "mx2-subtract-arrow",
      stroke: "#6e675e",
      strokeWidth: 1.6,
      roughness: 1.4,
    });
    const plate = roughRect(3, 3, 250, 46, {
      seed: "mx2-jacks-strip",
      stroke: "#b8ad9b",
      strokeWidth: 1.2,
      roughness: 1.5,
    });
    return { knobTicks, vuTicks, speaker, jackRing, rmsArrow, subtractArrow, plate };
  }, []);

  const row = XS[xIdx];
  const inputRms = rmsRow(row);
  const inputMean = mean(row);
  const out = centre ? layerNorm(row, gamma, EPS) : rmsNorm(row, gamma, EPS);
  const pointerDeg = -120 + ((gamma - 0.5) / 1.5) * 240;
  const gainPct = ((gamma - 0.5) / 1.5) * 100;

  const pickX = (i: 0 | 1 | 2) => {
    setXIdx(i);
    setLiveMsg(feedbackFor(i, centre, gamma));
  };
  const changeGamma = (g: number) => {
    setGamma(g);
    setLiveMsg(feedbackFor(xIdx, centre, g));
  };
  const toggleCentre = (on: boolean) => {
    setCentre(on);
    setLiveMsg(feedbackFor(xIdx, on, gamma));
  };

  const attempt = (jack: "A" | "B") => {
    setPicked(jack);
    if (jack === "A") {
      setCheck("solved");
      setLiveMsg(REVEAL);
    } else {
      setCheck("miss");
      setLiveMsg(NUDGE);
    }
  };
  const showAnswer = () => {
    setPicked("A");
    setCheck("revealed");
    setLiveMsg(REVEAL);
  };

  return (
    <div className="mx2-rmsnorm">
      <div className="mx2-prose">
        <h2 className="mx2-subhead">Level the row, keep its direction.</h2>
        <p>
          A row can be loud or quiet, positive or negative. RMSNorm divides it by its RMS, so its
          size becomes 1, then multiplies by a learned gain. Nothing is subtracted: signs and
          direction stay.
        </p>
      </div>

      <section className="mx2-rms-stage" aria-label="RMSNorm practice amp">
        <div className="mx2-rms-layout">
          <div className="mx2-amp-col">
            <div className="mx2-amp">
              <div className="mx2-amp-top">
                <div className="mx2-amp-brand">
                  <span>SHARED ROAD · LEVEL AMP</span>
                  <span className="mx2-amp-led" aria-hidden="true" />
                </div>
                <div className="mx2-amp-controls">
                  <div className="mx2-chips" role="group" aria-label="Input row">
                    {XS.map((r, i) => (
                      <button
                        key={i}
                        type="button"
                        className="mx2-chip"
                        aria-pressed={xIdx === i}
                        aria-label={`Input row [${r[0]}, ${r[1]}]`}
                        onClick={() => pickX(i as 0 | 1 | 2)}
                      >
                        [{r[0]}, {r[1]}]
                      </button>
                    ))}
                  </div>

                  <div className="mx2-gain">
                    <svg
                      className="mx2-knob"
                      aria-hidden="true"
                      focusable="false"
                      viewBox="0 0 168 126"
                    >
                      <path
                        d="M 42 98 A 50 50 0 1 1 126 98"
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.5"
                        strokeLinecap="round"
                      />
                      <RoughPaths paths={art.knobTicks} viewBox="0 0 168 126" />
                      <circle cx="84" cy="72" r="35" fill="#e7dcc8" stroke="#6e675e" strokeWidth="1.3" />
                      <circle cx="84" cy="72" r="30" fill="#f4eee0" stroke="#23201c" strokeWidth="2" />
                      <g
                        className="mx2-pointer"
                        style={{ transform: `rotate(${pointerDeg}deg)`, transformOrigin: "84px 72px" }}
                      >
                        <line
                          x1="84"
                          y1="72"
                          x2="84"
                          y2="46"
                          stroke="#23201c"
                          strokeWidth="3"
                          strokeLinecap="round"
                        />
                      </g>
                      <circle cx="84" cy="72" r="6.5" fill="#c9a45c" stroke="#23201c" strokeWidth="1.4" />
                      <g
                        fontFamily="'Patrick Hand', cursive"
                        fill="#23201c"
                        fontSize="11.5"
                        textAnchor="middle"
                      >
                        <text x="27" y="105">0.5</text>
                        <text x="41" y="21" fontWeight="700">1.0</text>
                        <text className="mx2-knob-15" x="127" y="21">1.5</text>
                        <text x="141" y="105">2.0</text>
                        <text
                          x="22"
                          y="12"
                          fill="#6e675e"
                          fontSize="11"
                          transform="rotate(-8 22 12)"
                        >
                          ×1
                        </text>
                      </g>
                    </svg>
                    <div
                      className="mx2-gain-slider"
                      style={{ "--mx2-pct": `${gainPct}%` } as CSSProperties}
                    >
                      <Slider
                        id="mx2-gain"
                        label="GAIN γ"
                        min={0.5}
                        max={2.0}
                        step={0.1}
                        value={gamma}
                        onChange={changeGamma}
                        minLabel="0.5"
                        maxLabel="2.0"
                        valueText={`γ ${gamma.toFixed(1)}`}
                      />
                    </div>
                  </div>
                </div>
                <div className="mx2-gain-note-line">
                  <MarginNote tone="pencil" className="mx2-gain-note">
                    real gain has {TINY.dModel} entries · {withCommas(MIXTRAL_8X7B.dModel)} at 8x7B
                  </MarginNote>
                </div>
              </div>

              <div className="mx2-grille">
                <RoughPaths
                  paths={art.speaker}
                  className="mx2-speaker"
                  viewBox="0 0 100 100"
                />
                <div className="mx2-meters">
                  {[0, 1].map((i) => (
                    <div key={i} className="mx2-meter">
                      <span className="mx2-meter-label">out {i}</span>
                      <div className="mx2-meter-window">
                        <svg
                          className="mx2-vu"
                          aria-hidden="true"
                          focusable="false"
                          viewBox="0 0 110 66"
                        >
                          <path
                            d="M 18.6 39 A 42 42 0 0 1 91.4 39"
                            fill="none"
                            stroke="#6e675e"
                            strokeWidth="1.4"
                          />
                          <RoughPaths paths={art.vuTicks} viewBox="0 0 110 66" />
                          <text x="9" y="58" fontSize="8" fill="#6e675e" fontFamily="'Patrick Hand', cursive">
                            -2.5
                          </text>
                          <text x="101" y="58" fontSize="8" fill="#6e675e" textAnchor="end" fontFamily="'Patrick Hand', cursive">
                            +2.5
                          </text>
                          <g
                            className="mx2-needle"
                            style={{
                              transform: `rotate(${needleDeg(out[i])}deg)`,
                              transformOrigin: "55px 60px",
                            }}
                          >
                            <line
                              x1="55"
                              y1="60"
                              x2="55"
                              y2="27"
                              stroke="#c8462f"
                              strokeWidth="2.3"
                              strokeLinecap="round"
                            />
                          </g>
                          <circle cx="55" cy="60" r="4.2" fill="#23201c" />
                        </svg>
                      </div>
                      <span className="mx2-meter-stamp">{signed2(out[i])}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="mx2-meter-bracket" aria-hidden="true">
                <svg viewBox="0 0 124 10" preserveAspectRatio="none" className="mx2-mb-svg">
                  <path
                    d="M4 2 C 4 8, 12 8, 18 8 L 106 8 C 112 8, 120 8, 120 2"
                    fill="none"
                    stroke="#6e675e"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
                <span className="mx2-mb-label">RMS {fmt4(inputRms)}</span>
                <RoughPaths
                  paths={art.rmsArrow}
                  className="mx2-mb-arrow"
                  viewBox="0 0 44 18"
                />
              </div>
            </div>

            <div className="mx2-floor">
              <div className="mx2-pedal">
                <span className="mx2-pedal-tag">HUM CANCEL</span>
                <div className="mx2-hum-wrap">
                  <Toggle
                    id="mx2-hum"
                    label="HUM CANCEL"
                    checked={centre}
                    onChange={toggleCentre}
                    offText="off · RMSNorm"
                    onText="on · LayerNorm (centres)"
                  />
                </div>
              </div>
              {!centre && (
                <span className="mx2-crossed" aria-hidden="true">
                  <span className="mx2-crossed-text">− mean</span>
                  <svg viewBox="0 0 58 24" className="mx2-crossed-x">
                    <path
                      d="M4 18 L54 6 M8 5 L50 20"
                      fill="none"
                      stroke="#6e675e"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                    />
                  </svg>
                </span>
              )}
            </div>
          </div>

          <div className="mx2-side">
            <div className="mx2-readouts" aria-label="Live readouts">
              <div className="mx2-readout">
                <span className="mx2-readout-key">RMS</span>{" "}
                <span className="mx2-readout-val">{fmt4(inputRms)}</span>
              </div>
              <div className="mx2-readout">
                <span className="mx2-readout-key">mean</span>{" "}
                <span className="mx2-readout-val">{fmt2(inputMean)}</span>
              </div>
              <div className="mx2-readout">
                <span className="mx2-readout-key">out</span>{" "}
                <span className="mx2-readout-val">
                  [{fmt2(out[0])}, {fmt2(out[1])}]
                </span>
              </div>
            </div>

            <div className="mx2-formula">
              <p className="mx2-formula-line">
                {centre ? "out = (x − mean) / RMS(x − mean) × γ" : "out = x / RMS × γ"}
              </p>
              <div className="mx2-formula-meta">
                <span className="mx2-eps">eps {EPS_LABEL}</span>
                {centre ? (
                  <span className="mx2-formula-note">
                    <RoughPaths
                      paths={art.subtractArrow}
                      className="mx2-note-arrow"
                      viewBox="0 0 46 18"
                    />
                    subtract mean
                  </span>
                ) : (
                  <span className="mx2-formula-note mx2-nomean">
                    <svg viewBox="0 0 30 18" className="mx2-note-arrow" aria-hidden="true">
                      <path
                        d="M26 3 C 20 12, 12 14, 4 10"
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.6"
                        strokeLinecap="round"
                      />
                      <path
                        d="M9 6 4 10 10 14"
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.6"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    no mean here
                  </span>
                )}
              </div>
            </div>

            <MarginNote tone="pencil" className="mx2-real-note">
              real: 2 × {withCommas(MIXTRAL_8X7B.dModel)} per layer + final{" "}
              {withCommas(MIXTRAL_8X7B.dModel)}
            </MarginNote>

            <div className="mx2-jacks">
              <RoughPaths
                paths={art.plate}
                className="mx2-jacks-frame"
                viewBox="0 0 256 52"
                preserveAspectRatio="none"
              />
              <p className="mx2-jacks-title">back panel · output jacks</p>
              <p className="mx2-check-prompt">{CHECK_PROMPT}</p>
              <div className="mx2-jack-row" role="group" aria-label="Output jacks">
                {JACKS.map((j) => {
                  const isPicked = picked === j.id;
                  const isCorrect =
                    j.id === "A" && (check === "solved" || check === "revealed");
                  return (
                    <button
                      key={j.id}
                      type="button"
                      className={`mx2-jack${isPicked ? " mx2-is-picked" : ""}${
                        isCorrect ? " mx2-is-correct" : ""
                      }`}
                      aria-describedby="mx2-live"
                      onClick={() => attempt(j.id)}
                    >
                      <span className="mx2-jack-socket" aria-hidden="true">
                        <RoughPaths
                          paths={art.jackRing(j.id)}
                          className="mx2-jack-ring"
                          viewBox="0 0 40 40"
                        />
                        <span className="mx2-jack-hole" />
                      </span>
                      <span className="mx2-jack-label">
                        OUT {j.id} · {j.text}
                      </span>
                      {isCorrect && (
                        <span className="mx2-jack-ok">
                          <svg viewBox="0 0 48 24" className="mx2-probe" aria-hidden="true">
                            <path
                              d="M2 16 C 12 16, 14 8, 24 9 L 34 9"
                              fill="none"
                              stroke="#23201c"
                              strokeWidth="2.2"
                              strokeLinecap="round"
                            />
                            <rect x="33" y="4.5" width="12" height="9" rx="2.5" fill="#f6d64a" stroke="#23201c" strokeWidth="1.6" />
                          </svg>
                          <Tick />
                          <span>matched</span>
                        </span>
                      )}
                      {isPicked && !isCorrect && <Squiggle className="mx2-jack-squiggle" />}
                    </button>
                  );
                })}
              </div>
              <div className="mx2-status-row">
                <p id="mx2-live" role="status" aria-live="polite" className="mx2-live">
                  {liveMsg}
                </p>
                {check === "miss" && (
                  <button type="button" className="mx2-linkbtn" onClick={showAnswer}>
                    Show answer
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        <p className="mx2-footer">
          gain is one dial here; real γ has {TINY.dModel} entries (Tiny) or{" "}
          {withCommas(MIXTRAL_8X7B.dModel)} (8x7B)
        </p>
      </section>

      <div className="mx2-prose">
        <p>
          The HUM CANCEL footswitch adds LayerNorm's step: subtract the mean. Every sublayer has
          its own RMSNorm, plus one final norm.
        </p>
      </div>

      <section className="mx2-code" aria-label="Python: RMSNorm and LayerNorm">
        <CodeBlock label="rmsnorm.py" code={RMSNORM_CODE} output={RMSNORM_OUT} />
        <ul className="mx2-points">
          <li>
            <Py>rms = x / np.sqrt((x**2).mean() + eps)</Py> — no <Py>x - x.mean()</Py> and no beta:
            both values stay positive; divide <Py>[3, 4]</Py> by RMS <Py>3.5355</Py> and you get{" "}
            <Py>[0.85, 1.13]</Py>.
          </li>
          <li>
            <Py>xc = x - x.mean()</Py> with <Py>ln = xc / np.sqrt((xc**2).mean() + eps)</Py> — the
            centring step: <Py>[3, 4]</Py> becomes <Py>[-0.5, 0.5]</Py>, then{" "}
            <Py>[-1.0, 1.0]</Py>.
          </li>
          <li>
            the printed <Py>RMSNorm [0.85, 1.13] LayerNorm [-1.0, 1.0]</Py> — the snippet prints
            LayerNorm at 1 dp; the jacks show 2-dp <Py>[-1.00, 1.00]</Py> to line up with{" "}
            <Py>[0.85, 1.13]</Py>.
          </li>
        </ul>
      </section>
    </div>
  );
}
