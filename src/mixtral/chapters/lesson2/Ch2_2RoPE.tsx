import { useMemo, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { MIXTRAL_8X7B, TINY } from "../../data";
import {
  dotAt,
  fmt3,
  fmt4,
  rot2,
  RoughGroup,
  RoughPaths,
  Squiggle,
  stepFor,
  Tick,
  withCommas,
} from "./parts";
import "./lesson.css";

const DIM = TINY.headDim;
const BASE_HI = MIXTRAL_8X7B.ropeTheta;
const BASE_LO = 10_000;
const BASES: readonly number[] = [BASE_HI, BASE_LO];
const K_BASE_DEG = (Math.atan2(0.8, 0.6) * 180) / Math.PI;
const DEFAULT_DOT = dotAt(1, 6, 0, BASE_HI, DIM);

const CHECK_PROMPT =
  "Query sits at seat 1, key at seat 6. Slide both forward +3 seats. What happens to their dot product?";
const CLAIMS = [
  "Unchanged — 0.9373",
  "It changes — both rotate faster",
  "It doubles",
] as const;
const CORRECT = 0;
const NUDGES = [
  "",
  "Both arms turn further, but by the same amount: only the gap (5 seats) matters.",
  "Rotation preserves length; the dot product depends on the angle between the arms, not their seat numbers.",
] as const;
const REVEAL = "Unchanged: gap 5 gives 0.9373 for seats (1, 6) and (4, 9). Gap 7 gives -0.0732.";

const ROPE_CODE = `import numpy as np

def rot2(v, pos, base=1_000_000, dim=16, pair=0):
    ang = pos * base ** (-2 * pair / dim)         # pair 0: angle = pos radians
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

q = np.array([1.0, 0.0])                          # query's first pair
k = np.array([0.6, 0.8])                          # key's first pair
print("rotate 0.5:", np.round(rot2(q, 0.5), 3).tolist())
a = rot2(q, 1) @ rot2(k, 6)                       # gap 5
b = rot2(q, 4) @ rot2(k, 9)                       # gap 5, both shifted by +3
c = rot2(q, 1) @ rot2(k, 8)                       # gap 7
print(round(float(a), 4), round(float(b), 4), round(float(c), 4))`;

const ROPE_OUT = `rotate 0.5: [0.878, 0.479]
0.9373 0.9373 -0.0732`;

function polar(deg: number, r: number): [number, number] {
  const a = (deg * Math.PI) / 180;
  return [110 + r * Math.cos(a), 110 - r * Math.sin(a)];
}

/** SVG arc from math angle a0 to a1 (degrees, CCW positive). */
function arcD(r: number, a0: number, a1: number): string {
  const [x0, y0] = polar(a0, r);
  const [x1, y1] = polar(a1, r);
  const delta = a1 - a0;
  const large = Math.abs(delta) > 180 ? 1 : 0;
  const sweep = delta >= 0 ? 0 : 1;
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r} ${r} 0 ${large} ${sweep} ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}

function signedDelta(a0: number, a1: number): number {
  return ((((a1 - a0) % 360) + 540) % 360) - 180;
}

function mod360(d: number): number {
  return ((d % 360) + 360) % 360;
}

function sceneMsg(qp: number, kp: number, pr: 0 | 1, bs: number): string {
  const d = dotAt(qp, kp, pr, bs, DIM);
  return `Q seat ${qp}, K seat ${kp}, gap ${kp - qp}, pair ${pr}, base ${withCommas(
    bs
  )}: q · k = ${fmt4(d)}.`;
}

export default function Ch2_2RoPE() {
  const [qPos, setQPos] = useState(1);
  const [kPos, setKPos] = useState(6);
  const [pair, setPair] = useState<0 | 1>(0);
  const [base, setBase] = useState<number>(BASE_HI);
  const [check, setCheck] = useState<"idle" | "miss" | "solved" | "revealed">("idle");
  const [picked, setPicked] = useState<number | null>(null);
  const [liveMsg, setLiveMsg] = useState(sceneMsg(1, 6, 0, BASE_HI));

  const art = useMemo(() => {
    const rimTicks = Array.from({ length: 12 }, (_, k) => {
      const deg = k * 30;
      const [x1, y1] = polar(deg, 88);
      const [x2, y2] = polar(deg, 96);
      return roughLine(x1, y1, x2, y2, {
        seed: `mx2-compass-rim-${k}`,
        stroke: "#6b5326",
        strokeWidth: k % 3 === 0 ? 2 : 1.4,
        roughness: 0.9,
      });
    }).flat();
    const armQ = roughLine(110, 110, 208, 110, {
      seed: "mx2-arm-q",
      stroke: "#2f5d8c",
      strokeWidth: 3.2,
      roughness: 1.1,
    });
    const armK = roughLine(110, 110, 208, 110, {
      seed: "mx2-arm-k",
      stroke: "#c8462f",
      strokeWidth: 3.2,
      roughness: 1.1,
    });
    const pin = roughEllipse(110, 110, 26, 26, {
      seed: "mx2-compass-pin",
      stroke: "#6b5326",
      strokeWidth: 1.6,
      roughness: 1.1,
    });
    const plate = roughRect(2, 2, 252, 30, {
      seed: "mx2-brass-plate",
      stroke: "#6b5326",
      strokeWidth: 1.6,
      roughness: 1.3,
    });
    const gapArrow = roughArrow(2, 30, 28, 4, {
      seed: "mx2-gap-note-arrow",
      stroke: "#6e675e",
      strokeWidth: 1.7,
      roughness: 1.4,
    });
    const circleA = roughEllipse(100, 25, 188, 40, {
      seed: "mx2-claim-circle-a",
      stroke: "#23201c",
      strokeWidth: 2.1,
      roughness: 1.7,
    });
    const circleB = roughEllipse(100, 25, 180, 34, {
      seed: "mx2-claim-circle-b",
      stroke: "#4a443d",
      strokeWidth: 1.5,
      roughness: 1.9,
    });
    return { rimTicks, armQ, armK, pin, plate, gapArrow, circleA, circleB };
  }, []);

  const step = stepFor(pair, base, DIM);
  const gap = kPos - qPos;
  const dot = dotAt(qPos, kPos, pair, base, DIM);
  const rq = rot2([1, 0], qPos, base, pair, DIM);
  const rk = rot2([0.6, 0.8], kPos, base, pair, DIM);
  const qTurn = (qPos * step * 180) / Math.PI;
  const kTurn = (kPos * step * 180) / Math.PI;
  const kDeg = K_BASE_DEG + kTurn;
  const qArmMod = mod360(qTurn);
  const kArmMod = mod360(kDeg);
  const stepLabel = step === 1 ? "1.000" : step.toFixed(4);

  const qFlag = polar(qArmMod, 104);
  const kFlag = polar(kArmMod, 104);
  const qFlagPos = {
    left: `${((qFlag[0] - 11.8 * Math.sin((qArmMod * Math.PI) / 180)) / 220) * 100}%`,
    top: `${((qFlag[1] - 11.8 * Math.cos((qArmMod * Math.PI) / 180)) / 220) * 100}%`,
  };
  const kFlagPos = {
    left: `${((kFlag[0] + 11.8 * Math.sin((kArmMod * Math.PI) / 180)) / 220) * 100}%`,
    top: `${((kFlag[1] + 11.8 * Math.cos((kArmMod * Math.PI) / 180)) / 220) * 100}%`,
  };

  const kDelta = signedDelta(K_BASE_DEG, kArmMod);
  const armDelta = signedDelta(qArmMod, kArmMod);
  const [qMidX, qMidY] = polar(qArmMod / 2, 58);
  const [kMidX, kMidY] = polar(K_BASE_DEG + kDelta / 2, 68);

  const changeSeat = (which: "q" | "k", value: number) => {
    const v = Math.max(0, Math.min(15, Math.round(value)));
    const nq = which === "q" ? v : qPos;
    const nk = which === "k" ? v : kPos;
    if (which === "q") setQPos(v);
    else setKPos(v);
    setLiveMsg(sceneMsg(nq, nk, pair, base));
  };
  const changePair = (p: 0 | 1) => {
    setPair(p);
    setLiveMsg(sceneMsg(qPos, kPos, p, base));
  };
  const changeBase = (b: number) => {
    setBase(b);
    setLiveMsg(sceneMsg(qPos, kPos, pair, b));
  };

  const attempt = (idx: number) => {
    setPicked(idx);
    if (idx === CORRECT) {
      setCheck("solved");
      setLiveMsg(REVEAL);
    } else {
      setCheck("miss");
      setLiveMsg(NUDGES[idx]);
    }
  };
  const showAnswer = () => {
    setPicked(CORRECT);
    setCheck("revealed");
    setLiveMsg(REVEAL);
  };

  return (
    <div className="mx2-rope">
      <div className="mx2-prose">
        <h2 className="mx2-subhead">Turn the arms, keep the gap.</h2>
        <p>
          Nothing is added to <Py>x</Py>. Only Q and K turn, pair by pair, by{" "}
          <Py>seat × base^(−2·pair/dim)</Py> radians; V stays put. Pair 0 turns 1 radian per seat
          (base doesn't matter); pair 1 turns {stepFor(1, BASE_HI, DIM).toFixed(4)} or{" "}
          {stepFor(1, BASE_LO, DIM).toFixed(4)}.
        </p>
      </div>

      <section className="mx2-rope-stage" aria-label="RoPE surveyor's compass">
        <div className="mx2-compass-col">
          <div className="mx2-compass-wrap">
            <div className="mx2-compass">
              <svg
                className="mx2-compass-svg"
                aria-hidden="true"
                focusable="false"
                viewBox="0 0 220 220"
              >
                <defs>
                  <linearGradient id="mx2-brass" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stopColor="#e8cc8c" />
                    <stop offset="0.5" stopColor="#c39c57" />
                    <stop offset="1" stopColor="#997237" />
                  </linearGradient>
                </defs>
                <circle cx="110" cy="110" r="108" fill="url(#mx2-brass)" stroke="#6b5326" strokeWidth="2.2" />
                <circle cx="110" cy="110" r="100" fill="#fbf7ee" stroke="#6b5326" strokeWidth="1.4" />
                <circle cx="110" cy="110" r="96" fill="#f8f3e7" stroke="#b8ad9b" strokeWidth="1" />
                <RoughGroup paths={art.rimTicks} />
                <line
                  x1="110"
                  y1="110"
                  x2="203"
                  y2="110"
                  stroke="#6e675e"
                  strokeWidth="1.7"
                  strokeDasharray="1.5 5"
                  strokeLinecap="round"
                />
                <g className="mx2-deg" fill="#23201c" fontSize="12" textAnchor="middle" fontFamily="'Patrick Hand', cursive">
                  <text x="187" y="114">0°</text>
                  <text className="mx2-deg-minor" x="110" y="39">90°</text>
                  <text x="33" y="114">180°</text>
                  <text className="mx2-deg-minor" x="110" y="187">270°</text>
                </g>

                {qArmMod > 0.5 && (
                  <path d={arcD(33, 0, qArmMod)} fill="none" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
                )}
                {Math.abs(kDelta) > 0.5 && (
                  <path d={arcD(23, K_BASE_DEG, K_BASE_DEG + kDelta)} fill="none" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
                )}
                {Math.abs(armDelta) > 0.5 && (
                  <path
                    d={arcD(45, qArmMod, qArmMod + armDelta)}
                    fill="none"
                    stroke="#6e675e"
                    strokeWidth="1.6"
                    strokeDasharray="4 4"
                    strokeLinecap="round"
                  />
                )}
                {(() => {
                  const [t1x, t1y] = polar(K_BASE_DEG, 82);
                  const [t2x, t2y] = polar(K_BASE_DEG, 93);
                  return <line x1={t1x} y1={t1y} x2={t2x} y2={t2y} stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />;
                })()}

                <g
                  className="mx2-arm mx2-arm-q"
                  style={{ transform: `rotate(${-qTurn}deg)`, transformOrigin: "110px 110px" }}
                >
                  <RoughGroup paths={art.armQ} />
                  <line x1="201" y1="103" x2="201" y2="117" stroke="#2f5d8c" strokeWidth="2.2" strokeLinecap="round" />
                  <line x1="206" y1="105" x2="206" y2="115" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
                  <circle cx="209.5" cy="110" r="2.8" fill="#2f5d8c" />
                </g>
                <g
                  className="mx2-arm mx2-arm-k"
                  style={{ transform: `rotate(${-kDeg}deg)`, transformOrigin: "110px 110px" }}
                >
                  <RoughGroup paths={art.armK} />
                  <line x1="201" y1="103" x2="201" y2="117" stroke="#c8462f" strokeWidth="2.2" strokeLinecap="round" />
                  <line x1="206" y1="105" x2="206" y2="115" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                  <circle cx="209.5" cy="110" r="2.8" fill="#c8462f" />
                </g>

                <g fill="#6e675e" fontFamily="'Patrick Hand', cursive" fontSize="9.5" stroke="#f8f3e7" strokeWidth="2.6" paintOrder="stroke">
                  <text className="mx2-arc-label" x={qMidX} y={qMidY} textAnchor="start">
                    +{qTurn.toFixed(1)}°
                  </text>
                  <text className="mx2-arc-label" x={kMidX} y={kMidY} textAnchor="start">
                    +{kTurn.toFixed(1)}° K turn
                  </text>
                </g>

                <RoughGroup paths={art.pin} />
                <circle cx="110" cy="110" r="6.8" fill="url(#mx2-brass)" stroke="#23201c" strokeWidth="1.5" />
                <circle cx="110" cy="110" r="2" fill="#23201c" />
              </svg>

              <span className="mx2-flag mx2-flag-q" style={qFlagPos}>
                <span className="mx2-flag-full">Q · seat {qPos}</span>
                <span className="mx2-flag-short" aria-hidden="true">
                  Q {qPos}
                </span>
              </span>
              <span className="mx2-flag mx2-flag-k" style={kFlagPos}>
                <span className="mx2-flag-full">K · seat {kPos}</span>
                <span className="mx2-flag-short" aria-hidden="true">
                  K {kPos}
                </span>
              </span>
              <span className="mx2-compass-stamp">no position added</span>
              <span className="mx2-nothing-note" aria-hidden="true">
                nothing added to x
              </span>
            </div>

            <p className="mx2-pin-label">pair {pair} · dim {DIM}</p>
            <p className="mx2-arc-note">
              <svg viewBox="0 0 26 16" className="mx2-arc-icon" aria-hidden="true">
                <path d="M3 13 C 6 3, 18 3, 23 12" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M16 3 23 12 25 5" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              angle between arms → q · k
            </p>
            {gap === 5 && (
              <p className="mx2-gap-note">
                <RoughPaths paths={art.gapArrow} className="mx2-gap-arrow" viewBox="0 0 32 34" />
                <MarginNote tone="pencil" className="mx2-gap-margin">
                  both +3 → gap stays 5
                </MarginNote>
              </p>
            )}
          </div>
          <div className="mx2-brass-plate">
            <RoughPaths
              paths={art.plate}
              className="mx2-plate-frame"
              viewBox="0 0 256 34"
              preserveAspectRatio="none"
            />
            <span className="mx2-rivet" aria-hidden="true" />
            <span className="mx2-plate-text">angle = pos × base^(−2·pair/dim)</span>
            <span className="mx2-rivet" aria-hidden="true" />
          </div>
        </div>

        <div className="mx2-claims">
          <p className="mx2-check-prompt">{CHECK_PROMPT}</p>
          <div className="mx2-claim-list" role="group" aria-label="Compass margin claims">
            {CLAIMS.map((claim, i) => {
              const isPicked = picked === i;
              const isCorrect = i === CORRECT && (check === "solved" || check === "revealed");
              return (
                <button
                  key={claim}
                  type="button"
                  className={`mx2-claim${isPicked ? " mx2-is-picked" : ""}${
                    isCorrect ? " mx2-is-correct" : ""
                  }`}
                  aria-describedby="mx2-live"
                  onClick={() => attempt(i)}
                >
                  <span className="mx2-claim-text">{claim}</span>
                  {isCorrect && (
                    <svg
                      className="mx2-claim-circle"
                      aria-hidden="true"
                      focusable="false"
                      viewBox="0 0 200 50"
                      preserveAspectRatio="none"
                    >
                      <RoughGroup paths={art.circleA} />
                      <RoughGroup paths={art.circleB} />
                    </svg>
                  )}
                  {isCorrect && (
                    <span className="mx2-claim-ok">
                      <Tick />
                      <span>circled</span>
                    </span>
                  )}
                  {isPicked && !isCorrect && <Squiggle className="mx2-claim-squiggle" />}
                </button>
              );
            })}
          </div>
        </div>

        <div className="mx2-controls">
          <div className="mx2-selectors">
            <div className="mx2-select-group" role="group" aria-label="RoPE pair">
              {([0, 1] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  className="mx2-select-btn"
                  aria-pressed={pair === p}
                  onClick={() => changePair(p)}
                >
                  pair {p}
                </button>
              ))}
            </div>
            <div className="mx2-select-group" role="group" aria-label="RoPE base">
              {BASES.map((b) => (
                <button
                  key={b}
                  type="button"
                  className="mx2-select-btn"
                  aria-pressed={base === b}
                  onClick={() => changeBase(b)}
                >
                  base {withCommas(b)}
                </button>
              ))}
            </div>
          </div>

          {(
            [
              { key: "q" as const, label: "Q seat", val: qPos },
              { key: "k" as const, label: "K seat", val: kPos },
            ] as const
          ).map((s) => (
            <div key={s.key} className="mx2-seat">
              <button
                type="button"
                className="mx2-step"
                aria-label={`Decrease ${s.label}`}
                disabled={s.val <= 0}
                onClick={() => changeSeat(s.key, s.val - 1)}
              >
                −
              </button>
              <div
                className="mx2-seat-slider"
                style={{ "--mx2-pct": `${(s.val / 15) * 100}%` } as CSSProperties}
              >
                <Slider
                  id={s.key === "q" ? "mx2-qseat" : "mx2-kseat"}
                  label={s.label}
                  min={0}
                  max={15}
                  step={1}
                  value={s.val}
                  onChange={(v) => changeSeat(s.key, v)}
                  minLabel="0"
                  maxLabel="15"
                  valueText={`seat ${s.val}`}
                />
              </div>
              <button
                type="button"
                className="mx2-step"
                aria-label={`Increase ${s.label}`}
                disabled={s.val >= 15}
                onClick={() => changeSeat(s.key, s.val + 1)}
              >
                +
              </button>
            </div>
          ))}

          <p className="mx2-dot-readout">q · k = {fmt4(dot)}</p>
          <div className="mx2-rot-readouts">
            <p className="mx2-rot">rot q [{fmt3(rq[0])}, {fmt3(rq[1])}]</p>
            <p className="mx2-rot">rot k [{fmt3(rk[0])}, {fmt3(rk[1])}]</p>
          </div>
          <p className="mx2-step-strip">step = {stepLabel} rad/seat</p>
          <p className="mx2-formula-strip">
            <span>angle = pos × base^(−2·pair/dim)</span>
            <span className="mx2-dim-tag">dim = {DIM}</span>
          </p>
          <p className="mx2-note">q = [1, 0] · k = [0.6, 0.8]</p>
        </div>

        <div className="mx2-status-wrap">
          <p id="mx2-live" role="status" aria-live="polite" className="mx2-live">
            {liveMsg}
          </p>
          {check === "miss" && (
            <button type="button" className="mx2-linkbtn" onClick={showAnswer}>
              Show answer
            </button>
          )}
        </div>
      </section>

      <p className="mx2-footer">
        seats 0–15 demo · real: {MIXTRAL_8X7B.headDim / 2} pairs, theta{" "}
        {withCommas(MIXTRAL_8X7B.ropeTheta)}
      </p>

      <div className="mx2-prose">
        <p>
          Slide both seats forward three and both arms turn further, yet only the gap between their
          angles matters: <Py>q · k</Py> stays {fmt4(DEFAULT_DOT)}.
        </p>
      </div>

      <section className="mx2-code" aria-label="Python: 2-D RoPE rotation">
        <CodeBlock label="rope.py" code={ROPE_CODE} output={ROPE_OUT} />
        <ul className="mx2-points">
          <li>
            <Py>ang = pos * base ** (-2 * pair / dim)</Py> — pair 0 makes the exponent 0, so{" "}
            <Py>ang = pos</Py> radians regardless of base.
          </li>
          <li>
            <Py>return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])</Py> — a 2-D rotation
            of one pair; it preserves length.
          </li>
          <li>
            the three dots: <Py>a</Py> at <Py>(1, 6)</Py> and <Py>b</Py> at <Py>(4, 9)</Py> both
            have gap 5 and both print <Py>0.9373</Py>, while <Py>c</Py> at <Py>(1, 8)</Py> has gap 7
            and prints <Py>-0.0732</Py>.
          </li>
        </ul>
      </section>
    </div>
  );
}
