import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Sketch } from "../../../components/Doodle";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { fmt } from "../../data";
import { Tick, dotAt, fmt3, spokeAngle, type RopeTheta } from "./parts";
import "./lesson.css";

const ROPE_CODE = `import numpy as np
rng = np.random.default_rng(0)
q = rng.normal(size=16)                      # one query head, D = 16
k = rng.normal(size=16)                      # one key head, D = 16
BASE, D = 500_000, 16                        # Llama 3 rope theta

def rope(v, pos, base=BASE):
    i = np.arange(D // 2)                    # pair index 0..7
    ang = pos * base ** (-2 * i / D)         # angle per pair
    a, b = v[0::2], v[1::2]                  # (v[2i], v[2i+1])
    out = np.empty_like(v)
    out[0::2] = a * np.cos(ang) - b * np.sin(ang)
    out[1::2] = a * np.sin(ang) + b * np.cos(ang)
    return out
def dot(p, s):
    return round(float(rope(q, p) @ rope(k, s)), 3)
print(dot(2, 5), dot(12, 15))
print(dot(7, 12), dot(9, 12), dot(12, 12))`;

const ROPE_OUT = `2.182 2.182
1.778 2.182 2.472`;

const THETAS = [500000, 10000] as const;
const PINS = [
  { seat: 7, correct: false, nudge: "Gap 5 gives 1.778, not 2.182. Aim for gap 3." },
  { seat: 9, correct: true, nudge: "" },
  { seat: 12, correct: false, nudge: "Gap 0 gives 2.472, the unrotated dot. Find gap 3." },
] as const;
const REVEAL =
  "Seat 9: 12 − 9 = 3, the same gap. Rotating both q and k by the same extra seats changes nothing, so q · k is still 2.182.";

const Q_PATHS = roughEllipse(100, 100, 192, 192, {
  seed: "ll2-q-protractor",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.4,
});
const K_PATHS = roughEllipse(100, 100, 192, 192, {
  seed: "ll2-k-protractor",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.4,
});
const GAP_BAR_PATHS = [
  ...roughLine(2, 4, 118, 3, { seed: "ll2-gap-bar", stroke: "#9a7b3f", strokeWidth: 2.8, roughness: 1.6 }),
  ...roughLine(2, 9, 118, 8, { seed: "ll2-gap-bar-b", stroke: "#9a7b3f", strokeWidth: 1.8, roughness: 1.6 }),
];

const T30 = [30, 60, 120, 150, 210, 240, 300, 330];
const T45 = [45, 135, 225, 315];
const CARDINALS = [
  { deg: 0, label: "0°", cls: "ll2-deg-0" },
  { deg: 90, label: "90°", cls: "ll2-deg-90" },
  { deg: 180, label: "180°", cls: "ll2-deg-180" },
  { deg: 270, label: "270°", cls: "ll2-deg-270" },
];

function summary(q: number, k: number, theta: RopeTheta): string {
  const gap = k - q;
  return `Query seat ${q}, key seat ${k}, gap ${gap}, theta ${fmt(theta)}: q dot k ${fmt3(dotAt(q, k, theta))}.`;
}

const DEFAULT_MSG = summary(2, 5, 500000);

function rimPoint(angleDeg: number, r: number): readonly [number, number] {
  const a = (angleDeg * Math.PI) / 180;
  return [100 + r * Math.cos(a), 100 - r * Math.sin(a)] as const;
}

type MoveKind = "seat" | "theta";

function Platter({
  kind,
  pos,
  theta,
}: {
  kind: "q" | "k";
  pos: number;
  theta: RopeTheta;
}) {
  const color = kind === "q" ? "#2f5d8c" : "#c8462f";
  const paths = kind === "q" ? Q_PATHS : K_PATHS;
  const sweep = pos % (2 * Math.PI);
  const arcR = 50;
  const arcEnd = [100 + arcR * Math.cos(sweep), 100 - arcR * Math.sin(sweep)] as const;
  const isQ = kind === "q";

  return (
    <div className={`ll2-plat-col ll2-plat-${kind}`}>
      <div className="ll2-plat-head">
        <span className="ll2-plat-title">{isQ ? "Q · query" : "K · key"}</span>
      </div>
      <div className="ll2-plat-disc">
        <svg viewBox="0 0 200 200" className="ll2-plat-svg" aria-hidden="true" focusable="false">
          <Sketch paths={paths} />
          <g className="ll2-ticks ll2-t30">
            {T30.map((deg) => {
              const [x1, y1] = rimPoint(deg, 85);
              const [x2, y2] = rimPoint(deg, 93);
              return <line key={deg} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />;
            })}
          </g>
          <g className="ll2-ticks ll2-t45">
            {T45.map((deg) => {
              const [x1, y1] = rimPoint(deg, 85);
              const [x2, y2] = rimPoint(deg, 93);
              return <line key={deg} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />;
            })}
          </g>
          {CARDINALS.map((c) => {
            const [x1, y1] = rimPoint(c.deg, 80);
            const [x2, y2] = rimPoint(c.deg, 94);
            const [lx, ly] = rimPoint(c.deg, 82);
            return (
              <g key={c.deg}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#23201c" strokeWidth="2" strokeLinecap="round" />
                <text x={lx} y={ly} textAnchor="middle" dominantBaseline="middle" className={`ll2-deg-label ${c.cls}`}>
                  {c.label}
                </text>
              </g>
            );
          })}

          {Array.from({ length: 8 }, (_, i) => {
            const ang = spokeAngle(pos, theta, i);
            const deg = -((ang * 180) / Math.PI);
            if (i === 0) {
              return (
                <g
                  key={i}
                  className="ll2-spoke ll2-spoke-i0"
                  style={{ transform: `rotate(${deg}deg)` }}
                >
                  <line x1="100" y1="100" x2="164" y2="100" stroke={color} strokeWidth="4.4" strokeLinecap="round" />
                  <path d="M174 100 163 94 163 106 Z" fill={color} />
                </g>
              );
            }
            return (
              <g
                key={i}
                className="ll2-spoke ll2-spoke-thin"
                style={{ transform: `rotate(${deg}deg)`, opacity: 0.74 - i * 0.055 }}
              >
                <line x1="100" y1="100" x2="166" y2="100" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
              </g>
            );
          })}

          {Array.from({ length: 8 }, (_, i) => {
            const ang = spokeAngle(pos, theta, i);
            const r = i === 0 ? 76 : 74 - (i - 1) * 2.3;
            const lx = 100 + r * Math.cos(ang);
            const ly = 100 - r * Math.sin(ang);
            return (
              <text
                key={i}
                x={lx}
                y={ly}
                textAnchor="middle"
                dominantBaseline="middle"
                className={`ll2-spoke-label${i === 0 ? " ll2-i0" : ""}`}
              >
                i{i}
              </text>
            );
          })}

          {pos > 0 && sweep > 0.001 && (
            <g className="ll2-i0-arc">
              <path
                d={`M ${100 + arcR} 100 A ${arcR} ${arcR} 0 ${sweep > Math.PI ? 1 : 0} 0 ${arcEnd[0].toFixed(
                  2
                )} ${arcEnd[1].toFixed(2)}`}
                fill="none"
                stroke={color}
                strokeWidth="2.2"
                strokeLinecap="round"
                opacity="0.85"
              />
              <circle cx={arcEnd[0]} cy={arcEnd[1]} r="2.4" fill={color} />
            </g>
          )}
        </svg>
        <span className="ll2-spindle-label">{isQ ? `q · seat ${pos}` : `k · seat ${pos}`}</span>
      </div>
      {isQ && (
        <MarginNote tone="blue" className="ll2-rad-note">
          one radian per seat
        </MarginNote>
      )}
    </div>
  );
}

function Rosette({ theta }: { theta: RopeTheta }) {
  return (
    <div className="ll2-rosette-wrap">
      <svg viewBox="0 0 80 80" className="ll2-rosette" aria-hidden="true" focusable="false">
        <circle cx="40" cy="40" r="2.6" fill="#6e675e" />
        {Array.from({ length: 8 }, (_, i) => {
          const ang = spokeAngle(2, theta, i);
          const deg = -((ang * 180) / Math.PI);
          return (
            <g
              key={i}
              className={`ll2-rosette-spoke${i === 0 ? " ll2-i0" : ""}`}
              style={{ transform: `rotate(${deg}deg)` }}
            >
              <line
                x1="40"
                y1="40"
                x2={i === 0 ? "68" : "65"}
                y2="40"
                stroke={i === 0 ? "#2f5d8c" : "#6e675e"}
                strokeWidth={i === 0 ? 2.2 : 1.3}
                strokeLinecap="round"
                opacity={i === 0 ? 1 : 0.7 - i * 0.05}
              />
            </g>
          );
        })}
      </svg>
      <MarginNote tone="pencil" className="ll2-rosette-label">
        i = 0..7
      </MarginNote>
    </div>
  );
}

function BrakeDoodle() {
  return (
    <svg className="ll2-brake" viewBox="0 0 70 44" aria-hidden="true" focusable="false">
      <path d="M6 38 H64" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
      <circle cx="22" cy="28" r="10" fill="none" stroke="#6e675e" strokeWidth="1.8" />
      <path d="M28 22 52 8" fill="none" stroke="#6e675e" strokeWidth="2.2" strokeLinecap="round" />
      <circle cx="53" cy="7" r="3.4" fill="#6e675e" />
      <path d="M36 32 C 42 26, 48 24, 56 24" fill="none" stroke="#6e675e" strokeWidth="1.4" strokeDasharray="3 3" strokeLinecap="round" />
    </svg>
  );
}

export default function Ch2_2Rope() {
  const [qPos, setQPos] = useState(2);
  const [kPos, setKPos] = useState(5);
  const [theta, setTheta] = useState<RopeTheta>(500000);
  const [moveKind, setMoveKind] = useState<MoveKind>("seat");
  const [liveMsg, setLiveMsg] = useState(DEFAULT_MSG);
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missSeat, setMissSeat] = useState<number | null>(null);
  const [hadMiss, setHadMiss] = useState(false);
  const statusRef = useRef<HTMLParagraphElement>(null);
  const solveByShow = useRef(false);

  const gap = kPos - qPos;
  const dotStr = fmt3(dotAt(qPos, kPos, theta));
  const statusClass = PINS.some((p) => p.nudge === liveMsg)
    ? " ll2-nudge"
    : liveMsg === REVEAL
      ? " ll2-reveal"
      : "";

  const seatKey = (which: "q" | "k", next: number): number => {
    const rounded = Math.max(0, Math.min(15, Math.round(next)));
    if (which === "q") {
      setQPos(rounded);
      setMoveKind("seat");
      setLiveMsg(summary(rounded, kPos, theta));
    } else {
      setKPos(rounded);
      setMoveKind("seat");
      setLiveMsg(summary(qPos, rounded, theta));
    }
    return rounded;
  };

  function changeTheta(next: RopeTheta) {
    setTheta(next);
    setMoveKind("theta");
    setLiveMsg(summary(qPos, kPos, next));
  }

  function pressPin(seat: number) {
    if (check === "solved") return;
    const pin = PINS.find((p) => p.seat === seat);
    if (!pin) return;
    setTheta(500000);
    setKPos(12);
    setQPos(seat);
    setMoveKind("seat");
    if (pin.correct) {
      setCheck("solved");
      setMissSeat(null);
      setLiveMsg(REVEAL);
      return;
    }
    setHadMiss(true);
    setCheck("miss");
    setMissSeat(seat);
    setLiveMsg(pin.nudge);
  }

  function showMe() {
    solveByShow.current = true;
    setTheta(500000);
    setKPos(12);
    setQPos(9);
    setMoveKind("seat");
    setCheck("solved");
    setMissSeat(null);
    setLiveMsg(REVEAL);
  }

  useEffect(() => {
    if (check === "solved" && solveByShow.current) {
      solveByShow.current = false;
      statusRef.current?.focus();
    }
  }, [check]);

  return (
    <div className="ll2-root ll2-rope" data-move={moveKind}>
      <div className="ll2-prose">
        <h2 className="ll2-subhead">Turn, don&apos;t add.</h2>
        <p>
          GPT-2 added a learned position vector to every row. Llama 3 leaves <Py>x</Py> alone and
          rotates queries and keys instead. Each 16-number Tiny head holds eight pairs; pair{" "}
          <Py>i</Py> turns by <Py>seat × 500,000^(−2i/16)</Py> radians.
        </p>
        <p>
          Pair 0 turns one radian per seat; the last pairs barely move. Dot a rotated query with a
          rotated key and only their gap survives. Slide both platters together: <Py>q · k</Py>{" "}
          stays 2.182. Switch θ to 10,000: 1.919.
        </p>
      </div>

      <section className="ll2-stage ll2-desk" aria-label="Radio room listening desk">
        <div className="ll2-top-line">
          <div className="ll2-formula">
            <span className="ll2-formula-main">angle_i = seat × θ^(−2i/16)</span>
            <span className="ll2-formula-sub">
              Tiny head: D = 16 → 8 pairs · 8B: D = 128 → 64 pairs
            </span>
            <span className="ll2-formula-theta">θ = {fmt(theta)}</span>
          </div>
          <Rosette theta={theta} />
          <BrakeDoodle />
        </div>

        <div className="ll2-platters" role="group" aria-label="Query and key turntables">
          <Platter kind="q" pos={qPos} theta={theta} />
          <div className="ll2-link-col">
            <div className="ll2-linkage">
              <svg viewBox="0 0 120 14" preserveAspectRatio="none" className="ll2-gap-svg" aria-hidden="true" focusable="false">
                <Sketch paths={GAP_BAR_PATHS} />
              </svg>
              <span className="ll2-gap-label">gap {gap}</span>
            </div>
          </div>
          <Platter kind="k" pos={kPos} theta={theta} />
        </div>

        <div className="ll2-bracket-row" aria-hidden="true">
          <svg viewBox="0 0 220 14" preserveAspectRatio="none" className="ll2-bracket">
            <path d="M4 3 C 4 10, 14 10, 24 10 L 196 10 C 206 10, 216 10, 216 3" fill="none" stroke="#6e675e" strokeWidth="2.2" strokeLinecap="round" />
          </svg>
          <MarginNote tone="pencil">slide both: same dot</MarginNote>
        </div>

        <div className="ll2-seat-controls">
          <div className="ll2-seat-ctl">
            <span className="ll2-seat-stamp">seat {qPos}</span>
            <div className="ll2-seat-row" role="group" aria-label="Query seat control">
              <button
                type="button"
                className="ll2-step-btn"
                aria-label="Decrease q seat"
                disabled={qPos <= 0}
                onClick={() => seatKey("q", qPos - 1)}
              >
                −
              </button>
              <div className="ll2-slider-wrap">
                <Slider
                  id="ll2-q-seat"
                  label="q seat"
                  min={0}
                  max={15}
                  step={1}
                  value={qPos}
                  onChange={(v) => seatKey("q", v)}
                  minLabel="0"
                  maxLabel="15"
                  valueText={`q seat ${qPos}`}
                />
              </div>
              <button
                type="button"
                className="ll2-step-btn"
                aria-label="Increase q seat"
                disabled={qPos >= 15}
                onClick={() => seatKey("q", qPos + 1)}
              >
                +
              </button>
            </div>
          </div>

          <div className="ll2-seat-ctl">
            <span className="ll2-seat-stamp">seat {kPos}</span>
            <div className="ll2-seat-row" role="group" aria-label="Key seat control">
              <button
                type="button"
                className="ll2-step-btn"
                aria-label="Decrease k seat"
                disabled={kPos <= 0}
                onClick={() => seatKey("k", kPos - 1)}
              >
                −
              </button>
              <div className="ll2-slider-wrap">
                <Slider
                  id="ll2-k-seat"
                  label="k seat"
                  min={0}
                  max={15}
                  step={1}
                  value={kPos}
                  onChange={(v) => seatKey("k", v)}
                  minLabel="0"
                  maxLabel="15"
                  valueText={`k seat ${kPos}`}
                />
              </div>
              <button
                type="button"
                className="ll2-step-btn"
                aria-label="Increase k seat"
                disabled={kPos >= 15}
                onClick={() => seatKey("k", kPos + 1)}
              >
                +
              </button>
            </div>
          </div>
        </div>

        <div className="ll2-theta-row" role="group" aria-label="RoPE theta">
          {THETAS.map((t) => (
            <button
              key={t}
              type="button"
              aria-pressed={theta === t}
              className={`ll2-theta-btn${theta === t ? " ll2-active" : ""}`}
              onClick={() => changeTheta(t)}
            >
              θ <span className="ll2-theta-eq">= </span>
              {fmt(t)}
              {theta === t && (
                <svg className="ll2-theta-under" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                  <path d="M3 5 C 22 2, 44 7, 66 4 S 88 4, 97 5" fill="none" stroke="#c8462f" strokeWidth="2.6" strokeLinecap="round" />
                </svg>
              )}
            </button>
          ))}
        </div>

        <div className="ll2-readout-row">
          <div className="ll2-readout">
            <span className="ll2-ro-item ll2-ro-gap">gap {gap}</span>
            <span className="ll2-ro-sep" aria-hidden="true">
              ·
            </span>
            <span className="ll2-ro-item ll2-ro-dot">q · k {dotStr}</span>
            <span className="ll2-ro-sep" aria-hidden="true">
              ·
            </span>
            <span className="ll2-ro-item ll2-ro-ang">
              pair 0 · q {qPos.toFixed(3)} rad · k {kPos.toFixed(3)} rad
            </span>
          </div>
          <div className="ll2-ro-side">
            <svg className="ll2-ro-arrow" viewBox="0 0 30 16" aria-hidden="true" focusable="false">
              <path d="M27 8 C 19 8, 12 9, 5 8" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" />
              <path d="M10 3.5 4 8 10 12.5" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <MarginNote tone="blue" className="ll2-same-gap-note">
              same gap, same q·k
            </MarginNote>
          </div>
        </div>

        <div className="ll2-desk-foot">
          <span>seats 0–15 demo · Tiny context 64</span>
          <span className="ll2-footer-stamp">illustrative vectors, real RoPE</span>
        </div>

        <section className="ll2-check" aria-label="Check yourself">
          <p className="ll2-check-prompt">
            Query at seat 2, key at seat 5 (gap 3), θ = 500,000. Keep the same key vector but move it
            to seat 12. Tap the query seat that gives the same q · k.
          </p>
          <div className="ll2-pins" role="group" aria-label="Query seat pins">
            {PINS.map((pin) => {
              const solvedThis = check === "solved" && pin.correct;
              const missThis = check === "miss" && missSeat === pin.seat;
              return (
                <button
                  key={pin.seat}
                  type="button"
                  className={`ll2-pin${solvedThis ? " ll2-solved" : ""}${missThis ? " ll2-miss" : ""}`}
                  aria-describedby="ll2-t2-status"
                  onClick={() => pressPin(pin.seat)}
                >
                  <span className="ll2-pin-head" aria-hidden="true" />
                  <span className="ll2-pin-label">seat {pin.seat}</span>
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
          {hadMiss && check !== "solved" && (
            <button type="button" className="ll2-showme" onClick={showMe}>
              Show me
            </button>
          )}
          <p
            id="ll2-t2-status"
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

      <section className="ll2-code" aria-label="Python: RoPE">
        <CodeBlock label="llama3/rope.py" code={ROPE_CODE} output={ROPE_OUT} highlightLines={[8, 9]} />
        <div className="ll2-shapes">
          <ShapeTag tone="blue">q (16,)</ShapeTag>
          <ShapeTag tone="red">k (16,)</ShapeTag>
          <ShapeTag>D = 16</ShapeTag>
          <ShapeTag tone="mint">θ = 500,000</ShapeTag>
        </div>
        <ul className="ll2-points">
          <li>
            <Py>i = np.arange(D // 2)</Py> with <Py>ang = pos * base ** (-2 * i / D)</Py> (the exponent
            uses the pair index <Py>i = 0..7</Py>, so pair 0 turns <Py>pos</Py> radians and pair 7
            turns only <Py>pos × 500,000^(−14/16)</Py> radians).
          </li>
          <li>
            the two print lines (<Py>(2, 5)</Py> and <Py>(12, 15)</Py> both have gap 3 and both print{" "}
            <Py>2.182</Py>; <Py>(12, 12)</Py> has gap 0 so the rotations cancel and the dot returns to{" "}
            <Py>2.472</Py>; <Py>(7, 12)</Py> has gap 5 and drops to <Py>1.778</Py>).
          </li>
        </ul>
      </section>
    </div>
  );
}
