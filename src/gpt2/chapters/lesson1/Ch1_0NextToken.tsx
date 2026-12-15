import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { CANONICAL } from "../../data";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py } from "../../kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import "./lesson.css";

const { words, probs } = CANONICAL;
const HAND = "'Patrick Hand', 'Segoe Print', cursive";

const BRANCH_FEEDBACK = [
  "0.428 — the busiest line. 'mat' fits best.",
  "0.235 — second busiest. A rug works fine on a floor.",
  "0.157 — likely and grammatical, just less common here.",
  "0.096 — a believable next word; a quieter branch.",
  "0.058 — possible, if the cat is sleepy.",
  "0.026 — a long shot, not a zero. Unlikely is not forbidden.",
];

const PY_NEXT_TOKEN = `import numpy as np

words  = [" mat", " rug", " floor", " sofa", " bed", " moon"]
logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])   # one raw score per candidate
probs  = np.exp(logits - logits.max())              # subtract max for stability
probs /= probs.sum()                                # six odds, summing to 1
print(words[probs.argmax()], np.round(probs, 3))    # top pick: " mat"
rng = np.random.default_rng(0)
print("roll:", words[rng.choice(len(words), p=probs)])  # let chance pick`;

const OUT_NEXT_TOKEN = ` mat [0.428 0.235 0.157 0.096 0.058 0.026]
roll:  rug`;

const VB = { w: 608, h: 404 };
const SWITCH = { x: 196, y: 200 };
const STATION_X = 448;
const BOARD_X = 456;
const BOARD_W = 132;
const YS = [62, 118, 174, 230, 286, 342];
const SLEEPER_TS = [0.14, 0.3, 0.46, 0.62, 0.78, 0.92];
const CAR_START: Pt = [92, 190];
const CAR_STOP_T = 0.62;

type Pt = [number, number];
interface Curve {
  p0: Pt;
  p1: Pt;
  p2: Pt;
  p3: Pt;
}

function makeCurve(i: number): Curve {
  const ey = YS[i];
  return {
    p0: [SWITCH.x, SWITCH.y],
    p1: [SWITCH.x + 86, SWITCH.y],
    p2: [STATION_X - 112, ey],
    p3: [STATION_X, ey],
  };
}
const CURVES = YS.map((_, i) => makeCurve(i));

function pt(c: Curve, t: number): Pt {
  const u = 1 - t;
  const a = u * u * u;
  const b = 3 * u * u * t;
  const cc = 3 * u * t * t;
  const d = t * t * t;
  return [
    a * c.p0[0] + b * c.p1[0] + cc * c.p2[0] + d * c.p3[0],
    a * c.p0[1] + b * c.p1[1] + cc * c.p2[1] + d * c.p3[1],
  ];
}

function tangent(c: Curve, t: number): Pt {
  const u = 1 - t;
  const x =
    3 * u * u * (c.p1[0] - c.p0[0]) +
    6 * u * t * (c.p2[0] - c.p1[0]) +
    3 * t * t * (c.p3[0] - c.p2[0]);
  const y =
    3 * u * u * (c.p1[1] - c.p0[1]) +
    6 * u * t * (c.p2[1] - c.p1[1]) +
    3 * t * t * (c.p3[1] - c.p2[1]);
  const len = Math.hypot(x, y) || 1;
  return [x / len, y / len];
}

function offsetPath(c: Curve, off: number, t0 = 0, t1 = 1, steps = 26): string {
  let d = "";
  for (let s = 0; s <= steps; s++) {
    const t = t0 + (t1 - t0) * (s / steps);
    const [x, y] = pt(c, t);
    const [tx, ty] = tangent(c, t);
    const px = x - ty * off;
    const py = y + tx * off;
    d += `${s === 0 ? "M" : "L"}${px.toFixed(1)} ${py.toFixed(1)} `;
  }
  return d.trim();
}

function sleeperLine(c: Curve, t: number, half: number) {
  const [x, y] = pt(c, t);
  const [tx, ty] = tangent(c, t);
  return {
    x1: x + ty * half,
    y1: y - tx * half,
    x2: x - ty * half,
    y2: y + tx * half,
  };
}

function carStop(i: number): Pt {
  const [x, y] = pt(CURVES[i], CAR_STOP_T);
  return [x, y - 13];
}

export default function Ch1_0NextToken() {
  const reduced = usePrefersReducedMotion();
  const [picked, setPicked] = useState<number | null>(null);
  const [showOdds, setShowOdds] = useState(false);
  const [msg, setMsg] = useState("Pick a branch.");
  const [trip, setTrip] = useState(0);
  const [pulse, setPulse] = useState<{ idx: number; n: number } | null>(null);
  const [flapOpen, setFlapOpen] = useState(false);
  const carRef = useRef<SVGGElement | null>(null);

  const leverAngle = picked === null ? 0 : 62 + picked * 11;
  const carXY: Pt = picked === null ? CAR_START : carStop(picked);
  const trail = useMemo(
    () => (picked === null ? "" : offsetPath(CURVES[picked], 0, 0.12, 0.5, 14)),
    [picked]
  );

  // Roll the railcar along the chosen curve (or jump, under reduced motion).
  useEffect(() => {
    if (trip === 0 || picked === null || reduced) return;
    const el = carRef.current;
    if (!el || typeof el.animate !== "function") return;
    const frames: Keyframe[] = [
      { transform: `translate(${CAR_START[0]}px, ${CAR_START[1]}px)` },
    ];
    const steps = 12;
    for (let s = 0; s <= steps; s++) {
      const t = 0.04 + (CAR_STOP_T - 0.04) * (s / steps);
      const [x, y] = pt(CURVES[picked], t);
      frames.push({ transform: `translate(${x.toFixed(1)}px, ${(y - 13).toFixed(1)}px)` });
    }
    el.animate(frames, { duration: 450, easing: "ease-in-out" });
  }, [trip, picked, reduced]);

  const choose = (i: number) => {
    setPicked(i);
    setShowOdds(true);
    setPulse(null);
    setTrip((t) => t + 1);
    setMsg(BRANCH_FEEDBACK[i]);
  };

  const roll = () => {
    const r = Math.random();
    let acc = 0;
    let idx = probs.length - 1;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (r < acc) {
        idx = i;
        break;
      }
    }
    const repeated = picked === idx;
    setPicked(idx);
    setShowOdds(true);
    setTrip((t) => t + 1);
    setPulse(repeated ? { idx, n: (pulse && pulse.idx === idx ? pulse.n : 0) + 1 } : null);
    setMsg(`Chance picked '${words[idx]}' (p ${probs[idx].toFixed(3)}). Low tracks still get trains.`);
  };

  const toggleOdds = () => {
    setShowOdds((v) => !v);
    setPulse(null);
  };

  const tagClass = (i: number) =>
    `l1-tag${showOdds ? " is-revealed" : ""}${
      showOdds && picked === i && pulse?.idx === i ? " is-pulsing" : ""
    }`;
  const tagKey = (i: number) =>
    `${i}-${showOdds ? "on" : "off"}-${picked === i && pulse?.idx === i ? pulse.n : 0}`;

  return (
    <div className="l1-ch l1-next">
      <p className="l1-handline l1-handline-top">Send the train down one branch.</p>

      {/* ---------- Wide yard: 608 / 540+ ---------- */}
      <div className="l1-yard-wide">
        <svg
          className="l1-yard-svg"
          viewBox={`0 0 ${VB.w} ${VB.h}`}
          aria-hidden="true"
          focusable="false"
        >
          <defs>
            <marker
              id="l1-arr-blue"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path
                d="M1 1 L9 5 L1 9"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </marker>
            <marker
              id="l1-arr-red"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path
                d="M1 1 L9 5 L1 9"
                fill="none"
                stroke="#C8462F"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </marker>
          </defs>

          {/* prompt rail */}
          {[SWITCH.y - 3.2, SWITCH.y + 3.2].map((y, i) => (
            <line key={i} x1="0" y1={y} x2={SWITCH.x} y2={y} stroke="#23201C" strokeWidth="1.7" />
          ))}
          {Array.from({ length: 12 }, (_, k) => {
            const x = 8 + k * 16;
            return (
              <line
                key={k}
                x1={x}
                y1={SWITCH.y - 8}
                x2={x}
                y2={SWITCH.y + 8}
                stroke="#23201C"
                strokeWidth="1.4"
              />
            );
          })}

          {/* six fanning branch rails */}
          {CURVES.map((c, i) => {
            const w = showOdds ? 2 + 14 * probs[i] : 2.1;
            const off = w / 2;
            return (
              <g key={i}>
                <path
                  d={offsetPath(c, off)}
                  fill="none"
                  stroke="#23201C"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                />
                <path
                  d={offsetPath(c, -off)}
                  fill="none"
                  stroke="#23201C"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                />
                {SLEEPER_TS.map((t, k) => {
                  const s = sleeperLine(c, t, (w + 9) / 2);
                  return (
                    <line
                      key={k}
                      x1={s.x1}
                      y1={s.y1}
                      x2={s.x2}
                      y2={s.y2}
                      stroke="#6E675E"
                      strokeWidth="1.2"
                    />
                  );
                })}
              </g>
            );
          })}

          {/* short pencil motion line behind the car */}
          {trail && (
            <path
              d={trail}
              fill="none"
              stroke="#6E675E"
              strokeWidth="1.6"
              strokeDasharray="3 5"
              strokeLinecap="round"
              opacity="0.75"
            />
          )}

          {/* buffer stops appear with the odds */}
          {showOdds &&
            YS.map((y, i) => {
              const half = 4 + 22 * probs[i];
              return (
                <g key={i} stroke="#23201C" strokeWidth="2.4" strokeLinecap="round">
                  <line x1={STATION_X - 4} y1={y - half} x2={STATION_X - 4} y2={y + half} />
                  <line
                    x1={STATION_X - 10}
                    y1={y - half * 0.45}
                    x2={STATION_X - 4}
                    y2={y - half}
                    strokeWidth="1.4"
                  />
                  <line
                    x1={STATION_X - 10}
                    y1={y + half * 0.45}
                    x2={STATION_X - 4}
                    y2={y + half}
                    strokeWidth="1.4"
                  />
                </g>
              );
            })}

          {/* station boards */}
          {YS.map((y, i) => (
            <g key={i}>
              <rect
                x={BOARD_X}
                y={y - 19}
                width={BOARD_W}
                height={34}
                rx="5"
                fill="#F4EEE0"
                stroke={picked === i ? "#C8462F" : "#23201C"}
                strokeWidth={picked === i ? 2.2 : 1.7}
              />
              <line
                x1={BOARD_X + 9}
                y1={y - 14}
                x2={BOARD_X + BOARD_W - 9}
                y2={y - 14}
                stroke="rgba(110,103,94,.28)"
                strokeWidth="1"
              />
            </g>
          ))}

          {/* red curly bracket spanning the six station tags */}
          <text
            x="605"
            y="24"
            textAnchor="end"
            fontFamily={HAND}
            fontSize="16.5"
            fill="#C8462F"
          >
            six possible next words
          </text>
          <path
            d="M 605 38 C 598 38, 600 46, 600 54 L 600 196 C 600 204, 596 209, 590 210 C 596 211, 600 216, 600 224 L 600 366 C 600 374, 598 382, 605 382"
            fill="none"
            stroke="#C8462F"
            strokeWidth="1.9"
            strokeLinecap="round"
          />

          {/* signal post */}
          <g>
            <line x1="184" y1="158" x2="184" y2="198" stroke="#23201C" strokeWidth="2.6" />
            <rect
              x="174"
              y="130"
              width="20"
              height="30"
              rx="5"
              fill="#F4EEE0"
              stroke="#23201C"
              strokeWidth="1.8"
            />
            <circle cx="184" cy="139" r="4.2" fill="#C8462F" />
            <circle cx="184" cy="151" r="4.2" fill="#BFE3C6" />
          </g>

          {/* flatbed railcar with the prompt strip */}
          <g
            ref={carRef}
            className="l1-car"
            style={{ transform: `translate(${carXY[0].toFixed(1)}px, ${carXY[1].toFixed(1)}px)` }}
          >
            <circle cx="-52" cy="8" r="6.5" fill="#23201C" />
            <circle cx="52" cy="8" r="6.5" fill="#23201C" />
            <circle cx="-52" cy="8" r="2" fill="#FBF7EE" />
            <circle cx="52" cy="8" r="2" fill="#FBF7EE" />
            <rect
              x="-82"
              y="-22"
              width="164"
              height="22"
              rx="3"
              fill="#E7D3AC"
              stroke="#23201C"
              strokeWidth="1.8"
            />
            <line x1="-70" y1="-11" x2="70" y2="-11" stroke="rgba(110,103,94,.4)" strokeWidth="1.2" />
            <rect
              x="-80"
              y="-49"
              width="160"
              height="26"
              rx="3"
              fill="#FFFDF7"
              stroke="#23201C"
              strokeWidth="1.6"
            />
            <text x="0" y="-31" textAnchor="middle" fontFamily={HAND} fontSize="19.5" fill="#23201C">
              the cat sat on the ___
            </text>
          </g>

          {/* brass switch lever */}
          <rect
            x={SWITCH.x - 20}
            y={SWITCH.y - 3}
            width="40"
            height="13"
            rx="4"
            fill="#B98A3C"
            stroke="#23201C"
            strokeWidth="1.7"
          />
          <g
            className="l1-lever-arm"
            style={{
              transform: `rotate(${leverAngle}deg)`,
              transformOrigin: `${SWITCH.x}px ${SWITCH.y}px`,
            }}
          >
            <line
              x1={SWITCH.x}
              y1={SWITCH.y}
              x2={SWITCH.x}
              y2={SWITCH.y - 42}
              stroke="#23201C"
              strokeWidth="9"
              strokeLinecap="round"
            />
            <line
              x1={SWITCH.x}
              y1={SWITCH.y}
              x2={SWITCH.x}
              y2={SWITCH.y - 42}
              stroke="#C9A24B"
              strokeWidth="5.5"
              strokeLinecap="round"
            />
            <circle
              cx={SWITCH.x}
              cy={SWITCH.y - 46}
              r="8"
              fill="#C9A24B"
              stroke="#23201C"
              strokeWidth="1.8"
            />
          </g>
          <circle cx={SWITCH.x} cy={SWITCH.y} r="5.5" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.8" />

          {/* pen notes */}
          <path
            d="M 96 228 C 122 244, 160 238, 186 214"
            fill="none"
            stroke="#2F5D8C"
            strokeWidth="1.7"
            markerEnd="url(#l1-arr-blue)"
          />
          <text x="12" y="268" fontFamily={HAND} fontSize="19" fill="#2F5D8C">
            the only input
          </text>

          {showOdds && (
            <g>
              <text
                x="428"
                y="28"
                textAnchor="end"
                fontFamily={HAND}
                fontSize="15.5"
                fill="#C8462F"
              >
                busiest line = highest odds
              </text>
              <path
                d="M 432 34 C 440 38, 443 44, 445 53"
                fill="none"
                stroke="#C8462F"
                strokeWidth="1.7"
                markerEnd="url(#l1-arr-red)"
              />
            </g>
          )}
        </svg>

        {words.map((w, i) => (
          <button
            key={w}
            type="button"
            className={`l1-station${picked === i ? " is-picked" : ""}`}
            style={{
              top: `${((YS[i] - 2) / VB.h) * 100}%`,
              left: `${(BOARD_X / VB.w) * 100}%`,
              width: `${(BOARD_W / VB.w) * 100}%`,
            }}
            aria-label={`Send the train to '${w}'`}
            onClick={() => choose(i)}
          >
            <span className="l1-board-word">{w}</span>
            <span
              key={tagKey(i)}
              className={tagClass(i)}
              style={{ "--i": i } as CSSProperties}
            >
              {showOdds ? probs[i].toFixed(3) : "?"}
            </span>
          </button>
        ))}
      </div>

      {/* ---------- Compact vertical fan: 350 / 280 ---------- */}
      <div className="l1-compact">
        <div className="l1-prompt-strip">
          <svg className="l1-mini-car" viewBox="0 0 76 36" aria-hidden="true" focusable="false">
            <circle cx="16" cy="29" r="4.5" fill="#23201C" />
            <circle cx="60" cy="29" r="4.5" fill="#23201C" />
            <circle cx="16" cy="29" r="1.4" fill="#FBF7EE" />
            <circle cx="60" cy="29" r="1.4" fill="#FBF7EE" />
            <rect x="4" y="4" width="68" height="19" rx="2.5" fill="#FFFDF7" stroke="#23201C" strokeWidth="1.5" />
            <rect x="2" y="22" width="72" height="6.5" rx="1.5" fill="#E7D3AC" stroke="#23201C" strokeWidth="1.4" />
          </svg>
          <span className="l1-prompt-text">the cat sat on the ___</span>
        </div>

        <div className="l1-lever-row">
          <svg className="l1-lever-sm" viewBox="0 0 64 58" aria-hidden="true" focusable="false">
            <rect x="14" y="47" width="36" height="8" rx="3" fill="#B98A3C" stroke="#23201C" strokeWidth="1.5" />
            <g
              className="l1-lever-arm-sm"
              style={{ transform: `rotate(${leverAngle}deg)`, transformOrigin: "32px 48px" }}
            >
              <line x1="32" y1="48" x2="32" y2="14" stroke="#23201C" strokeWidth="8" strokeLinecap="round" />
              <line x1="32" y1="48" x2="32" y2="14" stroke="#C9A24B" strokeWidth="4.5" strokeLinecap="round" />
              <circle cx="32" cy="10" r="7" fill="#C9A24B" stroke="#23201C" strokeWidth="1.6" />
            </g>
          </svg>
        </div>

        <div className="l1-rows" role="group" aria-label="Six next-word branches">
          {words.map((w, i) => (
            <button
              key={w}
              type="button"
              className={`l1-row${picked === i ? " is-picked" : ""}`}
              aria-label={`Send the train to '${w}'`}
              style={
                {
                  "--bar": `${showOdds ? 4 + 40 * probs[i] : 3}px`,
                  "--bar-sm": `${showOdds ? 4 + 24 * probs[i] : 3}px`,
                } as CSSProperties
              }
              onClick={() => choose(i)}
            >
              <span className="l1-row-board">{w}</span>
              <span className="l1-row-barwrap" aria-hidden="true">
                <span className="l1-row-bar" />
              </span>
              <span key={tagKey(i)} className={tagClass(i)}>
                {showOdds ? probs[i].toFixed(3) : "?"}
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* controls */}
      <div className="l1-controls">
        <button
          type="button"
          className="l1-odds-switch"
          aria-pressed={showOdds}
          onClick={toggleOdds}
        >
          <span className="l1-odds-track" aria-hidden="true">
            <span className="l1-odds-knob" />
          </span>
          <span className="l1-odds-label">Show odds</span>
        </button>

        <button type="button" className="doodle-btn l1-roll" onClick={roll}>
          <svg className="l1-roll-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
            <rect x="4" y="4" width="16" height="16" rx="4" fill="#FFFDF7" stroke="#23201C" strokeWidth="1.7" />
            <circle cx="9" cy="9" r="1.3" fill="#C8462F" />
            <circle cx="15" cy="15" r="1.3" fill="#2F5D8C" />
            <circle cx="15" cy="9" r="1.3" fill="#23201C" />
            <circle cx="9" cy="15" r="1.3" fill="#23201C" />
          </svg>
          Roll the switch
        </button>
      </div>

      <p className="l1-feedback g-feedback" role="status" aria-live="polite">
        {msg}
      </p>

      <p className="l1-tally" aria-hidden="true">
        0.428 + 0.235 + 0.157 + 0.096 + 0.058 + 0.026 = 1
      </p>

      {/* ticket strip + taped margin flap */}
      <div className="l1-ticket-row">
        <div className="l1-ticket-wrap">
          <p className="l1-ticket-cap">completion ticket</p>
          <div className="l1-ticket">
            <p className="l1-ticket-text">
              {picked === null ? (
                <>
                  the cat sat on the <span className="l1-ticket-blank">______</span>
                </>
              ) : (
                <>
                  the cat sat on the{" "}
                  <span className="l1-ticket-word">{words[picked]}</span>.
                </>
              )}
            </p>
            {picked !== null && (
              <span className="l1-stamp" key={words[picked]}>
                <span>next token:</span> <b>{words[picked]}</b>
              </span>
            )}
          </div>
        </div>

        <div className={`l1-flap-wrap${flapOpen ? " is-open" : ""}`}>
          <button
            type="button"
            className="l1-flap-btn"
            aria-expanded={flapOpen}
            aria-controls="l1-flap-answer"
            onClick={() => setFlapOpen((v) => !v)}
          >
            <span className="l1-flap-tape" aria-hidden="true" />
            <span className="l1-flap-q">Same five words twice — same six odds?</span>
          </button>
          <div id="l1-flap-answer" className="l1-flap-answer" aria-live="polite">
            {flapOpen && (
              <>
                <p className="l1-flap-text">
                  Yes — identical. The model only multiplies numbers; nothing is random unless you
                  roll the switch. For another ending, change the prompt or sample (Lesson 6).
                </p>
                <p className="l1-flap-nudge">
                  If you guessed a new ending: randomness enters only when you roll the switch.
                </p>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="l1-prose">
        <p className="l1-para">
          It doesn't hand you one word. It hands you six odds — <Py>mat</Py> 0.428, <Py>moon</Py>{" "}
          0.026 — then picks.
        </p>
        <p className="l1-para">
          That's GPT-2's whole job: text in, next-word odds out. Everything else in the machine
          makes those odds less wrong.
        </p>
      </div>

      <div className="l1-code-wrap">
        <CodeBlock
          label="gpt2/next_token.py"
          code={PY_NEXT_TOKEN}
          output={OUT_NEXT_TOKEN}
          highlightLines={[6, 9]}
        />
        <ul className="l1-code-notes">
          <li>
            <span className="l1-code-ref">line 6</span>
            <Py>probs /= probs.sum()</Py>
            <span className="l1-note-hand">raw scores in, six odds out</span>
          </li>
          <li>
            <span className="l1-code-ref">line 9</span>
            <Py>rng.choice(len(words), p=probs)</Py>
            <span className="l1-note-hand">
              the model hands you weights; a draw turns them into one word
            </span>
          </li>
        </ul>
        <p className="l1-lead-note">
          Words shown as <Py>" mat"</Py> in code labels use a leading space because GPT-2 tokens
          keep the space attached (see 1.1).
        </p>
      </div>

      <p className="l1-bridge">
        <svg viewBox="0 0 36 16" aria-hidden="true" focusable="false">
          <path
            d="M2 9 C 10 7, 20 9, 32 8 M 26 3 L 33 8 L 26 13"
            fill="none"
            stroke="#2F5D8C"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        First, the machine needs a clean way to cut text into tokens.
      </p>
    </div>
  );
}
