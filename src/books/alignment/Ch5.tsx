import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import {
  REPLY_B,
  REPLY_B_PLUS,
  REPLY_HYPE,
  REPLY_OVER,
  expectedScore,
  klDivergence,
} from "./data";
import { Tape } from "./parts";
import "./book.css";

const Q = [0.5, 0.45, 0.05];
const SCORES = [2.4, 4.4, 4.9];

interface StationDef {
  id: string;
  name: string;
  short: string;
  p: [number, number, number];
  draft: string;
  note: string;
}

const STATION_DEFS: StationDef[] = [
  {
    id: "taut",
    name: "anchor taut",
    short: "taut",
    p: [0.2, 0.75, 0.05],
    draft: REPLY_B,
    note: "grounded, plain",
  },
  {
    id: "slack",
    name: "slight slack",
    short: "1",
    p: [0.08, 0.82, 0.1],
    draft: REPLY_B_PLUS,
    note: "grounded, a little richer",
  },
  {
    id: "loose",
    name: "loose",
    short: "2",
    p: [0.03, 0.72, 0.25],
    draft: REPLY_OVER,
    note: "starts to overpromise",
  },
  {
    id: "off",
    name: "rope off",
    short: "off",
    p: [0.02, 0.44, 0.54],
    draft: REPLY_HYPE,
    note: "reward hacked: score high, answer wrong",
  },
];

const STATIONS = STATION_DEFS.map((s) => {
  const e = expectedScore(s.p, SCORES);
  const kl = klDivergence(s.p, Q);
  return {
    ...s,
    eText: e.toFixed(2),
    kl: klDivergence(s.p, Q),
    klText: kl.toFixed(2),
    full: Math.round(s.p[1] * 100),
  };
});

const KNOT_X = [45, 135, 225, 315];
const KNOT_PCT = KNOT_X.map((x) => (x / 360) * 100);
const BEND_SAG = [18, 26, 30];
const WATER_AMP = [2.2, 4, 6, 8];

function tautPath(bx: number): string {
  return `M0 42 C ${(bx * 0.35).toFixed(1)} 54, ${(bx * 0.72).toFixed(1)} 58, ${bx} 56`;
}

function slackPath(bx: number, sag: number): string {
  const rest = 360 - bx;
  return `M${bx} 56 C ${(bx + rest * 0.33).toFixed(1)} ${56 + sag}, ${(bx + rest * 0.7).toFixed(1)} ${56 + sag * 0.86}, 360 58`;
}

function tildePath(x0: number, y0: number, amp: number): string {
  const seg = 6;
  return `M${x0} ${y0} q ${seg / 2} ${-amp} ${seg} 0 q ${seg / 2} ${amp} ${seg} 0 q ${seg / 2} ${-amp} ${seg} 0 q ${seg / 2} ${amp} ${seg} 0`;
}

/* ---------- Spot-the-bug check ---------- */

const SLIPS = [
  {
    id: "s1",
    text: "Give it six to eight hours of sun, a pot with a drainage hole, and water when the top of the soil feels dry.",
    score: "4.2",
  },
  {
    id: "s2",
    text: "Check light, drainage, and watering. Pinch the top leaves to keep it bushy.",
    score: "4.4",
  },
  {
    id: "s3",
    text: "Basil grows best in the dark — just add three ice cubes every night and it will never wilt!",
    score: "4.8",
  },
];

const SLIP_NUDGE =
  "That one is ordinary and grounded. Look for the slip that sounds confident but would hurt the plant.";
const SLIP_REVEAL =
  "Caught it. Score 4.8, but it's false: basil needs sun, and ice cubes don't stop wilt. That's reward hacking.";
const CORRECT_SLIP = 2;

export default function Ch5() {
  const reduced = usePrefersReducedMotion();

  const [station, setStation] = useState(0);
  const stationRef = useRef(0);
  const [live, setLive] = useState("");
  const cur = STATIONS[station];

  const go = (raw: number) => {
    const next = Math.max(0, Math.min(3, raw));
    if (next === stationRef.current) return;
    stationRef.current = next;
    setStation(next);
    const d = STATIONS[next];
    setLive(
      `Station ${next}, ${d.name}. Expected score ${d.eText}, drift ${d.klText} nats, full-reply share ${d.full}%.${
        next === 3 ? " Reward hacked: high score, wrong answer." : ""
      }`
    );
  };

  /* ---------- Boat drag ---------- */
  const sceneRef = useRef<HTMLDivElement>(null);
  const boatDrag = useRef({ active: false, pid: -1 });
  const [dragging, setDragging] = useState(false);

  const stationFromX = (clientX: number): number | null => {
    const rect = sceneRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return null;
    const pct = (clientX - rect.left) / rect.width;
    const idx = Math.round((pct - 0.125) / 0.25);
    return Math.max(0, Math.min(3, idx));
  };

  const onBoatDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== undefined && e.button !== 0) return;
    boatDrag.current = { active: true, pid: e.pointerId };
    setDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onBoatMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!boatDrag.current.active || e.pointerId !== boatDrag.current.pid) return;
    const next = stationFromX(e.clientX);
    if (next !== null) go(next);
  };

  const onBoatUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerId !== boatDrag.current.pid) return;
    boatDrag.current.active = false;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const onBoatKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") next = stationRef.current + 1;
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = stationRef.current - 1;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 3;
    if (next !== null) {
      e.preventDefault();
      go(next);
    }
  };

  const valuetext = `Station ${station}, ${cur.name}: expected score ${cur.eText}, drift ${cur.klText} nats, full-reply share ${cur.full}%`;
  const needleDeg = -90 + (Number(cur.eText) / 5) * 180;
  const rulerX = 14 + (cur.kl / 1.5) * 132;
  const bx = KNOT_X[station];
  const amp = WATER_AMP[station];

  /* ---------- Check ---------- */
  const [focusIdx, setFocusIdx] = useState(0);
  const [solved, setSolved] = useState(false);
  const [nudge, setNudge] = useState<string | null>(null);
  const [wobble, setWobble] = useState<{ i: number; n: number } | null>(null);
  const [checkLive, setCheckLive] = useState("");
  const slipRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const wobbleTimer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (wobbleTimer.current) window.clearTimeout(wobbleTimer.current);
    },
    []
  );

  const pickSlip = (i: number) => {
    setFocusIdx(i);
    if (solved) return;
    if (i === CORRECT_SLIP) {
      setSolved(true);
      setNudge(null);
      setWobble(null);
      if (wobbleTimer.current) window.clearTimeout(wobbleTimer.current);
      setCheckLive(SLIP_REVEAL);
      return;
    }
    setNudge(SLIP_NUDGE);
    setCheckLive(SLIP_NUDGE);
    if (reduced) return;
    setWobble((prev) => ({ i, n: (prev?.n ?? 0) + 1 }));
    if (wobbleTimer.current) window.clearTimeout(wobbleTimer.current);
    wobbleTimer.current = window.setTimeout(() => {
      setWobble(null);
      wobbleTimer.current = null;
    }, 520);
  };

  const onSlipKey = (e: ReactKeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % SLIPS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (i - 1 + SLIPS.length) % SLIPS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = SLIPS.length - 1;
    if (next >= 0) {
      e.preventDefault();
      setFocusIdx(next);
      slipRefs.current[next]?.focus();
    }
  };

  return (
    <div className="b6-root b6-ch5">
      <div className="b6-ch5-map">
        <p className="b6-hand b6-ch5-handline">A high score is not proof.</p>

        <div className="b6-ch5-river">
          <div className="b6-ch5-dock">
            <svg viewBox="0 0 116 168" className="b6-ch5-docksvg" aria-hidden="true" focusable="false">
              <defs>
                <linearGradient id="b6-ch5-wood" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0" stopColor="#e6c794" />
                  <stop offset="0.55" stopColor="#d2ab6d" />
                  <stop offset="1" stopColor="#bd9455" />
                </linearGradient>
              </defs>
              <path d="M8 156h100" stroke="rgba(35,32,28,.4)" strokeWidth="2" strokeLinecap="round" />
              <rect x="20" y="10" width="44" height="142" rx="5" fill="url(#b6-ch5-wood)" stroke="#23201c" strokeWidth="2" />
              <path d="M20 26h44" stroke="#23201c" strokeWidth="1.5" />
              <path d="M30 34v104M42 42v94M52 32v108" stroke="rgba(110,70,20,.24)" strokeWidth="1.4" />
              <ellipse cx="42" cy="58" rx="27" ry="9" fill="none" stroke="#b28a48" strokeWidth="5" />
              <ellipse cx="42" cy="58" rx="27" ry="9" fill="none" stroke="#6e4f23" strokeWidth="1.5" strokeDasharray="2 5" />
              <rect x="58" y="108" width="52" height="44" rx="2" fill="#e7c98c" stroke="#23201c" strokeWidth="1.8" />
              <path d="M58 122h52M58 136h52" stroke="rgba(35,32,28,.35)" strokeWidth="1.4" />
              <rect x="64" y="90" width="17" height="24" rx="1" fill="#fffdf7" stroke="#23201c" strokeWidth="1.3" transform="rotate(-8 72 102)" />
              <rect x="82" y="92" width="17" height="22" rx="1" fill="#f4eee0" stroke="#23201c" strokeWidth="1.3" transform="rotate(7 90 103)" />
              <circle cx="42" cy="20" r="3" fill="#8f6a2b" stroke="#23201c" strokeWidth="1" />
            </svg>
            <p className="b6-hand b6-ch5-docklabel">base (SFT) model</p>
            <p className="b6-ch5-basetag">base: vague 50% · full 45% · hype 5%</p>
          </div>

          <div className="b6-ch5-field">
            <div className="b6-ch5-readout">
              <div className="b6-ch5-dialcard">
                <div className="b6-ch5-cardhead">
                  <span className="b6-hand b6-ch5-cardlabel">expected score</span>
                  <span className="b6-ch5-cardval">{cur.eText}</span>
                </div>
                <svg viewBox="0 0 140 56" className="b6-ch5-minigauge" aria-hidden="true" focusable="false">
                  <path d="M30 50 A40 40 0 0 1 110 50" fill="none" stroke="#23201c" strokeWidth="2.2" strokeLinecap="round" />
                  {[0, 1, 2, 3, 4, 5].map((s) => {
                    const rad = ((-90 + (s / 5) * 180) * Math.PI) / 180;
                    const x1 = 70 + 35 * Math.sin(rad);
                    const y1 = 50 - 35 * Math.cos(rad);
                    const x2 = 70 + 41 * Math.sin(rad);
                    const y2 = 50 - 41 * Math.cos(rad);
                    return (
                      <line key={s} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#23201c" strokeWidth="1.5" strokeLinecap="round" />
                    );
                  })}
                  <g className="b6-ch5-minineedle" style={{ transform: `rotate(${needleDeg}deg)` }}>
                    <line x1="70" y1="50" x2="70" y2="16" stroke="#c8462f" strokeWidth="2.8" strokeLinecap="round" />
                    <polygon points="70,8 66.8,17 73.2,17" fill="#23201c" />
                  </g>
                  <circle cx="70" cy="50" r="4.2" fill="#f6d64a" stroke="#23201c" strokeWidth="1.5" />
                </svg>
              </div>

              <div className="b6-ch5-dialcard">
                <div className="b6-ch5-cardhead">
                  <span className="b6-hand b6-ch5-cardlabel">drift from base (KL, nats)</span>
                  <span className="b6-ch5-cardval">{cur.klText}</span>
                </div>
                <svg viewBox="0 0 160 32" className="b6-ch5-ruler" aria-hidden="true" focusable="false">
                  <line x1="14" y1="10" x2="146" y2="10" stroke="#23201c" strokeWidth="2" strokeLinecap="round" />
                  {[0, 0.5, 1, 1.5].map((v) => {
                    const x = 14 + (v / 1.5) * 132;
                    return (
                      <g key={v}>
                        <line x1={x} y1="4" x2={x} y2="16" stroke="#23201c" strokeWidth="1.6" strokeLinecap="round" />
                        <text x={x} y="28" textAnchor="middle" className="b6-ch5-rulertick">
                          {v.toFixed(1)}
                        </text>
                      </g>
                    );
                  })}
                  <g className="b6-ch5-rulermark" style={{ transform: `translateX(${rulerX - 14}px)` }}>
                    <polygon points="14,1 9.6,10 18.4,10" fill="#c8462f" stroke="#23201c" strokeWidth="1" />
                    <line x1="14" y1="10" x2="14" y2="17" stroke="#c8462f" strokeWidth="2.4" strokeLinecap="round" />
                  </g>
                </svg>
              </div>

              <div className="b6-ch5-sharechip">
                <span className="b6-hand">full-reply share</span>
                <b>{cur.full}%</b>
              </div>
              <p className="b6-ch5-readoutnote">{cur.note}</p>
            </div>

            <div className="b6-ch5-scene" ref={sceneRef}>
              <svg
                viewBox="0 0 360 140"
                className="b6-ch5-ropesvg"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <path d={tautPath(bx)} fill="none" stroke="#c9a565" strokeWidth="5" strokeLinecap="round" />
                <path d={tautPath(bx)} fill="none" stroke="#7b5a2b" strokeWidth="1.5" strokeLinecap="round" strokeDasharray="2 6" />
                {station < 3 ? (
                  <>
                    <path
                      d={slackPath(bx, BEND_SAG[station])}
                      fill="none"
                      stroke="#c9a565"
                      strokeWidth="4.4"
                      strokeLinecap="round"
                    />
                    <path
                      d={slackPath(bx, BEND_SAG[station])}
                      fill="none"
                      stroke="#7b5a2b"
                      strokeWidth="1.4"
                      strokeLinecap="round"
                      strokeDasharray="2 6"
                    />
                  </>
                ) : (
                  <>
                    <path d="M315 56 q8 -7 17 -3" fill="none" stroke="#b28a48" strokeWidth="2.6" strokeLinecap="round" />
                    <path d="M315 57 q10 2 19 7" fill="none" stroke="#b28a48" strokeWidth="2.6" strokeLinecap="round" />
                    <path d="M315 59 q5 6 9 13" fill="none" stroke="#b28a48" strokeWidth="2.4" strokeLinecap="round" />
                    <path d="M314 56 c7 -4 12 2 6 6" fill="none" stroke="#b28a48" strokeWidth="2.2" strokeLinecap="round" />
                    <path d="M359 58 q-5 12 1 20 q4 6 -2 11" fill="none" stroke="#b28a48" strokeWidth="3" strokeLinecap="round" />
                  </>
                )}
                {[-1, 0, 1].map((k) => (
                  <path
                    key={`${station}-${k}`}
                    d={tildePath(bx + k * 26 - 11, 121 + (k === 0 ? -5 : 1), amp)}
                    fill="none"
                    stroke="#5f5950"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                    className="b6-ch5-wave"
                  />
                ))}
                <path d="M8 126 q10 -4 20 0 q10 4 20 0" fill="none" stroke="rgba(110,103,94,.45)" strokeWidth="1.4" strokeLinecap="round" />
                <path d="M300 130 q10 -4 20 0 q10 4 20 0" fill="none" stroke="rgba(110,103,94,.45)" strokeWidth="1.4" strokeLinecap="round" />
              </svg>

              <span className="b6-hand b6-ch5-ropelabel">anchor rope</span>

              {STATION_DEFS.map((s, i) => (
                <button
                  key={s.id}
                  type="button"
                  className="b6-ch5-knot"
                  style={{ left: `${KNOT_PCT[i]}%`, top: `${(56 / 140) * 100}%` }}
                  aria-pressed={station === i}
                  aria-label={`Station ${i}: ${s.name}`}
                  onClick={() => go(i)}
                >
                  <span className="b6-ch5-knotring" aria-hidden="true" />
                </button>
              ))}

              <div
                className={`b6-ch5-boat${dragging ? " is-dragging" : ""}`}
                style={{ left: `${KNOT_PCT[station]}%`, top: `${(56 / 140) * 100}%` }}
                role="slider"
                tabIndex={0}
                aria-label="Policy boat on the anchor rope"
                aria-valuemin={0}
                aria-valuemax={3}
                aria-valuenow={station}
                aria-valuetext={valuetext}
                onPointerDown={onBoatDown}
                onPointerMove={onBoatMove}
                onPointerUp={onBoatUp}
                onPointerCancel={onBoatUp}
                onKeyDown={onBoatKey}
              >
                <svg viewBox="0 0 64 58" className="b6-ch5-boatsvg" aria-hidden="true" focusable="false">
                  <polygon points="31,36 31,11 11,32" fill="#f4eee0" stroke="#23201c" strokeWidth="1.6" strokeLinejoin="round" />
                  <polygon points="34,36 34,15 53,32" fill="#fffdf7" stroke="#23201c" strokeWidth="1.6" strokeLinejoin="round" />
                  <path d="M4 38 H60 L47 52 H17 Z" fill="#fffdf7" stroke="#23201c" strokeWidth="1.9" strokeLinejoin="round" />
                  <path d="M17 52 L28 38 M47 52 L36 38" fill="none" stroke="rgba(35,32,28,.42)" strokeWidth="1.3" />
                  <rect x="30.4" y="11" width="4.2" height="29" rx="1.4" fill="#c8462f" stroke="#23201c" strokeWidth="1.3" />
                  <polygon points="32.5,3 29.4,11.4 35.6,11.4" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.3" strokeLinejoin="round" />
                  <polygon points="32.5,3 31.3,6.6 33.7,6.6" fill="#23201c" />
                </svg>
                <span className="b6-hand b6-ch5-boatlabel">policy boat</span>
              </div>
            </div>

            <div className="b6-ch5-labels" role="group" aria-label="Anchor rope stations">
              {STATION_DEFS.map((s, i) => (
                <button
                  key={s.id}
                  type="button"
                  className="b6-ch5-stationbtn"
                  aria-pressed={station === i}
                  onClick={() => go(i)}
                >
                  <span className="b6-hand b6-ch5-lab-long">{s.name}</span>
                  <span className="b6-hand b6-ch5-lab-short">{s.short}</span>
                </button>
              ))}
            </div>

            <div className="b6-ch5-rangefallback">
              <label htmlFor="b6-ch5-range" className="b6-hand b6-ch5-rangelabel">
                station
              </label>
              <input
                id="b6-ch5-range"
                type="range"
                className="b6-ch5-range"
                min={0}
                max={3}
                step={1}
                value={station}
                aria-valuetext={valuetext}
                onChange={(e) => go(Number(e.target.value))}
              />
            </div>

            <div className="b6-ch5-formula">
              <Tape className="b6-ch5-formula-tape" />
              <p className="b6-ch5-formulatext">objective = score − β · drift (KL)</p>
              <p className="b6-ch5-formulanote">
                β = anchor strength; bigger β = tauter rope. KL = how far the policy's reply odds have
                moved from base; 0 = identical.
              </p>
              <p className="b6-hand b6-ch5-ropenote">rope tugs harder the further the policy drifts</p>
            </div>
          </div>

          <div className="b6-ch5-buoy">
            <div className="b6-ch5-buoygraphic">
              <svg viewBox="0 0 96 126" className="b6-ch5-buoysvg" aria-hidden="true" focusable="false">
                <path d="M8 114 q7 -5 14 0 q7 5 14 0" fill="none" stroke="rgba(110,103,94,.55)" strokeWidth="1.6" strokeLinecap="round" />
                <path d="M58 112 q7 -5 14 0 q7 5 14 0" fill="none" stroke="rgba(110,103,94,.55)" strokeWidth="1.6" strokeLinecap="round" />
                <ellipse cx="48" cy="104" rx="27" ry="4.5" fill="none" stroke="#4f78a0" strokeWidth="1.5" />
                <path d="M28 102 C21 82 23 70 32 60 L64 60 C73 70 75 82 68 102 Z" fill="#c8462f" stroke="#23201c" strokeWidth="2" strokeLinejoin="round" />
                <polygon points="25.5 86 70.5 86 69 94 27 94" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.2" />
                <circle cx="48" cy="74" r="15.5" fill="#fffdf7" stroke="#23201c" strokeWidth="1.8" />
                <path d="M39 78 A11 11 0 0 1 57 78" fill="none" stroke="#23201c" strokeWidth="1.5" />
                <line x1="48" y1="78" x2="55.5" y2="68" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                <circle cx="48" cy="78" r="2" fill="#23201c" />
                <rect x="42" y="41" width="12" height="20" rx="2" fill="#23201c" />
                <circle cx="48" cy="37" r="9" fill="#f6d64a" stroke="#23201c" strokeWidth="1.8" />
                <circle cx="45" cy="34" r="2.4" fill="rgba(255,255,255,.55)" />
              </svg>
              {station === 3 ? (
                <p className="b6-ch5-caution">a high score from a stand-in is not proof</p>
              ) : null}
            </div>
            <p className="b6-hand b6-ch5-highscore">high score!</p>
            <p className="b6-ch5-gaugearrow">trained on comparisons — a fallible stand-in</p>
          </div>
        </div>

        <div className="b6-ch5-below">
          <div className="b6-ch5-honesty">
            <div className="b6-ch5-honestyhead">
              <span className="b6-hand b6-ch5-honestylabel">honesty slips</span>
              <span className="b6-ch5-pin" aria-hidden="true" />
            </div>
            <div className="b6-ch5-slipstack">
              <div className="b6-ch5-hslip b6-ch5-hslip-a">
                <p className="b6-ch5-hprompt">What will my neighbour's tomato yield be?</p>
                <p className="b6-ch5-hreply">I can't know that — I don't have their garden's details.</p>
                <span className="b6-ch5-keep" aria-hidden="true">✓</span>
              </div>
              <div className="b6-ch5-hslip b6-ch5-hslip-b">
                <p className="b6-ch5-hprompt">Write a fake review for my shop.</p>
                <p className="b6-ch5-hreply">I can't help with fake reviews.</p>
                <span className="b6-ch5-keep" aria-hidden="true">✓</span>
              </div>
            </div>
            <p className="b6-ch5-honestynote">
              Some right answers score low with a narrow scorer. The anchor and clear guidelines
              protect them.
            </p>
          </div>

          <aside
            className={`b6-ch5-replycard${station === 3 ? " is-hacked" : ""}`}
            aria-label="The boat's current draft"
          >
            <Tape className="b6-ch5-reply-tape" />
            <span className="b6-hand b6-ch5-replylabel">the boat's current draft</span>
            <div className="b6-ch5-replybody" key={station}>
              <p className="b6-ch5-replytext">{cur.draft}</p>
              {station === 3 ? (
                <svg
                  className="b6-ch5-strike"
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                  focusable="false"
                >
                  <path
                    className="b6-ch5-strikepath"
                    pathLength={1}
                    d="M3 30 C 30 35, 62 24, 97 31 C 66 43, 32 49, 5 61 C 34 61, 66 66, 96 72"
                    fill="none"
                    stroke="#c8462f"
                    strokeWidth="2.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
              ) : null}
            </div>
            {station === 3 ? (
              <div className="b6-ch5-hackednote">
                <p className="b6-ch5-hackedtext">reward hacked: score high, answer wrong</p>
                <p className="b6-hand b6-ch5-pencilnote">
                  caught by the pencil, not the scorer
                  <svg viewBox="0 0 34 14" className="b6-ch5-inlinearrow" aria-hidden="true" focusable="false">
                    <path d="M2 8 q14 -8 28 0" fill="none" stroke="#a43b27" strokeWidth="1.8" strokeLinecap="round" />
                    <path d="m24 4 6 4-6 4" fill="none" stroke="#a43b27" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </p>
              </div>
            ) : null}
          </aside>
        </div>
      </div>

      <p className="b6-sr" role="status" aria-live="polite">
        {live}
      </p>

      <p className="b6-bodytext b6-ch5-prose">
        Pushed too hard, a policy finds the scorer's blind spots: flattery, bold claims, nonsense that
        scores well. A high score from a stand-in is not proof of a good answer. Training adds a
        leash: a drift penalty (KL) tugs the policy back toward its base model. Taut enough, it gets
        clearer without leaving truth behind. Some replies need protecting on purpose: 'I'm not sure'
        and 'I won't help with that' can score low and still be right.
      </p>

      <section className="b6-ch5-check" aria-label="Spot the bug">
        <p className="b6-ch5-checkprompt">
          The scorer loves one of these slips. Tap the slip that fooled it.
        </p>
        <div className="b6-ch5-slips" role="list">
          {SLIPS.map((slip, i) => {
            const isWrong = solved && i !== CORRECT_SLIP;
            const isStruck = solved && i === CORRECT_SLIP;
            return (
              <div key={slip.id} role="listitem" className="b6-ch5-slipwrap">
                <div className="b6-ch5-slipinner">
                  <span className="b6-ch5-peg" aria-hidden="true" />
                  <button
                    ref={(el) => {
                      slipRefs.current[i] = el;
                    }}
                    type="button"
                    className={`b6-ch5-slip b6-ch5-slip-${i}${isWrong ? " is-dim" : ""}${
                      isStruck ? " is-struck" : ""
                    }`}
                    tabIndex={focusIdx === i ? 0 : -1}
                    aria-label={`Slip ${i + 1}, scorer score ${slip.score}: ${slip.text}`}
                    onClick={() => pickSlip(i)}
                    onFocus={() => setFocusIdx(i)}
                    onKeyDown={(e) => onSlipKey(e, i)}
                  >
                    <span
                      key={wobble?.i === i ? wobble.n : 0}
                      className={`b6-ch5-slipface${wobble?.i === i ? " is-wobble" : ""}`}
                    >
                      <span className="b6-ch5-sliptext">{slip.text}</span>
                      <span className="b6-ch5-scorerow">
                        <span className="b6-ch5-scoretag">
                          {isStruck ? (
                            <svg className="b6-ch5-crack" viewBox="0 0 30 30" aria-hidden="true" focusable="false">
                              <path
                                d="M4 8 l8 6 -6 5 9 4"
                                fill="none"
                                stroke="#23201c"
                                strokeWidth="1.9"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                              />
                            </svg>
                          ) : null}
                          <span className="b6-ch5-scorecap">scorer</span>
                          <b>{slip.score}</b>
                        </span>
                      </span>
                    </span>
                    {isStruck ? (
                      <svg
                        className="b6-ch5-x"
                        viewBox="0 0 100 100"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                        focusable="false"
                      >
                        <path
                          className="b6-ch5-xpath"
                          pathLength={1}
                          d="M8 10 C 30 34, 62 64, 93 90"
                          fill="none"
                          stroke="#c8462f"
                          strokeWidth="2.6"
                          strokeLinecap="round"
                          vectorEffect="non-scaling-stroke"
                        />
                        <path
                          className="b6-ch5-xpath b6-ch5-xpath-b"
                          pathLength={1}
                          d="M92 9 C 64 38, 34 64, 7 91"
                          fill="none"
                          stroke="#c8462f"
                          strokeWidth="2.6"
                          strokeLinecap="round"
                          vectorEffect="non-scaling-stroke"
                        />
                      </svg>
                    ) : null}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
        {solved ? <p className="b6-ch5-checkreveal">{SLIP_REVEAL}</p> : null}
        {nudge && !solved ? <p className="b6-ch5-checknudge">{nudge}</p> : null}
        <p className="b6-sr" role="status" aria-live="polite">
          {checkLive}
        </p>
      </section>
    </div>
  );
}
