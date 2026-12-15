import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion, MintTick } from "./parts";
import { BATCH_LR, TRACE_1, TRACE_8, type BatchMode, type BatchRow } from "./batches";
import { fmtNum } from "./toy";
import "./book.css";

const V = {
  W: 440,
  H: 190,
  padL: 30,
  padR: 12,
  top: 6,
  baseY: 176,
  wMin: -2,
  wMax: 8,
  lossMax: 9,
};
const xw = (w: number) => V.padL + ((w - V.wMin) / (V.wMax - V.wMin)) * (V.W - V.padL - V.padR);
const yl = (loss: number) => V.baseY - (Math.min(loss, V.lossMax) / V.lossMax) * (V.baseY - V.top);
const pctX = (w: number) => `${(xw(w) / V.W) * 100}%`;
const pctY = (loss: number) => `${(yl(loss) / V.H) * 100}%`;

const CURVE = (() => {
  let d = "";
  for (let i = 0; i <= 100; i++) {
    const w = V.wMin + ((V.wMax - V.wMin) * i) / 100;
    const loss = 0.5 * (w - 4) ** 2;
    d += `${i === 0 ? "M" : "L"}${xw(w).toFixed(2)} ${yl(loss).toFixed(2)}`;
  }
  return d;
})();
const AREA = `${CURVE} L${xw(V.wMax).toFixed(2)} ${V.baseY} L${xw(V.wMin).toFixed(2)} ${V.baseY} Z`;

const W_TICKS = [0, 2, 4, 6, 8] as const;
const LOSS_TICKS = [0, 2, 4, 8] as const;

const fmt1 = (x: number) => {
  const abs = Math.abs(x).toFixed(1);
  if (Number(abs) === 0) return "0.0";
  return `${x < 0 ? "−" : "+"}${abs}`;
};

const rowOf = (mode: BatchMode, step: number): BatchRow => (mode === 1 ? TRACE_1 : TRACE_8)[step];

const liveForDeal = (mode: BatchMode, k: number) => {
  const row = rowOf(mode, k);
  if (mode === 1) {
    if (k === 8) return "Card 8 points uphill (+0.8). The bead steps back to w 2.81, loss 0.71.";
    return `Card ${k}: slope ${fmt1(row.nudge)}. Step to w ${row.w.toFixed(2)}, loss ${row.loss.toFixed(2)}.`;
  }
  return `Eight cards: average slope ${fmt1(row.nudge)}. Step to w ${row.w.toFixed(2)}, loss ${row.loss.toFixed(2)}.`;
};

const modeLive = (mode: BatchMode, w: number, loss: number) =>
  `${mode === 1 ? "One card" : "Eight cards"} per step, step size ${BATCH_LR.toFixed(2)}. w ${fmtNum(w, 2)}, loss ${loss.toFixed(2)}.`;

function SlopeArrow({
  slope,
  wide = false,
  color = "#6e675e",
}: {
  slope: number;
  wide?: boolean;
  color?: string;
}) {
  const uphill = slope > 0;
  const x1 = uphill ? 52 : 4;
  const x2 = uphill ? 8 : 48;
  const dir = uphill ? -1 : 1;
  return (
    <svg
      className={`b4-c5-cardarrow${wide ? " is-wide" : ""}`}
      viewBox="0 0 56 12"
      aria-hidden="true"
      focusable="false"
    >
      <line x1={x1} y1="6" x2={x2} y2="6" stroke={color} strokeWidth="1.6" strokeLinecap="round" />
      <path
        d={`M${x2 - dir * 7} ${6 - 4} L${x2} 6 L${x2 - dir * 7} ${6 + 4}`}
        fill="none"
        stroke={color}
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d={`M${x2 - dir * 5} ${6 - 7} l${-dir * 3} 2.2 M${x2 - dir * 9} ${6 - 6} l${-dir * 3} 2.4`}
        fill="none"
        stroke={color}
        strokeWidth="1"
        strokeLinecap="round"
        opacity="0.75"
      />
    </svg>
  );
}

const CARD_ROTS = [-5, 3.5, -2.5, 4.5, -4, 2.5, -3, 5];

interface Claim {
  id: number;
  text: string;
  answer: "TRUE" | "NOPE";
  reveal: string;
  nudge: string;
}

const CLAIMS: Claim[] = [
  {
    id: 1,
    text: "Dealing 8 cards gives a steadier slope than 1 card.",
    answer: "TRUE",
    reveal: "Their errors partly cancel, so the average sits closer to the true slope.",
    nudge: "Look at the two trails: the blue batch path is the smooth one.",
  },
  {
    id: 2,
    text: "Dealing 8 cards is always exactly right.",
    answer: "NOPE",
    reveal: "Closer, not perfect. In real batches the average still wobbles a little — just less.",
    nudge: "Our toy deck cancels exactly, but real batches only average out roughly.",
  },
  {
    id: 3,
    text: "One noisy card still points downhill on average.",
    answer: "TRUE",
    reveal:
      "In expectation, yes. Single-card steps work, just noisier — and one card can still mislead on any given step.",
    nudge: "Remember the uphill step: noisy, not useless. A single card's error averages to zero over many draws.",
  },
];

export default function Ch5() {
  const reduced = usePrefersReducedMotion();
  const [mode, setMode] = useState<BatchMode>(1);
  const modeRef = useRef<BatchMode>(1);
  const [step1, setStep1] = useState(0);
  const [step8, setStep8] = useState(0);
  const step1Ref = useRef(0);
  const step8Ref = useRef(0);
  const [playing, setPlaying] = useState(false);
  const playingRef = useRef(false);
  const [hopTick, setHopTick] = useState(0);
  const [hopping, setHopping] = useState(false);
  const [live, setLive] = useState("One card per step, step size 0.15. w 0.00, loss 8.00.");

  const walkTimer = useRef<number | null>(null);
  const hopTimer = useRef<number | null>(null);

  const [solved, setSolved] = useState<[boolean, boolean, boolean]>([false, false, false]);
  const [nudges, setNudges] = useState<[string | null, string | null, string | null]>([null, null, null]);
  const [lifted, setLifted] = useState<string | null>(null);
  const liftTimer = useRef<number | null>(null);

  const clearWalk = () => {
    if (walkTimer.current !== null) {
      window.clearTimeout(walkTimer.current);
      walkTimer.current = null;
    }
    playingRef.current = false;
    setPlaying(false);
  };

  const clearHop = () => {
    if (hopTimer.current !== null) {
      window.clearTimeout(hopTimer.current);
      hopTimer.current = null;
    }
    setHopping(false);
  };

  useEffect(
    () => () => {
      if (walkTimer.current !== null) window.clearTimeout(walkTimer.current);
      if (hopTimer.current !== null) window.clearTimeout(hopTimer.current);
      if (liftTimer.current !== null) window.clearTimeout(liftTimer.current);
    },
    []
  );

  const setStepBoth = (m: BatchMode, n: number) => {
    if (m === 1) {
      step1Ref.current = n;
      setStep1(n);
    } else {
      step8Ref.current = n;
      setStep8(n);
    }
  };

  const applyDeal = (m: BatchMode, k: number) => {
    setStepBoth(m, k);
    setLive(liveForDeal(m, k));
    if (!reduced) {
      setHopTick((t) => t + 1);
      setHopping(true);
      if (hopTimer.current !== null) window.clearTimeout(hopTimer.current);
      hopTimer.current = window.setTimeout(() => {
        hopTimer.current = null;
        if (!playingRef.current) setHopping(false);
      }, 200);
    }
  };

  const chooseMode = (next: BatchMode) => {
    if (next === mode) return;
    clearWalk();
    clearHop();
    modeRef.current = next;
    setMode(next);
    const st = next === 1 ? step1Ref.current : step8Ref.current;
    const r = rowOf(next, st);
    setLive(modeLive(next, r.w, r.loss));
  };

  const onModeKey = (e: ReactKeyboardEvent<HTMLButtonElement>, cur: BatchMode) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
    e.preventDefault();
    const next: BatchMode = cur === 1 ? 8 : 1;
    chooseMode(next);
    const group = e.currentTarget.parentElement;
    group?.querySelectorAll<HTMLButtonElement>('[role="radio"]')[next === 1 ? 0 : 1]?.focus();
  };

  const dealStep = () => {
    clearWalk();
    clearHop();
    const m = modeRef.current;
    const cur = m === 1 ? step1Ref.current : step8Ref.current;
    if (cur >= 8) return;
    applyDeal(m, cur + 1);
  };

  const walkEight = () => {
    const m = modeRef.current;
    const cur = m === 1 ? step1Ref.current : step8Ref.current;
    if (cur >= 8 || playingRef.current) return;
    if (reduced) {
      setStepBoth(m, 8);
      setLive(liveForDeal(m, 8));
      return;
    }
    clearWalk();
    clearHop();
    playingRef.current = true;
    setPlaying(true);
    const tick = () => {
      const now = m === 1 ? step1Ref.current : step8Ref.current;
      if (now >= 8) {
        clearWalk();
        return;
      }
      applyDeal(m, now + 1);
      if (now + 1 >= 8) {
        clearWalk();
        setHopping(false);
        return;
      }
      walkTimer.current = window.setTimeout(tick, 260);
    };
    tick();
  };

  const resetAll = () => {
    if (step1Ref.current === 0 && step8Ref.current === 0) return;
    clearWalk();
    clearHop();
    setStepBoth(1, 0);
    setStepBoth(8, 0);
    const m = modeRef.current;
    const r = rowOf(m, 0);
    setLive(modeLive(m, r.w, r.loss));
  };

  const pressStamp = (claim: Claim, stamp: "TRUE" | "NOPE") => {
    if (solved[claim.id - 1]) return;
    const idx = claim.id - 1;
    if (stamp === claim.answer) {
      const nextSolved: [boolean, boolean, boolean] = [...solved] as [boolean, boolean, boolean];
      nextSolved[idx] = true;
      setSolved(nextSolved);
      const nextNudges: [string | null, string | null, string | null] = [...nudges] as [
        string | null,
        string | null,
        string | null,
      ];
      nextNudges[idx] = null;
      setNudges(nextNudges);
      setLive(claim.reveal);
      return;
    }
    const nextNudges: [string | null, string | null, string | null] = [...nudges] as [
      string | null,
      string | null,
      string | null,
    ];
    nextNudges[idx] = claim.nudge;
    setNudges(nextNudges);
    setLive(claim.nudge);
    setLifted(`${claim.id}-${stamp}`);
    if (liftTimer.current !== null) window.clearTimeout(liftTimer.current);
    liftTimer.current = window.setTimeout(() => {
      liftTimer.current = null;
      setLifted(null);
    }, reduced ? 0 : 340);
  };

  /* ---- active mode derived state ---- */
  const activeRows = mode === 1 ? TRACE_1 : TRACE_8;
  const step = mode === 1 ? step1 : step8;
  const row = activeRows[step];
  const w = step1 > 0 ? TRACE_1[step1].w : 0;
  const w8 = step8 > 0 ? TRACE_8[step8].w : 0;
  const activeW = mode === 1 ? w : w8;
  const activeLoss = row.loss;
  const dealtRow = step > 0 ? activeRows[step] : null;
  const trueSlope = step > 0 ? activeRows[step - 1].w - 4 : -4;
  const nudgeOrAvg = dealtRow ? dealtRow.nudge : null;
  const cardSlopes = dealtRow ? dealtRow.cardSlopes : [];

  const trailFor = (m: BatchMode, n: number) => {
    if (n <= 0) return null;
    const rows = m === 1 ? TRACE_1 : TRACE_8;
    const pts: Array<{ x: number; y: number; w: number; loss: number }> = [
      { x: xw(0), y: yl(8), w: 0, loss: 8 },
    ];
    for (let i = 1; i <= n; i++) {
      pts.push({ x: xw(rows[i].w), y: yl(rows[i].loss), w: rows[i].w, loss: rows[i].loss });
    }
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
    return { d, pts: pts.slice(1) };
  };
  const trail1 = trailFor(1, step1);
  const trail8 = trailFor(8, step8);

  let caption = "";
  if (mode === 1 && step1 === 8) {
    caption = "One card is a noisy messenger: big hops, stalls, and one shove backward.";
  } else if (mode === 8 && step8 > 0) {
    caption =
      "Eight errors cancel: −2.6 + 2.9 − 1.4 + 2.2 − 2.8 + 0.9 − 1.1 + 1.9 = 0.0. The average is the true slope in this toy.";
  }

  const modeState = mode === 1 ? { step: step1, w, loss: TRACE_1[step1].loss } : { step: step8, w: w8, loss: TRACE_8[step8].loss };

  return (
    <div className={`b4-root b4-ch5${hopping ? " is-hopping" : ""}`}>
      <div className="b4-c5-stage">
        <p className="b4-c5-handline b4-hand">Deal a card. Watch the nudge.</p>

        <div className="b4-c5-left">
          <div className="b4-c5-deck" aria-hidden="true">
            <div className="b4-c5-deckcards">
              <span className="b4-c5-deckcard is-c1" />
              <span className="b4-c5-deckcard is-c2" />
              <span className="b4-c5-deckcard is-c3" />
              <span className="b4-c5-deckcard is-c4" />
            </div>
            <span className="b4-c5-deckband" />
            <span className="b4-c5-decklabel b4-hand">deck</span>
          </div>

          <div className="b4-c5-switch" role="radiogroup" aria-label="Cards per step">
            <button
              type="button"
              role="radio"
              aria-checked={mode === 1}
              tabIndex={mode === 1 ? 0 : -1}
              className={`b4-c5-shute b4-hand${mode === 1 ? " is-active" : ""}`}
              onClick={() => chooseMode(1)}
              onKeyDown={(e) => onModeKey(e, 1)}
            >
              1 card
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={mode === 8}
              tabIndex={mode === 8 ? 0 : -1}
              className={`b4-c5-shute b4-hand${mode === 8 ? " is-active" : ""}`}
              onClick={() => chooseMode(8)}
              onKeyDown={(e) => onModeKey(e, 8)}
            >
              8 cards
            </button>
          </div>

          <div className="b4-c5-actions">
            <button
              type="button"
              className="b4-c5-btn b4-c5-btn-primary"
              disabled={step >= 8}
              onClick={dealStep}
            >
              Deal &amp; step
            </button>
            <button
              type="button"
              className="b4-c5-btn"
              disabled={step >= 8 || playing}
              aria-busy={playing}
              onClick={walkEight}
            >
              Walk 8
            </button>
            <button
              type="button"
              className="b4-c5-btn"
              disabled={step1 === 0 && step8 === 0}
              onClick={resetAll}
            >
              Reset
            </button>
          </div>
        </div>

        <div className="b4-c5-right">
          <div className="b4-c5-ledgewrap">
            <div className="b4-c5-ledge">
              <span className="b4-c5-clip is-left" aria-hidden="true" />
              <span className="b4-c5-clip is-right" aria-hidden="true" />

              {mode === 1 && step1 === 0 ? <span className="b4-c5-ledgeempty" aria-hidden="true" /> : null}

              {mode === 1 && step1 > 0 ? (
                <div className="b4-c5-single" key={`m1-${step1}`}>
                  <div className="b4-c5-card is-wide" style={{ "--rot": "-1.2deg" } as CSSProperties}>
                    <span className="b4-c5-cardnum b4-hand">{fmt1(cardSlopes[0] ?? 0)}</span>
                    <SlopeArrow slope={cardSlopes[0] ?? 0} wide />
                  </div>
                  <span className="b4-c5-cardslope b4-hand">card slope {fmt1(cardSlopes[0] ?? 0)}</span>
                </div>
              ) : null}

              {mode === 8 && step8 > 0 ? (
                <>
                  <div className="b4-c5-fan" key={`m8-${step8}`}>
                    {cardSlopes.map((s, i) => (
                      <div
                        key={i}
                        className="b4-c5-card"
                        style={
                          {
                            "--rot": `${CARD_ROTS[i]}deg`,
                            "--delay": `${i * 40}ms`,
                            "--i": i,
                          } as CSSProperties
                        }
                      >
                        <span className="b4-c5-cardnum b4-hand">{fmt1(s)}</span>
                        <SlopeArrow slope={s} />
                      </div>
                    ))}
                  </div>
                  <div className="b4-c5-avgarrow">
                    <span className="b4-c5-rule" aria-hidden="true" />
                    <SlopeArrow slope={dealtRow?.nudge ?? -4} wide color="#2f5d8c" />
                    <span className="b4-c5-avgval b4-hand">{fmt1(dealtRow?.nudge ?? -4)}</span>
                  </div>
                </>
              ) : null}
            </div>

            <p className="b4-c5-caption">{caption}</p>
            <p className="b4-c5-footnote b4-hand">
              toy deck: these eight errors sum to zero; real batches cancel only roughly
            </p>
          </div>

          <div className="b4-c5-valleywrap">
            <div className="b4-c5-valley">
              <svg
                className="b4-c5-svg"
                viewBox={`0 0 ${V.W} ${V.H}`}
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <defs>
                  <linearGradient id="b4c5-wash" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0" stopColor="#B4842C" stopOpacity="0.36" />
                    <stop offset="0.7" stopColor="#D9B15E" stopOpacity="0.2" />
                    <stop offset="1" stopColor="#D9B15E" stopOpacity="0.09" />
                  </linearGradient>
                  <pattern id="b4c5-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(-38)">
                    <line x1="0" y1="0" x2="0" y2="9" stroke="#B4842C" strokeWidth="1.05" opacity="0.5" />
                  </pattern>
                  <pattern
                    id="b4c5-hatch-heavy"
                    width="6"
                    height="6"
                    patternUnits="userSpaceOnUse"
                    patternTransform="rotate(-38)"
                  >
                    <line x1="0" y1="0" x2="0" y2="6" stroke="#8d6520" strokeWidth="1.25" opacity="0.58" />
                  </pattern>
                  <linearGradient id="b4c5-fade" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0" stopColor="#FBF7EE" stopOpacity="0" />
                    <stop offset="0.45" stopColor="#FBF7EE" stopOpacity="0.14" />
                    <stop offset="1" stopColor="#FBF7EE" stopOpacity="0.94" />
                  </linearGradient>
                  <clipPath id="b4c5-areaclip">
                    <path d={AREA} />
                  </clipPath>
                  <clipPath id="b4c5-plotclip">
                    <rect x="0" y="6" width="440" height="170" />
                  </clipPath>
                  <clipPath id="b4c5-topclip">
                    <rect x="0" y="6" width="440" height="88" />
                  </clipPath>
                </defs>

                <g clipPath="url(#b4c5-plotclip)">
                  <path d={AREA} fill="url(#b4c5-wash)" />
                  <g clipPath="url(#b4c5-areaclip)">
                    <rect x="0" y="6" width="440" height="170" fill="url(#b4c5-hatch)" opacity="0.7" />
                    <g clipPath="url(#b4c5-topclip)">
                      <rect x="0" y="6" width="440" height="170" fill="url(#b4c5-hatch-heavy)" opacity="0.78" />
                    </g>
                    <rect x="0" y="6" width="440" height="170" fill="url(#b4c5-fade)" />
                  </g>
                  <path d={CURVE} fill="none" stroke="#8d6520" strokeWidth="2.6" strokeLinecap="round" />
                </g>

                <path
                  d={`M26 178 L26 12 M26 12 l-4 8 M26 12 l4 8`}
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
                <path
                  d={`M28 178 L${V.W - 6} 178 M${V.W - 6} 178 l-9 -4 M${V.W - 6} 178 l-9 4`}
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
                <line x1={xw(4)} y1={V.baseY - 6} x2={xw(4)} y2={V.baseY + 4} stroke="#6e675e" strokeWidth="1.8" />

                {/* mode 8 trail — pen blue solid */}
                {trail8 ? (
                  <g>
                    <path
                      d={trail8.d}
                      fill="none"
                      stroke="#2f5d8c"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    {trail8.pts.map((p, i) => (
                      <circle key={i} cx={p.x} cy={p.y} r="3.3" fill="#2f5d8c" stroke="#fbf7ee" strokeWidth="1.2" />
                    ))}
                  </g>
                ) : null}

                {/* mode 1 trail — marker red dashed */}
                {trail1 ? (
                  <g>
                    <path
                      d={trail1.d}
                      fill="none"
                      stroke="#c8462f"
                      strokeWidth="2.1"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeDasharray="6 4"
                    />
                    {trail1.pts.map((p, i) => (
                      <circle key={i} cx={p.x} cy={p.y} r="3.2" fill="#23201c" stroke="#fbf7ee" strokeWidth="1.2" />
                    ))}
                  </g>
                ) : null}

                {/* starting ring */}
                <circle cx={xw(0)} cy={yl(8)} r="12" fill="none" stroke="#6e675e" strokeWidth="1.5" strokeDasharray="1.5 3.4" />
              </svg>

              <span className="b4-c5-ylabel b4-hand" aria-hidden="true">
                loss
              </span>
              <span className="b4-c5-xlabel b4-hand" aria-hidden="true">
                dial w →
              </span>
              {W_TICKS.map((t) => (
                <span key={t} className="b4-c5-xtick b4-hand" style={{ left: pctX(t) }} aria-hidden="true">
                  {t}
                </span>
              ))}
              {LOSS_TICKS.map((l) => (
                <span key={l} className="b4-c5-ytick b4-hand" style={{ top: pctY(l) }} aria-hidden="true">
                  {l}
                </span>
              ))}

              <div className="b4-c5-legend b4-hand" aria-hidden="true">
                <span className="b4-c5-legrow is-red">
                  <span className="b4-c5-legline" />
                  red dashed = 1 card
                </span>
                <span className="b4-c5-legrow is-blue">
                  <span className="b4-c5-legline" />
                  blue solid = 8 cards
                </span>
              </div>

              {step1 >= 8 ? (
                <span
                  className="b4-c5-uphill"
                  style={{ left: pctX(TRACE_1[8].w), top: pctY(TRACE_1[8].loss) }}
                  aria-hidden="true"
                >
                  <span className="b4-c5-flagpole" />
                  <span className="b4-c5-flagcloth b4-hand">uphill!</span>
                </span>
              ) : null}

              <span
                className="b4-c5-bead"
                style={{ left: pctX(activeW), top: pctY(activeLoss) }}
                aria-hidden="true"
              >
                <span className="b4-c5-beadarc" key={hopTick}>
                  <span className="b4-bead">
                    <span className="b4-bead-face" />
                  </span>
                </span>
              </span>
            </div>

            <div className="b4-c5-readout">
              <span className="b4-c5-ro">
                <span className="b4-c5-rolabel">true slope</span>{" "}
                <span className="b4-c5-roval b4-hand">{fmt1(trueSlope)}</span>
              </span>
              <span className="b4-c5-ro">
                <span className="b4-c5-rolabel">{mode === 1 ? "nudge used" : "average"}</span>{" "}
                <span className="b4-c5-roval b4-hand">{nudgeOrAvg === null ? "—" : fmt1(nudgeOrAvg)}</span>
              </span>
              <span className="b4-c5-ro">
                <span className="b4-c5-rolabel">w</span>{" "}
                <span className="b4-c5-roval b4-hand">{fmtNum(modeState.w, 2)}</span>
                <span className="b4-c5-rodot" aria-hidden="true">
                  ·
                </span>
                <span className="b4-c5-rolabel">loss</span>{" "}
                <span className="b4-c5-roval b4-hand">{modeState.loss.toFixed(2)}</span>
              </span>
              <span className="b4-c5-ro">
                <span className="b4-c5-rolabel">step</span>{" "}
                <span className="b4-c5-roval b4-hand">{modeState.step} / 8</span>
                <span className="b4-c5-rodot" aria-hidden="true">
                  ·
                </span>
                <span className="b4-c5-rolabel">step size</span>{" "}
                <span className="b4-c5-roval b4-hand">{BATCH_LR.toFixed(2)}</span>
              </span>
            </div>
          </div>
        </div>
      </div>

      <section className="b4-c5-check" aria-label="Check yourself">
        <p className="b4-c5-checkprompt b4-hand">Stamp each claim true or nope.</p>
        <div className="b4-c5-claims">
          {CLAIMS.map((claim, idx) => {
            const isSolved = solved[idx];
            const isTrueSolved = isSolved && claim.answer === "TRUE";
            const isNopeSolved = isSolved && claim.answer === "NOPE";
            return (
              <div className={`b4-c5-claim${isSolved ? " is-solved" : ""}`} key={claim.id}>
                <div className="b4-c5-claimtop">
                  <span className="b4-c5-claimnum b4-hand" aria-hidden="true">
                    {claim.id}
                  </span>
                  <p className="b4-c5-claimtext">{claim.text}</p>
                  {isSolved ? <MintTick className="b4-c5-claimtick" /> : null}
                </div>
                <div className="b4-c5-stamprow">
                  <button
                    type="button"
                    className={`b4-c5-stampbtn is-true b4-hand${isTrueSolved ? " is-inked" : ""}${
                      lifted === `${claim.id}-TRUE` ? " is-lifted" : ""
                    }`}
                    aria-disabled={isSolved}
                    aria-pressed={isTrueSolved}
                    onClick={() => pressStamp(claim, "TRUE")}
                  >
                    TRUE
                  </button>
                  <button
                    type="button"
                    className={`b4-c5-stampbtn is-nope b4-hand${isNopeSolved ? " is-inked" : ""}${
                      lifted === `${claim.id}-NOPE` ? " is-lifted" : ""
                    }`}
                    aria-disabled={isSolved}
                    aria-pressed={isNopeSolved}
                    onClick={() => pressStamp(claim, "NOPE")}
                  >
                    NOPE
                  </button>
                </div>
                {isSolved ? (
                  <p className="b4-c5-claimreveal">{claim.reveal}</p>
                ) : nudges[idx] ? (
                  <p className="b4-c5-claimnudge">{nudges[idx]}</p>
                ) : null}
              </div>
            );
          })}
        </div>
      </section>

      <div className="b4-prose b4-c5-prose">
        <p>
          Each example is its own index card with its own opinion about the slope — the true slope plus a little error.
          One card can point too hard, barely at all, or even uphill.
        </p>
        <p>
          A batch deals several cards at once and averages their slopes. Errors mostly cancel. The nudge still wobbles,
          but it wobbles around downhill.
        </p>
        <Bridge>Averaging steadies the nudge. The next page adds ballast and a ruler to steady the walk.</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
