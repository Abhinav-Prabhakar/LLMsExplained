import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion, RoundStamp } from "./parts";
import { W_TRAINED, W_UNTRAINED, fmtNum } from "./toy";
import { N_LOOPS, TRAJECTORY } from "./trajectory";
import "./book.css";

const GAINS_NOTE = "Gains shrink as the slope does: the first loop dropped 0.68, the last 0.02.";
const INITIAL_LIVE = "Loop 0 of 6. Guess: moon 67%, mat 33%. Loss 1.10.";
const COMPLETE_LIVE = "Card complete. Guess, measure, adjust — repeat.";

/* ---------------- ring geometry (canvas 250 × 230) ---------------- */

const RING = { W: 250, H: 230, cx: 116, cy: 108, r: 60 };
const TICKS = [-105, -60, -15, 30, 120, 165].map((deg) => {
  const a = (deg * Math.PI) / 180;
  return {
    x: RING.cx + 82 * Math.cos(a),
    y: RING.cy + 82 * Math.sin(a),
  };
});

function hillPoint(t: number) {
  const x0 = 82;
  const y0 = 134;
  const cx = 116;
  const cy = 112;
  const x1 = 150;
  const y1 = 134;
  const u = 1 - t;
  return {
    x: u * u * x0 + 2 * u * t * cx + t * t * x1,
    y: u * u * y0 + 2 * u * t * cy + t * t * y1,
  };
}

/* ---------------- loop variables ---------------- */

const ANSWER = ["guess", "measure", "adjust"] as const;
const BANK_WORDS = ["guess", "measure", "adjust", "delete", "freeze"] as const;
const HINT_MEASURE_FIRST = "Before you can measure the miss, the model has to make a guess.";
const HINT_ADJUST_EARLY = "You can't nudge without first measuring how wrong the guess was.";
const HINT_DECOY = "Nothing in the loop deletes or freezes — the dial only shifts a little.";
const HINT_GENERIC = "Guess first, measure second, adjust third.";
const DECOY_NOTE = "No blank needs that word.";

function hintFor(slots: Array<string | null>) {
  if (slots.includes("delete") || slots.includes("freeze")) return HINT_DECOY;
  if (slots[0] === "measure") return HINT_MEASURE_FIRST;
  const mi = slots.indexOf("measure");
  const ai = slots.indexOf("adjust");
  if (mi !== -1 && ai !== -1 && ai < mi) return HINT_ADJUST_EARLY;
  return HINT_GENERIC;
}

function loopAnnouncement(k: number) {
  const r = TRAJECTORY[k];
  const prev = TRAJECTORY[k - 1];
  const base = `Loop ${k}. Guess: mat ${r.pctMat}% (up from ${prev.pctMat}%). Loss ${r.lossText}. Slope ${fmtNum(
    r.slope,
    2
  )}. Adjust: w ${r.wText}.`;
  return k >= N_LOOPS ? `${base} ${GAINS_NOTE}` : base;
}

function GuessIcon() {
  return (
    <svg viewBox="0 0 22 18" aria-hidden="true" focusable="false">
      <rect x="1.5" y="3" width="8.5" height="12" rx="1.5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.4" />
      <path d="M3.5 6.5 H8 M3.5 9 H8 M3.5 11.5 H6.5" stroke="#6E675E" strokeWidth="1.1" strokeLinecap="round" />
      <rect x="12" y="2" width="8.5" height="12" rx="1.5" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" />
      <path d="M14 5.5 H18.5 M14 8 H18.5 M14 10.5 H17" stroke="#23201C" strokeWidth="1.1" strokeLinecap="round" />
    </svg>
  );
}

function MeasureIcon() {
  return (
    <svg viewBox="0 0 22 18" aria-hidden="true" focusable="false">
      <rect x="7" y="1.5" width="11" height="4.6" rx="1" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.2" />
      <rect x="4" y="6.6" width="12" height="4.6" rx="1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.2" />
      <rect x="3" y="12.2" width="11" height="4.4" rx="1" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.2" />
      <path d="M5.5 14.4 H9" stroke="#B4842C" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  );
}

function AdjustIcon() {
  return (
    <svg viewBox="0 0 22 18" aria-hidden="true" focusable="false">
      <path d="M3 4 C8 4.5 12 7 16.5 12.5" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" />
      <path d="M11.5 12.8 L17 13.2 L15.2 8.1" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="14.5" cy="5.5" r="2.2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.1" />
    </svg>
  );
}

export default function Ch7() {
  const reduced = usePrefersReducedMotion();

  /* ---------------- training-loop playback ---------------- */

  const [step, setStep] = useState(0);
  const stepRef = useRef(0);
  const [playing, setPlaying] = useState(false);
  const playingRef = useRef(false);
  const [phase, setPhase] = useState<"guess" | "measure" | "adjust" | null>(null);
  const [orbitMs, setOrbitMs] = useState(700);
  const [live, setLive] = useState(INITIAL_LIVE);
  const timers = useRef<number[]>([]);

  const clearLoopTimers = () => {
    timers.current.forEach((id) => window.clearTimeout(id));
    timers.current = [];
  };

  const commitStep = (target: number) => {
    stepRef.current = target;
    setStep(target);
    setLive(loopAnnouncement(target));
  };

  const playLoop = (target: number, chain: boolean) => {
    if (!playingRef.current) return;
    const g = chain ? 94 : 200;
    const m = chain ? 187 : 420;
    const total = chain ? 280 : 700;
    setPhase("guess");
    timers.current.push(
      window.setTimeout(() => {
        if (playingRef.current) setPhase("measure");
      }, g)
    );
    timers.current.push(
      window.setTimeout(() => {
        if (!playingRef.current) return;
        setPhase("adjust");
        commitStep(target);
      }, m)
    );
    timers.current.push(
      window.setTimeout(() => {
        if (!playingRef.current) return;
        if (chain && target < N_LOOPS) {
          playLoop(target + 1, true);
        } else {
          setPhase(null);
          playingRef.current = false;
          setPlaying(false);
          timers.current = [];
        }
      }, total)
    );
  };

  const runOne = () => {
    if (playingRef.current || stepRef.current >= N_LOOPS) return;
    if (reduced) {
      commitStep(stepRef.current + 1);
      return;
    }
    clearLoopTimers();
    playingRef.current = true;
    setPlaying(true);
    setOrbitMs(700);
    playLoop(stepRef.current + 1, false);
  };

  const runToSix = () => {
    if (playingRef.current || stepRef.current >= N_LOOPS) return;
    if (reduced) {
      commitStep(N_LOOPS);
      return;
    }
    clearLoopTimers();
    playingRef.current = true;
    setPlaying(true);
    setOrbitMs(280);
    playLoop(stepRef.current + 1, true);
  };

  const resetLoop = () => {
    if (!playingRef.current && stepRef.current === 0) return;
    playingRef.current = false;
    clearLoopTimers();
    setPlaying(false);
    setPhase(null);
    stepRef.current = 0;
    setStep(0);
    setLive(INITIAL_LIVE);
  };

  /* ---------------- keep-card check ---------------- */

  const [slots, setSlots] = useState<Array<string | null>>([null, null, null]);
  const [picked, setPicked] = useState<string | null>(null);
  const [hint, setHint] = useState<string | null>(null);
  const [decoyNote, setDecoyNote] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [locked, setLocked] = useState(false);
  const [wiggling, setWiggling] = useState<string[]>([]);

  const blankRefs = useRef<Array<HTMLButtonElement | null>>([null, null, null]);
  const checkTimer = useRef<number | null>(null);
  const returnTimer = useRef<number | null>(null);
  const wiggleTimer = useRef<number | null>(null);

  const clearCardTimers = () => {
    if (checkTimer.current !== null) {
      window.clearTimeout(checkTimer.current);
      checkTimer.current = null;
    }
    if (returnTimer.current !== null) {
      window.clearTimeout(returnTimer.current);
      returnTimer.current = null;
    }
    if (wiggleTimer.current !== null) {
      window.clearTimeout(wiggleTimer.current);
      wiggleTimer.current = null;
    }
  };

  useEffect(
    () => () => {
      clearLoopTimers();
      clearCardTimers();
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  const scheduleCheck = (candidate: Array<string | null>) => {
    if (checkTimer.current !== null) window.clearTimeout(checkTimer.current);
    setLocked(true);
    checkTimer.current = window.setTimeout(() => {
      checkTimer.current = null;
      const isRight = candidate.every((w, i) => w === ANSWER[i]);
      if (isRight) {
        setSolved(true);
        setLocked(false);
        setPicked(null);
        setHint(null);
        setDecoyNote(null);
        setLive(COMPLETE_LIVE);
        return;
      }
      const returnWrong = () => {
        returnTimer.current = null;
        const cleared = [...candidate];
        const moved: string[] = [];
        for (let i = 0; i < 3; i++) {
          if (cleared[i] !== null && cleared[i] !== ANSWER[i]) {
            moved.push(cleared[i] as string);
            cleared[i] = null;
          }
        }
        const msg = hintFor(candidate);
        setSlots(cleared);
        setHint(msg);
        setDecoyNote(null);
        setLive(msg);
        setLocked(false);
        if (!reduced && moved.length > 0) {
          setWiggling(moved);
          wiggleTimer.current = window.setTimeout(() => {
            wiggleTimer.current = null;
            setWiggling([]);
          }, 420);
        }
      };
      if (reduced) {
        returnWrong();
      } else {
        returnTimer.current = window.setTimeout(returnWrong, 400);
      }
    }, 350);
  };

  const pickSlip = (word: string) => {
    if (solved) return;
    if ((word === "delete" || word === "freeze") && slots.every((s) => s !== null)) {
      setDecoyNote(DECOY_NOTE);
      return;
    }
    if (locked) return;
    setDecoyNote(null);
    setHint(null);
    setPicked((prev) => (prev === word ? null : word));
  };

  const placeInSlot = (idx: number) => {
    if (solved || locked) return;
    if (!picked) {
      if (slots[idx]) {
        const next = [...slots];
        next[idx] = null;
        setSlots(next);
        setHint(null);
        setDecoyNote(null);
      }
      return;
    }
    if (slots[idx] === picked) {
      setPicked(null);
      return;
    }
    const next = [...slots];
    next[idx] = picked;
    setSlots(next);
    setPicked(null);
    setHint(null);
    setDecoyNote(null);
    if (next.every((s) => s !== null)) scheduleCheck(next);
  };

  const onBlankKey = (e: ReactKeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      if (idx < 2) blankRefs.current[idx + 1]?.focus();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (idx > 0) blankRefs.current[idx - 1]?.focus();
    }
  };

  const resetCard = () => {
    clearCardTimers();
    setSlots([null, null, null]);
    setPicked(null);
    setHint(null);
    setDecoyNote(null);
    setSolved(false);
    setLocked(false);
    setWiggling([]);
  };

  /* ---------------- derived render values ---------------- */

  const row = TRAJECTORY[step];
  const moonLeads = row.pctMat <= 50;
  const blankWord = moonLeads ? "moon" : "mat";
  const phaseClass = phase ? ` is-phase-${phase}` : "";

  const progress = Math.max(
    0,
    Math.min(1, (row.w - W_UNTRAINED) / (W_TRAINED - W_UNTRAINED))
  );
  const beadPt = hillPoint(progress);

  const orbitStyle = { "--orbit-dur": `${orbitMs}ms` } as CSSProperties;

  return (
    <div className="b4-root b4-ch7">
      <div className={`b4-c7-stage${playing ? " is-playing" : ""}`}>
        <div className="b4-c7-guess" role="group" aria-label="Next-word guess">
          <p className="b4-c7-sentence">
            the cat sat on the{" "}
            <span
              key={blankWord}
              className={`b4-c7-blankword${moonLeads ? " is-moon" : " is-mat"}${
                step === 1 && !moonLeads ? " is-flip" : ""
              }`}
            >
              {blankWord}
            </span>
            .
          </p>
          <div className="b4-c7-tabs">
            <span
              className={`b4-c7-tab is-mat${row.pctMat > 50 ? " is-lead" : ""}`}
              style={{ width: `${row.pctMat}%` }}
            >
              <span className="b4-c7-tabtop b4-hand">
                <span>mat {row.pctMat}%</span>
                {row.pctMat > 50 ? (
                  <span className="b4-c7-ahead b4-hand">
                    <svg viewBox="0 0 14 12" focusable="false">
                      <path
                        d="M2 9.5 C4 5 7.5 3 11.5 2.5 M8 1.5 L12 2.4 L9.5 5.8"
                        fill="none"
                        stroke="#23201C"
                        strokeWidth="1.5"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    ahead
                  </span>
                ) : null}
              </span>
              <span className="b4-c7-tabbar">
                <span className="b4-c7-tabfill is-mat" style={{ width: `${row.pctMat}%` }} />
              </span>
            </span>
            <span
              className={`b4-c7-tab is-moon${moonLeads ? " is-lead" : ""}`}
              style={{ width: `${row.pctMoon}%` }}
            >
              <span className="b4-c7-tabtop b4-hand">
                {moonLeads ? (
                  <span className="b4-c7-ahead b4-hand">
                    <svg viewBox="0 0 14 12" focusable="false">
                      <path
                        d="M2 9.5 C4 5 7.5 3 11.5 2.5 M8 1.5 L12 2.4 L9.5 5.8"
                        fill="none"
                        stroke="#23201C"
                        strokeWidth="1.5"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    ahead
                  </span>
                ) : null}
                <span>moon {row.pctMoon}%</span>
              </span>
              <span className="b4-c7-tabbar">
                <span className="b4-c7-tabfill is-moon" style={{ width: `${row.pctMoon}%` }} />
              </span>
            </span>
          </div>
          {step >= 1 ? (
            <p className="b4-c7-flipnote b4-hand">
              Loop 1 flips the guess: mat is ahead now (65%).
            </p>
          ) : null}
        </div>

        <div className="b4-c7-ringcol">
          <p className="b4-c7-handline b4-hand">Guess. Measure. Adjust. Repeat.</p>
          <div className={`b4-c7-ringwrap${phaseClass}`}>
            <div className="b4-c7-ringbox">
              <svg
                className="b4-c7-ringsvg"
                viewBox={`0 0 ${RING.W} ${RING.H}`}
                aria-hidden="true"
                focusable="false"
              >
                {/* circular ochre arrow with pencil-start overlap */}
                <path
                  d="M65.1 76.2 A60 60 0 1 1 58.3 91.5"
                  fill="none"
                  stroke="#B4842C"
                  strokeWidth="3.4"
                  strokeLinecap="round"
                />
                <path
                  d="M65.1 76.2 A60 60 0 1 1 58.3 91.5"
                  fill="none"
                  stroke="#8D6520"
                  strokeWidth="1.1"
                  strokeLinecap="round"
                  opacity="0.5"
                  transform="translate(0.7 0.9)"
                />
                <path
                  d="M62.3 93.7 L60.2 84.8 L53.7 91.3"
                  fill="none"
                  stroke="#8D6520"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                {/* overlapping pencil start */}
                <path
                  d="M57.7 88.2 A62 62 0 0 1 75.6 64.5"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  opacity="0.6"
                />
                {/* eraser smudge */}
                <ellipse
                  cx="87"
                  cy="57"
                  rx="12"
                  ry="4.2"
                  fill="#CFC7B8"
                  opacity="0.5"
                  transform="rotate(-24 87 57)"
                />

                {/* tiny hill and bead */}
                <path
                  d="M82 134 Q116 112 150 134"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                />
                <path
                  d="M86 139 H146"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1"
                  strokeDasharray="2 4"
                  opacity="0.55"
                />
                <g
                  className="b4-c7-hillbead"
                  style={{ transform: `translate(${beadPt.x.toFixed(2)}px, ${(beadPt.y - 5).toFixed(2)}px)` }}
                >
                  <circle cx="0" cy="0" r="4.6" fill="#F6D64A" stroke="#23201C" strokeWidth="1.5" />
                  <circle cx="-1.5" cy="-1.6" r="1.2" fill="#FFFDF6" />
                </g>

                {/* pencil arrow toward the trained flag */}
                <path
                  d="M150 86 C 168 74, 188 62, 212 56"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeDasharray="1 4"
                />
                <path
                  d="M201 53 L212 56 L208 66"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <line x1="222" y1="34" x2="222" y2="64" stroke="#6E521D" strokeWidth="1.8" strokeLinecap="round" />
                <path
                  d="M222 34 L246 40 L222 51 Z"
                  fill="#D9B15E"
                  stroke="#8D6520"
                  strokeWidth="1.3"
                  strokeLinejoin="round"
                />

                {phase ? (
                  <g className="b4-c7-orbit" style={orbitStyle}>
                    <circle cx="116" cy="48" r="3.1" fill="#6E675E" />
                  </g>
                ) : null}
              </svg>

              <span className="b4-c7-wcenter">
                <span className="b4-c7-wnum b4-hand">w = {row.wText}</span>
              </span>

              <span className="b4-c7-xsix b4-hand" aria-hidden="true">
                × 6
              </span>
              <span className="b4-c7-repeatnote b4-hand" aria-hidden="true">
                repeat
              </span>
              <span className="b4-c7-trained b4-hand" aria-hidden="true">
                trained
              </span>

              <span
                className={`b4-c7-station is-guess${phase === "guess" ? " is-lit" : ""}`}
                aria-hidden="true"
              >
                <span className="b4-c7-sbadge">
                  <GuessIcon />
                </span>
                <span className="b4-c7-slabel b4-hand">1 Guess</span>
              </span>
              <span
                className={`b4-c7-station is-measure${phase === "measure" ? " is-lit" : ""}`}
                aria-hidden="true"
              >
                <span className="b4-c7-sbadge">
                  <MeasureIcon />
                </span>
                <span className="b4-c7-slabel b4-hand">2 Measure</span>
              </span>
              <span
                className={`b4-c7-station is-adjust${phase === "adjust" ? " is-lit" : ""}`}
                aria-hidden="true"
              >
                <span className="b4-c7-sbadge">
                  <AdjustIcon />
                </span>
                <span className="b4-c7-slabel b4-hand">3 Adjust</span>
                <span className="b4-c7-times b4-hand">× 2.0</span>
                <span className="b4-c7-lrtag b4-hand">learning rate = 2.0</span>
              </span>

              {TICKS.map((pt, i) => (
                <span
                  key={i}
                  className={`b4-c7-tick${i < step ? " is-done" : ""}`}
                  style={{
                    left: `${(pt.x / RING.W) * 100}%`,
                    top: `${(pt.y / RING.H) * 100}%`,
                  }}
                  aria-hidden="true"
                >
                  {i < step ? (
                    <svg viewBox="0 0 20 20" focusable="false">
                      <path
                        d="M3 11 8 15.5 17 4.5"
                        fill="none"
                        stroke="#23402C"
                        strokeWidth="2.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  ) : null}
                </span>
              ))}
            </div>
            <span className="b4-c7-loopcount b4-hand">loop {step} / 6</span>
          </div>
        </div>

        <div className="b4-c7-ledgercol">
          <div className="b4-c7-ledgerwrap">
            <div className="b4-c7-ledger">
              <div className="b4-c7-read b4-c7-read-w">
                <div className="b4-c7-readrow">
                  <span className="b4-c7-readlabel b4-hand">w</span>
                  <span className="b4-c7-readnum b4-hand">{row.wText}</span>
                </div>
              </div>
              <div className="b4-c7-read b4-c7-read-p">
                <div className="b4-c7-readrow">
                  <span className="b4-c7-readlabel b4-hand">p(mat)</span>
                  <span className="b4-c7-readnum b4-hand">{row.pctMat}%</span>
                </div>
                <span className="b4-c7-minibar" aria-hidden="true">
                  <span className="b4-c7-minifill is-mat" style={{ width: `${row.pctMat}%` }} />
                  <span className="b4-c7-minifill is-moon" style={{ width: `${row.pctMoon}%` }} />
                </span>
              </div>
              <div className="b4-c7-read b4-c7-read-loss">
                <div className="b4-c7-readrow">
                  <span className="b4-c7-readlabel b4-hand">loss</span>
                  <span className="b4-c7-readnum b4-hand">{row.lossText}</span>
                </div>
              </div>
            </div>

            <div className="b4-c7-stair" aria-hidden="true">
              <div className="b4-c7-stairtrack">
                {TRAJECTORY.map((r) => (
                  <div key={r.step} className="b4-c7-staircol">
                    <div className="b4-c7-stairslot">
                      {r.step <= step ? (
                        <span
                          className={`b4-c7-bar${r.step === step && step > 0 ? " is-new" : ""}`}
                          style={{ height: `${(r.loss / TRAJECTORY[0].loss) * 100}%` }}
                        />
                      ) : null}
                    </div>
                    <span className="b4-c7-barval b4-hand">
                      {r.step > 0 && r.step <= step ? r.lossText : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {step >= N_LOOPS ? (
            <div className="b4-c7-completebox">
              <RoundStamp tone="mint" className="b4-c7-stamp">
                six loops: 1.10 → 0.08
              </RoundStamp>
              <p className="b4-c7-gains">{GAINS_NOTE}</p>
            </div>
          ) : null}

          <div className="b4-c7-slip">
            <div className="b4-c7-sliptop">
              <span className="b4-c7-sliptitle b4-hand">the whole loop, as arithmetic</span>
              <span className="b4-c7-slipnote b4-hand">toy: two words, mat vs moon</span>
            </div>
            <div className="b4-c7-arith">
              <div className="b4-c7-aline">
                <span className="b4-c7-alhs">p</span>
                <span className="b4-c7-aeq">= 1 / (1 + e^(−w))</span>
              </div>
              <div className="b4-c7-aline">
                <span className="b4-c7-alhs">loss</span>
                <span className="b4-c7-aeq">= −ln p</span>
              </div>
              <div className="b4-c7-aline">
                <span className="b4-c7-alhs">w</span>
                <span className="b4-c7-aeq">← w − 2.0 × (p − 1)</span>
              </div>
            </div>
          </div>
        </div>

        <div className="b4-c7-controls" role="group" aria-label="Training loop controls">
          <button
            type="button"
            className="b4-c7-btn b4-c7-btn-primary"
            disabled={playing || step >= N_LOOPS}
            aria-busy={playing}
            onClick={runOne}
          >
            <span className="b4-c7-pushbtn" aria-hidden="true" />
            Run one loop
          </button>
          <button
            type="button"
            className="b4-c7-btn"
            disabled={playing || step >= N_LOOPS}
            onClick={runToSix}
          >
            Run to 6
          </button>
          <button
            type="button"
            className="b4-c7-btn b4-c7-btn-reset"
            disabled={!playing && step === 0}
            onClick={resetLoop}
          >
            Reset
          </button>
        </div>
      </div>

      <div className="b4-prose b4-c7-prose">
        <p>
          Press the button and watch all three moves: read the guess from w, measure the surprise, then nudge w
          downhill by 2.0 times the slope. That is training.
        </p>
        <p>
          Six loops take the loss from 1.10 to 0.08 and the guess from moon 67% to mat 92%. Real models run this loop
          over billions of dials and shuffled batches of cards.
        </p>
      </div>

      <section className="b4-c7-check" aria-label="Check yourself">
        <div className="b4-c7-cardwrap">
          <div className="b4-c7-pocket" aria-hidden="true" />
          <div className={`b4-c7-card${solved ? " is-solved" : ""}`}>
          <div className="b4-c7-cardhead">
            <p className="b4-c7-cardprompt b4-hand">Fill the loop card. Then keep it.</p>
            <p className="b4-c7-cardhint">Tap a word slip, then tap a blank.</p>
          </div>

          <div className={`b4-c7-blanks${solved ? " is-solved" : ""}`}>
            {[0, 1, 2].map((i) => {
              const word = slots[i];
              return (
                <Fragment key={i}>
                  <span className="b4-c7-blankitem">
                    <span className="b4-c7-bnum b4-hand" aria-hidden="true">
                      {i + 1}
                    </span>
                    <button
                      type="button"
                      ref={(el) => {
                        blankRefs.current[i] = el;
                      }}
                      className={`b4-c7-blank${word ? " is-filled" : ""}${
                        picked && !word ? " is-target" : ""
                      }${solved ? " is-good" : ""}`}
                      aria-label={`Blank ${i + 1}${word ? `: ${word}` : ", empty"}`}
                      aria-disabled={solved || locked}
                      onClick={() => placeInSlot(i)}
                      onKeyDown={(e) => onBlankKey(e, i)}
                    >
                      {word ? (
                        <span key={word} className="b4-c7-placed b4-hand">
                          {word}
                        </span>
                      ) : (
                        <span className="b4-c7-dashes b4-hand" aria-hidden="true">
                          ______
                        </span>
                      )}
                    </button>
                  </span>
                  {i < 2 ? (
                    <span className="b4-c7-arrow" aria-hidden="true">
                      →
                    </span>
                  ) : null}
                </Fragment>
              );
            })}
            {solved ? (
              <svg
                className="b4-c7-sweep"
                viewBox="0 0 300 12"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <path
                  d="M3 7 C 55 2, 115 10, 170 5 S 272 3, 297 6"
                  fill="none"
                  stroke="#4E9A69"
                  strokeWidth="3.2"
                  strokeLinecap="round"
                  pathLength={1}
                />
              </svg>
            ) : null}
          </div>

          <p className="b4-c7-repeatline b4-hand">repeat until the loss stops falling</p>

          {solved ? (
            <div className="b4-c7-completed">
              <p className="b4-c7-fullline">
                1 guess the next word · 2 measure the surprise · 3 adjust every dial downhill · repeat
              </p>
              <RoundStamp tone="mint" className="b4-c7-keepstamp">
                KEEP THIS CARD
              </RoundStamp>
              <p className="b4-c7-keeprule b4-hand">w ← w − lr × slope</p>
            </div>
          ) : (
            <>
              <div className="b4-c7-bank" role="group" aria-label="Word slips">
                {BANK_WORDS.filter((w) => !slots.includes(w)).map((word) => (
                  <button
                    key={word}
                    type="button"
                    className={`b4-c7-slipbtn b4-hand${picked === word ? " is-picked" : ""}${
                      wiggling.includes(word) ? " is-wiggle" : ""
                    }`}
                    aria-pressed={picked === word}
                    aria-disabled={locked}
                    onClick={() => pickSlip(word)}
                  >
                    {word}
                  </button>
                ))}
              </div>
              {hint ? <p className="b4-c7-hint">{hint}</p> : null}
              {decoyNote ? <p className="b4-c7-decoynote b4-hand">{decoyNote}</p> : null}
            </>
          )}
          </div>
        </div>

        {solved ? (
          <button type="button" className="b4-c7-startover b4-hand" onClick={resetCard}>
            Start over
          </button>
        ) : null}
      </section>

      <div className="b4-c7-bridgewrap">
        <Bridge>Now the model has trained odds. It still needs a way to pick one word and write.</Bridge>
      </div>

      <LiveRegion text={live} />
    </div>
  );
}
