import { useEffect, useId, useRef, useState, type CSSProperties, type FormEvent } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import {
  LR_CAPTIONS,
  LR_KEYS,
  LOW_SPOT,
  TRAIN_PIECES,
  trainStats,
  trainStep,
  trainTrajectory,
} from "./pocket";
import { MintTick } from "./parts";
import "./book.css";

interface ProofState {
  w: number;
  n: number;
  lr: number;
  losses: number[];
}

const MAX_STEPS = 10;
const LOSS0 = trainStats(0).loss;

function fresh(lr: number): ProofState {
  return { w: 0, n: 0, lr, losses: [LOSS0] };
}

function signed(n: number): string {
  const v = Math.abs(n).toFixed(2);
  return n < 0 ? `−${v}` : `+${v}`;
}

/* Stepper fill-in check: three lr-1.0 steps from w = 0, computed from the same loop. */
const STEPPER = trainTrajectory(1.0, 3);
const CHECK_W = Number(STEPPER.ws[3].toFixed(2));
const CHECK_LOSS = Number(STEPPER.losses[3].toFixed(2));
const CHECK_TOL = 0.02;
const STEPPER_CHIPS = [
  { label: "start", text: `w ${STEPPER.ws[0].toFixed(2)} · loss ${STEPPER.losses[0].toFixed(2)}` },
  { label: "step 1", text: `w ${STEPPER.ws[1].toFixed(2)} · loss ${STEPPER.losses[1].toFixed(2)}` },
  { label: "step 2", text: `w ${STEPPER.ws[2].toFixed(2)} · loss ${STEPPER.losses[2].toFixed(2)}` },
] as const;
const CHECK_PROMPT =
  "Stepper check: start at w = 0 and lr = 1.0. Run three steps of the one-knob loop, then fill in w and loss.";
const CHECK_REVEAL = `w = ${CHECK_W.toFixed(2)}, loss = ${CHECK_LOSS.toFixed(
  2
)} after three lr 1.0 steps. Still above the 0.91 low spot — steady steps keep walking toward it.`;

/* Loss board geometry */
const BX0 = 36;
const BX1 = 286;
const BY0 = 16; // loss = 3
const BY1 = 132; // loss = 0
const boardX = (step: number) => BX0 + (step / MAX_STEPS) * (BX1 - BX0);
const boardY = (loss: number) => BY1 - (Math.max(0, Math.min(3, loss)) / 3) * (BY1 - BY0);

export default function Ch2() {
  const reduced = usePrefersReducedMotion();
  const radioName = useId();

  const [state, setState] = useState<ProofState>(() => fresh(1.0));
  const stateRef = useRef(state);
  const [running, setRunning] = useState(false);
  const [caption, setCaption] = useState("");
  const [announce, setAnnounce] = useState("");
  const timerRef = useRef<number | null>(null);

  const [wInput, setWInput] = useState("");
  const [lossInput, setLossInput] = useState("");
  const [checkMsg, setCheckMsg] = useState("");
  const [checkOk, setCheckOk] = useState(false);
  const [wBad, setWBad] = useState(false);
  const [lossBad, setLossBad] = useState(false);

  useEffect(() => () => {
    if (timerRef.current) window.clearInterval(timerRef.current);
  }, []);

  const st = trainStats(state.w);
  const needleDeg = -80 + 160 * Math.max(0, Math.min(1, st.loss / 3));
  const lowDeg = -80 + 160 * (LOW_SPOT.loss / 3);

  function commit(next: ProofState, text: string) {
    stateRef.current = next;
    setState(next);
    setAnnounce(text);
  }

  function doStep(): ProofState | null {
    const cur = stateRef.current;
    if (cur.n >= MAX_STEPS) return null;
    const res = trainStep(cur.w, cur.lr);
    const next: ProofState = {
      w: res.w,
      n: cur.n + 1,
      lr: cur.lr,
      losses: [...cur.losses, res.loss],
    };
    const a = res.stats;
    const speech = `Step ${next.n}. Loss ${a.loss.toFixed(2)}. Top piece ${a.top}, ${Math.round(
      a.probs[a.topIndex] * 100
    )} percent. w ${next.w.toFixed(2)}.`;
    commit(next, speech);
    if (next.n === MAX_STEPS) setCaption(LR_CAPTIONS[next.lr] ?? "");
    return next;
  }

  function handleCrank() {
    if (running || stateRef.current.n >= MAX_STEPS) return;
    doStep();
  }

  function stopTimer() {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setRunning(false);
  }

  function handleRun() {
    if (running || stateRef.current.n >= MAX_STEPS) return;
    if (reduced) {
      while (stateRef.current.n < MAX_STEPS) doStep();
      return;
    }
    setRunning(true);
    timerRef.current = window.setInterval(() => {
      const next = doStep();
      if (!next || next.n >= MAX_STEPS) stopTimer();
    }, 70);
  }

  function handleReset() {
    stopTimer();
    const next = fresh(stateRef.current.lr);
    commit(next, "Proof reset. Step 0.");
    setCaption("");
  }

  function changeLr(lr: number) {
    const cur = stateRef.current;
    const next = { ...cur, lr };
    stateRef.current = next;
    setState(next);
  }

  function editCheck(field: "w" | "loss", value: string) {
    if (field === "w") setWInput(value);
    else setLossInput(value);
    setCheckOk(false);
    setCheckMsg("");
    if (field === "w") setWBad(false);
    else setLossBad(false);
  }

  function runCheck(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const wVal = wInput.trim() === "" ? NaN : Number(wInput);
    const lVal = lossInput.trim() === "" ? NaN : Number(lossInput);
    const wNum = Number.isFinite(wVal);
    const lNum = Number.isFinite(lVal);
    const wOk = wNum && Math.abs(wVal - CHECK_W) <= CHECK_TOL;
    const lOk = lNum && Math.abs(lVal - CHECK_LOSS) <= CHECK_TOL;
    setWBad(!wOk);
    setLossBad(!lOk);

    const msgs: string[] = [];
    if (!wNum) {
      msgs.push("w: enter a number for w after three steps.");
    } else if (wVal < CHECK_W - CHECK_TOL) {
      msgs.push("w: too low. Each nudge uses blame = p(cat) − 1 + 0.1·w; recheck step 3.");
    } else if (wVal > CHECK_W + CHECK_TOL) {
      msgs.push("w: too high. The 0.1·w weight-decay pull shrinks each nudge; recheck step 3.");
    }

    if (!lNum) {
      msgs.push("loss: enter a number for the loss after three steps.");
    } else if (!lOk) {
      if (lVal < CHECK_LOSS - CHECK_TOL) {
        msgs.push(
          wOk
            ? "loss: too low. Read the loss at w = 2.19 with cross-entropy + 0.05·w²."
            : "loss: too low. Plug your w into the gauge — cross-entropy + 0.05·w²."
        );
      } else {
        msgs.push(
          wOk
            ? "loss: too high. Read the loss at w = 2.19 — the cross-entropy is below the step-1 value."
            : "loss: too high. Plug your w into the gauge — cross-entropy + 0.05·w²."
        );
      }
    }

    if (wOk && lOk) {
      setCheckOk(true);
      setCheckMsg(CHECK_REVEAL);
    } else {
      setCheckOk(false);
      setCheckMsg(msgs.join(" "));
    }
  }

  const atEnd = state.n >= MAX_STEPS;
  const disabledNote = atEnd ? "Ten steps is plenty for one proof. Reset to run again." : "";
  const ringKey = `ring-${st.topIndex}`;

  return (
    <div className="b7-ch b7-proof">
      <div className="b7-proof-copy">
        <p className="b7-handline">Guess. Measure the miss. Nudge.</p>
        <p className="b7-body">
          Here the press reads one proof line, “the cat sat on the mat”, and must answer “cat” after “the”.
          At first its four slips favour “mat”. Turning the crank runs one real step: measure the surprise,
          pass the blame back to the brass knob, nudge the knob. The loss also carries a small weight-decay
          pull toward zero.
        </p>
      </div>

      <div className="b7-proof-desk">
        <div className="b7-proof-left">
          <div className="b7-proof-gaugerow">
            <div className="b7-proof-gaugewrap">
              <svg className="b7-proof-gauge" viewBox="0 0 150 150" aria-hidden="true" focusable="false">
                <circle cx="75" cy="75" r="69" fill="#B4842C" stroke="#23201C" strokeWidth="2" />
                <circle cx="75" cy="75" r="58" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.6" />
                {Array.from({ length: 17 }, (_, i) => {
                  const v = i / 16;
                  const ang = ((-80 + 160 * v) * Math.PI) / 180;
                  const major = i % 4 === 0;
                  const r1 = major ? 42 : 46;
                  const r2 = 52;
                  return (
                    <line
                      key={i}
                      x1={75 + r1 * Math.sin(ang)}
                      y1={75 - r1 * Math.cos(ang)}
                      x2={75 + r2 * Math.sin(ang)}
                      y2={75 - r2 * Math.cos(ang)}
                      stroke="#23201C"
                      strokeWidth={major ? 1.8 : 1}
                      opacity={major ? 0.9 : 0.55}
                    />
                  );
                })}
                {[0, 1, 2, 3].map((v) => {
                  const ang = ((-80 + 160 * (v / 3)) * Math.PI) / 180;
                  return (
                    <text
                      key={v}
                      x={75 + 34 * Math.sin(ang)}
                      y={79 - 34 * Math.cos(ang)}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="'Patrick Hand', cursive"
                      fill="#23201C"
                    >
                      {v}
                    </text>
                  );
                })}
                <line
                  x1={75 + 53 * Math.sin((lowDeg * Math.PI) / 180)}
                  y1={75 - 53 * Math.cos((lowDeg * Math.PI) / 180)}
                  x2={75 + 62 * Math.sin((lowDeg * Math.PI) / 180)}
                  y2={75 - 62 * Math.cos((lowDeg * Math.PI) / 180)}
                  stroke="#C8462F"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
                <text
                  x="75"
                  y="110"
                  textAnchor="middle"
                  fontSize="17"
                  fontFamily="'Patrick Hand', cursive"
                  fill="#23201C"
                >
                  loss
                </text>
                <g
                  className="b7-proof-needle"
                  style={{ transform: `rotate(${needleDeg}deg)`, transformOrigin: "75px 75px" }}
                >
                  <line x1="75" y1="75" x2="75" y2="32" stroke="#23201C" strokeWidth="2.6" strokeLinecap="round" />
                  <circle cx="75" cy="75" r="6" fill="#E7C98C" stroke="#23201C" strokeWidth="1.8" />
                </g>
              </svg>
            </div>
            <div className="b7-proof-readout">
              <span className="b7-proof-readout-num" key={state.n}>
                {st.loss.toFixed(2)}
              </span>
              <span className="b7-proof-readout-label">loss</span>
              <span className="b7-proof-stepcount">step {state.n} / 10</span>
            </div>
          </div>

          <div className="b7-proof-boardwrap">
            <p className="b7-proof-boardtitle">loss over 10 turns · low spot 0.91</p>
            <svg className="b7-proof-board" viewBox="0 0 300 160" aria-hidden="true" focusable="false">
              {/* dotted grid */}
              {[0, 1, 2, 3].map((v) => (
                <g key={`y${v}`}>
                  <line
                    x1={BX0}
                    x2={BX1}
                    y1={boardY(v)}
                    y2={boardY(v)}
                    stroke="#6e675e"
                    strokeWidth="0.9"
                    strokeDasharray="1 4"
                    opacity="0.55"
                  />
                  <text x={BX0 - 7} y={boardY(v) + 3} textAnchor="end" fontSize="9.5" fontFamily="'Patrick Hand', cursive" fill="#6e675e">
                    {v}
                  </text>
                </g>
              ))}
              {[0, 5, 10].map((v) => (
                <g key={`x${v}`}>
                  <line
                    x1={boardX(v)}
                    x2={boardX(v)}
                    y1={BY0}
                    y2={BY1}
                    stroke="#6e675e"
                    strokeWidth="0.9"
                    strokeDasharray="1 4"
                    opacity="0.4"
                  />
                  <text x={boardX(v)} y={BY1 + 14} textAnchor="middle" fontSize="9.5" fontFamily="'Patrick Hand', cursive" fill="#6e675e">
                    {v}
                  </text>
                </g>
              ))}
              <line x1={BX0} y1={BY1} x2={BX1} y2={BY1} stroke="#23201C" strokeWidth="1.3" />
              <line x1={BX0} y1={BY0} x2={BX0} y2={BY1} stroke="#23201C" strokeWidth="1.3" />

              {/* low-spot ghost flag */}
              <line
                x1={BX0}
                x2={BX1 - 2}
                y1={boardY(LOW_SPOT.loss)}
                y2={boardY(LOW_SPOT.loss)}
                stroke="#B4842C"
                strokeWidth="1.2"
                strokeDasharray="4 4"
                opacity="0.8"
              />
              <g className="b7-proof-lowflag">
                <path
                  d={`M${BX1 - 2} ${boardY(LOW_SPOT.loss) - 10}h-15l4 5-4 5h15z`}
                  fill="#F6D64A"
                  stroke="#23201C"
                  strokeWidth="1.3"
                  strokeLinejoin="round"
                />
              </g>

              {state.losses.length > 1 && (
                <polyline
                  points={state.losses.map((l, i) => `${boardX(i)},${boardY(l)}`).join(" ")}
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}
              {state.losses.map((l, i) => (
                <circle
                  key={i}
                  className={i === state.losses.length - 1 && i > 0 ? "b7-proof-dot is-new" : "b7-proof-dot"}
                  cx={boardX(i)}
                  cy={boardY(l)}
                  r="3.7"
                  fill="#2F5D8C"
                  stroke="#23201C"
                  strokeWidth="1"
                />
              ))}
            </svg>
          </div>
        </div>

        <div className="b7-proof-right">
          <div className="b7-proof-strip">
            <span className="b7-proof-pin" aria-hidden="true" />
            <p className="b7-proof-stripline" aria-label="the cat sat on the mat .">
              <span className="b7-proof-token is-input">
                <span className="b7-proof-tab">input: the</span>the
              </span>{" "}
              <span className="b7-proof-token is-target">
                cat
                <svg className="b7-proof-ringmark" viewBox="0 0 64 40" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                  <ellipse cx="32" cy="20" rx="29" ry="16" fill="none" stroke="#A94835" strokeWidth="2" />
                </svg>
                <span className="b7-proof-tab b7-proof-tab-target">target: cat</span>
              </span>{" "}
              <span className="b7-proof-token">sat</span> <span className="b7-proof-token">on</span>{" "}
              <span className="b7-proof-token">the</span> <span className="b7-proof-token">mat</span>{" "}
              <span className="b7-proof-token">.</span>
            </p>
          </div>

          <div className="b7-proof-odds" role="group" aria-label="Next-piece odds">
            {TRAIN_PIECES.map((name, i) => {
              const p = st.probs[i];
              const isTop = i === st.topIndex;
              return (
                <div key={name} className={`b7-proof-oddslip${isTop ? " is-top" : ""}`}>
                  {isTop && <span key={ringKey} className="b7-proof-slipring" aria-hidden="true" />}
                  <span className="b7-proof-oddsname">{name}</span>
                  <span className="b7-proof-oddsbar" aria-hidden="true">
                    <span style={{ width: `${(p * 100).toFixed(1)}%` }} />
                  </span>
                  <span className="b7-proof-oddspct">{Math.round(p * 100)}%</span>
                </div>
              );
            })}
          </div>

          <div className="b7-proof-blamewrap">
            <div
              key={`blame-${state.n}`}
              className={`b7-proof-blameslip${state.n > 0 ? " is-fresh" : ""}`}
            >
              <span className="b7-proof-blame-label">blame slip</span>
              <span className="b7-proof-blame-val">g = {signed(st.grad)}</span>
            </div>
            <svg className="b7-proof-blamearrow" viewBox="0 0 44 36" aria-hidden="true" focusable="false">
              <path
                d="M42 8C28 8 20 16 12 26"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.8"
                strokeDasharray="3 4"
                strokeLinecap="round"
              />
              <path d="M18 26l-7 1 1-7" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <div className="b7-proof-knobbox">
              <svg
                className="b7-proof-knob"
                viewBox="0 0 48 48"
                aria-hidden="true"
                focusable="false"
                style={{ "--b7-knob": `${state.w * 47}deg` } as CSSProperties}
              >
                <circle cx="24" cy="24" r="19" fill="#B4842C" stroke="#23201C" strokeWidth="1.8" />
                <circle cx="24" cy="24" r="13" fill="none" stroke="#23201C" strokeWidth="1" opacity="0.4" />
                <g className="b7-proof-knobturn">
                  <path d="M24 24L36 15" stroke="#FBF7EE" strokeWidth="3" strokeLinecap="round" />
                  <circle cx="24" cy="24" r="4.2" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.5" />
                </g>
              </svg>
              <span className="b7-proof-wval">w = {state.w.toFixed(2)}</span>
            </div>
            <div className="b7-proof-formulas">
              <code>g = p(cat) − 1 + 0.1·w</code>
              <code>w ← w − lr·g</code>
            </div>
          </div>

          <div className="b7-proof-ribbon" aria-label="Training loop: guess, measure, blame, nudge, repeat">
            {["guess", "measure", "blame", "nudge", "repeat"].map((w, i) => (
              <span key={w} className="b7-proof-ribbonitem">
                {i > 0 && (
                  <span className="b7-proof-ribbonarrow" aria-hidden="true">
                    →
                  </span>
                )}
                <span className={`b7-proof-stamp${w === "repeat" ? " is-last" : ""}`}>{w}</span>
              </span>
            ))}
          </div>

          <div className="b7-proof-controls">
            <div className="b7-proof-buttonrow">
              <button
                type="button"
                className="b7-proof-crankbtn"
                onClick={handleCrank}
                disabled={running || atEnd}
              >
                <svg viewBox="0 0 36 36" aria-hidden="true" focusable="false" className="b7-proof-crankicon">
                  <circle cx="18" cy="18" r="14" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.6" />
                  <path d="M18 18L29 9" stroke="#23201C" strokeWidth="2.6" strokeLinecap="round" />
                  <circle cx="29" cy="9" r="5" fill="#E7C98C" stroke="#23201C" strokeWidth="1.5" />
                </svg>
                <span>Turn crank · +1 step</span>
              </button>
              <button type="button" className="b7-proof-runbtn" onClick={handleRun} disabled={running || atEnd}>
                Run 10
              </button>
              <button type="button" className="b7-textbtn b7-proof-reset" onClick={handleReset}>
                Reset proof
              </button>
            </div>

            <fieldset className="b7-proof-lrkeys">
              <legend className="b7-sr">Learning rate keys</legend>
              {LR_KEYS.map((lr) => (
                <label key={lr} className="b7-proof-key">
                  <input
                    type="radio"
                    name={radioName}
                    value={lr}
                    checked={state.lr === lr}
                    onChange={() => changeLr(lr)}
                  />
                  <span className="b7-proof-keyface">
                    <b>{lr.toFixed(1)}</b> {lr === 0.1 ? "whisper" : lr === 1.0 ? "steady" : "leap"}
                  </span>
                </label>
              ))}
            </fieldset>

            {(disabledNote || caption) && (
              <p className="b7-proof-captionline">
                {disabledNote && <span className="b7-proof-disablednote">{disabledNote}</span>}
                {caption && <span className="b7-proof-dyncaption">{caption}</span>}
              </p>
            )}
          </div>
        </div>
      </div>

      <p className="b7-proof-staticnote">
        A one-knob press, small enough to check on paper. Every knob in Pocket GPT turns the same way.
      </p>

      <div className="b7-proof-check">
        <div className="b7-proof-checkhead">
          <span className="b7-proof-checkpin" aria-hidden="true" />
          <p className="b7-proof-checkprompt">{CHECK_PROMPT}</p>
        </div>
        <div className="b7-proof-stepper">
          {STEPPER_CHIPS.map((chip) => (
            <span key={chip.label} className="b7-proof-stepgroup">
              <span className="b7-proof-stepchip">
                <b>{chip.label}</b>
                <span>{chip.text}</span>
              </span>
              <span className="b7-proof-stepparrow" aria-hidden="true">
                →
              </span>
            </span>
          ))}
          <span className="b7-proof-stepchip is-goal">
            <b>step 3</b>
            <span>w ? · loss ?</span>
          </span>
        </div>
        <form className="b7-proof-fill" onSubmit={runCheck} noValidate>
          <label className="b7-proof-field">
            <span className="b7-proof-fieldlabel">w after 3 steps</span>
            <input
              className={`b7-proof-input${wBad ? " is-bad" : ""}${checkOk ? " is-ok" : ""}`}
              type="number"
              inputMode="decimal"
              step="0.01"
              value={wInput}
              onChange={(e) => editCheck("w", e.target.value)}
              aria-invalid={wBad || undefined}
              placeholder="?"
            />
          </label>
          <label className="b7-proof-field">
            <span className="b7-proof-fieldlabel">loss after 3 steps</span>
            <input
              className={`b7-proof-input${lossBad ? " is-bad" : ""}${checkOk ? " is-ok" : ""}`}
              type="number"
              inputMode="decimal"
              step="0.01"
              value={lossInput}
              onChange={(e) => editCheck("loss", e.target.value)}
              aria-invalid={lossBad || undefined}
              placeholder="?"
            />
          </label>
          <button type="submit" className="b7-proof-checkbtn">
            Check
          </button>
        </form>
        <div className="b7-proof-feedback">
          <p className="b7-proof-checkmsg" role="status" aria-live="polite">
            {checkMsg && (
              <>
                {checkOk && <MintTick className="b7-inline-tick" />} {checkMsg}
              </>
            )}
          </p>
        </div>
      </div>

      <p className="b7-bridge">Trained odds are ready. Now pick a piece.</p>
      <div className="b7-sr" role="status" aria-live="polite">
        {announce}
      </div>
    </div>
  );
}
