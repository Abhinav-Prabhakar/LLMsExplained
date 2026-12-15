import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import "./book.css";
import { fmtInt, X0 } from "./data";
import {
  BED,
  GATE_CODES,
  GATE_OUTPUTS,
  MLP_CARDS,
  MLP_CARD_ORDER,
  converge,
  countGate,
  fanStreams,
  gateStateAt,
  gelu,
  lowerStreams,
  type MlpCard,
} from "./mlp";
import { MintStamp, ToolButton } from "./parts";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";

const CHECK_PROMPT = "One card's input row changes. Inside the MLP, whose output changes?";
const CHECK_REVEAL =
  "The MLP sees one card at a time. Its weights are shared across cards; its numbers are not.";
const CHECK_NUDGES: Record<string, string> = {
  "All five cards": "Mixing cards is attention's job, upstairs. The MLP never sees a neighbour's row.",
  "No card": "The bed reshapes the card that enters it. Change its numbers and its 8 outputs change.",
};
const TICKETS = ["Only that card", "All five cards", "No card"] as const;

const FAN = fanStreams();

const GELU_PATH = (() => {
  const pts: string[] = [];
  for (let i = 0; i <= 26; i += 1) {
    const x = -2.6 + (5.2 * i) / 26;
    const y = gelu(x);
    const px = 14 + ((x + 2.6) / 5.2) * 84;
    const py = 54 - ((Math.max(-0.5, Math.min(2.5, y)) + 0.5) / 3) * 46;
    pts.push(`${i === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`);
  }
  return pts.join(" ");
})();

function geluPoint(x: number): [number, number] {
  const y = gelu(x);
  const px = 14 + ((x + 2.6) / 5.2) * 84;
  const py = 54 - ((Math.max(-0.5, Math.min(2.5, y)) + 0.5) / 3) * 46;
  return [px, py];
}

export default function Ch4() {
  const reduced = usePrefersReducedMotion();
  const [card, setCard] = useState<MlpCard>("spine");
  const [comb, setComb] = useState(0);
  const [status, setStatus] = useState(
    "spine at the bed: 32 wide numbers — 14 turned up, 12 half, 6 damped. Pull the comb to gather them into 8."
  );
  const [animKey, setAnimKey] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const enteredRef = useRef(false);
  const tabRefs = useRef<Record<MlpCard, HTMLButtonElement | null>>({ spine: null, glued: null, the: null });

  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [wrongN, setWrongN] = useState(0);

  const code = GATE_CODES[card];
  const counts = useMemo(() => countGate(code), [code]);
  const outputs = GATE_OUTPUTS[card];
  const locked = comb === 100;
  const yComb = BED.combTop + (BED.combBottom - BED.combTop) * (comb / 100);
  const cFactor = converge(comb);
  const lower = useMemo(() => lowerStreams(comb), [comb]);

  // One-time fan-and-settle when the bed scrolls into view.
  useEffect(() => {
    if (reduced || enteredRef.current) return;
    const el = rootRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting && !enteredRef.current) {
            enteredRef.current = true;
            setAnimKey((k) => k + 1);
            io.disconnect();
          }
        }
      },
      { threshold: 0.25 }
    );
    io.observe(el);
    return () => io.disconnect();
  }, [reduced]);

  const changeCard = (next: MlpCard) => {
    if (next === card) return;
    setCard(next);
    const c = countGate(GATE_CODES[next]);
    setStatus(
      `${MLP_CARDS[next].word} at the bed: 32 wide numbers — ${c.open} turned up, ${c.half} half, ${c.damped} damped.`
    );
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % 3;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx + 2) % 3;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 2;
    else return;
    e.preventDefault();
    const id = MLP_CARD_ORDER[next];
    changeCard(id);
    tabRefs.current[id]?.focus();
  };

  const changeComb = (raw: number) => {
    const next = Math.max(0, Math.min(100, Math.round(raw)));
    if (next === 100 && comb !== 100) {
      if (card === "spine") {
        setStatus("spine returns 8 numbers. Same bed, same weights; glued and the each get their own numbers.");
      } else {
        setStatus(`${MLP_CARDS[card].word} returns 8 numbers. Same bed, same weights; every card gets its own numbers.`);
      }
    } else if (next < 100 && comb === 100) {
      setStatus("");
    }
    setComb(next);
  };

  const onCombKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "PageUp") {
      e.preventDefault();
      changeComb(comb + 25);
    } else if (e.key === "PageDown") {
      e.preventDefault();
      changeComb(comb - 25);
    }
  };

  const replay = () => {
    if (reduced) return;
    setAnimKey((k) => k + 1);
  };

  const answer = (ticket: string) => {
    if (solved) return;
    if (ticket === "Only that card") {
      setSolved(true);
      setFeedback(CHECK_REVEAL);
    } else {
      setWrongN((n) => n + 1);
      setFeedback(CHECK_NUDGES[ticket]);
    }
  };

  const valuetext = comb === 0 ? "wide, 0%" : comb === 100 ? "returned to 8, 100%" : `squeezing, ${comb}%`;
  const rangeProps = {
    type: "range" as const,
    min: 0,
    max: 100,
    step: 5,
    value: comb,
    "aria-label": "Squeeze comb: gather 32 wide numbers into 8",
    "aria-valuetext": valuetext,
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => changeComb(Number(e.target.value)),
    onKeyDown: onCombKey,
  };

  const combY = yComb;
  const animateClass = animKey > 0 && !reduced ? "b3-mlp-anim" : "";
  const [gx0, gy0] = geluPoint(-1);
  const [gx1, gy1] = geluPoint(0);
  const [gx2, gy2] = geluPoint(1);

  return (
    <div
      className="b3-ch b3-mlp"
      data-locked={locked || undefined}
      ref={rootRef}
    >
      <p className="b3-hand b3-mlp-hand">Pull the comb. Watch 8 numbers widen, soften, and come back.</p>

      <div className="b3-mlp-stage">
        {/* Left margin: ghost cards with identical miniature beds */}
        <aside className="b3-mlp-left">
          <div className="b3-mlp-ghostcard">
            <span className="b3-mlp-ghosthead">glued 3</span>
            <span className="b3-mlp-minibed" aria-hidden="true">
              {Array.from({ length: 32 }).map((_, i) => (
                <span key={i} />
              ))}
            </span>
          </div>
          <div className="b3-mlp-ghostcard b3-mlp-ghostcard--second">
            <span className="b3-mlp-ghosthead">the 4</span>
            <span className="b3-mlp-minibed" aria-hidden="true">
              {Array.from({ length: 32 }).map((_, i) => (
                <span key={i} />
              ))}
            </span>
          </div>
          <p className="b3-mlp-ghostnote">same bed, same weights, one card at a time</p>
          <p className="b3-mlp-margin">downstairs: think alone · upstairs: gather from others</p>
        </aside>

        {/* Bed column: tabs, input, SVG bed, comb, output, check */}
        <div className="b3-mlp-bedcol">
          <div className="b3-mlp-tabs" role="radiogroup" aria-label="Choose a card">
            {MLP_CARD_ORDER.map((id, idx) => {
              const active = card === id;
              return (
                <button
                  key={id}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  tabIndex={active ? 0 : -1}
                  ref={(el) => {
                    tabRefs.current[id] = el;
                  }}
                  className={`b3-mlp-tab${active ? " is-on" : ""}`}
                  onClick={() => changeCard(id)}
                  onKeyDown={(e) => onTabKey(e, idx)}
                >
                  <span className="b3-mlp-tablong">{MLP_CARDS[id].long}</span>
                  <span className="b3-mlp-tabshort">{MLP_CARDS[id].word}</span>
                </button>
              );
            })}
          </div>

          <div className="b3-mlp-input">
            <span className="b3-mlp-inputcard">
              <span className="b3-tokcard-corner">{MLP_CARDS[card].pos}</span>
              <span className="b3-mlp-inputword">{MLP_CARDS[card].word}</span>
              <span className="b3-mlp-inputticks" aria-hidden="true">
                {X0.map((v, i) => (
                  <span key={i} style={{ height: `${8 + (v / 14) * 14}px` }} />
                ))}
              </span>
            </span>
            <span className="b3-mlp-strip">8</span>
          </div>

          <div className="b3-mlp-bedflex">
            <div className="b3-mlp-bedwrap">
              <svg
                className="b3-mlp-svg"
                viewBox={`0 0 ${BED.width} ${BED.height}`}
                role="img"
                aria-label={`${MLP_CARDS[card].long} at the bed: four rows of eight rollers; soft gate has ${counts.open} turned up, ${counts.half} half, ${counts.damped} damped; squeeze comb at ${comb} percent.`}
              >
                <defs>
                  <radialGradient id="b3-mlp-brass" cx="35%" cy="30%" r="75%">
                    <stop offset="0%" stopColor="#F0D38A" />
                    <stop offset="55%" stopColor="#C9973F" />
                    <stop offset="100%" stopColor="#93702B" />
                  </radialGradient>
                  <linearGradient id="b3-mlp-bar" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#E8C577" />
                    <stop offset="60%" stopColor="#C9973F" />
                    <stop offset="100%" stopColor="#A47A2F" />
                  </linearGradient>
                </defs>

                {/* Vertical comb rails */}
                <line x1="7" y1="196" x2="7" y2="292" stroke="#6E675E" strokeWidth="2" strokeLinecap="round" />
                <line x1="313" y1="196" x2="313" y2="292" stroke="#6E675E" strokeWidth="2" strokeLinecap="round" />
                <circle cx="7" cy="196" r="3" fill="#C9973F" stroke="#23201C" strokeWidth="1" />
                <circle cx="313" cy="196" r="3" fill="#C9973F" stroke="#23201C" strokeWidth="1" />

                <g key={animKey} className={animateClass}>
                  {/* Fan streams: 8 ticks → 32 rollers */}
                  {FAN.map((s, i) => (
                    <line
                      key={`fan-${i}`}
                      className="b3-mlp-fanline"
                      style={{ "--i": i } as CSSProperties}
                      x1={s.x1}
                      y1={s.y1}
                      x2={s.x2}
                      y2={s.y2}
                      stroke="#6E675E"
                      strokeWidth="0.9"
                      opacity="0.45"
                      strokeLinecap="round"
                    />
                  ))}

                  {/* Gate rail */}
                  <rect x="10" y="152" width="300" height="34" rx="6" fill="#F4EEE0" stroke="#93702B" strokeWidth="1.2" />
                  <line x1="18" y1="152" x2="302" y2="152" stroke="#93702B" strokeWidth="1" strokeDasharray="3 4" opacity="0.5" />

                  {/* 32 rollers: 4 rows × 8 columns */}
                  {Array.from({ length: BED.cols }).map((_, j) =>
                    Array.from({ length: BED.rows }).map((__, r) => {
                      const cx = BED.x(j);
                      const cy = BED.rollerY(r);
                      const idx = j * BED.rows + r;
                      return (
                        <g
                          key={`roller-${j}-${r}`}
                          className="b3-mlp-roller"
                          style={{ "--i": idx } as CSSProperties}
                        >
                          <circle cx={cx + 1.6} cy={cy + 1.8} r="7" fill="#D8CCB6" opacity="0.85" />
                          <circle cx={cx} cy={cy} r="7" fill="url(#b3-mlp-brass)" stroke="#23201C" strokeWidth="1.2" />
                          <circle cx={cx} cy={cy} r="2.1" fill="#23201C" opacity="0.8" />
                          <path
                            d={`M ${cx - 4} ${cy - 3} A 5 5 0 0 1 ${cx + 1} ${cy - 4.4}`}
                            fill="none"
                            stroke="#FBF7EE"
                            strokeWidth="1.1"
                            strokeLinecap="round"
                            opacity="0.7"
                          />
                        </g>
                      );
                    })
                  )}

                  {/* 32 gate vanes: open (+ on yellow disc) / half (hatch tick) / damped (dark slot) */}
                  {Array.from({ length: BED.cols }).map((_, j) =>
                    Array.from({ length: BED.rows }).map((__, r) => {
                      const gx = BED.x(j) + (r - 1.5) * 8;
                      const gy = BED.vaneY;
                      const state = gateStateAt(code, j, r);
                      const idx = j * BED.rows + r;
                      return (
                        <g
                          key={`vane-${j}-${r}`}
                          className="b3-mlp-vane"
                          style={{ "--i": idx } as CSSProperties}
                        >
                          {state === "open" && (
                            <>
                              <circle cx={gx} cy={gy} r="4.8" fill="#F6D64A" stroke="#23201C" strokeWidth="0.9" />
                              <path
                                d={`M ${gx - 2.2} ${gy} H ${gx + 2.2} M ${gx} ${gy - 2.2} V ${gy + 2.2}`}
                                stroke="#23201C"
                                strokeWidth="1.2"
                                strokeLinecap="round"
                              />
                            </>
                          )}
                          {state === "half" && (
                            <>
                              <path
                                d={`M ${gx - 3} ${gy + 3} L ${gx + 3} ${gy - 3}`}
                                stroke="#23201C"
                                strokeWidth="1.9"
                                strokeLinecap="round"
                              />
                              <circle cx={gx + 2.4} cy={gy + 2.2} r="1" fill="#6E675E" />
                            </>
                          )}
                          {state === "damped" && (
                            <>
                              <rect x={gx - 3.8} y={gy - 1.9} width="7.6" height="3.8" rx="1.2" fill="#23201C" opacity="0.86" />
                              <line x1={gx - 2.4} y1={gy - 4} x2={gx + 2.4} y2={gy - 4} stroke="#6E675E" strokeWidth="1" strokeLinecap="round" />
                            </>
                          )}
                        </g>
                      );
                    })
                  )}

                  {/* Lower streams: 32 → comb teeth, converging as the comb passes 60% */}
                  {lower.map((s, i) => (
                    <line
                      key={`low-${i}`}
                      x1={s.x1}
                      y1={s.y1}
                      x2={s.x2}
                      y2={s.y2}
                      stroke="#6E675E"
                      strokeWidth="0.9"
                      opacity={0.3 + 0.35 * cFactor}
                      strokeLinecap="round"
                    />
                  ))}

                  {/* Squeeze comb: brass bar + 8 downward teeth + wooden handle */}
                  <g className="b3-mlp-comb" transform={`translate(0 ${combY})`}>
                    <rect x="14" y="-11" width="13" height="26" rx="4" fill="#B98552" stroke="#23201C" strokeWidth="1.2" />
                    <line x1="18" y1="-6" x2="18" y2="10" stroke="#8A5C32" strokeWidth="0.9" opacity="0.7" />
                    <line x1="22" y1="-5" x2="22" y2="9" stroke="#8A5C32" strokeWidth="0.9" opacity="0.5" />
                    <rect x="10" y="0" width="300" height="10" rx="3" fill="url(#b3-mlp-bar)" stroke="#23201C" strokeWidth="1.2" />
                    {Array.from({ length: BED.cols }).map((_, j) => {
                      const cx = BED.x(j);
                      return (
                        <path
                          key={`tooth-${j}`}
                          d={`M ${cx - 5.5} 10 L ${cx + 5.5} 10 L ${cx + 2.6} 22 L ${cx - 2.6} 22 Z`}
                          fill="#E8C577"
                          stroke="#23201C"
                          strokeWidth="1.1"
                          strokeLinejoin="round"
                        />
                      );
                    })}
                  </g>
                </g>
              </svg>
            </div>

            <div className="b3-mlp-vslider">
              <span className="b3-mlp-vlabel" aria-hidden="true">
                squeeze
              </span>
              <input
                id="b3-mlp-squeeze-v"
                className="b3-mlp-vrange"
                aria-orientation="vertical"
                {...rangeProps}
              />
              <span className="b3-mlp-vpct" aria-hidden="true">
                {comb}%
              </span>
            </div>
          </div>

          <div className="b3-mlp-gaterail">
            <p className="b3-mlp-gaterail-label">soft gate (GELU) — turns some up, damps others</p>
            <p className="b3-mlp-gatecount">
              <span className="b3-mlp-key b3-mlp-key--open" aria-hidden="true">
                +
              </span>
              {counts.open} turned up
              <span className="b3-mlp-key b3-mlp-key--half" aria-hidden="true">
                ╱
              </span>
              {counts.half} half
              <span className="b3-mlp-key b3-mlp-key--damped" aria-hidden="true">
                ▬
              </span>
              {counts.damped} damped
            </p>
          </div>

          <div className="b3-mlp-combcap">squeeze comb (32 → 8, learned)</div>

          <div className="b3-mlp-output">
            <div className="b3-mlp-outhead">
              <span className="b3-mlp-outtitle">{MLP_CARDS[card].long} · new note</span>
              {locked && <MintStamp className="b3-mlp-sametag">returned to 8</MintStamp>}
            </div>
            <div className="b3-mlp-outbody">
              <div className="b3-mlp-outticks" aria-hidden={!locked}>
                {outputs.map((v, i) => (
                  <span key={i} className={`b3-mlp-outtick${v < 0 ? " is-neg" : ""}`}>
                    <span className="b3-mlp-outbar" style={{ height: `${8 + ((v + 2) / 6) * 24}px` }} />
                    <i>{fmtInt(v)}</i>
                  </span>
                ))}
              </div>
              <span className="b3-mlp-shim" aria-hidden="true">
                squeeze to see
              </span>
            </div>
          </div>

          <div className="b3-mlp-hslider">
            <label htmlFor="b3-mlp-squeeze-h" className="b3-mlp-hlabel">
              squeeze
            </label>
            <div className="b3-mlp-hrow">
              <button
                type="button"
                className="b3-mlp-step"
                aria-label="Squeeze 5 percent less"
                onClick={() => changeComb(comb - 5)}
              >
                −
              </button>
              <input id="b3-mlp-squeeze-h" className="b3-mlp-hrange" {...rangeProps} />
              <button
                type="button"
                className="b3-mlp-step"
                aria-label="Squeeze 5 percent more"
                onClick={() => changeComb(comb + 5)}
              >
                +
              </button>
            </div>
            <span className="b3-mlp-hpct" aria-hidden="true">
              {comb}%
            </span>
          </div>

          {/* Check yourself: inline pick on three torn tickets */}
          <div className="b3-mlp-check">
            <p className="b3-mlp-checkprompt">{CHECK_PROMPT}</p>
            <div className="b3-mlp-tickets" role="group" aria-label="Choose the answer">
              {TICKETS.map((t) => {
                const correct = t === "Only that card";
                const isPicked = solved && correct;
                return (
                  <button
                    key={t}
                    type="button"
                    className={`b3-mlp-ticket${isPicked ? " is-punched" : ""}`}
                    onClick={() => answer(t)}
                  >
                    <span className="b3-mlp-tickettext">{t}</span>
                    {isPicked && <span className="b3-mlp-eyelet" aria-hidden="true" />}
                  </button>
                );
              })}
            </div>
            <p className="b3-mlp-feedback" role="status" aria-live="polite">
              {feedback}
              {feedback && !solved ? (wrongN % 2 === 1 ? "\u200B" : "") : ""}
            </p>
          </div>
        </div>

        {/* Right: GELU slip, shape tag, stamp, replay */}
        <aside className="b3-mlp-right">
          <div className="b3-mlp-geluslip">
            <span className="b3-tape b3-mlp-gelutape" aria-hidden="true" />
            <svg viewBox="0 0 110 64" className="b3-mlp-gelusvg" aria-label="Sketch of the GELU curve">
              <line x1="9" y1="54" x2="102" y2="54" stroke="#6E675E" strokeWidth="1" />
              <line x1="59" y1="6" x2="59" y2="58" stroke="#6E675E" strokeWidth="1" strokeDasharray="2 3" />
              <path d={GELU_PATH} fill="none" stroke="#23201C" strokeWidth="1.9" strokeLinecap="round" />
              <circle cx={gx0} cy={gy0} r="2.6" fill="#6E675E" stroke="#23201C" strokeWidth="0.7" />
              <circle cx={gx1} cy={gy1} r="2.4" fill="#FBF7EE" stroke="#23201C" strokeWidth="0.9" />
              <circle cx={gx2} cy={gy2} r="3.4" fill="#F6D64A" stroke="#23201C" strokeWidth="1" />
            </svg>
            <p className="b3-mlp-gelunote">GPT-2 uses GELU</p>
          </div>

          <p className="b3-mlp-shapetag">
            <span className="b3-hook-pin" aria-hidden="true" />
            8 → 32 → 8
          </p>

          <div className="b3-mlp-stampblock">
            <p>GPT-2 small: 768 → 3,072 → 768</p>
            <span className="b3-mlp-times4" aria-hidden="true">
              ×4
            </span>
          </div>

          <ToolButton className="b3-mlp-replay" onClick={replay}>
            Replay
          </ToolButton>
          <p className="b3-mlp-caption">illustrative numbers</p>
        </aside>
      </div>

      <p className="b3-status b3-mlp-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          The bottom shelf is the MLP. For each card alone, it lifts the 8 numbers to 32, lets a soft gate turn
          some up and damp others, then squeezes back to 8. Same bed and weights for every card; only the numbers
          differ.
        </p>
        <p>
          The gate bends the numbers along a curve instead of a straight stretch, so the shelf can pick out
          patterns. GPT-2's gate is called GELU.
        </p>
      </div>

      <p className="b3-bridge">Gathering and thinking are both edits. Next, see how the press keeps the old page.</p>
    </div>
  );
}

export const MLP_GATE_CODES = GATE_CODES;
