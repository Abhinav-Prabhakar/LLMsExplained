import { useEffect, useId, useRef, useState, type CSSProperties } from "react";
import {
  SEEDS,
  START_STRIP,
  TEMPS,
  TEMP_LABELS,
  WINDOW,
  fmtPct,
  fmtPctSpeech,
  mulberry32,
  nextPick,
  rowOdds,
} from "./pocket";
import { MintTick, ScissorsMark } from "./parts";
import "./book.css";

type Temp = (typeof TEMPS)[number];

const CHECK_PROMPT =
  "Dial at 0.3. Before you pull: which piece do you expect on the strip? Tap one slip on the rack to guess.";
const CHECK_NUDGE = "At 0.3, mat keeps 97.3% of the length. Look at the slip lengths before you choose.";
const CHECK_REVEAL =
  "Mat: 97.3% at 0.3. Likely, not certain — a seed can still land in the other 2.7%.";
const CAP_NOTE = "Six new pieces is a good strip. Reset to pull again.";
const CARD_NOTE =
  "The blocks are stood in for by a precomputed odds card here — same shape, same softmax, same picker.";

function capFirst(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function needleAngle(t: Temp): number {
  if (t === 0.3) return -52;
  if (t === 1.0) return 0;
  return 52;
}

export default function Ch3() {
  const dialName = useId();

  const [temp, setTemp] = useState<Temp>(1.0);
  const [seed, setSeed] = useState<number>(12);
  const [strip, setStrip] = useState<string[]>([...START_STRIP]);
  const [pulls, setPulls] = useState(0);
  const [pullTick, setPullTick] = useState(0);
  const [live, setLive] = useState("");

  const [guess, setGuess] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [checkWrong, setCheckWrong] = useState(false);

  const rngRef = useRef<() => number>(mulberry32(12));
  const checkTabRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (solved) checkTabRef.current?.focus();
  }, [solved]);

  const last = strip[strip.length - 1];
  const odds = rowOdds(last, temp);
  const windowStart = Math.max(0, strip.length - WINDOW);
  const oldSlips = strip.slice(0, windowStart).map((piece, i) => ({ piece, index: i }));
  const windowSlips = strip.slice(windowStart).map((piece, i) => ({ piece, index: windowStart + i }));
  const inView = windowSlips.length;
  const fallen = WINDOW - inView;

  const checkActive = pulls === 0 && !solved;
  const capReached = pulls >= 6;

  function pullLever() {
    if (pulls >= 6) return;
    const curLast = strip[strip.length - 1];
    const o = rowOdds(curLast, temp);
    const piece = nextPick(rngRef.current, o);
    const nextStrip = [...strip, piece];
    const nextPulls = pulls + 1;
    setStrip(nextStrip);
    setPulls(nextPulls);
    setPullTick((t) => t + 1);
    const win = Math.min(WINDOW, nextStrip.length);
    const winSpeech =
      win >= WINDOW ? `Window full: ${win} of ${WINDOW} seats.` : `Window ${win} of ${WINDOW} seats.`;
    setLive(`Printed ${piece}. Strip: ${nextStrip.join(" ")}. ${winSpeech}`);
  }

  function changeTemp(next: Temp) {
    setTemp(next);
    const curLast = strip[strip.length - 1];
    const o = rowOdds(curLast, next);
    const top3 = o.row
      .slice(0, 3)
      .map(([name], i) => `${i === 0 ? capFirst(name) : name} ${fmtPctSpeech(o.probs[i])}`)
      .join(", ");
    setLive(`Temperature ${next}. ${top3}.`);
  }

  function newSeed() {
    const idx = (SEEDS as readonly number[]).indexOf(seed);
    const next = SEEDS[(idx + 1) % SEEDS.length];
    setSeed(next);
    rngRef.current = mulberry32(next);
    setStrip([...START_STRIP]);
    setPulls(0);
    setPullTick((t) => t + 1);
    setLive(`Seed ${next}. Strip reset.`);
  }

  function resetStrip() {
    rngRef.current = mulberry32(seed);
    setStrip([...START_STRIP]);
    setPulls(0);
    setPullTick((t) => t + 1);
    setLive(`Strip reset. Seed ${seed}.`);
  }

  function handleGuess(name: string) {
    if (!checkActive) return;
    setGuess(name);
    if (name === "mat") {
      setSolved(true);
      setCheckWrong(false);
    } else {
      setCheckWrong(true);
    }
  }

  const checkTabClass = `b7-odds-checktab${solved ? " is-flat" : ""}${
    pulls > 0 && !solved ? " is-gone" : ""
  }`;

  return (
    <div className="b7-ch b7-odds">
      <div className="b7-odds-copy">
        <p className="b7-handline">Cool is tidy. Hot wanders. Same odds.</p>
        <p className="b7-body">
          The press has odds, not an answer. Pull the lever and a seeded die picks one piece; then the die
          moves to the next seat. Turn the dial to reshape the same scores before you pull. Cool 0.3 sharpens
          the odds until “mat” almost always wins, and a strip can fall into a loop. Hot 1.6 flattens the odds
          and lets stranger pieces through. Same seed, same dial: same strip.
        </p>
      </div>

      <div className="b7-odds-stage">
        <div className="b7-odds-leftcol">
          <section className="b7-odds-rackcol" aria-label="Next piece odds rack">
            <p className="b7-odds-racktitle">next piece</p>
            <div className="b7-odds-rack">
              {odds.row.map(([name], i) => {
                const p = odds.probs[i];
                const cls = `b7-odds-row b7-odds-named${guess === name ? " is-guessed" : ""}`;
                const inner = (
                  <>
                    <span className="b7-odds-name">
                      {name}
                      <span className="b7-odds-hook" aria-hidden="true" />
                    </span>
                    <span className="b7-odds-track" aria-hidden="true">
                      <span
                        className={`b7-odds-tongue${pulls > 0 ? " is-new" : ""}`}
                        style={{ "--b7-p": p } as CSSProperties}
                      />
                    </span>
                    <span className="b7-odds-pct">{fmtPct(p)}</span>
                  </>
                );
                return checkActive ? (
                  <button
                    key={name}
                    type="button"
                    className={cls}
                    style={{ "--b7-p": p } as CSSProperties}
                    aria-pressed={guess === name}
                    aria-label={`${name}: ${fmtPct(p)}. Tap to guess the next piece.`}
                    onClick={() => handleGuess(name)}
                  >
                    {inner}
                  </button>
                ) : (
                  <div key={name} className={cls} style={{ "--b7-p": p } as CSSProperties}>
                    {inner}
                  </div>
                );
              })}
              <div className="b7-odds-row b7-odds-other" style={{ "--b7-p": odds.pOther } as CSSProperties}>
                <span className="b7-odds-name">
                  other 91
                  <span className="b7-odds-hook" aria-hidden="true" />
                </span>
                <span className="b7-odds-track" aria-hidden="true">
                  <span className="b7-odds-tongue" style={{ "--b7-p": odds.pOther } as CSSProperties} />
                </span>
                <span className="b7-odds-pct">{fmtPct(odds.pOther)}</span>
              </div>
            </div>
          </section>

          <div className="b7-odds-underrack">
            <fieldset className="b7-odds-dial">
              <legend className="b7-sr">Temperature</legend>
              <div className="b7-odds-dialface" aria-hidden="true">
                <svg viewBox="0 0 130 130" focusable="false">
                  <circle cx="65" cy="65" r="58" fill="#B4842C" stroke="#23201C" strokeWidth="2" />
                  <circle cx="65" cy="65" r="46" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.6" />
                  {[-52, 0, 52].map((a) => {
                    const rad = (a * Math.PI) / 180;
                    return (
                      <g key={a}>
                        <line
                          x1={65 + 34 * Math.sin(rad)}
                          y1={65 - 34 * Math.cos(rad)}
                          x2={65 + 44 * Math.sin(rad)}
                          y2={65 - 44 * Math.cos(rad)}
                          stroke="#23201C"
                          strokeWidth="2.4"
                          strokeLinecap="round"
                        />
                      </g>
                    );
                  })}
                  <g
                    className="b7-odds-needle"
                    style={{ transform: `rotate(${needleAngle(temp)}deg)`, transformOrigin: "65px 65px" }}
                  >
                    <path d="M65 65L65 24" stroke="#B4842C" strokeWidth="3.6" strokeLinecap="round" />
                    <circle cx="65" cy="65" r="7" fill="#E7C98C" stroke="#23201C" strokeWidth="1.8" />
                  </g>
                  <text x="65" y="96" textAnchor="middle" fontSize="14" fontFamily="'Patrick Hand', cursive" fill="#23201C">
                    temp
                  </text>
                </svg>
              </div>
              <div className="b7-odds-notches">
                {TEMPS.map((t) => (
                  <label key={t} className={`b7-odds-notch${t === 1.6 ? " is-hot" : ""}`}>
                    <input
                      type="radio"
                      name={dialName}
                      value={t}
                      checked={temp === t}
                      onChange={() => changeTemp(t)}
                    />
                    <span className="b7-odds-notchface">
                      <b>{t.toFixed(1)}</b> {TEMP_LABELS[t]}
                      {t === 1.6 && (
                        <svg className="b7-odds-wisp" viewBox="0 0 22 16" aria-hidden="true" focusable="false">
                          <path d="M4 15c3-3-2-5 1-8s-1-4 1-6M11 15c3-3-2-5 1-8M18 15c3-3-2-5 1-7" />
                        </svg>
                      )}
                    </span>
                  </label>
                ))}
              </div>
            </fieldset>

            <div className="b7-odds-leverbracket">
              <button
                type="button"
                className="b7-odds-lever"
                onClick={pullLever}
                disabled={capReached}
                aria-label="Pull the lever — print one piece"
              >
                <span className="b7-odds-leverart" key={`lever-${pullTick}`} aria-hidden="true">
                  <svg viewBox="0 0 84 108" focusable="false">
                    <rect x="10" y="86" width="64" height="14" rx="4" fill="#35322D" stroke="#23201C" strokeWidth="1.8" />
                    <circle cx="26" cy="88" r="4" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                    <circle cx="58" cy="88" r="4" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                    <g className="b7-odds-leverarm">
                      <line x1="30" y1="86" x2="54" y2="22" stroke="#23201C" strokeWidth="6" strokeLinecap="round" />
                      <circle cx="55" cy="18" r="11" fill="#C8462F" stroke="#23201C" strokeWidth="1.8" />
                      <path d="M48 17c4-3 9-3 14 0" fill="none" stroke="#FBF7EE" strokeWidth="2" strokeLinecap="round" opacity="0.7" />
                      <circle cx="30" cy="86" r="6" fill="#B4842C" stroke="#23201C" strokeWidth="1.6" />
                    </g>
                  </svg>
                </span>
                <span className="b7-odds-leverlabel">Pull the lever — print one piece</span>
              </button>
              {capReached && <p className="b7-odds-capnote">{CAP_NOTE}</p>}
            </div>
          </div>

          <div ref={checkTabRef} tabIndex={-1} className={checkTabClass} role="status" aria-live="polite">
            <span className="b7-odds-tabthread b7-odds-tabthread-l" aria-hidden="true" />
            <span className="b7-odds-tabthread b7-odds-tabthread-r" aria-hidden="true" />
            {solved ? (
              <p className="b7-odds-checkreveal">
                <MintTick className="b7-inline-tick" /> {CHECK_REVEAL}
              </p>
            ) : (
              <>
                <p className="b7-odds-checkprompt">{CHECK_PROMPT}</p>
                <p className="b7-odds-checknudge">{guess && checkWrong ? CHECK_NUDGE : ""}</p>
              </>
            )}
          </div>
        </div>

        <div className="b7-odds-outcol">
          <div className="b7-odds-mouth" aria-hidden="true">
            <span className="b7-odds-mouthlabel">OUT</span>
            <span className="b7-odds-mouthslot" />
          </div>

          <div className="b7-odds-strip" role="group" aria-label={`Printed strip: ${strip.join(" ")}`}>
            {oldSlips.map(({ piece, index }) => (
              <span key={`old-${index}-${piece}`} className="b7-odds-piece is-old">
                {piece}
                <ScissorsMark className="b7-odds-cutmark" />
              </span>
            ))}
            <div
              key={`win-${pullTick}`}
              className={`b7-odds-window${pullTick > 0 ? " is-shift" : ""}`}
            >
              <div className="b7-odds-brace" aria-hidden="true">
                <span className="b7-odds-rivet b7-odds-rivet-l" />
                <span className="b7-odds-bracelabel">8 seats in view</span>
                <span className="b7-odds-rivet b7-odds-rivet-r" />
              </div>
              <div className="b7-odds-pieces">
                {windowSlips.map(({ piece, index }) => {
                  const newest = index === strip.length - 1;
                  return (
                    <span
                      key={`${index}-${piece}`}
                      className={`b7-odds-piece${newest ? " is-newest" : ""}${
                        newest && pulls > 0 ? " is-fresh" : ""
                      }`}
                    >
                      {piece}
                      {newest && (
                        <span key={`flag-${pullTick}`} className="b7-odds-flag" aria-hidden="true">
                          <svg viewBox="0 0 16 18" focusable="false">
                            <path d="M3 1v16" stroke="#23201C" strokeWidth="1.6" strokeLinecap="round" />
                            <path d="M3 2h11l-3 4 3 4H3z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" strokeLinejoin="round" />
                          </svg>
                        </span>
                      )}
                    </span>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="b7-odds-ticks" aria-hidden="true">
            <span className="b7-odds-ticks-label">8 seats in view</span>
            <span className="b7-odds-tickrow">
              {Array.from({ length: WINDOW }, (_, i) => (
                <span key={i} className={`b7-odds-tick${i >= fallen ? " is-filled" : ""}`} />
              ))}
            </span>
          </div>

          <div className="b7-odds-controls">
            <span className="b7-odds-chip">seed {seed}</span>
            <button type="button" className="b7-odds-btn" onClick={newSeed}>
              New seed
            </button>
            <button type="button" className="b7-odds-btn" onClick={resetStrip}>
              Reset strip
            </button>
            <span className="b7-odds-pullcount">pull {pulls} / 6</span>
          </div>

          <p className="b7-odds-note">{CARD_NOTE}</p>
        </div>
      </div>

      <p className="b7-bridge">It writes lines. Now make it answer you.</p>
      <div className="b7-sr" role="status" aria-live="polite">
        {live}
      </div>
    </div>
  );
}
