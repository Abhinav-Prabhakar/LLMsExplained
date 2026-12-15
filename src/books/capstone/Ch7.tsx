import { useId, useState, type CSSProperties } from "react";
import { CLOTH, type BookNo } from "./pocket";
import { MintTick, TinyPress } from "./parts";
import "./book.css";

interface Experiment {
  id: string;
  title: string;
  book: BookNo;
  cloth: string;
  line: string;
  watch: string;
}

const EXPERIMENTS: Experiment[] = [
  {
    id: "primer",
    title: "More primer",
    book: "04",
    cloth: CLOTH["04"],
    line: "Add more kinds of lines to the proof sheets.",
    watch: "A drop in loss and fewer one-track replies.",
  },
  {
    id: "block",
    title: "Third block",
    book: "03",
    cloth: CLOTH["03"],
    line: "Stack one more block on the press.",
    watch: "4,872 more knobs (17,160 total) and slower turns.",
  },
  {
    id: "window",
    title: "Wider window",
    book: "07",
    cloth: CLOTH["07"],
    line: "Stretch the context from 8 seats to 16.",
    watch: "192 more knobs in the seat table (12,480 total) and a longer memory.",
  },
  {
    id: "test",
    title: "Test it hard",
    book: "06",
    cloth: CLOTH["06"],
    line: "Write ten test prompts and try to break the reply wrapper.",
    watch: "A judge that passes nonsense it should catch.",
  },
];

const RUBRIC = [
  "I can name what each of the six parts does.",
  "I can trace a piece from tape to odds.",
  "I can explain how a loss becomes a nudge.",
  "I can set temperature and say why a strip changes.",
  "I can turn a raw continuation into a replied slip.",
  "I can read a bad strip and pick the station to check first.",
];

const RUBRIC_PROMPT = "Tick what you can do. Six ticks arm the stamp.";
const PAD_TITLE = "Next bench — tear one off";
const BENCH_LABEL = "On your bench";
const BENCH_EMPTY = "Torn cards land here.";
const LOCKED_NOTE = "Tick all six lines to unlock the stamp.";
const READY_NOTE = "Six of six. The stamp is armed.";
const STAMP_READY_MSG = "Six of six ticked. The stamp is ready.";
const STAMPED_MSG = "Certificate stamped: Tiny GPT assembler.";
const CLOSING = "You built a small machine that writes. The next one is yours to size.";

const OPEN_WORDS = ["", "One", "Two", "Three", "Four", "Five", "Six"];
const THREAD_COLOURS = [
  CLOTH["01"],
  CLOTH["02"],
  CLOTH["03"],
  CLOTH["04"],
  CLOTH["05"],
  CLOTH["06"],
];

function openPhrase(open: number): string {
  return `${OPEN_WORDS[open]} line${open === 1 ? "" : "s"} open. Stamp tucked away.`;
}

export default function Ch7() {
  const uid = useId();
  const noteId = `${uid}-stamp-note`;

  const [ticks, setTicks] = useState<Set<number>>(() => new Set());
  const [torn, setTorn] = useState<Set<string>>(() => new Set());
  const [stamped, setStamped] = useState(false);
  const [cleared, setCleared] = useState(false);
  const [pressKey, setPressKey] = useState(0);
  const [live, setLive] = useState<{ msg: string; n: number }>({ msg: "", n: 0 });

  const count = ticks.size;
  const ready = count === RUBRIC.length;
  const open = RUBRIC.length - count;

  function announce(msg: string) {
    setLive((prev) => ({ msg, n: prev.n + 1 }));
  }

  function toggleTick(i: number) {
    const next = new Set(ticks);
    const wasOn = next.has(i);
    if (wasOn) next.delete(i);
    else next.add(i);
    setTicks(next);

    if (wasOn) {
      const removed = stamped;
      if (stamped) {
        setStamped(false);
        setCleared(true);
      }
      const left = RUBRIC.length - next.size;
      if (removed) {
        announce(`${next.size} of 6 ticked. ${openPhrase(left)}`);
      } else {
        announce(`${next.size} of 6 ticked.`);
      }
    } else {
      if (next.size === RUBRIC.length) {
        setCleared(false);
        announce(STAMP_READY_MSG);
      } else {
        announce(`${next.size} of 6 ticked.`);
      }
    }
  }

  function pressStamp() {
    if (!ready) return;
    setStamped(true);
    setCleared(false);
    setPressKey((k) => k + 1);
    announce(STAMPED_MSG);
  }

  function toggleCard(card: Experiment) {
    const next = new Set(torn);
    if (next.has(card.id)) {
      next.delete(card.id);
      setTorn(next);
      announce(`${card.title} back on the pad.`);
    } else {
      next.add(card.id);
      setTorn(next);
      announce(`${card.title} pinned to your bench.`);
    }
  }

  const tornCards = EXPERIMENTS.filter((c) => torn.has(c.id));
  const disabledNote = stamped
    ? "Stamped. Press again to re-thunk."
    : ready
      ? READY_NOTE
      : cleared
        ? openPhrase(open)
        : LOCKED_NOTE;
  const stampLabel = stamped ? "Stamped · Book 07" : "Press the stamp";

  return (
    <div className="b7-ch b7-stamp">
      <div className="b7-stamp-copy">
        <p className="b7-handline">You assembled a small machine that writes.</p>
        <p className="b7-body">
          The press is small on purpose. Every knob and seat is something you can point to and explain. Tear
          off the next experiment you want to try, tick the six things you can now do, then press the stamp.
          Keep the fold-out sheet nearby. When someone asks how a language model writes, you have a bench, a
          page, and a straight answer.
        </p>
      </div>

      <div className="b7-stamp-workbench">
        <div className="b7-stamp-padcol">
          <div className="b7-stamp-pad">
            <div className="b7-stamp-spiral" aria-hidden="true">
              <span className="b7-stamp-wire" />
              {Array.from({ length: 9 }, (_, i) => (
                <span key={i} className="b7-stamp-ring" />
              ))}
            </div>
            <div className="b7-stamp-padhead">
              <h3 className="b7-stamp-padtitle">{PAD_TITLE}</h3>
              <div className="b7-stamp-padholes" aria-hidden="true" />
            </div>

            <div className="b7-stamp-cards">
              {EXPERIMENTS.map((card) => {
                const isTorn = torn.has(card.id);
                return (
                  <button
                    key={card.id}
                    type="button"
                    className={`b7-stamp-card${isTorn ? " is-torn" : ""}`}
                    style={{ "--b7-cloth": card.cloth } as CSSProperties}
                    aria-pressed={isTorn}
                    aria-label={
                      isTorn
                        ? `${card.title} — torn off, on your bench. Activate to return it to the pad.`
                        : `${card.title}: ${card.line} Watch for: ${card.watch} Tear off.`
                    }
                    onClick={() => toggleCard(card)}
                  >
                    {!isTorn ? (
                      <span key="full" className="b7-stamp-cardfull">
                        <span className="b7-stamp-cardtop">
                          <span className="b7-stamp-cardtab" aria-hidden="true">
                            {card.book}
                          </span>
                          <span className="b7-stamp-cardtitle">{card.title}</span>
                        </span>
                        <span className="b7-stamp-cardline">{card.line}</span>
                        <span className="b7-stamp-cardwatch">
                          <b>Watch for:</b> {card.watch}
                        </span>
                        <span className="b7-stamp-tearline" aria-hidden="true">
                          <svg className="b7-stamp-perf" viewBox="0 0 220 8" preserveAspectRatio="none" focusable="false">
                            <path d="M0 4q5.5-4 11 0t11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0 11 0" />
                          </svg>
                          <span className="b7-stamp-tearword">
                            tear here
                            <svg viewBox="0 0 22 12" focusable="false">
                              <path d="M1 6h17M13 2l5 4-5 4" />
                            </svg>
                          </span>
                        </span>
                      </span>
                    ) : (
                      <span key="stub" className="b7-stamp-cardstub">
                        <span className="b7-stamp-stubtab" aria-hidden="true">
                          {card.book}
                        </span>
                        <span className="b7-stamp-stubtitle">{card.title}</span>
                        <span className="b7-stamp-stubnote">torn off · on your bench</span>
                        <span className="b7-stamp-stubreturn">tap to put back</span>
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="b7-stamp-bench">
            <p className="b7-stamp-benchlabel" aria-hidden="true">
              {BENCH_LABEL}
            </p>
            <div className="b7-stamp-benchstrip" aria-live="off">
              {tornCards.length === 0 && <span className="b7-stamp-bunchempty">{BENCH_EMPTY}</span>}
              {tornCards.map((card) => (
                <span
                  key={card.id}
                  className="b7-stamp-benchslip"
                  style={{ "--b7-cloth": card.cloth } as CSSProperties}
                >
                  <span className="b7-stamp-benchpin" aria-hidden="true" />
                  <span className="b7-stamp-benchslipbook" aria-hidden="true">
                    {card.book}
                  </span>
                  <span className="b7-stamp-benchsliptitle">{card.title}</span>
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="b7-stamp-certcol">
          <div className="b7-stamp-certwrap">
            <span className={`b7-stamp-peek${stamped ? " is-out" : ""}`} aria-hidden="true">
              <svg viewBox="0 0 54 74" focusable="false">
                <path d="M4 2h46l-9 14 9 14H4z" fill="#F6D64A" stroke="#23201C" strokeWidth="2" strokeLinejoin="round" />
                <path d="M11 11h22M11 17h15" stroke="#23201C" strokeWidth="1.5" strokeLinecap="round" opacity="0.55" />
              </svg>
            </span>

            <section className="b7-stamp-cert" aria-label="Tiny GPT assembler certificate">
              <span className="b7-stamp-ribbon" aria-hidden="true">
                <svg viewBox="0 0 36 62" focusable="false">
                  <path d="M2 0h32v56l-16-11L2 56z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" strokeLinejoin="round" />
                  <path d="M9 8h18" stroke="#23201C" strokeWidth="1.4" strokeLinecap="round" opacity="0.55" />
                  <circle cx="18" cy="30" r="5.5" fill="none" stroke="#23201C" strokeWidth="1.4" />
                </svg>
              </span>

              <div className="b7-stamp-threads" aria-hidden="true">
                {THREAD_COLOURS.map((c, i) => (
                  <span key={c} className="b7-stamp-thread" style={{ backgroundColor: c, "--b7-i": i } as CSSProperties} />
                ))}
                <span className="b7-stamp-knot" />
              </div>

              <p className="b7-stamp-certhead">Field Notes · Lending Library</p>
              <h3 className="b7-stamp-certtitle">Tiny GPT assembler</h3>
              <p className="b7-stamp-certline">
                This certifies that <span className="b7-stamp-blank">____________</span> assembled every part
                of Pocket GPT: 96 pieces · 8 seats · 2 blocks · 12,288 knobs
              </p>

              <p className="b7-stamp-rubricprompt">{RUBRIC_PROMPT}</p>
              <div className="b7-stamp-rubric" role="group" aria-label="Self-check rubric">
                {RUBRIC.map((line, i) => {
                  const on = ticks.has(i);
                  return (
                    <button
                      key={line}
                      type="button"
                      className={`b7-stamp-tickrow${on ? " is-on" : ""}`}
                      aria-pressed={on}
                      onClick={() => toggleTick(i)}
                    >
                      <span className="b7-stamp-checkbox" aria-hidden="true">
                        {on && (
                          <svg key={`tick-${i}`} viewBox="0 0 28 26" focusable="false">
                            <path d="M3 14l7 8L26 3" />
                          </svg>
                        )}
                      </span>
                      <span className="b7-stamp-ticktext">{line}</span>
                    </button>
                  );
                })}
              </div>

              <div className="b7-stamp-certbottom">
                <div className={`b7-stamp-target${stamped ? " is-stamped" : ""}`}>
                  {!stamped && (
                    <span className="b7-stamp-ghost">
                      <svg viewBox="0 0 140 140" aria-hidden="true" focusable="false">
                        <circle cx="70" cy="70" r="64" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="6 7" strokeLinecap="round" />
                      </svg>
                      <span className="b7-stamp-here">stamp here</span>
                    </span>
                  )}
                  {stamped && (
                    <span key={`mark-${pressKey}`} className="b7-stamp-inkwrap">
                      <svg className="b7-stamp-ink" viewBox="0 0 164 164" aria-hidden="true" focusable="false">
                        <defs>
                          <path id="b7-stamp-arctop" d="M34 84a50 50 0 1 1 100 0" fill="none" />
                          <path id="b7-stamp-arcbot" d="M34 84a50 50 0 0 0 100 0" fill="none" />
                        </defs>
                        <g className="b7-stamp-inkbody">
                          <circle cx="84" cy="84" r="67" fill="none" stroke="currentColor" strokeWidth="6" opacity="0.92" />
                          <circle cx="35" cy="84" r="2.2" fill="currentColor" />
                          <circle cx="133" cy="84" r="2.2" fill="currentColor" />
                          <path d="M84 103l2.2 3-2.2 3-2.2-3z" fill="currentColor" opacity="0.85" />
                          <text className="b7-stamp-arctext" fontSize="12.4" letterSpacing="1.1">
                            <textPath href="#b7-stamp-arctop" startOffset="50%" textAnchor="middle">
                              TINY GPT ASSEMBLER
                            </textPath>
                          </text>
                          <text className="b7-stamp-arctext" fontSize="10.4" letterSpacing="0.9">
                            <textPath href="#b7-stamp-arcbot" startOffset="50%" textAnchor="middle">
                              FIELD NOTES · BOOK 07
                            </textPath>
                          </text>
                          {/* press mark */}
                          <g fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                            <rect x="68" y="57" width="32" height="21" rx="3.5" />
                            <path d="M79 57v-7h10v7" />
                            <circle cx="84" cy="45" r="4.6" />
                            <path d="M71 65c8 4 18 4 26 0" strokeWidth="2" strokeDasharray="2.5 3" />
                            <circle cx="84" cy="70" r="4.4" fill="none" />
                            <path d="M84 70l4-3.6" strokeWidth="1.8" />
                          </g>
                          {/* small open book mark */}
                          <g fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M72 99c4.5-2.4 8-2.4 12 0 4-2.4 7.5-2.4 12 0v11c-4.5-2.2-8-2.2-12 0-4-2.2-7.5-2.2-12 0z" />
                            <path d="M84 99v11" strokeWidth="1.6" />
                          </g>
                          {/* uneven ink voids */}
                          <g fill="#FBF7EE" opacity="0.85">
                            <ellipse cx="31" cy="60" rx="4" ry="1.8" transform="rotate(24 31 60)" />
                            <ellipse cx="132" cy="106" rx="3.4" ry="1.5" transform="rotate(-32 132 106)" />
                            <ellipse cx="104" cy="22" rx="3.2" ry="1.3" transform="rotate(-12 104 22)" />
                            <circle cx="52" cy="136" r="2.1" />
                            <circle cx="118" cy="44" r="1.7" />
                          </g>
                        </g>
                        {/* three tiny ink specks */}
                        <g className="b7-stamp-specks">
                          <circle className="b7-stamp-speck b7-stamp-speck-1" cx="155" cy="38" r="2.4" fill="currentColor" />
                          <path className="b7-stamp-speck b7-stamp-speck-2" d="M9 118c2.6-1.6 5 .6 4 3.2-1.2 3-6 1.2-4-3.2z" fill="currentColor" />
                          <circle className="b7-stamp-speck b7-stamp-speck-3" cx="144" cy="141" r="1.8" fill="currentColor" />
                        </g>
                      </svg>
                    </span>
                  )}
                </div>

                <div className="b7-stamp-pressart" aria-hidden="true">
                  <TinyPress />
                </div>
              </div>
            </section>
          </div>

          <div className="b7-stamp-armwrap">
            <button
              type="button"
              className={`b7-stamp-bigbtn${ready ? " is-ready" : ""}${stamped ? " is-stamped" : ""}`}
              onClick={pressStamp}
              disabled={!ready}
              aria-describedby={noteId}
              aria-label={stampLabel}
            >
              <span key={`stamp-${pressKey}`} className={`b7-stamp-bigart${pressKey > 0 ? " is-thunking" : ""}`} aria-hidden="true">
                <svg viewBox="0 0 128 108" focusable="false">
                  <ellipse cx="64" cy="99" rx="47" ry="6.5" fill="rgba(35,32,28,0.14)" />
                  <rect x="24" y="74" width="80" height="22" rx="6" fill="#35322D" stroke="#23201C" strokeWidth="2" />
                  <rect x="31" y="78" width="66" height="10" rx="3" fill="#23201C" opacity="0.6" />
                  <path d="M37 83h54" stroke="#B4842C" strokeWidth="1.6" strokeDasharray="3 5" strokeLinecap="round" opacity="0.85" />
                  <g className="b7-stamp-bigrubber">
                    <rect x="32" y="60" width="64" height="15" rx="5" fill="#B4842C" stroke="#23201C" strokeWidth="2" />
                    <path d="M38 70.5h52" stroke="#23201C" strokeWidth="1.3" strokeDasharray="2 3.5" strokeLinecap="round" opacity="0.55" />
                    <rect x="51" y="51" width="26" height="10" rx="3" fill="#E7C98C" stroke="#23201C" strokeWidth="2" />
                    <path
                      d="M55 51V37c0-4-8-5-8-14 0-8 7.5-14 17-14s17 6 17 14c0 9-8 10-8 14v14z"
                      fill="#35322D"
                      stroke="#23201C"
                      strokeWidth="2"
                      strokeLinejoin="round"
                    />
                    <path d="M53 24c5-4.5 15-4.5 21 0" fill="none" stroke="#8d8478" strokeWidth="2" strokeLinecap="round" opacity="0.7" />
                  </g>
                </svg>
              </span>
              <span className="b7-stamp-biglabel">
                {stamped && <MintTick className="b7-stamp-bigcheck" />}
                {stampLabel}
              </span>
            </button>
            <p id={noteId} className={`b7-stamp-note${ready ? " is-ready" : ""}`}>
              {disabledNote}
            </p>
          </div>
        </div>
      </div>

      {stamped && (
        <p key={`closing-${pressKey}`} className="b7-bridge b7-stamp-closing">
          {CLOSING}
        </p>
      )}

      <div className="b7-sr" role="status" aria-live="polite">
        {live.msg && <span key={live.n}>{live.msg}</span>}
      </div>
    </div>
  );
}
