import { useState, type CSSProperties, type KeyboardEvent } from "react";
import { CLOTH } from "./pocket";
import { MintTick } from "./parts";
import "./book.css";

interface StationDef {
  id: string;
  label: string;
  book: string;
  cloth: string;
  cleanClue: string;
}

const STATIONS: StationDef[] = [
  {
    id: "data",
    label: "Data",
    book: "04",
    cloth: CLOTH["04"],
    cleanClue: "the primer is varied and whole; its lines show up in the output.",
  },
  {
    id: "pieces",
    label: "Pieces",
    book: "02",
    cloth: CLOTH["02"],
    cleanClue: "cutting and joining use the same 96-piece table — no scraps.",
  },
  {
    id: "lr",
    label: "Lr",
    book: "04",
    cloth: CLOTH["04"],
    cleanClue: "loss drops smoothly; training is not the trouble.",
  },
  {
    id: "prompt",
    label: "Prompt",
    book: "06",
    cloth: CLOTH["06"],
    cleanClue: "the tape is wrapped with [user] and [reply] where needed.",
  },
  {
    id: "sampling",
    label: "Sampling",
    book: "05",
    cloth: CLOTH["05"],
    cleanClue: "the picker is not stuck; different pulls give different pieces.",
  },
];

interface StripDef {
  id: string;
  tab: string;
  text: string;
  station: string;
  telltale: string;
  cause: string;
  fix: string;
}

const STRIPS: StripDef[] = [
  {
    id: "one-track",
    tab: "One-track press",
    text: "Every ask comes back about cats and mats. The primer held seven simple lines about cats, dogs, rain and greetings — nothing else.",
    station: "data",
    telltale: "nothing else",
    cause: "The press can only echo its proof sheets.",
    fix: "Add more kinds of lines to the primer, then retrain.",
  },
  {
    id: "scrap",
    tab: "Scrap letters",
    text: "Even lines it saw in training come out as scraps — “th e c at” and stray marks — though the loss fell fine.",
    station: "pieces",
    telltale: "“th e c at”",
    cause: "Cutting and joining disagree.",
    fix: "Join with the same 96-piece table the cutter used; retrain if the table changed.",
  },
  {
    id: "flat",
    tab: "Flat loss",
    text: "Loss creeps from 2.57 to 2.49 after ten turns. The odds barely move.",
    station: "lr",
    telltale: "2.57 to 2.49",
    cause: "The nudge is a whisper.",
    fix: "Raise lr from 0.01 toward 1.0; watch the loss drop.",
  },
  {
    id: "never",
    tab: "Never answers",
    text: "Ask about rain and it carries your words along: “write a line about rain . the dog sat on the mat .”",
    station: "prompt",
    telltale: "the dog sat on the mat .",
    cause: "No chat template, so it only continues.",
    fix: "Clip on [user] and [reply] markers so it continues as a reply.",
  },
  {
    id: "loop",
    tab: "Tidy loop",
    text: "It repeats one tidy line: “the cat sat on the mat . the cat sat on the mat .” The odds look healthy, but the top slip wins every time.",
    station: "sampling",
    telltale: "the top slip wins every time",
    cause: "The picker is too cold.",
    fix: "Warm the dial (0.3 → 1.0) or trim to top-k so the picker can vary.",
  },
];

const DONE_NOTE = "All five traced. Trace first, tweak second.";

const TALLY_PROMPT =
  "Margin tally: of the five bad prints on this bench, how many point at the picker (Sampling)?";
const TALLY_REVEAL =
  "One. Tidy loop is the only picker fault — the dial is too cold. The other four point at Data, Pieces, Lr, and Prompt.";
const TALLY_NUDGE_ZERO =
  "Zero is too low. One strip says the odds look healthy, yet the top slip keeps winning. Which station owns that?";
const TALLY_NUDGE_HIGH =
  "Too many. Only one strip points at the picker — the others trace back to data, pieces, the nudge, and the wrapper.";

function inspect(strip: StripDef, stationId: string) {
  const station = STATIONS.find((s) => s.id === stationId) ?? STATIONS[0];
  if (stationId === strip.station) {
    return {
      correct: true,
      title: strip.cause,
      body: strip.fix,
    };
  }
  return {
    correct: false,
    title: "Clean here",
    body: station.cleanClue,
  };
}

export default function Ch5() {
  const [stripId, setStripId] = useState<string>(STRIPS[0].id);
  const [found, setFound] = useState<Record<string, string>>({});
  const [last, setLast] = useState<{ stationId: string; correct: boolean } | null>(null);
  const [pullKey, setPullKey] = useState(0);

  const [tallyCount, setTallyCount] = useState(0);
  const [tallyMsg, setTallyMsg] = useState("");
  const [tallyOk, setTallyOk] = useState(false);

  const strip = STRIPS.find((s) => s.id === stripId) ?? STRIPS[0];
  const foundCount = Object.keys(found).length;
  const showCause = Boolean(last && last.correct);
  const matchedStation = last?.correct ? STATIONS.find((s) => s.id === last.stationId) : undefined;
  const wrongStation = last && !last.correct ? STATIONS.find((s) => s.id === last.stationId) : undefined;

  function selectStrip(id: string) {
    setStripId(id);
    const saved = found[id];
    if (saved) {
      setLast({ stationId: saved, correct: true });
    } else {
      setLast(null);
    }
  }

  function pullLamp(stationId: string) {
    const res = inspect(strip, stationId);
    setPullKey((k) => k + 1);
    if (res.correct) {
      setFound((prev) => (prev[stripId] ? prev : { ...prev, [stripId]: stationId }));
    }
    setLast({ stationId, correct: res.correct });
  }

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Escape" && last) {
      setLast(null);
    }
  }

  function stepTally(delta: number) {
    const next = Math.max(0, Math.min(5, tallyCount + delta));
    setTallyCount(next);
    setTallyOk(false);
    setTallyMsg(`Tally: ${next} of 5.`);
  }

  function checkTally() {
    if (tallyCount === 1) {
      setTallyOk(true);
      setTallyMsg(TALLY_REVEAL);
    } else {
      setTallyOk(false);
      setTallyMsg(tallyCount === 0 ? TALLY_NUDGE_ZERO : TALLY_NUDGE_HIGH);
    }
  }

  const telltaleIndex = strip.text.indexOf(strip.telltale);
  const hit = Boolean(last?.correct);
  const stripText =
    hit && telltaleIndex >= 0 ? (
      <>
        {strip.text.slice(0, telltaleIndex)}
        <mark className="b7-repair-circled">{strip.telltale}</mark>
        {strip.text.slice(telltaleIndex + strip.telltale.length)}
      </>
    ) : (
      strip.text
    );

  return (
    <div className="b7-ch b7-repair" onKeyDown={onKeyDown}>
      <div className="b7-repair-copy">
        <p className="b7-handline">Bad print? Trace it before you tweak it.</p>
        <p className="b7-body">
          Every bad strip leaves a clue about where to look. Pick a strip from the rack, read what it says,
          then pull the lamp on the station you suspect. A wrong lamp tells you what is clean there. A right
          lamp names the cause and the fix. Work through all five and you will have a habit that outlasts this
          bench.
        </p>
      </div>

      <div className="b7-repair-stage">
        <div className="b7-repair-rackwrap">
          <p className="b7-repair-racklabel">Bad prints</p>
          <div className="b7-repair-rack" role="group" aria-label="Bad prints rack">
            {STRIPS.map((s) => {
              const solved = Boolean(found[s.id]);
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`b7-repair-tab${stripId === s.id ? " is-selected" : ""}`}
                  aria-pressed={stripId === s.id}
                  onClick={() => selectStrip(s.id)}
                >
                  <span className="b7-repair-tabpin" aria-hidden="true" />
                  <span className="b7-repair-tabtext">{s.tab}</span>
                  {solved && <MintTick className="b7-repair-tabtick" />}
                </button>
              );
            })}
          </div>
          {foundCount === STRIPS.length && <p className="b7-repair-done">{DONE_NOTE}</p>}
        </div>

        <div className="b7-repair-tally" aria-label={`faults traced: ${foundCount} of 5`}>
          <div className="b7-repair-boxes" aria-hidden="true">
            {STRIPS.map((s) => (
              <span key={s.id} className={`b7-repair-box${found[s.id] ? " is-ticked" : ""}`}>
                {found[s.id] && (
                  <svg viewBox="0 0 20 20" focusable="false">
                    <path d="M3 11l5 5L17 4" />
                  </svg>
                )}
              </span>
            ))}
          </div>
          <p className="b7-repair-tallytext">faults traced: {foundCount} / 5</p>
        </div>

        <div className="b7-repair-case">
          <div className="b7-repair-mag" aria-hidden="true">
            <svg viewBox="0 0 72 72" focusable="false">
              <circle cx="29" cy="29" r="22" fill="rgba(251,247,238,0.28)" stroke="#B4842C" strokeWidth="5" />
              <circle cx="29" cy="29" r="22" fill="none" stroke="#23201C" strokeWidth="1.4" />
              <path d="M45 45l19 19" stroke="#35322D" strokeWidth="7" strokeLinecap="round" />
              <path d="M45 45l19 19" stroke="#B4842C" strokeWidth="3" strokeLinecap="round" />
              <path d="M17 22c4-7 13-9 20-5" fill="none" stroke="#FBF7EE" strokeWidth="2.4" strokeLinecap="round" opacity="0.7" />
            </svg>
          </div>
          <p className="b7-repair-strip">
            <span className="b7-repair-striplabel" aria-hidden="true">
              {strip.tab}
            </span>
            {stripText}
          </p>
        </div>

        <div className="b7-repair-spool">
          <div className="b7-repair-spoolhead" aria-hidden="true">
            <span className="b7-repair-spoolroll" />
            <span className="b7-repair-spoolword">fixes</span>
          </div>
          <div
            className={`b7-repair-causeslip${showCause ? " is-out" : ""}`}
            role="status"
            aria-live="polite"
          >
            {showCause && (
              <span className="b7-repair-causeinner">
                <span
                  className="b7-repair-causetab"
                  style={{ backgroundColor: matchedStation?.cloth ?? CLOTH["04"] } as CSSProperties}
                  aria-hidden="true"
                >
                  {matchedStation?.book}
                </span>
                <span className="b7-repair-causetext">
                  <span className="b7-repair-causeline">
                    <b>Cause:</b> {strip.cause}
                  </span>
                  <span className="b7-repair-causeline">
                    <b>Fix:</b> {strip.fix}
                  </span>
                </span>
              </span>
            )}
            {wrongStation && <span className="b7-sr">Clean here: {wrongStation.cleanClue}</span>}
          </div>
        </div>

        <div className="b7-repair-linewrap">
          <div className="b7-repair-line" role="group" aria-label="Press stations">
            {STATIONS.map((st) => {
              const lit = Boolean(last?.correct && last.stationId === st.id);
              const clean = Boolean(last && !last.correct && last.stationId === st.id);
              const jiggle = Boolean(last && last.stationId === st.id);
              return (
                <div key={st.id} className={`b7-repair-station${lit ? " is-lit" : ""}${clean ? " is-clean" : ""}`}>
                  <button
                    type="button"
                    className={`b7-repair-lamp${lit ? " is-lit" : ""}${clean ? " is-clean" : ""}`}
                    aria-label={`Inspect ${st.label} (Book ${st.book})`}
                    aria-pressed={lit || clean}
                    onClick={() => pullLamp(st.id)}
                  >
                    <span className="b7-repair-chainwrap" aria-hidden="true">
                      <span
                        key={`${st.id}-${jiggle ? pullKey : 0}`}
                        className={`b7-repair-chain${jiggle ? " is-jiggle" : ""}`}
                      >
                        <svg viewBox="0 0 48 64" focusable="false">
                          <path d="M24 2v18" stroke="#B4842C" strokeWidth="2.2" strokeDasharray="2 3" />
                          <path
                            d="M24 22c-9 0-15 7-15 15 0 7 5 12 11 13v6h8v-6c6-1 11-6 11-13 0-8-6-15-15-15z"
                            fill={lit ? "#F6D64A" : "#FBF7EE"}
                            stroke="#23201C"
                            strokeWidth="1.8"
                            strokeLinejoin="round"
                          />
                          <path d="M19 42c2-4 3-6 5-8s3 4 5 8" fill="none" stroke="#23201C" strokeWidth="1.4" strokeLinecap="round" />
                          <rect x="20" y="54" width="8" height="6" rx="1.4" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                        </svg>
                        {lit && (
                          <span className="b7-repair-checktag">
                            <svg viewBox="0 0 18 18" focusable="false">
                              <rect x="2" y="2" width="14" height="14" rx="2" fill="#BFE3C6" stroke="#23201C" strokeWidth="1.3" />
                              <path d="M5 9l2.7 2.8L13 6" fill="none" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                            </svg>
                          </span>
                        )}
                      </span>
                    </span>
                    <span className="b7-repair-lampname">{st.label}</span>
                    {(lit || clean) && (
                      <span className={`b7-repair-lamptag${lit ? " is-matched" : ""}`}>
                        {lit ? "matched ✓" : "clean"}
                      </span>
                    )}
                  </button>
                  <span
                    className="b7-repair-clothtab"
                    style={{ backgroundColor: st.cloth } as CSSProperties}
                    aria-hidden="true"
                  >
                    {st.book}
                  </span>
                  {clean && <p className="b7-repair-clue">Clean here: {st.cleanClue}</p>}
                </div>
              );
            })}
          </div>
        </div>

        <div className="b7-repair-ticket">
          <span className="b7-repair-clip" aria-hidden="true">
            <svg viewBox="0 0 26 44" focusable="false">
              <path
                d="M8 40V12c0-6 4-9 7-9s7 3 7 9v24M12 40V13c0-3 1.5-5 3-5s3 2 3 5v25"
                fill="none"
                stroke="#6e675e"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
            </svg>
          </span>
          <p className="b7-repair-ticketlabel" aria-hidden="true">
            repair ticket
          </p>
          <p className="b7-repair-ticketprompt">{TALLY_PROMPT}</p>
          <div className="b7-repair-tallyexercise">
            <span className="b7-repair-tallylamp">
              <span
                className="b7-repair-tallytab"
                style={{ backgroundColor: CLOTH["05"] }}
                aria-hidden="true"
              >
                05
              </span>
              Sampling
            </span>
            <div className="b7-repair-tallyrow" role="group" aria-label="Picker fault count">
              <button
                type="button"
                className="b7-repair-stepbtn"
                onClick={() => stepTally(-1)}
                disabled={tallyCount <= 0}
                aria-label="One fewer picker fault"
              >
                −
              </button>
              <output className="b7-repair-tallynum" aria-label={`Picker faults tallied: ${tallyCount}`}>
                {tallyCount}
              </output>
              <button
                type="button"
                className="b7-repair-stepbtn"
                onClick={() => stepTally(1)}
                disabled={tallyCount >= 5}
                aria-label="One more picker fault"
              >
                +
              </button>
              <span className="b7-repair-tallyunit">of 5 bad prints</span>
            </div>
            <button
              type="button"
              className={`b7-repair-checkbtn${tallyOk ? " is-ok" : ""}`}
              onClick={checkTally}
            >
              Check tally
            </button>
          </div>
          <p className="b7-repair-ticketmsg" role="status" aria-live="polite">
            {tallyMsg && (
              <>
                {tallyOk && <MintTick className="b7-inline-tick" />} {tallyMsg}
              </>
            )}
          </p>
        </div>
      </div>

      <p className="b7-bridge">Five faults, one habit: trace before you tweak.</p>
    </div>
  );
}
