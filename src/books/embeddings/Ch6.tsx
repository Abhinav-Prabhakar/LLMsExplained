import {
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import { roughRect } from "../../lib/rough";
import {
  COATS,
  GAPS,
  ID_OF,
  LEVER_NOTES,
  SAY_VALUES,
  SHELF_BANK,
  TICKETS,
  ZERO_HALF_NOTE,
  fmt2,
  speakVal,
  type SayValue,
} from "./data";
import { Bridge, MintStamp, RoughPaths, WithNotches } from "./parts";
import "./book.css";

const TICKET_IDS = ["A", "B"] as const;
type TicketId = (typeof TICKET_IDS)[number];

const PREDICTION_REVEAL =
  "Stays the same. The shelf row never moves. What changes is the coat it hands on after attention: neighbours mix their rows in.";
const PREDICTION_EXTRA =
  'Look at the card labelled "never moves" — that is the shelf row. You spotted the coat changing, which is the next layer\'s work.';
const FULL_MIX_FEEDBACK =
  "Full mix. On the shelf they share one row; in a sentence their coats part.";

function spokenCoats(vals: number[]) {
  return vals.map((v) => speakVal(v, 2)).join(", ");
}

function coatName(ticket: TicketId) {
  return ticket === "A" ? "River-bank coat" : "Bank-loan coat";
}

const INITIAL_LIVE = `Ticket A: a river bank floods. Neighbours' say is 100 percent. The river-bank coat is ${spokenCoats(
  COATS.A[100]
)}.`;

export default function Ch6() {
  const [ticket, setTicket] = useState<TicketId>("A");
  const [say, setSay] = useState<SayValue>(100);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);
  const [zeroFlipped, setZeroFlipped] = useState(false);
  const [flipDir, setFlipDir] = useState<"down" | "up" | null>(null);

  const [prediction, setPrediction] = useState<"changes" | "stays" | null>(null);
  const [cornerOpen, setCornerOpen] = useState(false);

  const sayRef = useRef<SayValue>(100);
  const lastSayRef = useRef<string>("");
  const ticketRef = useRef<TicketId>("A");

  const announceSay = (value: SayValue, currentTicket: TicketId) => {
    if (value === 0) {
      setFeedback("");
      setLive(
        "Neighbours' say 0 percent. Both coats equal the shelf row. The coats are identical."
      );
      return;
    }
    if (value === 100) {
      setFeedback(FULL_MIX_FEEDBACK);
      setLive(
        `${FULL_MIX_FEEDBACK} ${coatName(currentTicket)} ${spokenCoats(
          COATS[currentTicket][100]
        )}.`
      );
      return;
    }
    setFeedback("");
    setLive(
      `Neighbours' say ${value} percent. ${coatName(
        currentTicket
      )} ${spokenCoats(COATS[currentTicket][value])}. Gap between the coats ${
        GAPS[value]
      }.`
    );
  };

  const commitSay = () => {
    const value = sayRef.current;
    const key = `${ticketRef.current}-${value}`;
    if (lastSayRef.current === key) return;
    lastSayRef.current = key;
    announceSay(value, ticketRef.current);
  };

  const onSayInput = (raw: number) => {
    const next = (SAY_VALUES.includes(raw as SayValue) ? raw : 100) as SayValue;
    if (next !== 0) {
      setZeroFlipped(false);
    } else if (sayRef.current !== 0) {
      setZeroFlipped(false);
    }
    sayRef.current = next;
    setSay(next);
    lastSayRef.current = "";
  };

  const flipTicket = (next: TicketId) => {
    if (next === ticketRef.current) return;
    ticketRef.current = next;
    setTicket(next);
    setFlipDir(next === "B" ? "down" : "up");
    lastSayRef.current = "";
    const curSay = sayRef.current;
    setZeroFlipped(curSay === 0);
    setFeedback(TICKETS[next].feedback);
    if (curSay === 0) {
      setLive(
        `Ticket ${next} active. Neighbours' say 0 percent. Both coats equal the shelf row. The coats are identical.${
          ZERO_HALF_NOTE ? ` ${ZERO_HALF_NOTE}` : ""
        }`
      );
    } else {
      setLive(
        `Ticket ${next} active. Neighbours' say ${curSay} percent. ${coatName(
          next
        )}: ${spokenCoats(COATS[next][curSay])}.`
      );
    }
  };

  const onTicketKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      flipTicket("A");
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      flipTicket("B");
    }
  };

  const choosePrediction = (choice: "changes" | "stays") => {
    setPrediction(choice);
    setCornerOpen(true);
    if (choice === "stays") {
      setLive(`${PREDICTION_REVEAL} Exactly.`);
    } else {
      setLive(`${PREDICTION_EXTRA} ${PREDICTION_REVEAL}`);
    }
  };

  const toggleCorner = () => {
    const next = !cornerOpen;
    setCornerOpen(next);
    setLive(next ? "Corner lifted." : "Corner folded down.");
  };

  const noteFrame = useMemo(
    () =>
      roughRect(2, 2, 330, 160, {
        seed: "b2-260-predictionnote",
        stroke: "rgba(110,103,94,0.55)",
        strokeWidth: 1.3,
        roughness: 1.5,
      }),
    []
  );

  return (
    <div className="b2-root b2-ch6">
      <p className="b2-hand b2-ch6-handline">Flip the ticket. Watch the coat change.</p>

      <div className="b2-ch6-scene">
        <div className="b2-ch6-ticketscol">
          <div
            className="b2-ch6-tickets"
            data-flip={flipDir ?? undefined}
            role="group"
            aria-label="Two order tickets. Use left and right arrows to flip."
            onKeyDown={onTicketKeyDown}
          >
            <svg className="b2-ch6-ticketline" viewBox="0 0 380 20" preserveAspectRatio="none" aria-hidden="true">
              <path
                d="M6 12 C 70 4 130 16 196 9 S 310 6 374 11"
                fill="none"
                stroke="#4e735f"
                strokeWidth="2"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
            </svg>

            {TICKET_IDS.map((id) => {
              const active = ticket === id;
              const info = TICKETS[id];
              return (
                <button
                  key={id}
                  type="button"
                  className={`b2-ch6-ticket is-${id}${active ? " is-active" : " is-inactive"}`}
                  aria-pressed={active}
                  aria-label={`Ticket ${id}: ${info.sentence}. ${info.coatLabel}.`}
                  onClick={() => flipTicket(id)}
                >
                  <span className="b2-ch6-ticketclip" aria-hidden="true" />
                  <span className="b2-ch6-cells">
                    {info.cells.map((_, i) => {
                      if (i === 2) {
                        return (
                          <span className="b2-ch6-cell is-bank" key={i}>
                            <WithNotches text={info.cells[i]} />
                            {active && (
                              <span className="b2-ch6-lens" aria-hidden="true">
                                <svg viewBox="0 0 92 92" focusable="false">
                                  <ellipse cx="50" cy="70" rx="22" ry="7" fill="rgba(35,32,28,0.16)" transform="rotate(-28 50 70)" />
                                  <path d="M47 48 L68 76" stroke="#b7935f" strokeWidth="7" strokeLinecap="round" />
                                  <path d="M46 49 L66 75" stroke="#e0c69a" strokeWidth="3.4" strokeLinecap="round" />
                                  <path d="M51 55 l6 9 M54 53 l6 9" stroke="#4e735f" strokeWidth="1.6" strokeLinecap="round" />
                                  <circle cx="36" cy="34" r="22" fill="rgba(191,227,198,0.36)" stroke="#d2a545" strokeWidth="6" />
                                  <circle cx="36" cy="34" r="22" fill="none" stroke="#23201c" strokeWidth="1.5" />
                                  <path d="M24 24 C 29 17 39 15 47 20" fill="none" stroke="rgba(255,255,255,0.8)" strokeWidth="3" strokeLinecap="round" />
                                </svg>
                              </span>
                            )}
                          </span>
                        );
                      }
                      return (
                        <span className="b2-ch6-cell" key={i}>
                          <WithNotches text={info.cells[i]} />
                        </span>
                      );
                    })}
                  </span>

                  <svg
                    className="b2-ch6-rays"
                    viewBox="0 0 380 84"
                    preserveAspectRatio="none"
                    style={{ opacity: active ? say / 100 : 0 }}
                    aria-hidden="true"
                    focusable="false"
                  >
                    <g
                      fill="none"
                      stroke={id === "A" ? "#2f5d8c" : "#d9b021"}
                      strokeWidth="2.1"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    >
                      <path pathLength={1} d="M92 24 C 92 10 132 4 154 18 C 174 30 186 32 198 34" />
                      <path pathLength={1} d="m189 34 11 1-4-9" />
                      <path pathLength={1} d="M98 46 C 104 26 142 22 166 36" opacity="0.85" />
                      <path pathLength={1} d="m160 38 8 1-3-7" opacity="0.85" />
                      <path pathLength={1} d="M292 22 C 290 8 250 4 226 20 C 210 30 200 32 190 34" />
                      <path pathLength={1} d="m197 34 -10 2 3-10" />
                      <path pathLength={1} d="M286 48 C 278 28 240 22 214 38" opacity="0.85" />
                      <path pathLength={1} d="m220 39 -8 2 3-8" opacity="0.85" />
                    </g>
                  </svg>

                  <span className="b2-ch6-company">{info.company}</span>
                  <span className={`b2-ch6-tickettag is-${id}`}>{info.coatLabel}</span>
                  {!active && <span className="b2-ch6-fold" aria-hidden="true" />}
                </button>
              );
            })}
          </div>

          {feedback && (
            <p className="b2-feedback b2-ch6-feedback">
              <WithNotches text={feedback} />
            </p>
          )}
        </div>

        <div className="b2-ch6-inspector">
          <div className="b2-ch6-shelfcard">
            <span className="b2-ch6-tack" aria-hidden="true" />
            <div className="b2-ch6-cardhead">
              <span className="b2-ch6-cardword">
                <WithNotches text="␣bank" />
              </span>
              <span className="b2-ch6-cardid">{ID_OF["␣bank"]}</span>
            </div>
            <div className="b2-ch6-grid4 b2-ch6-shelfgrid">
              {SHELF_BANK.map((v, i) => (
                <span className="b2-ch6-shelfcell" key={i}>
                  {fmt2(v)}
                </span>
              ))}
            </div>
            <p className="b2-hand b2-ch6-shelflabel">shelf row — never moves</p>
          </div>

          <div className="b2-ch6-coats">
            {TICKET_IDS.map((id) => {
              const vals = COATS[id][say];
              const active = ticket === id;
              return (
                <div
                  key={id}
                  className={`b2-ch6-coat is-${id}${active ? " is-active" : " is-inactive"}`}
                >
                  <p className="b2-hand b2-ch6-coatlabel">{TICKETS[id].stripLabel}</p>
                  <div className="b2-ch6-grid4 b2-ch6-coatgrid">
                    {vals.map((v, i) => {
                      const changed = Math.abs(v - SHELF_BANK[i]) > 0.004;
                      return (
                        <span
                          className={`b2-ch6-coatcell${changed ? " is-changed" : ""}`}
                          key={i}
                        >
                          <span className="b2-ch6-coatval">{fmt2(v)}</span>
                        </span>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>

          <p className="b2-hand b2-ch6-gap">gap between the coats: {GAPS[say]}</p>
          <p className="b2-hand b2-ch6-mixlabel">shelf row + neighbours' mix</p>

          {say === 0 && (
            <div className="b2-ch6-zero">
              <p className="b2-ch6-zeronote">
                0%: both banks wear the plain shelf row. One row, two senses — no way to tell them
                apart.
              </p>
              {zeroFlipped && <p className="b2-ch6-zerohalf">{ZERO_HALF_NOTE}</p>}
            </div>
          )}
        </div>

        <div className="b2-ch6-levercol">
          <div className="b2-ch6-paperslip">
            <p className="b2-hand">coat = shelf row + mix × neighbours</p>
          </div>

          <div className="b2-ch6-lever">
            <span className="b2-ch6-leverplate b2-hand">neighbours' say</span>
            <svg className="b2-ch6-quadrant" viewBox="0 0 300 42" preserveAspectRatio="none" aria-hidden="true">
              <path
                d="M14 34 C 70 4 230 4 286 34"
                fill="none"
                stroke="#8f6a2b"
                strokeWidth="2"
                strokeLinecap="round"
              />
              <path
                d="M14 38 C 70 8 230 8 286 38"
                fill="none"
                stroke="rgba(210,165,69,0.55)"
                strokeWidth="6"
                strokeLinecap="round"
              />
              {SAY_VALUES.map((v) => {
                const t = v / 100;
                const x = 20 + t * 260;
                const y = 34 - Math.sin(t * Math.PI) * 24;
                return (
                  <g key={v}>
                    <circle cx={x} cy={y} r="3" fill={say === v ? "#4e735f" : "#23201c"} />
                    <line x1={x} y1={y} x2={x} y2={y + 6} stroke="#6e675e" strokeWidth="1.2" />
                  </g>
                );
              })}
            </svg>
            <div className="b2-ch6-rangewrap">
              <span
                className="b2-ch6-saybubble"
                style={{ left: `clamp(22px, ${say}%, calc(100% - 22px))` }}
                aria-hidden="true"
              >
                {say}%
              </span>
              <input
                className="b2-ch6-range"
                type="range"
                min={0}
                max={100}
                step={25}
                value={say}
                aria-label="neighbours' say"
                aria-valuetext={`${say} percent`}
                onChange={(e) => onSayInput(Number(e.target.value))}
                onPointerUp={commitSay}
                onBlur={commitSay}
                onKeyUp={(e) => {
                  if (
                    [
                      "ArrowLeft",
                      "ArrowRight",
                      "ArrowUp",
                      "ArrowDown",
                      "Home",
                      "End",
                      "PageUp",
                      "PageDown",
                    ].includes(e.key)
                  ) {
                    commitSay();
                  }
                }}
              />
            </div>
            <div className="b2-ch6-leverticks" aria-hidden="true">
              <span>0</span>
              <span>25</span>
              <span>50</span>
              <span>75</span>
              <span>100%</span>
            </div>
          </div>

          {say > 0 && <p className="b2-hand b2-ch6-levernote">{LEVER_NOTES[say]}</p>}
          <p className="b2-ch6-recipe">
            toy lever: mixes in half of each neighbour's row. Real models do this with attention,
            layer after layer.
          </p>
        </div>
      </div>

      {/* Check: taped-corner prediction note */}
      <section className="b2-ch6-check" aria-label="Prediction note">
        <div className={`b2-ch6-checknote${cornerOpen ? " is-open" : ""}`}>
          <svg className="b2-ch6-notebg" viewBox="0 0 334 164" preserveAspectRatio="none" aria-hidden="true">
            <rect x="2" y="2" width="330" height="160" rx="2" fill="#f8efd9" />
            <RoughPaths paths={noteFrame} />
          </svg>
          <span className="b2-ch6-noteTape" aria-hidden="true" />
          <p className="b2-hand b2-ch6-checkprompt">
            Two tickets, one <WithNotches text="␣bank" />. Does its shelf row change?
          </p>
          <div className="b2-ch6-checkopts" role="group" aria-label="Choose your prediction">
            <button
              type="button"
              className={`b2-ch6-checkopt${prediction === "changes" ? " is-picked" : ""}`}
              aria-pressed={prediction === "changes"}
              onClick={() => choosePrediction("changes")}
            >
              <span className="b2-ch6-checkbox" aria-hidden="true">
                {prediction === "changes" ? "✓" : ""}
              </span>
              <span className="b2-hand">changes</span>
            </button>
            <button
              type="button"
              className={`b2-ch6-checkopt${prediction === "stays" ? " is-picked" : ""}`}
              aria-pressed={prediction === "stays"}
              onClick={() => choosePrediction("stays")}
            >
              <span className="b2-ch6-checkbox" aria-hidden="true">
                {prediction === "stays" ? "✓" : ""}
              </span>
              <span className="b2-hand">stays the same</span>
            </button>
          </div>
          <div
            id="b2-ch6-prediction-reveal"
            className="b2-ch6-checkrevealwrap"
            hidden={!cornerOpen || prediction === null}
          >
            {prediction === "changes" && (
              <p className="b2-nudge b2-ch6-checkextra">{PREDICTION_EXTRA}</p>
            )}
            <p className="b2-reveal b2-ch6-checkreveal">{PREDICTION_REVEAL}</p>
            {prediction === "stays" && (
              <p className="b2-ch6-exactly">
                <MintStamp justCheck className="b2-ch6-exacttick" aria-hidden="true" />
                <span className="b2-hand">exactly</span>
              </p>
            )}
          </div>
          <button
            type="button"
            className={`b2-ch6-flap${cornerOpen ? " is-open" : ""}`}
            aria-expanded={cornerOpen}
            aria-controls="b2-ch6-prediction-reveal"
            aria-label={cornerOpen ? "Fold the taped corner back down" : "Lift the taped corner"}
            onClick={toggleCorner}
          >
            <span className="b2-ch6-flaptape" aria-hidden="true" />
          </button>
        </div>
      </section>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-prose b2-ch6-prose">
        <p>
          On the shelf, <WithNotches text="␣bank" /> has one row. In a sentence its neighbours lend
          it their numbers, so the vector passed on to the next layer leans toward the water or
          toward the lender.
        </p>
        <p>
          That is the door into attention: neighbours decide how much of their row to mix in. Book
          01 showed the mixing; now you see why it matters.
        </p>
      </div>

      <Bridge>You have every piece of the front half. Let's tie them together.</Bridge>
    </div>
  );
}
