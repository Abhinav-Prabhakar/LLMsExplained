import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { roughRect } from "../../lib/rough";
import {
  DEFAULT_ORDER,
  REVERSE_ORDER,
  STAMPS,
  addRows,
  fmtSigned,
  rowOf,
  sentence,
  speak,
  speakVal,
} from "./data";
import { Bridge, MintStamp, RoughPaths, WithNotches } from "./parts";
import "./book.css";

const INITIAL_LIVE =
  "Three slips on clips one, two, three. Swap them, or switch the position stamps on.";

const SWAP_OFF_FEEDBACK =
  "Swapped. Same bag of three rows, different order — and with stamps off, nothing marks which slip came first.";
const SWAP_ON_FEEDBACK =
  "The stamps stayed put. The words changed seats, so every sum changed.";
const STAMP_ON_FEEDBACK =
  "Stamped. Clip 1 always adds the same strip, so dog in first place and dog in third place stop looking alike.";
const REVERSE_STAMP_FEEDBACK =
  "New order, new sums: the stamps stayed on their clips and every word moved under a different strip.";

const TICKET_NUDGE_A =
  "Count the slips: five, not three — the and ␣the are extra pieces.";
const TICKET_NUDGE_C =
  "dog twice is a different bag. Look for the same three slips, reordered.";
const TICKET_REVEAL =
  "B. Same three slips — dog, ␣bites, ␣man — in a different order. With stamps off, the model receives the same bag of rows. A and C have different slips.";

type DragState = {
  index: number;
  startX: number;
  startY: number;
  moved: boolean;
  over: number | null;
} | null;

function isReverse(order: string[]) {
  return order.every((w, i) => w === REVERSE_ORDER[i]);
}

function clipLabel(i: number) {
  return ["one", "two", "three"][i] ?? String(i + 1);
}

export default function Ch5() {
  const [order, setOrder] = useState<string[]>(() => [...DEFAULT_ORDER]);
  const [stampsOn, setStampsOn] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [focusSlot, setFocusSlot] = useState<number | null>(null);
  const [dragUI, setDragUI] = useState<{ from: number; over: number | null } | null>(null);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);

  const [ticketPick, setTicketPick] = useState<"A" | "B" | "C" | null>(null);
  const [twinSolved, setTwinSolved] = useState(false);
  const [ticketWobble, setTicketWobble] = useState<{
    id: "A" | "B" | "C";
    n: number;
  } | null>(null);
  const wobbleTickRef = useRef(0);

  const slotRefs = useRef<Array<HTMLDivElement | null>>([null, null, null]);
  const slipRefs = useRef<Array<HTMLButtonElement | null>>([null, null, null]);
  const dragRef = useRef<DragState>(null);
  const suppressClickRef = useRef(false);

  useEffect(() => {
    if (focusSlot === null) return;
    const el = slipRefs.current[focusSlot] ?? slotRefs.current[focusSlot];
    if (el) el.focus();
    setFocusSlot(null);
  }, [focusSlot, order]);

  const reverseNow = isReverse(order);
  const changed = !order.every((w, i) => w === DEFAULT_ORDER[i]);

  const swapWords = (i: number, j: number) => {
    if (i === j) return;
    const next = [...order];
    [next[i], next[j]] = [next[j], next[i]];
    setOrder(next);
    setPicked(null);
    if (stampsOn) {
      setFeedback(SWAP_ON_FEEDBACK);
      setLive(SWAP_ON_FEEDBACK);
    } else {
      setFeedback(SWAP_OFF_FEEDBACK);
      setLive(SWAP_OFF_FEEDBACK);
    }
  };

  const onSlipActivate = (index: number) => {
    if (picked === null) {
      setPicked(index);
      setLive(
        `Slip ${speak(order[index])} lifted from clip ${clipLabel(index)}. Tap another slip to swap, or use the arrow keys.`
      );
    } else if (picked === index) {
      setPicked(null);
      setLive(`Slip ${speak(order[index])} put back on clip ${clipLabel(index)}.`);
    } else {
      swapWords(picked, index);
    }
  };

  const onSlipClick = (index: number, e: ReactMouseEvent<HTMLButtonElement>) => {
    if (suppressClickRef.current && e.detail > 0) {
      suppressClickRef.current = false;
      return;
    }
    suppressClickRef.current = false;
    onSlipActivate(index);
  };

  const onSlipKeyDown = (index: number, e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const dir = e.key === "ArrowLeft" ? -1 : 1;
      const activeSlot = picked !== null ? picked : index;
      const target = activeSlot + dir;
      if (target < 0 || target >= order.length) return;
      const wasPicked = picked !== null;
      swapWords(activeSlot, target);
      if (wasPicked) setPicked(target);
      setFocusSlot(target);
    } else if (e.key === "Escape") {
      if (picked !== null) {
        e.preventDefault();
        setPicked(null);
        setLive("Slip put down. Back on its clip.");
      }
    }
  };

  const findSlotAt = (clientX: number, clientY: number) => {
    for (let i = 0; i < 3; i++) {
      const el = slotRefs.current[i];
      if (!el) continue;
      const r = el.getBoundingClientRect();
      if (
        clientX >= r.left - 6 &&
        clientX <= r.right + 6 &&
        clientY >= r.top - 6 &&
        clientY <= r.bottom + 6
      ) {
        return i;
      }
    }
    return null;
  };

  const onSlipPointerDown = (index: number, e: ReactPointerEvent<HTMLButtonElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    suppressClickRef.current = false;
    dragRef.current = {
      index,
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
      over: null,
    };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* optional */
    }
  };

  const onSlipPointerMove = (index: number, e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d || d.index !== index) return;
    if (Math.hypot(e.clientX - d.startX, e.clientY - d.startY) > 8) {
      d.moved = true;
      const over = findSlotAt(e.clientX, e.clientY);
      d.over = over;
      setDragUI({ from: index, over });
    }
  };

  const onSlipPointerUp = (index: number, e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    dragRef.current = null;
    setDragUI(null);
    if (!d || d.index !== index || !d.moved) return;
    suppressClickRef.current = true;
    const over = findSlotAt(e.clientX, e.clientY) ?? d.over;
    if (over !== null && over !== index) {
      swapWords(index, over);
    }
  };

  const onSlipPointerCancel = () => {
    dragRef.current = null;
    setDragUI(null);
  };

  const toggleStamps = () => {
    const next = !stampsOn;
    setStampsOn(next);
    if (next) {
      if (reverseNow) {
        const sums = order.map((w, i) => addRows(rowOf(w), STAMPS[i]));
        setFeedback(REVERSE_STAMP_FEEDBACK);
        setLive(
          `Clip one ${order[0].replace(/^␣/, "")}: ${sums[0]
            .slice(0, 3)
            .map((v) => speakVal(v))
            .join(", ")}. Clip two ${order[1].replace(/^␣/, "")}: ${sums[1]
            .slice(0, 3)
            .map((v) => speakVal(v))
            .join(", ")}. Clip three ${order[2].replace(/^␣/, "")}: ${sums[2]
            .slice(0, 3)
            .map((v) => speakVal(v))
            .join(", ")}.`
        );
      } else {
        setFeedback(STAMP_ON_FEEDBACK);
        setLive(STAMP_ON_FEEDBACK);
      }
    } else {
      setFeedback("");
      setLive("Stamps off: same bag of three rows — no order.");
    }
  };

  const resetOrder = () => {
    setOrder([...DEFAULT_ORDER]);
    setPicked(null);
    setFeedback("");
    setLive("Order reset to dog bites man.");
    setFocusSlot(0);
  };

  const pickTicket = (id: "A" | "B" | "C") => {
    setTicketPick(id);
    if (id === "B") {
      setTwinSolved(true);
      setTicketWobble(null);
      setLive(speak(TICKET_REVEAL));
    } else {
      wobbleTickRef.current += 1;
      setTicketWobble({ id, n: wobbleTickRef.current });
      if (id === "A") {
        setLive(speak(TICKET_NUDGE_A));
      } else {
        setLive(TICKET_NUDGE_C);
      }
    }
  };

  const stripFrame = useMemo(
    () =>
      roughRect(1.5, 1.5, 585, 41, {
        seed: "b2-250-readingstrip",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.4,
      }),
    []
  );

  const readingText = sentence(order);
  const biteNote = reverseNow;

  const mobileStrips = order.map((word, i) => {
    const row = rowOf(word);
    const stamp = STAMPS[i];
    const sum = addRows(row, stamp);
    return { word, i, row, stamp, sum };
  });

  return (
    <div className="b2-root b2-ch5">
      <p className="b2-hand b2-ch5-handline">Swap the slips, then flip the stamps on.</p>

      <div className="b2-ch5-scene">
        <div className="b2-ch5-railzone">
          <span className="b2-hand b2-ch5-clipnote">
            clip number = position
            <svg viewBox="0 0 28 20" aria-hidden="true" focusable="false">
              <path
                d="M3 4 C 11 4 15 9 23 15"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
              <path d="m17 8 7 8-9 1" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <span className="b2-hand b2-ch5-rownote">the same row, just moved</span>
          <span className="b2-hand b2-ch5-rowsstamps">rows + stamps</span>

          <div className="b2-ch5-railbar" aria-hidden="true">
            <svg viewBox="0 0 600 18" preserveAspectRatio="none">
              <defs>
                <linearGradient id="b2-ch5-railgrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor="#f2dfaa" />
                  <stop offset="0.45" stopColor="#d2a545" />
                  <stop offset="1" stopColor="#a27b34" />
                </linearGradient>
              </defs>
              <rect x="2" y="4" width="596" height="10" rx="4" fill="url(#b2-ch5-railgrad)" stroke="#23201c" strokeWidth="1.5" />
              <circle cx="12" cy="9" r="2.4" fill="#8f6a2b" />
              <circle cx="588" cy="9" r="2.4" fill="#8f6a2b" />
            </svg>
          </div>

          <div className="b2-ch5-slots">
            {order.map((word, i) => {
              const row = rowOf(word);
              const stamp = STAMPS[i];
              const sum = addRows(row, stamp);
              const isPicked = picked === i;
              const isDragTarget = dragUI && dragUI.over === i && dragUI.from !== i;
              const isDragging = dragUI && dragUI.from === i;
              return (
                <div
                  key={i}
                  className={`b2-ch5-slot${isDragTarget ? " is-dragtarget" : ""}${
                    isDragging ? " is-dragging" : ""
                  }`}
                  ref={(el) => {
                    slotRefs.current[i] = el;
                  }}
                >
                  <div className="b2-ch5-clip" aria-hidden="true">
                    <svg viewBox="0 0 44 46" className="b2-ch5-clipwire">
                      <path
                        d="M12 2 C 20 6 14 12 22 16 C 30 20 22 26 28 30"
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                      />
                      <rect x="8" y="24" width="28" height="18" rx="3" fill="#d2a545" stroke="#23201c" strokeWidth="1.6" />
                      <path d="M13 28 H31" stroke="rgba(255,250,232,0.65)" strokeWidth="1.8" strokeLinecap="round" />
                    </svg>
                    <span className="b2-ch5-clipnum">{i + 1}</span>
                  </div>

                  <button
                    ref={(el) => {
                      slipRefs.current[i] = el;
                    }}
                    type="button"
                    className={`b2-ch5-slip${isPicked ? " is-picked" : ""}${
                      stampsOn ? " is-stamped" : ""
                    }`}
                    aria-pressed={isPicked}
                    aria-label={`Clip ${i + 1}: slip ${speak(word)}. ${
                      isPicked ? "Picked up." : "Press Enter to pick up, or use left and right arrows to swap."
                    }`}
                    onClick={(e) => onSlipClick(i, e)}
                    onPointerDown={(e) => onSlipPointerDown(i, e)}
                    onPointerMove={(e) => onSlipPointerMove(i, e)}
                    onPointerUp={(e) => onSlipPointerUp(i, e)}
                    onPointerCancel={onSlipPointerCancel}
                    onKeyDown={(e) => onSlipKeyDown(i, e)}
                  >
                    <span className="b2-ch5-word">
                      <WithNotches text={word} />
                    </span>

                    <span className="b2-ch5-slipnums">
                      <span className="b2-ch5-slipline is-row">
                        <span className="b2-ch5-linelabel">row</span>
                        <span className="b2-ch5-cells">
                          {row.slice(0, 3).map((v, k) => (
                            <span className="b2-ch5-cell" key={k}>
                              {fmtSigned(v)}
                            </span>
                          ))}
                          <span className="b2-ch5-ellipsis" aria-hidden="true">
                            …
                          </span>
                        </span>
                      </span>

                      {stampsOn ? (
                        <>
                          <span className="b2-ch5-slipline is-stamp">
                            <span className="b2-ch5-linelabel">+ stamp</span>
                            <span className="b2-ch5-cells">
                              {stamp.slice(0, 3).map((v, k) => (
                                <span className="b2-ch5-cell" key={k}>
                                  {fmtSigned(v)}
                                </span>
                              ))}
                              <span className="b2-ch5-ellipsis" aria-hidden="true">
                                …
                              </span>
                            </span>
                          </span>
                          <span className="b2-ch5-slipline is-sum">
                            <span className="b2-ch5-linelabel">= sum</span>
                            <span className="b2-ch5-cells">
                              {sum.slice(0, 3).map((v, k) => (
                                <span className="b2-ch5-cell" key={k}>
                                  {fmtSigned(v)}
                                </span>
                              ))}
                              <span className="b2-ch5-ellipsis" aria-hidden="true">
                                …
                              </span>
                            </span>
                          </span>
                        </>
                      ) : (
                        <span className="b2-ch5-clipq">clip ?</span>
                      )}
                    </span>
                  </button>

                  <div className="b2-ch5-mobileswaps">
                    <button
                      type="button"
                      className="b2-ch5-swapbtn"
                      disabled={i === 0}
                      aria-label={`Move slip at clip ${i + 1} left`}
                      onClick={() => swapWords(i, i - 1)}
                    >
                      ◀
                    </button>
                    <button
                      type="button"
                      className="b2-ch5-swapbtn"
                      disabled={i === order.length - 1}
                      aria-label={`Move slip at clip ${i + 1} right`}
                      onClick={() => swapWords(i, i + 1)}
                    >
                      ▶
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* compact strip rows, shown at <=420px */}
        <div className="b2-ch5-striprows">
          {mobileStrips.map(({ word, i, row, stamp, sum }) => (
            <div className="b2-ch5-striprow" key={i}>
              <span className="b2-ch5-striphead">
                clip {i + 1} · <WithNotches text={word} />
              </span>
              <span className="b2-ch5-stripnums">
                <span className="b2-ch5-stripgroup">
                  <span className="b2-ch5-striplabel">row</span>{" "}
                  {row.slice(0, 3).map((v, k) => (
                    <span key={k}>{fmtSigned(v)} </span>
                  ))}
                  <span aria-hidden="true">…</span>
                </span>
                {stampsOn && (
                  <>
                    <span className="b2-ch5-stripgroup">
                      <span className="b2-ch5-striplabel">+ stamp</span>{" "}
                      {stamp.slice(0, 3).map((v, k) => (
                        <span key={k}>{fmtSigned(v)} </span>
                      ))}
                      <span aria-hidden="true">…</span>
                    </span>
                    <span className="b2-ch5-stripgroup">
                      <span className="b2-ch5-striplabel">=</span>{" "}
                      {sum.slice(0, 3).map((v, k) => (
                        <span key={k}>{fmtSigned(v)} </span>
                      ))}
                      <span aria-hidden="true">…</span>
                    </span>
                  </>
                )}
              </span>
            </div>
          ))}
        </div>

        {/* reading strip */}
        <div className="b2-ch5-readingwrap">
          <svg className="b2-ch5-readingbg" viewBox="0 0 588 44" preserveAspectRatio="none" aria-hidden="true">
            <rect x="1.5" y="1.5" width="585" height="41" rx="2" fill="#fffdf7" />
            <RoughPaths paths={stripFrame} />
          </svg>
          <span className="b2-ch5-readinglabel">reading strip</span>
          <span className="b2-ch5-readingtext" aria-live="off">
            {readingText}
          </span>
          {biteNote && (
            <>
              <svg className="b2-ch5-dogbite" viewBox="0 0 62 44" aria-hidden="true" focusable="false">
                <path
                  d="M10 30 C 8 16 18 8 30 10 C 38 11 44 16 46 24 L 54 26 L 47 30 C 45 36 38 39 30 38 C 22 37 14 35 10 30 Z"
                  fill="none"
                  stroke="#c8462f"
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
                <circle cx="37" cy="20" r="1.7" fill="#c8462f" />
                <path d="M12 17 C 16 12 22 10 28 10" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" />
                <path d="M22 38 l3-6 3 5 3-6 3 5" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span className="b2-hand b2-ch5-samenote">same slips, new meaning</span>
            </>
          )}
        </div>

        <div className="b2-ch5-under">
          <div className="b2-ch5-underleft">
            <button
              type="button"
              role="switch"
              aria-checked={stampsOn}
              className={`b2-ch5-switch${stampsOn ? " is-on" : ""}`}
              onClick={toggleStamps}
            >
              <span className="b2-ch5-switchplate" aria-hidden="true">
                <span className="b2-ch5-screw s1" />
                <span className="b2-ch5-screw s2" />
                <span className="b2-ch5-switchlever" />
                <span className="b2-ch5-switchoff">off</span>
                <span className="b2-ch5-switchon">on</span>
              </span>
              <span className="b2-hand b2-ch5-switchlabel">position stamps</span>
            </button>

            <div className="b2-ch5-tornslip">
              <span className="b2-ch5-tornfold" aria-hidden="true" />
              <p className="b2-hand b2-ch5-tornmain">input = word row + clip stamp</p>
            </div>
          </div>

          <div className="b2-ch5-underright">
            <div className="b2-ch5-bracketnote">
              <svg viewBox="0 0 22 48" preserveAspectRatio="none" aria-hidden="true">
                <path
                  d="M18 3 C 6 10 6 18 18 24 M18 24 C 6 30 6 38 18 45"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
              </svg>
              <p className="b2-hand b2-ch5-brackettext">
                {stampsOn
                  ? "stamps on: each clip leaves its mark"
                  : "stamps off: same bag of 3 rows — no order"}
              </p>
            </div>
            {feedback && <p className="b2-feedback b2-ch5-feedback">{feedback}</p>}
          </div>
        </div>

        <p className="b2-ch5-footnote">
          GPT-2 small keeps 1,024 position stamps, 0–1,023.
        </p>
      </div>

      {/* Check: spot-the-twin */}
      <section className="b2-ch5-check" aria-label="Which ticket is the twin?">
        <p className="b2-hand b2-ch5-checkprompt">Which ticket is the twin?</p>
        <p className="b2-ch5-checkbody">
          Stamps are off. Tap the order the model cannot tell apart from dog bites man.
        </p>
        <div className="b2-ch5-tickets">
          {(
            [
              { id: "A", text: "the dog bites the man" },
              { id: "B", text: "man bites dog" },
              { id: "C", text: "dog bites dog" },
            ] as const
          ).map((ticket) => {
            const selected = ticketPick === ticket.id;
            const isTwin = ticket.id === "B" && twinSolved;
            const wobbling =
              ticketWobble && ticketWobble.id === ticket.id
                ? ticketWobble.n % 2 === 1
                  ? " is-wobble-a"
                  : " is-wobble-b"
                : "";
            return (
              <button
                key={ticket.id}
                type="button"
                className={`b2-ch5-ticket${selected ? " is-selected" : ""}${
                  isTwin ? " is-twin" : ""
                }${wobbling}`}
                aria-pressed={selected}
                onClick={() => pickTicket(ticket.id)}
              >
                <span className="b2-ch5-ticketletter">{ticket.id}</span>
                <span className="b2-ch5-tickettext">{ticket.text}</span>
                {isTwin && (
                  <>
                    <span className="b2-ch5-twinbracket" aria-hidden="true" />
                    <MintStamp className="b2-ch5-twinstamp" aria-hidden="true">
                      twin
                    </MintStamp>
                  </>
                )}
              </button>
            );
          })}
        </div>
        <div className="b2-ch5-checkout">
          {ticketPick === "A" && (
            <p className="b2-nudge b2-ch5-checknudge">
              <WithNotches text={TICKET_NUDGE_A} />
            </p>
          )}
          {ticketPick === "C" && <p className="b2-nudge b2-ch5-checknudge">{TICKET_NUDGE_C}</p>}
          {twinSolved && (
            <p className="b2-reveal b2-ch5-checkreveal">
              <WithNotches text={TICKET_REVEAL} />
            </p>
          )}
        </div>
      </section>

      {(changed || picked !== null) && (
        <div className="b2-ch5-resetrow">
          {changed && (
            <button type="button" className="b2-link" onClick={resetOrder}>
              Reset order
            </button>
          )}
        </div>
      )}

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-prose b2-ch5-prose">
        <p>
          Each clip owns a position: 1, 2, 3. On its own, a slip's row knows nothing about where it
          hangs. With stamps off, dog bites man and man bites dog hand the model the very same three
          rows.
        </p>
        <p>
          Switch the stamps on and every slip gains a small extra strip, one pattern per position,
          added number by number. Now the order survives.
        </p>
      </div>

      <Bridge>Order is settled. But one word in two sentences still needs a closer look.</Bridge>
    </div>
  );
}
