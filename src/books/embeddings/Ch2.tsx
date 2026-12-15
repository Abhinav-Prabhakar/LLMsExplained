import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { roughRect } from "../../lib/rough";
import {
  CANONICAL_SLIPS,
  ID_OF,
  LEDGER,
  fmtSigned,
  rowOf,
  speak,
} from "./data";
import { Bridge, RoughPaths, WithNotches } from "./parts";
import "./book.css";

const INITIAL_LIVE =
  "Five slips on the spike. Tap a slip to look it up in the ledger.";

const SLIP_FEEDBACK: Record<string, string> = {
  the: "the → 41. Tag 41.",
  "␣un": "␣un → 5. Short piece, small address — don't read anything into it.",
  believ: "believ → 8. Tag 8.",
  able: "able → 3. Tag 3.",
  "␣bread":
    "␣bread → 12. Tag 12. Five tags, one per slip. Five numbers: one address per slip.",
};

const CHECK_REVEAL =
  "None. The row belongs to the piece; the number only says where to find it. A bigger address is just a different hook, not a bigger or better row.";
const CHECK_NUDGE =
  "A tag is an address. Renumbering the hook doesn't repaint the row hanging on it.";
const CHECK_NUDGE_AFTER =
  "The row's numbers are unchanged — only its shelf address moved.";

type CheckChoice = "the" | "hammer" | "bread" | "none";

export default function Ch2() {
  const [tagged, setTagged] = useState<string[]>([]);
  const [sorted, setSorted] = useState(false);
  const [active, setActive] = useState<string | null>(null);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);
  const [focusKey, setFocusKey] = useState<string | null>(null);
  const [tagPulse, setTagPulse] = useState(0);
  const [checkPick, setCheckPick] = useState<CheckChoice | null>(null);
  const [checkRevealed, setCheckRevealed] = useState(false);
  const [checkPulse, setCheckPulse] = useState(0);

  const slipRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const sortRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!focusKey) return;
    if (focusKey === "__sort") {
      if (sortRef.current && !sortRef.current.disabled) sortRef.current.focus();
    } else {
      const el = slipRefs.current[focusKey];
      if (el && !el.disabled) el.focus();
    }
    setFocusKey(null);
  }, [focusKey, tagged]);

  const allTagged = tagged.length === CANONICAL_SLIPS.length;
  const sortAvailable = tagged.length >= 2;

  const ordered = useMemo(() => {
    if (!sorted) return tagged;
    return [...tagged].sort((a, b) => ID_OF[a] - ID_OF[b]);
  }, [tagged, sorted]);

  const activeRowIdx = active
    ? LEDGER.findIndex((entry) => entry.piece === active)
    : -1;

  const tagSlip = (piece: string) => {
    if (tagged.includes(piece)) return;
    const nextTagged = [...tagged, piece];
    const nextAll = nextTagged.length === CANONICAL_SLIPS.length;
    setTagged(nextTagged);
    setActive(piece);
    setTagPulse((p) => p + 1);

    const fb = SLIP_FEEDBACK[piece];
    setFeedback(fb);
    if (nextAll) {
      setLive(`${speak(fb)} Sort by number is now available.`);
    } else {
      setLive(speak(fb));
    }

    // Focus the next untagged slip in DOM order; if none, the sort switch.
    const nextUntagged = CANONICAL_SLIPS.find((p) => !nextTagged.includes(p));
    const nextFocus = nextUntagged ?? (nextTagged.length >= 2 ? "__sort" : null);
    if (nextFocus) setFocusKey(nextFocus);
  };

  const toggleSort = () => {
    if (!sortAvailable) return;
    const nextSorted = !sorted;
    setSorted(nextSorted);
    if (nextSorted) {
      const sortedList = [...tagged].sort((a, b) => ID_OF[a] - ID_OF[b]);
      const liveList = sortedList.map((p) => `${speak(p)} ${ID_OF[p]}`).join(", ");
      setFeedback("Sorted by address. Same five slips, no longer a sentence.");
      setLive(`Sorted by address: ${liveList}.`);
    } else {
      const readOrder = CANONICAL_SLIPS.filter((p) => tagged.includes(p));
      const reading = readOrder.map((p) => p.replace(/^␣/, "")).join(" ");
      const full = allTagged ? "the unbelievable bread" : reading;
      setFeedback(`Back in reading order: ${full}.`);
      setLive(`Back in reading order: ${full}.`);
    }
  };

  const startOver = () => {
    setTagged([]);
    setSorted(false);
    setActive(null);
    setFeedback("");
    setLive(INITIAL_LIVE);
    setFocusKey(CANONICAL_SLIPS[0]);
  };

  const orderedSlots =
    ordered.length < CANONICAL_SLIPS.length
      ? [...ordered, ...Array.from({ length: CANONICAL_SLIPS.length - ordered.length }, () => null)]
      : ordered;

  const readingStrip = (() => {
    if (tagged.length === 0) {
      return <span className="b2-ch2-strip-empty">tag each slip</span>;
    }
    if (sorted) {
      return (
        <span className="b2-ch2-strip-sorted">
          {ordered.map((p, i) => (
            <span key={p} className="b2-ch2-strip-piece">
              {i > 0 && <span className="b2-ch2-strip-sep"> | </span>}
              <WithNotches text={p} />
            </span>
          ))}
        </span>
      );
    }
    if (allTagged) {
      return (
        <span className="b2-ch2-strip-reading">
          {CANONICAL_SLIPS.map((p) => (
            <WithNotches key={p} text={p} />
          ))}
        </span>
      );
    }
    const readOrder = CANONICAL_SLIPS.filter((p) => tagged.includes(p));
    return (
      <span className="b2-ch2-strip-reading">
        {readOrder.map((p, i) => (
          <span key={p}>
            {i > 0 && <span className="b2-ch2-strip-gap"> </span>}
            <WithNotches text={p} />
          </span>
        ))}
      </span>
    );
  })();

  const pickCheck = (choice: CheckChoice) => {
    setCheckPick(choice);
    setCheckPulse((p) => p + 1);
    if (choice === "none") {
      setCheckRevealed(true);
      setLive(CHECK_REVEAL);
    } else {
      setLive(checkRevealed ? `${CHECK_NUDGE} ${CHECK_NUDGE_AFTER}` : CHECK_NUDGE);
    }
  };

  const checkRows: Array<{
    id: CheckChoice;
    word: string;
    rest: ReactNode;
  }> = [
    {
      id: "the",
      word: "the",
      rest: (
        <>
          <span className="b2-ch2-checksmall">41</span>
          <span className="b2-ch2-checknums">
            {rowOf("the").slice(0, 3).map((v) => fmtSigned(v)).join(", ")}, …
          </span>
        </>
      ),
    },
    {
      id: "hammer",
      word: "␣hammer",
      rest: (
        <>
          <span className="b2-ch2-checksmall">19</span>
          <span className="b2-ch2-checknums">
            {rowOf("␣hammer").slice(0, 3).map((v) => fmtSigned(v)).join(", ")}, …
          </span>
        </>
      ),
    },
    {
      id: "bread",
      word: "␣bread",
      rest: (
        <>
          <span className="b2-ch2-checksmall">
            12 <span aria-hidden="true">→</span> 50,256
          </span>
          <span className="b2-ch2-checknums">
            {rowOf("␣bread").slice(0, 3).map((v) => fmtSigned(v)).join(", ")}, …
          </span>
        </>
      ),
    },
  ];

  const ledgerFrame = useMemo(
    () =>
      roughRect(1, 1, 342, 434, {
        seed: "b2-220-ledger-frame",
        stroke: "#6e675e",
        strokeWidth: 1.5,
        roughness: 1.4,
      }),
    []
  );

  return (
    <div className="b2-root b2-ch2">
      {/* Scene: spike | ledger | order line */}
      <div className="b2-ch2-scene">
        {/* Left: order spike */}
        <div className="b2-ch2-spike">
          <div className="b2-ch2-spike-head" aria-hidden="true" />
          <div className="b2-ch2-spike-list" role="group" aria-label="Slips on the order spike">
            {CANONICAL_SLIPS.map((piece) => {
              const isTagged = tagged.includes(piece);
              return (
                <button
                  key={piece}
                  ref={(el) => {
                    slipRefs.current[piece] = el;
                  }}
                  type="button"
                  className={`b2-ch2-slipbtn${isTagged ? " is-tagged" : ""}`}
                  disabled={isTagged}
                  aria-label={
                    isTagged
                      ? `${speak(piece)} tagged ${ID_OF[piece]}`
                      : `Look up ${speak(piece)} in the ledger`
                  }
                  onClick={() => tagSlip(piece)}
                >
                  <span className="b2-ch2-punched" aria-hidden="true" />
                  <span className="b2-ch2-slipword">
                    <WithNotches text={piece} />
                  </span>
                  {isTagged && (
                    <span className="b2-ch2-sliptagstate" aria-hidden="true">
                      ✓ tagged
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <div className="b2-ch2-spike-foot" aria-hidden="true" />
        </div>

        {/* Centre: open ledger */}
        <div className="b2-ch2-ledgerwrap">
          <p className="b2-hand b2-ch2-handline">Look up the slip. Stamp its tag.</p>
          <div className="b2-ch2-ledger">
            <svg
              className="b2-ch2-ledgerbg"
              viewBox="0 0 344 436"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <rect x="2" y="2" width="340" height="432" rx="3" fill="#fcf8ee" />
              <RoughPaths paths={ledgerFrame} />
              <g stroke="#4e735f" strokeWidth="1.3" opacity="0.65">
                <line x1="74" y1="20" x2="74" y2="414" />
                <line x1="126" y1="20" x2="126" y2="414" opacity="0.5" />
                <line x1="24" y1="54" x2="320" y2="50" />
                <line x1="24" y1="54" x2="72" y2="55" strokeWidth="2" />
              </g>
              <g fill="none" stroke="rgba(35,32,28,0.35)" strokeWidth="1.2">
                <path d="M20 24 C 100 20 210 26 322 22" />
              </g>
              {/* coffee ring */}
              <g fill="none" stroke="rgba(143,106,43,0.34)" strokeWidth="2.4">
                <circle cx="286" cy="388" r="31" />
                <circle cx="284" cy="390" r="29" strokeWidth="1" opacity="0.6" />
              </g>
              {/* door doodle with 41 */}
              <g transform="translate(270 62)" fill="none" stroke="#6e675e" strokeWidth="1.4">
                <rect x="0" y="0" width="22" height="32" rx="1" />
                <circle cx="17" cy="17" r="1.5" fill="#6e675e" />
                <path d="M-10 16 H-2 M-7 11 L-12 16 L-7 21" />
              </g>
            </svg>

            <div className="b2-ch2-ledgerhead" aria-hidden="true">
              <span>ID</span>
              <span>slip</span>
            </div>
            <span className="b2-ch2-doordoodle" aria-hidden="true">
              41
            </span>

            {/* red bracket over rows 6 ␣giant and 41 the via side annotation */}
            <div className="b2-ch2-ledgerrows" role="table" aria-label="Shelf ledger excerpt">
              <span
                className={`b2-ch2-pointer${activeRowIdx >= 0 ? " is-down" : ""}`}
                style={{ top: activeRowIdx >= 0 ? `calc(${activeRowIdx} * var(--b2-ch2-rowh))` : "0px" }}
                aria-hidden="true"
              >
                <span className="b2-ch2-pointerknob" />
              </span>
              {LEDGER.map((entry) => {
                const isActive = active === entry.piece;
                return (
                  <div
                    key={entry.id}
                    role="row"
                    className={`b2-ch2-ledgerrow${isActive ? " is-active" : ""}`}
                  >
                    <span role="cell" className="b2-ch2-ledgerid">
                      {entry.id}
                    </span>
                    <span role="cell" className="b2-ch2-ledgerpiece">
                      <WithNotches text={entry.piece} />
                    </span>
                  </div>
                );
              })}
            </div>

            <div className="b2-ch2-bracket" aria-hidden="true">
              <svg viewBox="0 0 18 292" preserveAspectRatio="none">
                <path
                  d="M14 4 C 6 20 6 40 14 64 M14 228 C 6 250 6 270 14 286"
                  fill="none"
                  stroke="#c8462f"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <span className="b2-hand b2-ch2-bracketnote">
              bigger number ≠ bigger thing
            </span>
            <span className="b2-hand b2-ch2-addressnote">
              <svg viewBox="0 0 44 22" aria-hidden="true" focusable="false">
                <path
                  d="M2 16 C 12 6 24 5 38 10"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                />
                <path d="m31 5 8 5-9 4" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              address, not a size
            </span>

            {allTagged && (
              <p className="b2-ch2-mintnote">five numbers: one address per slip.</p>
            )}
          </div>
          <p className="b2-ch2-ledgernote">
            our shelf: 42 slips, 0–41 · GPT-2 small: 50,257 slips, 0–50,256
          </p>
          <p className="b2-ch2-ledgercaption">one row per slip: an address, not a size.</p>
        </div>

        {/* Right: order line, ticket, toggle */}
        <div className="b2-ch2-order">
          <div className="b2-ch2-orderline" aria-live="off">
            <svg className="b2-ch2-twine" viewBox="0 0 164 34" preserveAspectRatio="none" aria-hidden="true">
              <path
                d="M8 22 C 38 12 70 28 108 17 S 146 16 156 20"
                fill="none"
                stroke="#4e735f"
                strokeWidth="2.1"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
              <circle cx="7" cy="22" r="3.4" fill="#d2a545" stroke="#23201c" strokeWidth="1.1" />
              <circle cx="157" cy="20" r="3.4" fill="#d2a545" stroke="#23201c" strokeWidth="1.1" />
            </svg>
            <div className="b2-ch2-orderslots">
              {orderedSlots.map((p, i) =>
                p ? (
                  <span
                    className="b2-ch2-orderslip"
                    key={p}
                    style={{ animationDelay: `${sorted ? i * 60 : 0}ms` }}
                  >
                    <span className="b2-ch2-ordertag" key={`tag-${tagPulse}`}>
                      {ID_OF[p]}
                    </span>
                    <span className="b2-ch2-orderword">
                      <WithNotches text={p} />
                    </span>
                  </span>
                ) : (
                  <span className="b2-ch2-orderslot" key={`slot-${i}`} aria-hidden="true" />
                )
              )}
            </div>
          </div>
          <p className="b2-ch2-ordercaption">
            {allTagged ? (
              sorted ? (
                "ascending by number"
              ) : (
                "reading order"
              )
            ) : (
              <span className="b2-hand">tag each slip</span>
            )}
          </p>

          {allTagged && (
            <div className="b2-ch2-ticket">
              [41, 5, 8, 3, 12]
            </div>
          )}

          <div className="b2-ch2-sortblock">
            <button
              ref={sortRef}
              type="button"
              role="switch"
              aria-checked={sorted}
              disabled={!sortAvailable}
              className={`b2-ch2-switch${sorted ? " is-on" : ""}`}
              onClick={toggleSort}
            >
              <span className="b2-ch2-switchplate" aria-hidden="true">
                <span className="b2-ch2-screw s1" />
                <span className="b2-ch2-screw s2" />
                <span className="b2-ch2-lever" />
                <span className="b2-ch2-switchstate">{sorted ? "on" : "off"}</span>
              </span>
              <span className="b2-hand b2-ch2-switchlabel">sort by number</span>
            </button>
            {!sortAvailable && (
              <p className="b2-ch2-sortwait">tag two slips to switch sorting</p>
            )}
          </div>

          <div className="b2-ch2-sentencestrip">
            <span className="b2-ch2-striplabel">sentence strip</span>
            <div className={`b2-ch2-striptext${sorted ? " is-sorted" : ""}`}>
              {readingStrip}
            </div>
            {sorted && (
              <p className="b2-hand b2-ch2-sortnote">sorted by address: no longer a sentence</p>
            )}
          </div>

          {feedback && (
            <p className="b2-feedback b2-ch2-feedback">
              <WithNotches text={feedback} />
            </p>
          )}

          {(tagged.length > 0 || sorted) && (
            <button type="button" className="b2-link b2-ch2-reset" onClick={startOver}>
              Start over
            </button>
          )}

          {/* Check: torn ledger scrap */}
          <section className="b2-ch2-check" aria-label="Tap the slip whose row changes">
            <div className="b2-ch2-checkpaper">
              <p className="b2-hand b2-ch2-checkprompt">
                <WithNotches text="Renumbered: ␣bread goes from 12 to 50,256." />
              </p>
              <p className="b2-bodytext b2-ch2-checkbody">Tap the slip whose row of numbers changes.</p>
              <div className="b2-ch2-checkopts" role="group" aria-label="Ledger scrap">
                {checkRows.map((row) => {
                  const picked = checkPick === row.id;
                  const wrong = picked && row.id !== "none";
                  return (
                    <button
                      key={row.id}
                      type="button"
                      className={`b2-ch2-checkbtn${picked ? " is-picked" : ""}${
                        picked && row.id !== "none" && checkRevealed ? " is-nudged" : ""
                      }`}
                      aria-pressed={picked}
                      onClick={() => pickCheck(row.id)}
                    >
                      {picked && (
                        <span className="b2-ch2-greenring" aria-hidden="true" />
                      )}
                      <span className="b2-ch2-checkword">
                        <WithNotches text={row.word} />
                      </span>
                      {row.rest}
                      {picked && (
                        <span className="b2-ch2-checkmark" aria-hidden="true">
                          {row.id === "none" ? "✓" : "…"}
                        </span>
                      )}
                      {wrong && (
                        <span key={`w-${checkPulse}`} className="b2-ch2-wobble" aria-hidden="true" />
                      )}
                    </button>
                  );
                })}
                <button
                  type="button"
                  className={`b2-ch2-checkbtn b2-ch2-tornbtn${
                    checkPick === "none" ? " is-picked is-correct" : ""
                  }`}
                  aria-pressed={checkPick === "none"}
                  onClick={() => pickCheck("none")}
                >
                  {checkPick === "none" && (
                    <span className="b2-ch2-greenring" aria-hidden="true" />
                  )}
                  <span className="b2-ch2-checkword">none of them</span>
                  {checkPick === "none" && (
                    <span className="b2-ch2-checkmark" aria-hidden="true">
                      ✓
                    </span>
                  )}
                </button>
              </div>
              <div className="b2-ch2-checkout">
                {checkPick && checkPick !== "none" && (
                  <p className="b2-nudge b2-ch2-checknudge">
                    {CHECK_NUDGE}
                    {checkRevealed ? ` ${CHECK_NUDGE_AFTER}` : ""}
                  </p>
                )}
                {checkRevealed && (
                  <p className="b2-reveal b2-ch2-checkreveal">{CHECK_REVEAL}</p>
                )}
              </div>
            </div>
          </section>
        </div>
      </div>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-prose b2-ch2-prose">
        <p>
          That is the whole job of a token ID: an address on the shelf. On our little shelf{" "}
          <span className="b2-ch2-mono">the</span> is 41 and <WithNotches text="␣giant" /> is 6. The
          bigger number belongs to the smaller word.
        </p>
        <p>
          IDs keep every piece distinct and nothing more. Sort an order by its IDs and the sentence
          falls apart, because addresses carry no meaning.
        </p>
      </div>

      <Bridge>Addresses point at something. Here is what they point at.</Bridge>
    </div>
  );
}
