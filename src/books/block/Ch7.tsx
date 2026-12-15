import { useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import "./book.css";
import { fmtInt, X0 } from "./data";
import {
  BUILD_CHECK_OPTIONS,
  BUILD_CHECK_REVEAL,
  BUILD_INITIAL_STATUS,
  LOCKED_MESSAGE,
  RUN_FOOTER,
  RUN_LEDGER,
  SUCCESS_STATUS,
  TILES,
  TRAY_START,
  X2,
  buildCheckNudge,
  findJam,
  jamMessage,
  type BuildCheckOption,
  type StationType,
  type TileId,
} from "./assemble";
import { MiniTicks, MintStamp, ToolButton } from "./parts";

type Phase = "assemble" | "jammed" | "proofed";

interface Picked {
  from: "tray" | "slot";
  id: TileId;
  slotIndex?: number;
}

const SLOT_COUNT = 6;
const EMPTY_SLOTS: (TileId | null)[] = Array<TileId | null>(SLOT_COUNT).fill(null);

const DIAGRAM_ARIA = "x → LN → Causal attention → + → LN → MLP → + → out";

function typeClass(type: StationType): string {
  if (type === "+") return "plus";
  return type.toLowerCase();
}

function BlockGlyph({ type }: { type: StationType }) {
  return (
    <svg viewBox="0 0 36 22" className="b3-build-glyph" aria-hidden="true" focusable="false">
      {type === "LN" && (
        <>
          <path d="M4 6c4-4 8 4 12 0s8 4 12 0" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" />
          <path d="M4 11c4-4 8 4 12 0s8 4 12 0" fill="none" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
          <path d="M4 16c4-4 8 4 12 0s8 4 12 0" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeLinecap="round" />
        </>
      )}
      {type === "Attend" && (
        <>
          <path d="M4 18 C 9 3, 20 3, 25 17" fill="none" stroke="#2F5D8C" strokeWidth="2.1" strokeLinecap="round" />
          <path d="M11 19 C 16 8, 25 8, 32 16" fill="none" stroke="#2F5D8C" strokeWidth="2.1" strokeLinecap="round" />
          <circle cx="25" cy="17" r="1.8" fill="#2F5D8C" />
        </>
      )}
      {type === "+" && (
        <>
          <circle cx="18" cy="11" r="8.5" fill="#F6D64A" stroke="#23201C" strokeWidth="1.4" />
          <path d="M18 6.6v8.8M13.6 11h8.8" stroke="#23201C" strokeWidth="2" strokeLinecap="round" />
        </>
      )}
      {type === "MLP" && (
        <>
          {Array.from({ length: 32 }).map((_, i) => (
            <circle
              key={i}
              cx={4 + (i % 8) * 3.8}
              cy={5 + Math.floor(i / 8) * 4}
              r="1.25"
              fill={i % 5 === 1 ? "#C9973F" : "#23201C"}
            />
          ))}
        </>
      )}
    </svg>
  );
}

function FoldIcon() {
  return (
    <svg viewBox="0 0 28 18" className="b3-build-foldicon" aria-hidden="true" focusable="false">
      <g transform="rotate(-18 14 9)">
        <rect x="5" y="6.4" width="18" height="5.2" rx="2.4" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
        <circle cx="6" cy="5.8" r="3.1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
        <circle cx="6" cy="12.2" r="3.1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
        <circle cx="22" cy="5.8" r="3.1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
        <circle cx="22" cy="12.2" r="3.1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
        <rect x="6.2" y="7.5" width="15.6" height="3" rx="1.5" fill="#F4EEE0" />
      </g>
    </svg>
  );
}

function BarHandle() {
  return (
    <svg viewBox="0 0 74 64" className="b3-build-barsvg" aria-hidden="true" focusable="false">
      <rect x="10" y="48" width="54" height="11" rx="4" fill="#C9973F" stroke="#23201C" strokeWidth="1.6" />
      <line x1="17" y1="53.5" x2="57" y2="53.5" stroke="#23201C" strokeWidth="1" strokeDasharray="2 4" opacity="0.6" />
      <path d="M4 59 Q 37 71 70 59" fill="none" stroke="#6E675E" strokeWidth="1.3" strokeDasharray="3 4" />
      <g className="b3-build-bararm">
        <line x1="37" y1="49" x2="37" y2="13" stroke="#8A5C32" strokeWidth="8" strokeLinecap="round" />
        <line x1="37" y1="49" x2="37" y2="13" stroke="#C9973F" strokeWidth="4" strokeLinecap="round" />
        <circle cx="37" cy="12" r="8" fill="#C8462F" stroke="#23201C" strokeWidth="1.8" />
        <circle cx="34.2" cy="9.4" r="2" fill="#FBF7EE" opacity="0.5" />
      </g>
      <circle cx="37" cy="49" r="5.5" fill="#E8C577" stroke="#23201C" strokeWidth="1.6" />
    </svg>
  );
}

export default function Ch7() {
  const [slots, setSlots] = useState<(TileId | null)[]>(EMPTY_SLOTS);
  const [picked, setPicked] = useState<Picked | null>(null);
  const [phase, setPhase] = useState<Phase>("assemble");
  const [jamIndex, setJamIndex] = useState<number | null>(null);
  const [jamKey, setJamKey] = useState(0);
  const [barKey, setBarKey] = useState(0);
  const [runKey, setRunKey] = useState(0);
  const [hasPulled, setHasPulled] = useState(false);
  const [hasProofed, setHasProofed] = useState(false);
  const [status, setStatus] = useState(BUILD_INITIAL_STATUS);
  const [statusNonce, setStatusNonce] = useState(0);

  const [solved, setSolved] = useState(false);
  const [checkMsg, setCheckMsg] = useState("");
  const [checkNonce, setCheckNonce] = useState(0);
  const [boltNudge, setBoltNudge] = useState<number | null>(null);

  const slotRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const revealRef = useRef<HTMLParagraphElement>(null);

  const locked = phase === "proofed";
  const tray = TRAY_START.filter((id) => !slots.includes(id));
  const inHand = picked ? TILES[picked.id] : null;

  const announce = (msg: string) => {
    setStatus(msg);
    setStatusNonce((n) => n + 1);
  };

  const announceLocked = () => {
    setStatus(LOCKED_MESSAGE);
    setStatusNonce((n) => n + 1);
  };

  const focusSlot = (i: number) => {
    window.setTimeout(() => slotRefs.current[i]?.focus(), 30);
  };

  const pickTray = (id: TileId) => {
    if (locked) {
      announceLocked();
      return;
    }
    if (picked?.from === "tray" && picked.id === id) {
      setPicked(null);
      setPhase("assemble");
      setJamIndex(null);
      announce(`${TILES[id].label} put back in the tray.`);
      return;
    }
    setPicked({ from: "tray", id });
    setPhase("assemble");
    setJamIndex(null);
    announce(`Picked up ${TILES[id].label}. Choose a slot.`);
  };

  const clickSlot = (i: number) => {
    if (locked) {
      announceLocked();
      return;
    }
    const existing = slots[i];
    if (!picked) {
      if (!existing) {
        announce(`Slot ${i + 1} is empty. Pick up a station block from the tray.`);
        return;
      }
      setPicked({ from: "slot", id: existing, slotIndex: i });
      setPhase("assemble");
      setJamIndex(null);
      announce(`Picked up ${TILES[existing].label}. Choose a slot.`);
      return;
    }
    if (picked.from === "slot" && picked.slotIndex === i) {
      setPicked(null);
      setPhase("assemble");
      setJamIndex(null);
      announce(`${TILES[picked.id].label} stays in slot ${i + 1}.`);
      return;
    }

    const next = [...slots];
    const moved = picked.id;
    if (picked.from === "slot" && picked.slotIndex !== undefined) {
      const origin = picked.slotIndex;
      const displaced = next[i];
      next[i] = moved;
      next[origin] = displaced;
    } else {
      next[i] = moved;
    }
    setSlots(next);
    setPicked(null);
    setPhase("assemble");
    setJamIndex(null);
    const firstEmpty = next.findIndex((s) => s === null);
    const tail = firstEmpty >= 0 ? ` Slot ${firstEmpty + 1} empty.` : " All six slots filled.";
    announce(`${TILES[moved].label} placed in slot ${i + 1}.${tail}`);
    focusSlot(i);
  };

  const cancelPicked = () => {
    if (!picked) return;
    const label = TILES[picked.id].label;
    setPicked(null);
    setPhase("assemble");
    setJamIndex(null);
    announce(`${label} put back.`);
  };

  const onRootKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape" && picked) {
      e.preventDefault();
      cancelPicked();
    }
  };

  const pull = () => {
    if (locked) {
      announceLocked();
      return;
    }
    setHasPulled(true);
    setBarKey((n) => n + 1);
    const jam = findJam(slots);
    if (jam) {
      setPhase("jammed");
      setJamIndex(jam.index);
      setJamKey((n) => n + 1);
      announce(jamMessage(jam));
      return;
    }
    setPhase("proofed");
    setJamIndex(null);
    setPicked(null);
    setHasProofed(true);
    setRunKey((n) => n + 1);
    announce(SUCCESS_STATUS);
  };

  const reassemble = () => {
    setSlots([...EMPTY_SLOTS]);
    setPicked(null);
    setPhase("assemble");
    setJamIndex(null);
    announce("Chase cleared. Tray reset; the keep card stays.");
  };

  const tryBolt = (opt: BuildCheckOption) => {
    if (solved) return;
    if (opt.type === "Attend" && opt.slot === 2) {
      setSolved(true);
      setBoltNudge(null);
      setCheckMsg(BUILD_CHECK_REVEAL);
      setCheckNonce((n) => n + 1);
      window.setTimeout(() => revealRef.current?.focus(), 70);
      return;
    }
    const nudge = buildCheckNudge(opt.type) ?? "Try another station.";
    setBoltNudge(opt.slot);
    setCheckMsg(nudge);
    setCheckNonce((n) => n + 1);
  };

  const barPose = phase === "proofed" ? "swing" : phase === "jammed" ? "dip" : "rest";
  const proofed = phase === "proofed";

  return (
    <div className="b3-ch b3-build" data-phase={phase} onKeyDown={onRootKeyDown}>
      <p className="b3-hand b3-build-hand">Place six blocks. Pull the bar. Keep the card.</p>

      <div className="b3-build-bench">
        {/* Iron letterpress chase */}
        <section className="b3-build-chasecol" aria-label="Iron letterpress chase">
          <div className={`b3-build-chase${proofed ? " is-proofed" : ""}`}>
            <span className="b3-build-quoin b3-build-quoin--tl" aria-hidden="true" />
            <span className="b3-build-quoin b3-build-quoin--tr" aria-hidden="true" />
            <span className="b3-build-quoin b3-build-quoin--bl" aria-hidden="true" />
            <span className="b3-build-quoin b3-build-quoin--br" aria-hidden="true" />
            <span className="b3-build-plate">pre-LN block</span>

            <div className="b3-build-cap b3-build-cap--in">
              <span className="b3-build-captext">card in: spine 5</span>
              <MiniTicks values={[...X0]} max={15} className="b3-build-capticks" />
            </div>

            <div className="b3-build-slots">
              {slots.map((id, i) => {
                const tile = id ? TILES[id] : null;
                const isOrigin =
                  picked?.from === "slot" && picked.slotIndex === i && picked.id === id;
                return (
                  <button
                    key={i}
                    type="button"
                    ref={(el) => {
                      slotRefs.current[i] = el;
                    }}
                    className={`b3-build-slot${id ? " is-filled" : ""}${isOrigin ? " is-origin" : ""}${
                      jamIndex === i ? " is-jam" : ""
                    }`}
                    aria-label={`Slot ${i + 1}, ${tile ? `holds ${tile.label}` : "empty"}`}
                    onClick={() => clickSlot(i)}
                  >
                    <span className="b3-build-slotnum" aria-hidden="true">
                      {i + 1}
                    </span>
                    {tile ? (
                      <span
                        className={`b3-build-block b3-build-block--slot is-${typeClass(tile.type)}`}
                        aria-hidden="true"
                      >
                        <span className="b3-build-woodgrain" />
                        <BlockGlyph type={tile.type} />
                        <span className="b3-build-blocklabel">{tile.label}</span>
                      </span>
                    ) : (
                      <span className="b3-build-slotempty" aria-hidden="true" />
                    )}
                    {jamIndex === i && (
                      <span key={jamKey} className="b3-build-jamflag" aria-hidden="true">
                        jam!
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="b3-build-cap b3-build-cap--out">
              <span className="b3-build-captext">card out</span>
              <span className={`b3-build-capout${proofed ? " is-fresh" : ""}`}>
                <MiniTicks values={[...X2]} max={15} ghost={!proofed} className="b3-build-capticks" />
                {proofed && <i className="b3-build-capvals">{X2.map(fmtInt).join(" ")}</i>}
              </span>
            </div>

            <span key={runKey} className="b3-build-runner" aria-hidden="true">
              <span className="b3-build-runnerticks" />
            </span>
          </div>
        </section>

        {/* Wooden type tray */}
        <aside className="b3-build-traycol">
          <div className="b3-build-tray" aria-label="Station block tray">
            <div className={`b3-build-inhand${picked ? " is-on" : ""}`}>
              <span className="b3-build-inhandlabel" aria-hidden="true">
                in hand
              </span>
              {inHand ? (
                <span
                  className={`b3-build-block b3-build-block--inhand is-${typeClass(inHand.type)}`}
                  aria-hidden="true"
                >
                  <span className="b3-build-woodgrain" />
                  <BlockGlyph type={inHand.type} />
                  <span className="b3-build-blocklabel">{inHand.label}</span>
                </span>
              ) : (
                <span className="b3-build-inhandempty" aria-hidden="true">
                  —
                </span>
              )}
            </div>
            <div className="b3-build-traygrid">
              {tray.map((id) => {
                const tile = TILES[id];
                const isPicked = picked?.from === "tray" && picked.id === id;
                return (
                  <button
                    key={id}
                    type="button"
                    className={`b3-build-block b3-build-block--tray is-${typeClass(tile.type)}${
                      isPicked ? " is-picked" : ""
                    }`}
                    aria-pressed={isPicked}
                    aria-label={tile.ariaLabel}
                    onClick={() => pickTray(id)}
                  >
                    <span className="b3-build-woodgrain" aria-hidden="true" />
                    <BlockGlyph type={tile.type} />
                    <span className="b3-build-blocklabel">{tile.label}</span>
                  </button>
                );
              })}
              {tray.length === 0 && (
                <span className="b3-build-trayempty" aria-hidden="true">
                  tray empty
                </span>
              )}
            </div>
          </div>
        </aside>

        {/* Press bar handle */}
        <div className="b3-build-barcol">
          <button type="button" className="b3-build-pull" onClick={pull} aria-label="Pull the bar">
            <span key={barKey} className="b3-build-barwrap" data-pose={barPose} aria-hidden="true">
              <BarHandle />
            </span>
            <span className="b3-build-pulltext">Pull the bar</span>
          </button>
          {hasPulled && (
            <ToolButton className="b3-build-reassemble" onClick={reassemble}>
              Reassemble
            </ToolButton>
          )}
        </div>

        {/* Check: engraved bolt strip on the front rail */}
        <div className="b3-build-checkcol">
          <div className="b3-build-check">
            <p className="b3-build-checkprompt">Which single station may read other cards?</p>
            <div className="b3-build-bolts" role="group" aria-label="Six stations on the engraved rail">
              {BUILD_CHECK_OPTIONS.map((opt) => {
                const isRight = solved && opt.slot === 2;
                const isNudged = boltNudge === opt.slot && !solved;
                return (
                  <button
                    key={opt.slot}
                    type="button"
                    className={`b3-build-bolt is-${typeClass(opt.type)}${isRight ? " is-right" : ""}${
                      isNudged ? " is-nudged" : ""
                    }`}
                    aria-label={opt.ariaLabel}
                    onClick={() => tryBolt(opt)}
                  >
                    <span className="b3-build-bolthead" aria-hidden="true">
                      <span className="b3-build-boltslot" />
                    </span>
                    <span className="b3-build-boltlabel">{opt.label}</span>
                    <span className="b3-build-boltnumslot" aria-hidden="true">
                      {opt.slot}
                    </span>
                  </button>
                );
              })}
            </div>
            {solved && (
              <p className="b3-build-checknote" aria-hidden="true">
                reads other cards — left only
              </p>
            )}
            <p
              key={checkNonce || "check-idle"}
              ref={revealRef}
              tabIndex={-1}
              className="b3-build-checkmsg"
              role="status"
              aria-live="polite"
            >
              {checkMsg}
            </p>
          </div>
        </div>
      </div>

      <p key={statusNonce} className="b3-status b3-build-status" role="status" aria-live="polite">
        {status}
      </p>

      {/* Printed paper-roll run ledger + proof card */}
      {proofed && (
        <div key={runKey} className="b3-build-result">
          <div className="b3-build-resultgrid">
            <section className="b3-build-roll" aria-label="Run ledger">
              <div className="b3-build-punchholes" aria-hidden="true">
                {Array.from({ length: 7 }).map((_, i) => (
                  <span key={i} />
                ))}
              </div>
              <div className="b3-build-ledgehead">
                <span>station</span>
                <span>stream page</span>
              </div>
              <ol className="b3-build-ledger">
                {RUN_LEDGER.map((row, idx) => (
                  <li
                    key={row.slot}
                    className="b3-build-ledgerrow"
                    style={{ "--i": idx } as CSSProperties}
                  >
                    <div className="b3-build-lstation">
                      <div className="b3-build-ltopline">
                        <span className="b3-build-lslot">{row.slot}</span>
                        <span className={`b3-build-lbadge is-${typeClass(row.type)}`}>{row.label}</span>
                        <span className="b3-build-lnote">{row.note}</span>
                      </div>
                      {row.type === "LN" && (
                        <span className="b3-build-copyonly">copy only — page untouched</span>
                      )}
                      {row.copyLine && <span className="b3-build-lcopy">{row.copyLine}</span>}
                    </div>
                    <div className="b3-build-lpage">
                      <span className="b3-build-lpagevals">{row.pageLabel}</span>
                    </div>
                  </li>
                ))}
              </ol>
              <p className="b3-build-ledgerfoot">{RUN_FOOTER}</p>
            </section>

            <aside className="b3-build-proofcard" aria-label="Proof card: spine 5">
              <span className="b3-build-proofpin" aria-hidden="true" />
              <div className="b3-build-proofhead">
                <span className="b3-tokcard-corner">5</span>
                <span className="b3-build-proofword">spine 5</span>
              </div>
              <div className="b3-build-proofticks">
                {X2.map((v, i) => (
                  <span key={i} className="b3-build-prooftick">
                    <span className="b3-build-prooftickplot" aria-hidden="true">
                      <span style={{ height: `${8 + v * 3.6}px` }} />
                    </span>
                    <i>{fmtInt(v)}</i>
                  </span>
                ))}
              </div>
              <MintStamp className="b3-build-blockproof">block proof</MintStamp>
              <div className="b3-build-prooffoot">
                <p className="b3-build-footnote">final LN after block 12 → readout</p>
                <p className="b3-build-footnote b3-build-footnote--sub">outside this block</p>
              </div>
            </aside>
          </div>
        </div>
      )}

      {/* Perforated keep card, earned forever after first success */}
      {hasProofed && (
        <section
          key={proofed ? `fresh-${runKey}` : "kept"}
          className={`b3-build-keep${proofed ? " is-fresh" : ""}`}
          aria-label="Keep card: The Transformer Block"
        >
          <div className="b3-build-crease">
            <FoldIcon />
            <span>fold here</span>
          </div>

          <div className="b3-build-keephead">
            <p className="b3-build-keeptitle">The Transformer Block · pre-LN</p>
            <span className="b3-build-keepshape">
              <span className="b3-build-pin" aria-hidden="true" />
              same shape
            </span>
          </div>

          <div className="b3-build-diagram" role="img" aria-label={DIAGRAM_ARIA}>
            <span className="b3-build-dpill">x</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dpill">LN</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dpill b3-build-dpill--wide">Causal attention</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dplus" aria-hidden="true">+</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dpill">LN</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dpill">MLP</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dplus" aria-hidden="true">+</span>
            <span className="b3-build-darrow" aria-hidden="true">→</span>
            <span className="b3-build-dpill">out</span>
          </div>
          <div className="b3-build-keepribbon" aria-hidden="true" />

          <ol className="b3-build-rules">
            <li>
              <span className="b3-build-rulenum" aria-hidden="true">1</span>
              Reads only left (causal mask, ÷ √head width)
            </li>
            <li>
              <span className="b3-build-rulenum" aria-hidden="true">2</span>
              LN washes a copy; the + adds the edit to the page
            </li>
            <li>
              <span className="b3-build-rulenum" aria-hidden="true">3</span>
              MLP: 8 → 32 → 8 (768 → 3,072 → 768)
            </li>
          </ol>

          <p className="b3-build-keepfoot">
            GPT-2 small · 12 blocks · 12 heads of 64 · 24 adds · 7,087,872 params per block
          </p>
          <span className="b3-build-keepstamp">illustrative numbers, real order</span>
        </section>
      )}

      <div className="b3-prose">
        <p>
          A pre-LN block runs two shelves in order. Wash a copy, read left only, add the edit to the page; wash a
          copy again, think card by card, add that edit too.
        </p>
        <p>
          Every station returns the same eight numbers, so the card leaves shaped just as it came in. Pull the bar
          to proof your chase and keep the block card.
        </p>
      </div>

      <p className="b3-bridge">The press is built. Book 04 asks how it learns which edits to make.</p>
    </div>
  );
}
