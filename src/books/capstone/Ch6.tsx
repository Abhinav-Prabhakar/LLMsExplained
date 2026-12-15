import { useEffect, useId, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { CLOTH, type BookNo } from "./pocket";
import { BookBadge } from "./parts";
import "./book.css";

type Band = "write" | "train" | "answer";

interface SheetStation {
  id: string;
  title: string;
  band: Band;
  books: BookNo[];
  lens: string;
  sub: string;
  x: number;
  y: number;
  w: number;
}

const STATIONS: SheetStation[] = [
  {
    id: "tape",
    title: "Tape & pieces",
    band: "write",
    books: ["02"],
    lens: "Tape & pieces — Text cut into 5 slips — (text) → (5) — Book 02",
    sub: "Text cut into 5 slips",
    x: 10,
    y: 87,
    w: 86,
  },
  {
    id: "lookup",
    title: "Lookup & seat",
    band: "write",
    books: ["02"],
    lens: "Lookup & seat — Addresses, rows of 24, plus a seat stamp — (5) → (5 × 24) — Book 02",
    sub: "Addresses + seat stamp",
    x: 102,
    y: 87,
    w: 88,
  },
  {
    id: "block1",
    title: "Block 1",
    band: "write",
    books: ["03", "01"],
    lens: "Block 1 — reads left only, then thinks wider — (5 × 24) → (5 × 24) — Books 01 + 03",
    sub: "reads left only, thinks wider",
    x: 196,
    y: 87,
    w: 72,
  },
  {
    id: "block2",
    title: "Block 2",
    band: "write",
    books: ["03", "01"],
    lens: "Block 2 — Same coat again — (5 × 24) → (5 × 24) — Books 01 + 03",
    sub: "same coat again",
    x: 274,
    y: 87,
    w: 68,
  },
  {
    id: "readout",
    title: "Read-out",
    band: "write",
    books: ["03", "02"],
    lens: "Read-out — last row meets the tied table — last row 24 → 96 logits — Books 02 + 03",
    sub: "last row 24 → 96 logits",
    x: 348,
    y: 87,
    w: 74,
  },
  {
    id: "pick",
    title: "Pick",
    band: "write",
    books: ["05"],
    lens: "Pick — Softmax, temperature, a seeded pull — 96 logits → 1 piece — Book 05",
    sub: "96 logits → 1 piece",
    x: 428,
    y: 87,
    w: 74,
  },
  {
    id: "loop",
    title: "Loop & window",
    band: "write",
    books: ["07"],
    lens: "Loop & window — Append the piece, keep the newest 8 seats, repeat — 9th piece drops the oldest — Book 07",
    sub: "keep newest 8 seats, repeat",
    x: 244,
    y: 4,
    w: 128,
  },
  {
    id: "train",
    title: "Train loop",
    band: "train",
    books: ["04"],
    lens: "Train loop — loss, blame backward, nudge every knob — all 12,288 knobs — Book 04",
    sub: "all 12,288 knobs",
    x: 12,
    y: 224,
    w: 132,
  },
  {
    id: "clip",
    title: "Chat clip",
    band: "answer",
    books: ["06"],
    lens: "Chat clip — Pack [user] … [reply] into the 8 seats — 5, 8, or 7 pieces — Book 06",
    sub: "packs [user] … [reply]",
    x: 12,
    y: 286,
    w: 148,
  },
  {
    id: "judge",
    title: "Judge",
    band: "answer",
    books: ["06"],
    lens: "Judge — answers? no loop? backed by its primer? — reply, trim, or fallback — Book 06",
    sub: "reply, trim, or fallback",
    x: 440,
    y: 286,
    w: 150,
  },
];

const SENTENCES: [BookNo, string][] = [
  ["01", "Attention gathers from earlier seats only."],
  ["02", "Text becomes pieces, addresses, then rows."],
  ["03", "A block reads, thinks, and adds back."],
  ["04", "Guess, measure the miss, nudge every knob."],
  ["05", "Odds plus temperature pick one piece."],
  ["06", "A template and a judge turn writer into reply."],
  ["07", "Eight seats in view; repeat until done."],
];

interface FlapDef {
  id: string;
  part: string;
  book: BookNo;
  reminder: string;
}

const FLAPS: FlapDef[] = [
  { id: "attention", part: "Attention", book: "01", reminder: "gathers earlier seats" },
  { id: "pieces", part: "Pieces & lookup", book: "02", reminder: "cuts, addresses, rows" },
  { id: "block", part: "Block", book: "03", reminder: "norm, small brain, shortcut" },
  { id: "training", part: "Proof & nudge", book: "04", reminder: "loss, blame, step" },
  { id: "sampling", part: "Picker", book: "05", reminder: "temperature and a seeded pull" },
  { id: "reply", part: "Reply clip & judge", book: "06", reminder: "template in, rubric out" },
];

const LENS_PLACEHOLDER = "Tap any station on the sheet.";
const FLAP_PROMPT = "Name the book under each flap before you lift.";
const HAND = "'Patrick Hand', cursive";

function capFirst(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

export default function Ch6() {
  const uid = useId();
  const bodyId = `${uid}-sheet-body`;
  const foldBtnRef = useRef<HTMLButtonElement>(null);
  const didMount = useRef(false);

  const [pinnedId, setPinnedId] = useState<string | null>(null);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [folded, setFolded] = useState(false);
  const [openFlaps, setOpenFlaps] = useState<Record<string, boolean>>({});
  const [flapLive, setFlapLive] = useState("");

  useEffect(() => {
    if (!didMount.current) {
      didMount.current = true;
      return;
    }
    foldBtnRef.current?.focus();
  }, [folded]);

  const shown = STATIONS.find((s) => s.id === (hoverId ?? pinnedId));
  const lensText = shown ? shown.lens : LENS_PLACEHOLDER;
  const pinned = STATIONS.find((s) => s.id === pinnedId);

  function togglePin(id: string) {
    setPinnedId((prev) => (prev === id ? null : id));
  }

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Escape" && pinnedId) {
      setPinnedId(null);
    }
  }

  function toggleFold() {
    setFolded((f) => !f);
    setHoverId(null);
  }

  function toggleFlap(f: FlapDef) {
    const willOpen = !openFlaps[f.id];
    setOpenFlaps((prev) => ({ ...prev, [f.id]: willOpen }));
    if (willOpen) {
      setFlapLive(`Book ${f.book}. ${capFirst(f.reminder)}.`);
    } else {
      setFlapLive(`${f.part} flap closed.`);
    }
  }

  const stopStyle = (s: SheetStation) =>
    ({
      "--x": `${((s.x / 608) * 100).toFixed(3)}%`,
      "--y": `${((s.y / 384) * 100).toFixed(3)}%`,
      "--w": `${((s.w / 608) * 100).toFixed(3)}%`,
    }) as CSSProperties;

  const ringStyle = pinned
    ? ({
        "--ring-x": `${(((pinned.x + pinned.w / 2) / 608) * 100).toFixed(3)}%`,
        "--ring-y": `${((((pinned.y + 22) / 384) * 100)).toFixed(3)}%`,
      } as CSSProperties)
    : undefined;

  function renderStop(s: SheetStation) {
    const isPinned = pinnedId === s.id;
    const isHover = hoverId === s.id && !isPinned;
    return (
      <li
        key={s.id}
        className="b7-sheet-stopitem"
        data-band={s.band}
        style={stopStyle(s)}
      >
        <button
          type="button"
          className={`b7-sheet-stop${isPinned ? " is-pinned" : ""}${isHover ? " is-hover" : ""}`}
          aria-pressed={isPinned}
          onClick={() => togglePin(s.id)}
          onMouseEnter={() => setHoverId(s.id)}
          onMouseLeave={() => setHoverId(null)}
        >
          <span className="b7-sheet-stopbadges" aria-hidden="true">
            {s.books.map((b) => (
              <BookBadge key={b} book={b} size="sm" />
            ))}
          </span>
          <span className="b7-sheet-stoptitle">{s.title}</span>
          <span className="b7-sheet-stopsub">{s.sub}</span>
        </button>
      </li>
    );
  }

  const writeStops = STATIONS.slice(0, 7);
  const trainStop = STATIONS.slice(7, 8);
  const answerStops = STATIONS.slice(8);

  return (
    <div className="b7-ch b7-sheet" onKeyDown={onKeyDown}>
      <div className="b7-sheet-copy">
        <p className="b7-handline">One sheet. Every part. Your whole press.</p>
        <p className="b7-body">
          This is the page to keep. The red belt is the forward pass: tape in, pieces, rows, two blocks,
          read-out, odds, a picked piece, then round again. The ochre line underneath is training: compare
          with the true piece, measure the loss, pass the blame back, and nudge every knob. The plum clips
          show where Book 06 wraps the writer. Tap any station to see its job, shape, and home book.
        </p>
      </div>

      <div className="b7-sheet-layout">
        <div className="b7-sheet-rail">
          <svg className="b7-sheet-loupe" viewBox="0 0 64 64" aria-hidden="true" focusable="false">
            <circle cx="26" cy="26" r="19" fill="rgba(246,214,74,0.25)" stroke="#B4842C" strokeWidth="5" />
            <circle cx="26" cy="26" r="19" fill="none" stroke="#23201C" strokeWidth="1.4" />
            <path d="M40 40l17 17" stroke="#35322D" strokeWidth="6" strokeLinecap="round" />
            <path d="M40 40l17 17" stroke="#B4842C" strokeWidth="2.6" strokeLinecap="round" />
            <path d="M15 20c3-6 11-8 18-5" fill="none" stroke="#FBF7EE" strokeWidth="2.2" strokeLinecap="round" opacity="0.85" />
          </svg>
          <p className="b7-sheet-lensnote" role="status" aria-live="polite">
            {lensText}
          </p>
        </div>

        <div className="b7-sheet-wrap">
          {folded && (
            <div className="b7-sheet-toolbar b7-sheet-toolbar-folded">
              <button
                ref={foldBtnRef}
                type="button"
                className="b7-sheet-foldbtn is-folded"
                aria-expanded={false}
                aria-controls={bodyId}
                onClick={toggleFold}
              >
                <span className="b7-sheet-foldicon" aria-hidden="true">
                  <svg viewBox="0 0 22 16" focusable="false">
                    <path d="M1 4l6-3 4 3 4-3 6 3v8l-6 3-4-3-4 3-6-3z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
                    <path d="M7 1v8M15 4v9" stroke="currentColor" strokeWidth="1.3" opacity="0.6" />
                  </svg>
                </span>
                Unfold sheet
              </button>
            </div>
          )}
          <div className="b7-sheet-body" id={bodyId} hidden={folded} aria-hidden={folded || undefined} inert={folded ? true : undefined}>
            <span className="b7-sheet-tape b7-sheet-tape-tl" aria-hidden="true" />
            <span className="b7-sheet-tape b7-sheet-tape-tr" aria-hidden="true" />
            <span className="b7-sheet-tape b7-sheet-tape-bl" aria-hidden="true" />
            <span className="b7-sheet-tape b7-sheet-tape-br" aria-hidden="true" />
            <span className="b7-sheet-dogear" aria-hidden="true" />
            <span className="b7-sheet-tapenote" aria-hidden="true">
              ← tape
            </span>

            <div className="b7-sheet-unfold" aria-hidden="true">
              <span className="b7-sheet-panel b7-sheet-panel-1" />
              <span className="b7-sheet-panel b7-sheet-panel-2" />
              <span className="b7-sheet-panel b7-sheet-panel-3" />
            </div>

            <div className="b7-sheet-canvas">
              <svg className="b7-sheet-svg" viewBox="0 0 608 384" aria-hidden="true" focusable="false">
                {/* fold creases */}
                <line x1="202.67" y1="4" x2="202.67" y2="380" stroke="#6e675e" strokeWidth="1.1" strokeDasharray="4 5" opacity="0.45" />
                <line x1="405.33" y1="4" x2="405.33" y2="380" stroke="#6e675e" strokeWidth="1.1" strokeDasharray="4 5" opacity="0.45" />

                {/* WRITE return arc */}
                <path
                  d="M562 84 V34 Q562 26 554 26 H46 Q38 26 38 34 V78"
                  fill="none"
                  stroke="#C8462F"
                  strokeWidth="2.2"
                  strokeDasharray="6 5"
                  strokeLinecap="round"
                />
                <path d="M38 84l-5-8M38 84l5-8" fill="none" stroke="#C8462F" strokeWidth="2.2" strokeLinecap="round" />
                <text x="232" y="14" textAnchor="end" fontFamily={HAND} fontSize="11.4" fill="#23201C">
                  append · keep newest 8 seats
                </text>
                <g>
                  <rect x="388" y="6" width="18" height="19" rx="3" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                  <text x="397" y="20" textAnchor="middle" fontFamily={HAND} fontSize="13" fill="#FBF7EE">
                    8
                  </text>
                </g>
                <text x="600" y="66" textAnchor="end" fontFamily={HAND} fontSize="9.6" fill="#6e675e" letterSpacing="1.6">
                  WRITE
                </text>

                {/* WRITE belt */}
                <line x1="16" y1="109" x2="512" y2="109" stroke="#C8462F" strokeWidth="3.4" strokeDasharray="7 6" strokeLinecap="round" />
                <path d="M512 109l-10-5.5v11z" fill="#C8462F" />
                <text x="102" y="64" fontFamily={HAND} fontSize="11.4" fill="#23201C">
                  Tape in
                </text>
                <text x="102" y="77" fontFamily={HAND} fontSize="10.8" fill="#6e675e">
                  the cat sat on the
                </text>

                {/* picked piece slip */}
                <g>
                  <path
                    d="M514 92l6-3 5 2 6-2 5 3h38l4 3-3 5 3 6-3 6 3 6-4 5h-54l-4-5 3-6-3-6 3-5-4-4z"
                    fill="#FBF7EE"
                    stroke="#23201C"
                    strokeWidth="1.4"
                    strokeLinejoin="round"
                  />
                  <text x="552" y="107" textAnchor="middle" fontFamily={HAND} fontSize="10.8" fill="#23201C">
                    picked
                  </text>
                  <text x="552" y="120" textAnchor="middle" fontFamily={HAND} fontSize="10.8" fill="#23201C">
                    piece
                  </text>
                </g>

                {/* write notes */}
                <g fontFamily={HAND} fill="#6e675e" textAnchor="middle">
                  <text x="53" y="150" fontSize="10" fill="#23201C">Pieces + addresses</text>
                  <text x="53" y="162" fontSize="9.8">5 pieces ·</text>
                  <text x="53" y="174" fontSize="9.8">ids 12 27 41 33 12</text>

                  <text x="146" y="150" fontSize="10" fill="#23201C">Rows + seat stamp</text>
                  <text x="146" y="162" fontSize="9.8">5 × 24</text>
                  <text x="146" y="174" fontSize="9.4">piece table 96 × 24</text>
                  <text x="146" y="186" fontSize="9.4">seat table 8 × 24</text>

                  <text x="232" y="148" fontSize="9.6">[01] attention</text>
                  <text x="232" y="159" fontSize="9.6">MLP 24 → 48 → 24</text>
                  <text x="232" y="170" fontSize="9.6">red ribbon +</text>
                  <text x="232" y="181" fontSize="9.2">scores 5 × 5</text>
                  <text x="232" y="192" fontSize="9.2">15 shown · 10 masked</text>

                  <text x="308" y="150" fontSize="10" fill="#23201C">same coat</text>
                  <text x="308" y="162" fontSize="9.8">5 × 24</text>
                  <text x="308" y="174" fontSize="9.6">[01] + [03]</text>

                  <text x="385" y="150" fontSize="10" fill="#23201C">last row 24 ×</text>
                  <text x="385" y="162" fontSize="9.8">table 24 × 96</text>
                  <text x="385" y="174" fontSize="9.8">→ 96 logits</text>
                  <text x="385" y="186" fontSize="9.4">tied 96 × 24</text>

                  <text x="465" y="150" fontSize="10" fill="#23201C">temperature ·</text>
                  <text x="465" y="162" fontSize="9.8">seeded pull</text>
                  <text x="465" y="174" fontSize="9.8">96 logits → 1 piece</text>
                </g>
                {/* dotted tie between piece table and read-out */}
                <path d="M146 192 C 146 206, 385 200, 385 194" fill="none" stroke="#4E735F" strokeWidth="1.2" strokeDasharray="2 4" opacity="0.9" />

                {/* TRAIN band */}
                <text x="600" y="194" textAnchor="end" fontFamily={HAND} fontSize="9.6" fill="#6e675e" letterSpacing="1.6">
                  TRAIN
                </text>
                {[26, 46, 66, 86, 106].map((cx) => (
                  <g key={cx}>
                    <circle cx={cx} cy="207" r="6" fill="#B4842C" stroke="#23201C" strokeWidth="1.4" />
                    <path d={`M${cx} 207l4-4`} stroke="#FBF7EE" strokeWidth="1.6" strokeLinecap="round" />
                  </g>
                ))}
                <text x="120" y="211" fontFamily={HAND} fontSize="10.8" fill="#23201C">
                  all 12,288 knobs
                </text>
                <line x1="590" y1="246" x2="152" y2="246" stroke="#B4842C" strokeWidth="2.6" strokeLinecap="round" />
                <path d="M146 246l10-5.5v11z" fill="#B4842C" />
                {[520, 468, 360, 232].map((cx) => (
                  <circle key={cx} cx={cx} cy="246" r="3.2" fill="#FBF7EE" stroke="#B4842C" strokeWidth="1.8" />
                ))}
                <path d="M178 244 Q 164 224 130 218" fill="none" stroke="#B4842C" strokeWidth="2" strokeLinecap="round" />
                <path d="M136 214l-8 3 7 4" fill="none" stroke="#B4842C" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                <g fontFamily={HAND} fontSize="10.6" fill="#23201C">
                  <text x="590" y="235" textAnchor="end">true next piece</text>
                  <text x="478" y="235" textAnchor="middle">loss gauge</text>
                  <text x="360" y="235" textAnchor="middle">blame slips backward</text>
                  <text x="238" y="235" textAnchor="middle">optimiser nudge (lr)</text>
                </g>

                {/* ANSWER band */}
                <text x="600" y="279" textAnchor="end" fontFamily={HAND} fontSize="9.6" fill="#6e675e" letterSpacing="1.6">
                  ANSWER
                </text>
                <path d="M4 280 V72 Q4 58 14 56" fill="none" stroke="#8A536F" strokeWidth="2.2" strokeLinecap="round" strokeDasharray="5 4" />
                <path d="M10 54l6 1-2 6" fill="none" stroke="#8A536F" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                <path d="M604 280 V78 Q604 60 594 56" fill="none" stroke="#8A536F" strokeWidth="2.2" strokeLinecap="round" strokeDasharray="5 4" />
                <path d="M590 52l6 3-5 4" fill="none" stroke="#8A536F" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                <g fontFamily={HAND} fontSize="10.6" fill="#23201C">
                  <text x="12" y="346">chat clip [user] … [reply]</text>
                  <text x="12" y="358">feeds seat 1</text>
                </g>
                <g fontFamily={HAND} fontSize="10.2" fill="#23201C">
                  <text x="600" y="346" textAnchor="end">judge: answers? · no loop?</text>
                  <text x="600" y="358" textAnchor="end">backed by its primer?</text>
                  <text x="600" y="370" textAnchor="end">→ reply / trim / fallback</text>
                </g>
              </svg>

              {pinned && (
                <span className="b7-sheet-lensring" style={ringStyle} aria-hidden="true">
                  <svg viewBox="0 0 64 64" focusable="false">
                    <circle cx="28" cy="28" r="21" fill="rgba(246,214,74,0.18)" stroke="#23201C" strokeWidth="2" />
                    <circle cx="28" cy="28" r="21" fill="none" stroke="#B4842C" strokeWidth="5" opacity="0.85" />
                    <path d="M44 44l13 13" stroke="#35322D" strokeWidth="5" strokeLinecap="round" />
                  </svg>
                </span>
              )}

              <ol className="b7-sheet-list" aria-label="Pocket GPT stations">
                <li className="b7-sheet-band" data-band="write" aria-hidden="true">
                  WRITE · forward pass
                </li>
                {writeStops.map(renderStop)}
                <li className="b7-sheet-band" data-band="train" aria-hidden="true">
                  TRAIN · return path
                </li>
                {trainStop.map(renderStop)}
                <li className="b7-sheet-band" data-band="answer" aria-hidden="true">
                  ANSWER · wrapper
                </li>
                {answerStops.map(renderStop)}
              </ol>
            </div>

            <div className="b7-sheet-footer">
              <div className="b7-sheet-plate">
                <span className="b7-sheet-rivet b7-sheet-rivet-tl" aria-hidden="true" />
                <span className="b7-sheet-rivet b7-sheet-rivet-tr" aria-hidden="true" />
                <span className="b7-sheet-rivet b7-sheet-rivet-bl" aria-hidden="true" />
                <span className="b7-sheet-rivet b7-sheet-rivet-br" aria-hidden="true" />
                POCKET GPT · 96 pieces · 8 seats · 24 wide · 2 blocks · 3 heads × 8 · MLP 48 · 12,288 knobs · 48 KiB
              </div>
              <ol className="b7-sheet-keys">
                {SENTENCES.map(([book, sentence]) => (
                  <li key={book}>
                    <BookBadge book={book} size="sm" />
                    <span>{sentence}</span>
                  </li>
                ))}
              </ol>
            </div>

            <div className="b7-sheet-toolbar">
              <button
                ref={foldBtnRef}
                type="button"
                className="b7-sheet-foldbtn"
                aria-expanded={true}
                aria-controls={bodyId}
                onClick={toggleFold}
              >
                <span className="b7-sheet-foldicon" aria-hidden="true">
                  <svg viewBox="0 0 22 16" focusable="false">
                    <path d="M1 4l6-3 4 3 4-3 6 3v8l-6 3-4-3-4 3-6-3z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
                    <path d="M7 1v8M15 4v9" stroke="currentColor" strokeWidth="1.3" opacity="0.6" />
                  </svg>
                </span>
                Fold sheet
              </button>
            </div>

            <div className="b7-sheet-flaps">
              <p className="b7-sheet-flaptab">{FLAP_PROMPT}</p>
              <div className="b7-sheet-flapgrid">
                {FLAPS.map((f) => {
                  const open = Boolean(openFlaps[f.id]);
                  const underId = `${uid}-flap-${f.id}`;
                  return (
                    <button
                      key={f.id}
                      type="button"
                      className={`b7-sheet-flap${open ? " is-open" : ""}`}
                      aria-expanded={open}
                      aria-controls={underId}
                      onClick={() => toggleFlap(f)}
                    >
                      {!open ? (
                        <span className="b7-sheet-flapface b7-sheet-flaptop">
                          <span className="b7-sheet-flappart">{f.part}</span>
                          <span className="b7-sheet-flapq">Book ?</span>
                          <span className="b7-sheet-flapstitch" aria-hidden="true" />
                        </span>
                      ) : (
                        <span id={underId} className="b7-sheet-flapface b7-sheet-flapunder">
                          <span className="b7-sheet-flapbook">
                            <span
                              className="b7-sheet-flapswatch"
                              style={{ backgroundColor: CLOTH[f.book] }}
                              aria-hidden="true"
                            />
                            Book {f.book}
                          </span>
                          <span className="b7-sheet-flaprem">· {f.reminder}</span>
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {folded && (
            <div className="b7-sheet-foldedart" aria-hidden="true">
              <div className="b7-sheet-foldedpanel">
                <span className="b7-sheet-foldedkicker">Field Notes · Book 07</span>
                <span className="b7-sheet-foldedtitle">Pocket GPT</span>
                <span className="b7-sheet-foldedsub">field sheet · folded</span>
              </div>
            </div>
          )}
        </div>
      </div>

      <p className="b7-bridge">One sheet holds the whole press. Now take it further.</p>
      <div className="b7-sr" role="status" aria-live="polite">
        {flapLive}
      </div>
    </div>
  );
}
