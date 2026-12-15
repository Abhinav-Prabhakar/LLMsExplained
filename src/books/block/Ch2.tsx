import { useMemo, useRef, useState } from "react";
import "./book.css";
import { CARDS, CARD_WORDS, FEED_TICKS } from "./data";
import {
  DISPLAY_WEIGHTS,
  NOTCHES,
  RAW_ROWS,
  arcStroke,
  barWidth,
  rowDisplay,
  rowWeights,
  type Notch,
} from "./attention";
import { MiniTicks, MintStamp } from "./parts";

const INITIAL_STATUS = "spine reads row 5: glued takes 0.636 of its attention.";

const CHECK_REVEAL =
  "Cards 4 and 5 come after 'glued', so their cells are covered. Row 3 keeps 3 open cells — and its weights still add to 1.";
const NUDGE_OPEN = "Cards 1–3 are fair game, including 'glued' itself.";
const NUDGE_OFF_ROW = "Stay on row 3 — the reader is 'glued'.";
const CORRECT_CELLS = new Set(["3-4", "3-5"]);

const LEVER_INDEX: Record<Notch, number> = { raw: 0, half: 1, weights: 2 };
const NEXT_NOTCH: Record<Notch, Notch> = { raw: "half", half: "weights", weights: "raw" };
const PREV_NOTCH: Record<Notch, Notch> = { raw: "weights", half: "raw", weights: "half" };

function readerMessage(rowIdx: number, notch: Notch): string {
  const n = rowIdx + 1;
  const word = CARD_WORDS[rowIdx];
  if (notch === "raw") {
    return `Reader ${n}, ${word}, raw scores: ${RAW_ROWS[rowIdx].join(", ")}.`;
  }
  if (notch === "half") {
    return `Reader ${n}, ${word}, scaled scores: ${rowDisplay(rowIdx, "half").join(", ")}.`;
  }
  const trueW = rowWeights(RAW_ROWS[rowIdx]);
  const pairs = trueW
    .map((w, c) => ({ w, word: CARD_WORDS[c], disp: DISPLAY_WEIGHTS[rowIdx][c] }))
    .sort((a, b) => b.w - a.w || a.word.localeCompare(b.word));
  const first = `${pairs[0].word} takes ${pairs[0].disp}`;
  const rest = pairs.slice(1).map((p) => `${p.word} ${p.disp}`);
  return `Reader ${n}, ${word}: ${[first, ...rest].join(", ")}.`;
}

function leverMessage(rowIdx: number, notch: Notch): string {
  const word = CARD_WORDS[rowIdx];
  if (rowIdx === 4) {
    if (notch === "raw") return "Raw dot-product scores for spine: 2, 4, 10, 6, 8.";
    if (notch === "half") return "Scaled by 1/√4: scores halved, so the softmax stays gentle.";
    return "Weights: positive, and the row adds to 1.000.";
  }
  if (rowIdx === 0) {
    if (notch === "weights") return "Only one cell is open, so The takes all the weight, 1.000.";
    if (notch === "raw") return "Raw dot-product scores for The: 2.";
    return "Scaled by 1/√4: 2 becomes 1, and the single cell still takes all the weight.";
  }
  if (notch === "raw") return `Raw dot-product scores for ${word}: ${RAW_ROWS[rowIdx].join(", ")}.`;
  if (notch === "half") return "Scaled by 1/√4: scores halved, so the softmax stays gentle.";
  return `Weights for ${word}: positive, and the row adds to 1.000.`;
}

export default function Ch2() {
  const [reader, setReader] = useState(4); // 0-based; default row 5 (spine)
  const [notch, setNotch] = useState<Notch>("weights");
  const [status, setStatus] = useState(INITIAL_STATUS);

  const [found, setFound] = useState<Set<string>>(new Set());
  const [solved, setSolved] = useState(false);
  const [checkLive, setCheckLive] = useState("");
  const [focusCell, setFocusCell] = useState({ r: 1, c: 1 });

  const cardRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const cellRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const weights = useMemo(() => RAW_ROWS.map((row) => rowWeights(row)), []);

  const selectReader = (idx: number) => {
    const clamped = Math.max(0, Math.min(4, idx));
    setReader(clamped);
    setStatus(readerMessage(clamped, notch));
  };

  const onCardKey = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % 5;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx + 4) % 5;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 4;
    else return;
    e.preventDefault();
    selectReader(next);
    cardRefs.current[next]?.focus();
  };

  const changeNotch = (next: Notch) => {
    setNotch(next);
    setStatus(leverMessage(reader, next));
  };

  const onLeverKey = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      changeNotch(NEXT_NOTCH[notch]);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      changeNotch(PREV_NOTCH[notch]);
    } else if (e.key === "Home") {
      e.preventDefault();
      changeNotch("raw");
    } else if (e.key === "End") {
      e.preventDefault();
      changeNotch("weights");
    }
  };

  const markCell = (r: number, c: number) => {
    if (solved) return;
    const key = `${r}-${c}`;
    if (CORRECT_CELLS.has(key)) {
      if (found.has(key)) return;
      const next = new Set(found);
      next.add(key);
      setFound(next);
      if (next.size === 2) {
        setSolved(true);
        setCheckLive(CHECK_REVEAL);
      } else {
        setCheckLive(`Marked row ${r}, column ${c}. One more cell to find.`);
      }
      return;
    }
    if (r === 3) {
      setCheckLive(NUDGE_OPEN);
    } else {
      setCheckLive(NUDGE_OFF_ROW);
    }
  };

  const moveCellFocus = (r: number, c: number) => {
    const rr = Math.max(1, Math.min(5, r));
    const cc = Math.max(1, Math.min(5, c));
    setFocusCell({ r: rr, c: cc });
    cellRefs.current[`${rr}-${cc}`]?.focus();
  };

  const onCellKey = (e: React.KeyboardEvent<HTMLButtonElement>, r: number, c: number) => {
    let nr = r;
    let nc = c;
    if (e.key === "ArrowRight") nc = Math.min(5, c + 1);
    else if (e.key === "ArrowLeft") nc = Math.max(1, c - 1);
    else if (e.key === "ArrowDown") nr = Math.min(5, r + 1);
    else if (e.key === "ArrowUp") nr = Math.max(1, r - 1);
    else if (e.key === "Home") nc = 1;
    else if (e.key === "End") nc = 5;
    else return;
    e.preventDefault();
    moveCellFocus(nr, nc);
  };

  const activeWeights = weights[reader];
  const currentNotch = NOTCHES[LEVER_INDEX[notch]];
  const activeLabel = rowDisplay(reader, notch);
  const weightStrip =
    notch === "weights"
      ? `row ${reader + 1} weights: ${activeLabel.join(" · ")}`
      : `row ${reader + 1} ${notch === "raw" ? "scores" : "scaled"}: ${activeLabel.join(" · ")}`;

  return (
    <div className="b3-ch b3-att" data-notch={notch}>
      <p className="b3-hand b3-att-hand">Pick a reader. Then pull the scale lever.</p>

      <div className="b3-att-bench">
        <div className="b3-att-main">
          <div className="b3-att-marginrow">
            <span className="b3-att-margin">LN already washed these rows (3.1)</span>
            <span className="b3-att-ribbontag">edit → +</span>
          </div>

          {/* Card rail with pen-blue arcs */}
          <div className="b3-att-rail">
            <svg
              className="b3-att-arcs"
              viewBox="0 0 500 72"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {Array.from({ length: reader + 1 }).map((_, s) => {
                const xs = 50 + s * 100;
                const xt = 50 + reader * 100;
                const strokeW = notch === "weights" ? arcStroke(activeWeights[s]) : 1.6;
                if (s === reader) {
                  return (
                    <ellipse
                      key={`self-${reader}-${notch}`}
                      className="b3-att-arc"
                      cx={xt + 34}
                      cy={46}
                      rx={11}
                      ry={9}
                      fill="none"
                      stroke="#2F5D8C"
                      strokeWidth={strokeW}
                      style={{ animationDelay: `${s * 60}ms` }}
                      vectorEffect="non-scaling-stroke"
                    />
                  );
                }
                const d = reader - s;
                const midY = -2 - d * 10;
                return (
                  <path
                    key={`arc-${reader}-${notch}-${s}`}
                    className="b3-att-arc"
                    d={`M ${xs} 66 Q ${(xs + xt) / 2} ${midY} ${xt} 66`}
                    fill="none"
                    stroke="#2F5D8C"
                    strokeWidth={strokeW}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    opacity={notch === "raw" ? 0.5 : notch === "half" ? 0.78 : 1}
                    style={{ animationDelay: `${s * 60}ms` }}
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
            </svg>

            <div className="b3-att-cards" role="radiogroup" aria-label="Reader card">
              {CARDS.map((card, i) => {
                const active = i === reader;
                return (
                  <div key={card.id} className={`b3-att-cardslot${active ? " is-reader" : ""}`}>
                    <button
                      type="button"
                      role="radio"
                      aria-checked={active}
                      aria-label={`Reader card ${card.pos}, ${card.word}`}
                      tabIndex={active ? 0 : -1}
                      ref={(el) => {
                        cardRefs.current[i] = el;
                      }}
                      className="b3-att-card"
                      onClick={() => selectReader(i)}
                      onKeyDown={(e) => onCardKey(e, i)}
                    >
                      <span className="b3-tokcard-corner">{card.pos}</span>
                      <span className="b3-tokcard-word">{card.word}</span>
                      <span className="b3-att-cardticks" aria-hidden="true">
                        <MiniTicks values={FEED_TICKS[card.id]} max={14} />
                      </span>
                      {active && (
                        <span className="b3-att-readerflag" aria-hidden="true">
                          reader
                        </span>
                      )}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          <p className="b3-att-topnote">one head: 4 numbers here, 64 in GPT-2</p>

          {/* 5×5 score ledger with brass shutter */}
          <div className="b3-att-ledgerrow">
            <div className="b3-att-ledger">
              <div className="b3-att-corner" aria-hidden="true" />
              <div className="b3-att-colheads" aria-hidden="true">
                {CARD_WORDS.map((w, i) => (
                  <span key={w + i} className="b3-att-colhead">
                    <b>{i + 1}</b>
                    <i>{w}</i>
                  </span>
                ))}
              </div>
              <div className="b3-att-rowlabels" aria-hidden="true">
                {CARD_WORDS.map((w, i) => (
                  <span key={w + i} className={`b3-att-rowlabel${i === reader ? " is-active" : ""}`}>
                    <span className="b3-att-rowptr">▸</span>
                    <b>{i + 1}</b>
                    <i>{w}</i>
                  </span>
                ))}
              </div>
              <div className="b3-att-cells">
                <svg
                  className="b3-att-shutter"
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                  focusable="false"
                >
                  <defs>
                    <linearGradient id="b3-shutter-brass" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0%" stopColor="#E8C577" />
                      <stop offset="55%" stopColor="#C9973F" />
                      <stop offset="100%" stopColor="#A97A2E" />
                    </linearGradient>
                    <pattern id="b3-shutter-hatch" width="7" height="7" patternUnits="userSpaceOnUse">
                      <path d="M0 7 L7 0" stroke="#6E675E" strokeWidth="0.9" opacity="0.5" />
                    </pattern>
                  </defs>
                  <path d="M20 0 L100 0 L100 100 Z" fill="url(#b3-shutter-brass)" />
                  <path d="M20 0 L100 0 L100 100 Z" fill="url(#b3-shutter-hatch)" />
                  <path
                    d="M20 0.6 L99.4 0.6 L99.4 99.4 Z"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="1.6"
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />
                  <path
                    d="M20.8 1.4 L98.6 1.4 L98.6 98.6 Z"
                    fill="none"
                    stroke="#6E675E"
                    strokeWidth="1"
                    opacity="0.6"
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
                <span className="b3-att-shutterlabel" aria-hidden="true">
                  not written yet
                </span>
                <span className="b3-att-hinge b3-att-hinge--1" aria-hidden="true" />
                <span className="b3-att-hinge b3-att-hinge--2" aria-hidden="true" />

                {Array.from({ length: 5 }).map((_, r) =>
                  Array.from({ length: 5 }).map((__, c) => {
                    if (c > r) {
                      return <span key={`${r}-${c}`} className="b3-att-cell is-shuttered" aria-hidden="true" />;
                    }
                    const isActive = r === reader;
                    const disp = rowDisplay(r, notch)[c];
                    const w = weights[r][c];
                    return (
                      <span
                        key={`${r}-${c}`}
                        className={`b3-att-cell${isActive ? " is-active-row" : ""}`}
                      >
                        <span className="b3-att-cval">{disp}</span>
                        {notch === "weights" && (
                          <span
                            className="b3-att-wbar"
                            style={{ width: `${barWidth(w)}px` }}
                            aria-hidden="true"
                          />
                        )}
                        {isActive && c === r && notch === "weights" && (
                          <span className="b3-att-seal" aria-hidden="true">
                            Σ = 1.000
                          </span>
                        )}
                      </span>
                    );
                  })
                )}
              </div>
            </div>

            {/* Scale lever + GPT-2 stamp */}
            <div className="b3-att-side">
              <div className="b3-att-lever">
                <div className="b3-att-leverhead">
                  <span>÷ √4</span>
                  <span className="b3-att-levercur">{currentNotch.label}</span>
                </div>
                <button
                  type="button"
                  className="b3-att-leverbtn"
                  aria-label="Scale lever: current notch raw, half, weights"
                  onClick={() => changeNotch(NEXT_NOTCH[notch])}
                  onKeyDown={onLeverKey}
                  data-pos={LEVER_INDEX[notch]}
                >
                  <span className="b3-att-leverrail" aria-hidden="true" />
                  <span className="b3-att-leverknob" aria-hidden="true" />
                  <span className="b3-att-levernotches" aria-hidden="true">
                    {NOTCHES.map((n) => (
                      <span key={n.id} className={n.id === notch ? "is-on" : ""}>
                        {n.label}
                      </span>
                    ))}
                  </span>
                </button>
              </div>
              <div className="b3-att-gptstamp">
                <p>GPT-2 small: 64-wide head, ÷ √64 = ÷ 8</p>
              </div>
            </div>
          </div>

          <p className="b3-att-weightstrip">{weightStrip}</p>
          <p className="b3-att-caption">illustrative scores, real behaviour</p>
        </div>

        {/* Check yourself: click-the-cell proof slip */}
        <div className="b3-att-check">
          <span className="b3-tape b3-att-check-tape" aria-hidden="true" />
          <p className="b3-att-check-prompt">Card 3 ("glued") is reading. Tap every cell it may never see.</p>
          <div className="b3-att-minigrid" role="grid" aria-label="Proof grid: cells glued may never see">
            <div className="b3-att-minirow b3-att-minihrow" role="row">
              <span className="b3-att-minicorner" aria-hidden="true" />
              {[1, 2, 3, 4, 5].map((c) => (
                <span key={`ch-${c}`} className="b3-att-minihead" role="columnheader" aria-label={`Column ${c}`}>
                  {c}
                </span>
              ))}
            </div>
            {[1, 2, 3, 4, 5].map((r) => (
              <div key={`row-${r}`} className="b3-att-minirow" role="row">
                <span className="b3-att-minirhead" role="rowheader" aria-label={`Row ${r}`}>
                  {r}
                </span>
                {[1, 2, 3, 4, 5].map((c) => {
                  const key = `${r}-${c}`;
                  const marked = found.has(key);
                  return (
                    <button
                      key={key}
                      type="button"
                      role="gridcell"
                      aria-label={`row ${r}, column ${c}, glued reading ${CARD_WORDS[c - 1]}`}
                      aria-selected={marked}
                      tabIndex={focusCell.r === r && focusCell.c === c ? 0 : -1}
                      ref={(el) => {
                        cellRefs.current[key] = el;
                      }}
                      className={`b3-att-minicell${marked ? " is-marked" : ""}`}
                      onClick={() => markCell(r, c)}
                      onFocus={() => setFocusCell({ r, c })}
                      onKeyDown={(e) => onCellKey(e, r, c)}
                    >
                      {marked && <span className="b3-att-rivet" aria-hidden="true" />}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
          <div className="b3-att-checkfoot">
            {solved && <MintStamp className="b3-att-checkstamp">shuttered</MintStamp>}
            <p className="b3-att-checkmsg" role="status" aria-live="polite">
              {checkLive}
            </p>
          </div>
        </div>
      </div>

      <p className="b3-status b3-att-status" role="status" aria-live="polite">
        {status}
      </p>

      <div className="b3-prose">
        <p>
          Book 01 built the mix: queries, keys, scores, weights, a blend of values. A block adds two rules. First,
          divide every score by the square root of the head width so the odds stay gentle.
        </p>
        <p>
          Second, shutter every cell to the reader's right. Future cards are not written yet, so their weight is
          zero.
        </p>
      </div>

      <p className="b3-bridge">One reader only takes one view. The press has room for more.</p>
    </div>
  );
}
