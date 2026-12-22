import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughEllipse, roughLine, roughRect, type PathSpec } from "../../../lib/rough";
import { BASE_SCALE, NudgeFace, RAW, Tick, fmt3, maskedSoftmax, unmaskedFutureMass } from "./parts";
import "./lesson.css";

const MASKED_CODE = `import numpy as np
np.set_printoptions(precision=3, suppress=True)
T, D = 4, 16                              # four seats, head_dim 16
rng = np.random.default_rng(0)
q = rng.normal(size=(T, D))               # (4, 16) one head's queries
k = rng.normal(size=(T, D))               # (4, 16) one head's keys
raw = q @ k.T                             # (4, 4) dot products
scaled = raw / np.sqrt(D)                 # divide by 4: scale = 0.25
future = np.triu(np.ones((T, T), dtype=bool), k=1)   # above the diagonal
scores = np.where(future, -np.inf, scaled)           # causal lid
e = np.exp(scores - scores.max(axis=-1, keepdims=True))   # stable softmax
attn = e / e.sum(axis=-1, keepdims=True)  # (4, 4) masked weights
print(attn.round(3))                      # rows: seats 0..3
print(attn.sum(axis=-1))                  # [1. 1. 1. 1.]`;

const MASKED_OUT = `[[1.    0.    0.    0.   ]
 [0.628 0.372 0.    0.   ]
 [0.227 0.763 0.01  0.   ]
 [0.064 0.37  0.258 0.309]]
[1. 1. 1. 1.]`;

const SEATS = [0, 1, 2, 3] as const;
const CHECK_NUDGES = [
  "Seat 0 already happened. Row 2 may read it.",
  "Seat 1 is in the past; its cell stays open.",
  "Seat 2 is the diagonal: row 2 may read itself.",
  "Column 3 is still in the future. The shutter hides it, so its weight is zero.",
];
const CHECK_REVEAL = CHECK_NUDGES[3];

type Cell = readonly [number, number];

const SLAT_Y = [4, 38, 72] as const;
const SLAT_H = 24;

const CELL_RING_PATHS: PathSpec[] = [
  ...roughEllipse(35, 29, 62, 50, { seed: "cell-ring", stroke: "#23201c", strokeWidth: 1.8, roughness: 1.2 }),
  ...roughEllipse(35, 29, 55, 43, { seed: "cell-ring-inner", stroke: "#23201c", strokeWidth: 1.3, roughness: 1.4 }),
];

const STAMP_RING_PATHS: PathSpec[] = roughEllipse(60, 22, 112, 36, {
  seed: "scale-stamp-ring",
  stroke: "#c8462f",
  strokeWidth: 1.6,
  roughness: 1.4,
});

function Slat({ r, c }: { r: number; c: number }) {
  const paths = useMemo(
    () => [
      ...SLAT_Y.flatMap((y, i) => [
        ...roughRect(3, y, 94, SLAT_H, {
          seed: `slat-${r}-${c}-${i}`,
          stroke: "#6e675e",
          strokeWidth: 1,
          roughness: 1,
        }),
        ...roughLine(3, y + SLAT_H, 97, y + SLAT_H, {
          seed: `slat-${r}-${c}-shadow-${i}`,
          stroke: "#23201c",
          strokeWidth: 0.9,
          roughness: 1.2,
        }),
      ]),
    ],
    [r, c]
  );

  return (
    <svg className="ll3-slats" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      {SLAT_Y.map((y) => (
        <g key={y}>
          <rect x="3" y={y} width="94" height={SLAT_H} fill="#f4eee0" opacity="0.86" />
          <path
            d={`M3 ${y} L9 ${y + SLAT_H} M97 ${y} L91 ${y + SLAT_H}`}
            fill="none"
            stroke="#6e675e"
            strokeWidth="1"
            vectorEffect="non-scaling-stroke"
            opacity="0.75"
          />
        </g>
      ))}
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill="none"
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          vectorEffect="non-scaling-stroke"
          strokeLinecap="round"
          opacity={p.stroke === "#23201c" ? 0.18 : 0.8}
        />
      ))}
    </svg>
  );
}

function ring(paths: PathSpec[]) {
  return paths.map((p, i) => <path key={i} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} />);
}

function rowAnnouncement(r: number): string {
  const read = Array.from({ length: r + 1 }, (_, i) => i);
  if (r === 3) return "Row 3 selected. It reads seats 0, 1, 2 and 3. Nothing is hidden.";
  const hidden = [r + 1, r + 2, r + 3].filter((v) => v <= 3);
  const readText = read.length === 1 ? `${read[0]}` : `${read.slice(0, -1).join(", ")} and ${read[read.length - 1]}`;
  const hiddenText =
    hidden.length === 1 ? `seat ${hidden[0]}` : `seats ${hidden.slice(0, -1).join(", ")} and ${hidden[hidden.length - 1]}`;
  return `Row ${r} selected. It reads seat${read.length === 1 ? "" : "s"} ${readText}. Shutter hides ${hiddenText}.`;
}

export default function Ch3_1Mask() {
  const [row, setRow] = useState(2);
  const [cell, setCell] = useState<Cell>([2, 0]);
  const [scaleOn, setScaleOn] = useState(true);
  const [mult, setMult] = useState(0.25);
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [hasMoved, setHasMoved] = useState(false);
  const cellRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const announceTimer = useRef<number | null>(null);
  const reduced = usePrefersReducedMotion();

  const activeMult = scaleOn ? mult : 1;
  const weights = maskedSoftmax(RAW, activeMult);
  const [cr, cc] = cell;
  const raw = RAW[cr][cc];
  const covered = cc > cr;
  const scaled = raw * activeMult;
  const weight = weights[cr][cc];
  const futureMass = unmaskedFutureMass(RAW, cr, activeMult);
  const showGhost = futureMass >= 0.0005;

  function clearTimer() {
    if (announceTimer.current !== null) {
      window.clearTimeout(announceTimer.current);
      announceTimer.current = null;
    }
  }

  useEffect(
    () => () => {
      if (announceTimer.current !== null) window.clearTimeout(announceTimer.current);
    },
    []
  );

  function setCellAndRow(r: number, c: number, announce: boolean) {
    clearTimer();
    if (r !== cr || c !== cc) setHasMoved(true);
    setCell([r, c]);
    setRow(r);
    if (announce) {
      const w = maskedSoftmax(RAW, activeMult)[r][c];
      setAnnouncement(
        c > r
          ? `Row ${r}, column ${c}: hidden by shutter. The score exists, but the lid makes it minus infinity.`
          : `Row ${r}, column ${c}. Scaled score ${fmt3(RAW[r][c] * activeMult)}, weight ${w.toFixed(3)}.`
      );
    }
  }

  function chooseRow(r: number) {
    setCellAndRow(r, r, false);
    setAnnouncement(rowAnnouncement(r));
  }

  function chooseCell(r: number, c: number) {
    setCellAndRow(r, c, true);
  }

  function onCellKey(e: KeyboardEvent<HTMLButtonElement>, r: number, c: number) {
    let next: Cell | null = null;
    if (e.key === "ArrowRight") next = [r, Math.min(3, c + 1)];
    else if (e.key === "ArrowLeft") next = [r, Math.max(0, c - 1)];
    else if (e.key === "ArrowDown") next = [Math.min(3, r + 1), c];
    else if (e.key === "ArrowUp") next = [Math.max(0, r - 1), c];
    else if (e.key === "Home") next = [r, 0];
    else if (e.key === "End") next = [r, 3];
    if (!next) return;
    e.preventDefault();
    const [nr, nc] = next;
    setCellAndRow(nr, nc, true);
    cellRefs.current[`${nr}-${nc}`]?.focus();
  }

  function toggleScale(on: boolean) {
    clearTimer();
    setScaleOn(on);
    const nextMult = on ? mult : 1;
    const rowW = maskedSoftmax(RAW, nextMult)[cr].map((w) => w.toFixed(3)).join(", ");
    setAnnouncement(
      on
        ? `Scale on. Multiplier ${mult.toFixed(2)}. Row ${cr} weights: ${rowW}.`
        : `Scale off. Raw scores. Row ${cr} weights: ${rowW}.`
    );
  }

  function changeMult(next: number) {
    setMult(next);
    clearTimer();
    const announceScale = () => {
      const rowW = maskedSoftmax(RAW, next)[cr].map((w) => w.toFixed(3)).join(", ");
      setAnnouncement(`Scale ${next.toFixed(2)}. Row ${cr} weights: ${rowW}.`);
    };
    if (reduced) {
      announceScale();
    } else {
      announceTimer.current = window.setTimeout(announceScale, 260);
    }
  }

  function chooseSeat(seat: number) {
    setPick(seat);
    if (seat === 3) {
      setSolved(true);
      setAnnouncement(CHECK_REVEAL);
    } else {
      setAnnouncement(CHECK_NUDGES[seat]);
    }
  }

  const miss = pick !== null && pick !== 3 && !solved;

  return (
    <div className={`ll3-root ll3-mask${hasMoved ? " is-moved" : ""}`}>
      <h2 className="ll3-scene-head">Pull the shutter down on tomorrow.</h2>

      <div className="ll3-scale-strip">
        <div className="ll3-scale-toggle">
          <span className="ll3-scale-switch-label">Scale scores</span>
          <Toggle
            id="ll3-scale-switch"
            label="Scale scores"
            checked={scaleOn}
            onChange={toggleScale}
            offText="scale off"
            onText="scale on"
          />
        </div>
        <div className={`ll3-scale-slider${scaleOn ? "" : " is-off"}`}>
          <div className="ll3-slider-head">
            <label htmlFor="ll3-scale">score scale ×</label>
            <output htmlFor="ll3-scale">{mult.toFixed(2)}</output>
          </div>
          <input
            id="ll3-scale"
            type="range"
            min={0.1}
            max={1}
            step={0.05}
            value={mult}
            disabled={!scaleOn}
            aria-disabled={!scaleOn}
            aria-valuetext={`${mult.toFixed(2)}, ${
              Math.abs(mult - BASE_SCALE) < 1e-9 ? "one over square root of 16" : "score scale"
            }`}
            onChange={(e) => changeMult(Number(e.target.value))}
          />
          <div className="ll3-slider-ends" aria-hidden="true">
            <span>0.10</span>
            <span>1.00</span>
          </div>
        </div>
        <div className="ll3-scale-stamp-wrap">
          <span className={`ll3-scale-stamp${scaleOn ? "" : " is-off"}`}>
            <svg className="ll3-stamp-ring" viewBox="0 0 120 44" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              {ring(STAMP_RING_PATHS)}
            </svg>
            1/√16 = 0.25
          </span>
          {scaleOn ? (
            <span className="ll3-scale-cap">scaled = raw × {mult.toFixed(2)}</span>
          ) : (
            <span className="ll3-raw-note" aria-hidden="true">
              raw scores
            </span>
          )}
        </div>
      </div>

      <div className="ll3-mask-stage">
        <div className="ll3-grid-wrap">
          <p className="ll3-grid-label">rows = queries · columns = keys</p>
          <div className="ll3-grid-cols" aria-hidden="true">
            <span className="ll3-corner" />
            {SEATS.map((c) => (
              <span key={c} className="ll3-col-head">
                <span className="ll3-seat-word">seat</span>
                <span className="ll3-seat-num">{c}</span>
              </span>
            ))}
          </div>
          <div className="ll3-grid-body">
            <div className="ll3-row-labels" role="group" aria-label="Choose the query row">
              {SEATS.map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`ll3-row-btn${row === r ? " is-active" : ""}`}
                  aria-pressed={row === r}
                  onClick={() => chooseRow(r)}
                >
                  <span className="ll3-seat-word">seat</span>
                  <span className="ll3-seat-num">{r}</span>
                </button>
              ))}
            </div>
            <div
              className="ll3-grid"
              role="grid"
              aria-label={`Attention scores for four seats. Row ${row} selected. Scale ${
                scaleOn ? activeMult.toFixed(2) : "off"
              }.`}
              aria-rowcount={4}
              aria-colcount={4}
              style={{ "--ll3-row": row } as CSSProperties}
            >
              <span className="ll3-row-wash" aria-hidden="true" />
              {SEATS.map((r) => (
                <div key={r} role="row" className="ll3-grid-row">
                  {SEATS.map((c) => {
                    const coveredCell = c > r;
                    const w = weights[r][c];
                    const selected = cr === r && cc === c;
                    const label = coveredCell
                      ? `row ${r}, column ${c}, hidden by shutter`
                      : `row ${r}, column ${c}, scaled score ${fmt3(RAW[r][c] * activeMult)}, weight ${w.toFixed(3)}`;
                    return (
                      <button
                        key={c}
                        type="button"
                        role="gridcell"
                        ref={(el) => {
                          cellRefs.current[`${r}-${c}`] = el;
                        }}
                        tabIndex={selected ? 0 : -1}
                        aria-label={label}
                        aria-selected={selected}
                        className={`ll3-cell${r === row ? " is-row" : ""}${selected ? " is-sel" : ""}${
                          coveredCell ? " is-covered" : ""
                        }`}
                        style={
                          coveredCell
                            ? undefined
                            : { backgroundColor: `rgba(47, 93, 140, ${0.06 + 0.45 * w})` }
                        }
                        onClick={() => chooseCell(r, c)}
                        onKeyDown={(e) => onCellKey(e, r, c)}
                      >
                        {coveredCell ? (
                          <>
                            <span className="ll3-cell-score" aria-hidden="true">
                              −∞
                            </span>
                            <span className="ll3-cell-weight" aria-hidden="true">
                              0.000
                            </span>
                          </>
                        ) : (
                          <>
                            <span className="ll3-cell-score" aria-hidden="true">
                              {fmt3(RAW[r][c] * activeMult)}
                            </span>
                            <span className="ll3-cell-weight" aria-hidden="true">
                              {w.toFixed(3)}
                            </span>
                          </>
                        )}
                        {coveredCell && <Slat r={r} c={c} />}
                        {selected && (
                          <span className="ll3-cell-ring" aria-hidden="true">
                            <svg viewBox="0 0 70 58" preserveAspectRatio="none" focusable="false">
                              {ring(CELL_RING_PATHS)}
                            </svg>
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              ))}
              <span className="ll3-cord" aria-hidden="true" />
              <span className="ll3-ring" aria-hidden="true" />
            </div>
          </div>
        </div>

        <p className="ll3-body ll3-mask-p1">
          Each cell dots a query seat with a key seat, divided by √16 = 4. Scaling stops one seat
          swallowing the row.
        </p>

        <div className="ll3-mask-side">
          <p className="ll3-body">
            Seats to the right haven&apos;t happened. The shutter covers them, their score becomes −∞,
            and softmax hands them zero.
          </p>
          <MarginNote tone="pencil" className="ll3-future-note">
            future
          </MarginNote>
        </div>

        <div className="ll3-readout-block">
          <div className="ll3-readout">
            {covered ? (
              <>
                <span className="ll3-ro-a">raw {fmt3(raw)}</span>{" "}
                <span className="ll3-ro-b">→ hidden: −∞ → weight 0.000</span>
              </>
            ) : (
              <>
                <span className="ll3-ro-a">
                  raw {fmt3(raw)} × {activeMult.toFixed(2)}
                </span>{" "}
                <span className="ll3-ro-b">
                  = scaled {fmt3(scaled)} → weight {weight.toFixed(3)}
                </span>
              </>
            )}
          </div>
          {showGhost && (
            <p className="ll3-ghost">
              <span className="ll3-ghost-tag" aria-hidden="true">
                unmasked: {futureMass.toFixed(3)}
              </span>{" "}
              Without the shutter, seat {cr} gives {futureMass.toFixed(3)} to future seats.
            </p>
          )}
        </div>
      </div>

      <p className="ll3-bridge">One grid per head. Llama 3&apos;s 32 query heads share just 8 key/value pairs.</p>

      <section className="ll3-tear" aria-label="Check yourself">
        <span className="ll3-tear-label">row 2 · tear strip</span>
        <p className="ll3-check-prompt">
          Row 2 is asking. Tap the seat the shutter hides on this tear strip.
        </p>
        <div className="ll3-stubs" role="group" aria-label="Choose the seat hidden from row 2">
          {SEATS.map((seat) => {
            const isPick = pick === seat;
            const solvedSeat = solved && seat === 3;
            return (
              <button
                key={seat}
                type="button"
                className={`ll3-stub${isPick ? " is-picked" : ""}${miss && isPick ? " is-circled" : ""}${
                  solvedSeat ? " is-solved" : ""
                }`}
                aria-pressed={isPick}
                onClick={() => chooseSeat(seat)}
              >
                <span className="ll3-stub-seat">seat {seat}</span>
                {seat < 3 ? (
                  <span className="ll3-stub-mark" aria-hidden="true">
                    <svg viewBox="0 0 34 16" focusable="false">
                      <path
                        d="M2 8 C 7 2, 15 2, 20 8 C 15 14, 7 14, 2 8 Z"
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.5"
                      />
                      <circle cx="11" cy="8" r="2.6" fill="#6e675e" />
                    </svg>
                    open
                  </span>
                ) : (
                  <span className="ll3-stub-blank" aria-hidden="true">
                    {solvedSeat && (
                      <>
                        <span className="ll3-stub-slat" />
                        <span className="ll3-stub-slat" />
                        <span className="ll3-stub-slat" />
                        <span className="ll3-stub-inf">−∞</span>
                      </>
                    )}
                  </span>
                )}
                {solvedSeat && <Tick className="ll3-stub-tick" />}
              </button>
            );
          })}
        </div>
        {solved && (
          <p className="ll3-check-good">
            <Tick />
            <span>Column 3 is still in the future. The shutter hides it, so its weight is zero.</span>
          </p>
        )}
        {miss && (
          <p className="ll3-check-nudge">
            <NudgeFace />
            <span>{CHECK_NUDGES[pick]}</span>
          </p>
        )}
      </section>

      <section className="ll3-code" aria-label="Python: masked softmax">
        <CodeBlock label="masked_softmax.py" code={MASKED_CODE} output={MASKED_OUT} highlightLines={[8, 9, 11]} />
        <ul className="ll3-points">
          <li>
            <Py>scores = np.where(future, -np.inf, scaled)</Py>: <Py>np.triu(..., k=1)</Py> keeps the
            diagonal open (a seat may read itself) and marks only seats strictly to the right, which become{" "}
            <Py>-np.inf</Py> so <Py>exp</Py> turns them into exact zeros.
          </li>
          <li>
            <Py>attn = e / e.sum(axis=-1, keepdims=True)</Py>: softmax runs after the mask, so every row
            renormalises over only the seats that have happened (row 2&apos;s three allowed weights{" "}
            <Py>0.227 + 0.763 + 0.010 = 1.000</Py>).
          </li>
        </ul>
      </section>

      <p className="ll3-sr-only" role="status" aria-live="polite">
        {announcement}
      </p>
    </div>
  );
}

