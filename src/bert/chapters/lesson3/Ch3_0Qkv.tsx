import { useState, type CSSProperties } from "react";
import { Toggle } from "../../../components/Toggle";
import { Sketch, Swoosh } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, ShapeTag } from "../../../gpt2/kit/ui";
import { roughEllipse } from "../../../lib/rough";
import { BERT_BASE, TINY } from "../../data";
import { QKV_CODE, QKV_OUT, SEATS, WEIGHTS, causalRow } from "./parts";
import "./lesson.css";

const CENTER_X = 304;
const CENTER_Y = 220;
const RX = 0.41 * 608;
const RY = 0.36 * 440;
const RX_NARROW = 0.38 * 608;
const RY_NARROW = 0.34 * 440;

interface Point {
  x: number;
  y: number;
}

function seatPoint(i: number, rx: number, ry: number): Point {
  const angle = -Math.PI / 2 + (i * Math.PI * 2) / 7;
  return { x: CENTER_X + rx * Math.cos(angle), y: CENTER_Y + ry * Math.sin(angle) };
}

const SEAT_POINTS = SEATS.map((_, i) => seatPoint(i, RX, RY));
const SEAT_POINTS_NARROW = SEATS.map((_, i) => seatPoint(i, RX_NARROW, RY_NARROW));

function threadPath(from: Point, to: Point, i: number): { d: string; cx: number; cy: number; label: Point } {
  if (i === 0 && Math.abs(from.x - to.x) < 0.01 && Math.abs(from.y - to.y) < 0.01) {
    const d = `M ${from.x - 10} ${from.y + 8} C ${from.x - 46} ${from.y - 24}, ${from.x + 20} ${from.y - 46}, ${from.x + 24} ${from.y - 8} S ${from.x - 2} ${from.y + 20}, ${from.x} ${from.y}`;
    return { d, cx: from.x, cy: from.y, label: { x: from.x - 62, y: from.y - 34 } };
  }
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len = Math.hypot(dx, dy) || 1;
  const side = i % 2 === 0 ? 1 : -1;
  const bow = side * (16 + (i % 3) * 5);
  const cx = (from.x + to.x) / 2 + (-dy / len) * bow;
  const cy = (from.y + to.y) / 2 + (dx / len) * bow;
  const t = 0.55;
  const lx = (1 - t) * (1 - t) * from.x + 2 * (1 - t) * t * cx + t * t * to.x;
  const ly = (1 - t) * (1 - t) * from.y + 2 * (1 - t) * t * cy + t * t * to.y;
  return { d: `M ${from.x} ${from.y} Q ${cx} ${cy} ${to.x} ${to.y}`, cx, cy, label: { x: lx, y: ly } };
}

function curtainPath(p: Point): string {
  const x0 = p.x - 48;
  const x1 = p.x + 48;
  const y0 = p.y - 40;
  const y1 = p.y + 28;
  let d = `M ${x0} ${y0} L ${x1} ${y0} L ${x1} ${y1}`;
  const scallops = 5;
  for (let s = scallops - 1; s >= 0; s--) {
    const sx = x0 + ((x1 - x0) * s) / scallops;
    const ex = x0 + ((x1 - x0) * (s + 1)) / scallops;
    d += ` Q ${(sx + ex) / 2} ${y1 + 11} ${sx} ${y1}`;
  }
  return `${d} Z`;
}

const TABLE_RIM = roughEllipse(CENTER_X, CENTER_Y, 498, 316, {
  seed: "b3-qkv-table-rim",
  stroke: "#23201C",
  strokeWidth: 2,
  roughness: 1.3,
});
const TABLE_GRAIN_A = roughEllipse(CENTER_X, CENTER_Y, 438, 266, {
  seed: "b3-qkv-table-grain-a",
  stroke: "#6E675E",
  strokeWidth: 1,
  roughness: 1.7,
});
const TABLE_GRAIN_B = roughEllipse(CENTER_X, CENTER_Y, 366, 214, {
  seed: "b3-qkv-table-grain-b",
  stroke: "#6E675E",
  strokeWidth: 1,
  roughness: 1.7,
});

const SEAT_LABELS = [
  "make [CLS] the query",
  "make the query seat 1 (the)",
  "make cat the query",
  "make the query seat 3 ([SEP])",
  "make it the query",
  "make slept the query",
  "make the query seat 6 ([SEP])",
];

const NUDGES: Record<"B" | "C", string> = {
  B: "That's a causal triangle — GPT-2's pattern. BERT has no future to hide.",
  C: "Strict triangle blocks the diagonal too. In BERT a token can look at itself and both sides.",
};
const CORRECT =
  "Right — 8 × 8 = 64 cells. No seat hides from another, so every one of the 64 cells can carry weight.";
const REVEAL = "A — 64 cells: every query looks at all 8 tokens, itself included.";

const TILES = [
  { id: "A", label: "Full square · 64 cells" },
  { id: "B", label: "Triangle + diagonal · 36 cells" },
  { id: "C", label: "Strict triangle · 28 cells" },
] as const;

type TileId = (typeof TILES)[number]["id"];

function MiniGrid({ kind }: { kind: TileId }) {
  const cells: React.ReactElement[] = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const inked = kind === "A" ? true : kind === "B" ? c <= r : c < r;
      cells.push(
        <rect
          key={`${r}-${c}`}
          x={4 + c * 9}
          y={4 + r * 9}
          width="8"
          height="8"
          fill={inked ? "#2F5D8C" : "none"}
          fillOpacity={inked ? "0.58" : "1"}
          stroke="#23201C"
          strokeWidth="0.75"
        />
      );
    }
  }
  return (
    <svg className="b3-qkv-minigrid" viewBox="0 0 80 80" aria-hidden="true" focusable="false">
      {cells}
    </svg>
  );
}

function Arrow({ vertical = false }: { vertical?: boolean }) {
  return (
    <svg
      className={`b3-qkv-arrow${vertical ? " is-vertical" : ""}`}
      viewBox="0 0 28 12"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M2 6 H23 M17 2 L23 6 L17 10"
        fill="none"
        stroke="#6E675E"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

const xShape = `x (1, 7, ${BERT_BASE.embd})`;
const qkvShape = `q, k, v (1, ${BERT_BASE.heads}, 7, ${BERT_BASE.headDim})`;
const scoreShape = `scores (1, ${BERT_BASE.heads}, 7, 7)`;

export default function Ch3_0Qkv() {
  const [query, setQuery] = useState(4);
  const [causal, setCausal] = useState(false);
  const [picked, setPicked] = useState<TileId | null>(null);
  const [solved, setSolved] = useState(false);
  const [announceKey, setAnnounceKey] = useState(0);

  const causalWeights = causalRow(query);
  const source = SEAT_POINTS[query];
  const sourceNarrow = SEAT_POINTS_NARROW[query];
  const listLabel = `Attention weights for ${SEATS[query]} as query, ${
    causal ? "causal curtain" : "open table"
  }`;

  const pick = (id: TileId) => {
    setPicked(id);
    if (id === "A") setSolved(true);
    setAnnounceKey((k) => k + 1);
  };

  const feedback = picked === null ? null : picked === "A" ? CORRECT : NUDGES[picked];

  return (
    <section className={`b3-qkv${causal ? " is-causal" : ""}`} aria-label="Queries, keys and values">
      <p className="b3-copy b3-qkv-copy">
        Each token makes three projections: a query (what I'm looking for), a key (what I offer) and a
        value (what I pass on if chosen). A query meets every key and gets a weight. GPT-2 pins a
        curtain over the future; BERT leaves the whole table open, so every seat can talk to every
        other seat — both directions,{" "}
        <Swoosh seed="b3-qkv-copy-swoosh" color="#2F5D8C">
          no curtain
        </Swoosh>
        .
      </p>

      <div className="b3-qkv-controls">
        <Toggle
          id="b3-qkv-curtain"
          label="Causal curtain"
          checked={causal}
          onChange={setCausal}
          offText="Open table"
          onText="Causal curtain"
        />
        <div className="b3-qkv-swatchwrap">
          <span className="b3-qkv-swatch" aria-hidden="true" />
          <span className="b3-qkv-swatch-label">not BERT</span>
        </div>
      </div>

      <div className="b3-qkv-tablewrap">
        <div className="b3-qkv-scene">
          <svg
            className="b3-qkv-tableart"
            viewBox="0 0 608 440"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <g className="b3-qkv-tablegeom">
              <ellipse cx={CENTER_X} cy={CENTER_Y} rx={RX} ry={RY} fill="#F4EEE0" />
              <Sketch paths={TABLE_RIM} />
              <g className="b3-qkv-grain">
                <Sketch paths={TABLE_GRAIN_A} />
                <Sketch paths={TABLE_GRAIN_B} />
              </g>
              <circle cx={CENTER_X} cy={CENTER_Y} r="5" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.6" />
              <path d={`M ${CENTER_X - 16} ${CENTER_Y} H ${CENTER_X + 16} M ${CENTER_X} ${CENTER_Y - 16} V ${CENTER_Y + 16}`} stroke="#6E675E" strokeWidth="1" />
            </g>
          </svg>

          <svg
            className="b3-qkv-threads"
            viewBox="0 0 608 440"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <defs>
              <pattern id="b3-qkv-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width="8" height="8" fill="#F4EEE0" />
                <line x1="0" y1="0" x2="0" y2="8" stroke="#C8462F" strokeWidth="1.6" />
              </pattern>
            </defs>
            <g className="b3-qkv-threadgeom">
              {SEATS.map((_, i) => {
                if (causal && i > query) return null;
                const w = causal ? causalWeights[i] : WEIGHTS[query][i];
                const curve = threadPath(source, SEAT_POINTS[i], i === query ? 0 : i + 1);
                return (
                  <path
                    key={`${query}-${causal ? "c" : "o"}-${i}`}
                    d={curve.d}
                    fill="none"
                    stroke="#2F5D8C"
                    strokeWidth={1.2 + 3.6 * w}
                    strokeLinecap="round"
                    pathLength={1}
                    className="b3-qkv-thread"
                    style={{ "--b3-qkv-i": i } as CSSProperties}
                  />
                );
              })}
              {causal &&
                SEATS.map((_, i) =>
                  i > query ? (
                    <path
                      key={`curtain-${query}-${i}`}
                      d={curtainPath(SEAT_POINTS[i])}
                      fill="url(#b3-qkv-hatch)"
                      stroke="#C8462F"
                      strokeWidth="1.5"
                      className="b3-qkv-curtain"
                    />
                  ) : null
                )}
            </g>
          </svg>

          <div className="b3-qkv-labels">
            {SEATS.map((token, i) => {
              if (causal && i > query) return null;
              const w = causal ? causalWeights[i] : WEIGHTS[query][i];
              const curve = threadPath(source, SEAT_POINTS[i], i === query ? 0 : i + 1);
              const curveNarrow = threadPath(sourceNarrow, SEAT_POINTS_NARROW[i], i === query ? 0 : i + 1);
              return (
                <span
                  key={`${query}-${causal ? "c" : "o"}-label-${i}`}
                  className="b3-qkv-thread-label"
                  style={
                    {
                      "--b3-qkv-lx": `${(curve.label.x / 608) * 100}%`,
                      "--b3-qkv-ly": `${(curve.label.y / 440) * 100}%`,
                      "--b3-qkv-lx-n": `${(curveNarrow.label.x / 608) * 100}%`,
                      "--b3-qkv-ly-n": `${(curveNarrow.label.y / 440) * 100}%`,
                      "--b3-qkv-i": i,
                    } as CSSProperties
                  }
                >
                  {token} {w.toFixed(causal ? 3 : 2)}
                </span>
              );
            })}
          </div>

          <div className="b3-qkv-seats" role="group" aria-label="Choose the query seat">
            {SEATS.map((token, i) => {
              const hidden = causal && i > query;
              const active = query === i;
              return (
                <button
                  key={`${token}-${i}`}
                  type="button"
                  className={`b3-qkv-seat b3-qkv-seat-${i}${active ? " is-active" : ""}${
                    hidden ? " is-hidden" : ""
                  }`}
                  aria-label={SEAT_LABELS[i]}
                  aria-pressed={active}
                  onClick={() => setQuery(i)}
                >
                  <span className="b3-qkv-seat-hole" aria-hidden="true" />
                  <span className="b3-qkv-seat-num">{i}</span>
                  <span className="b3-qkv-seat-token">{token}</span>
                  {hidden && <span className="b3-qkv-hidden-stamp">hidden</span>}
                  {active && (
                    <>
                      <span className="b3-qkv-pin" aria-hidden="true">
                        <svg viewBox="0 0 18 26" focusable="false">
                          <polygon points="9,1 17,9 12,25 4,25 1,9" fill="#2F5D8C" stroke="#23201C" strokeWidth="1.2" />
                          <path d="M9 2 L6 12 L9 24 M9 2 L12 12 L9 24" fill="none" stroke="#FBF7EE" strokeWidth="1" opacity="0.82" />
                          <polygon points="1,9 17,9 12,25 4,25" fill="#1E466F" opacity="0.25" />
                        </svg>
                      </span>
                      <span className="b3-qkv-querytag" aria-hidden="true">
                        query seat
                      </span>
                    </>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        <div className="b3-qkv-listwrap">
          <p className="b3-qkv-listhead">weights</p>
          <ol className="b3-qkv-list" aria-label={listLabel}>
            {SEATS.map((token, i) => {
              const hidden = causal && i > query;
              const weight = hidden ? 0 : causal ? causalWeights[i] : WEIGHTS[query][i];
              const value = hidden ? "0" : causal ? weight.toFixed(3) : weight.toFixed(2);
              return (
                <li key={`${token}-${i}`} className={`b3-qkv-listrow${hidden ? " is-hidden" : ""}`}>
                  <span className="b3-qkv-listlabel">
                    {i} {token}
                  </span>
                  <span className="b3-qkv-bar" aria-hidden="true">
                    <span className="b3-qkv-barfill" style={{ width: `${Math.max(3, weight * 100)}%` }} />
                  </span>
                  <span className="b3-qkv-listval">
                    {value}
                    {hidden && <span className="b3-qkv-listhidden"> · hidden</span>}
                  </span>
                </li>
              );
            })}
          </ol>
        </div>

        <div className="b3-qkv-margin">
          <MarginNote tone={causal ? "red" : "pencil"}>
            {causal ? "not BERT" : "no seat is hidden"}
          </MarginNote>
          <svg className="b3-qkv-margin-arrow" viewBox="0 0 40 18" aria-hidden="true" focusable="false">
            <path d="M2 13 C 12 3, 25 3, 38 9 M31 4 L38 9 L30 13" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
        </div>
      </div>

      <div className="b3-qkv-shapes">
        <div className="b3-qkv-shapetrail">
          <ShapeTag>{xShape}</ShapeTag>
          <Arrow />
          <ShapeTag>{qkvShape}</ShapeTag>
          <Arrow />
          <ShapeTag>{scoreShape}</ShapeTag>
        </div>
        <span className="b3-qkv-tiny">
          Tiny: {TINY.heads} heads × {TINY.headDim}
        </span>
        <span className="b3-qkv-bias">+ bq, bk, bv, bo (in counts · omitted in snippets)</span>
      </div>

      <div className="b3-code-wrap">
        <CodeBlock label="qkv.py" code={QKV_CODE} output={QKV_OUT} />
      </div>

      <div className="b3-qkv-check">
        <p className="b3-qkv-strip-label">T = 8 tokens · no future, no curtain</p>
        <p className="b3-qkv-prompt">T = 8 tokens. No future, no curtain. Which grid matches BERT's attention?</p>
        <div className="b3-qkv-tiles" role="group" aria-label="Choose BERT's attention grid for 8 tokens">
          {TILES.map((tile) => {
            const isPicked = picked === tile.id;
            const showTick = solved && tile.id === "A";
            const showUnderline = isPicked && tile.id !== "A";
            return (
              <button
                key={tile.id}
                type="button"
                className={`b3-qkv-tile${isPicked ? " is-picked" : ""}${showTick ? " is-correct" : ""}`}
                aria-pressed={isPicked}
                onClick={() => pick(tile.id)}
              >
                <span className="b3-qkv-tilegrid">
                  <MiniGrid kind={tile.id} />
                </span>
                <span className="b3-qkv-tilelabel">{tile.label}</span>
                {showTick && (
                  <span className="b3-qkv-tick" aria-hidden="true">
                    <svg viewBox="0 0 32 32" focusable="false">
                      <path d="M6 17 L13 24 L27 7" fill="none" stroke="#2F7A55" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </span>
                )}
                {showUnderline && <span className="b3-qkv-pencil-line" aria-hidden="true" />}
              </button>
            );
          })}
        </div>
        <div className="b3-qkv-result">
          <div role="status" aria-live="polite" aria-atomic="true">
            {feedback && (
              <p
                key={`${picked}-${announceKey}`}
                className={`b3-qkv-feedback${picked === "A" ? " is-good" : " is-nudge"}`}
              >
                <span>{feedback}</span>
                {picked === "A" && (
                  <span className="b3-qkv-stamp">
                    <svg viewBox="0 0 26 26" aria-hidden="true" focusable="false">
                      <path d="M4 14 L10 20 L22 5" fill="none" stroke="#2F7A55" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                    full square
                  </span>
                )}
              </p>
            )}
          </div>
          {solved && <p className="b3-qkv-reveal">{REVEAL}</p>}
        </div>
      </div>
    </section>
  );
}
