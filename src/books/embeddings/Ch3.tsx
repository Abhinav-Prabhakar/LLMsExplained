import { useMemo, useRef, useState } from "react";
import { roughRect } from "../../lib/rough";
import {
  CHECK_PINS,
  ID_OF,
  ROWS,
  TOY_WORDS,
  clampDistinct,
  distCells,
  fmtSigned,
  rowOf,
  speak,
  speakVal,
} from "./data";
import { Bridge, MintStamp, RoughPaths, WithNotches } from "./parts";
import "./book.css";

type ToyWord = (typeof TOY_WORDS)[number];

const TOY_LIST: ToyWord[] = ["␣bread", "␣toast", "␣hammer"];
const WORD_COLOR: Record<string, string> = {
  "␣bread": "#d2a545",
  "␣toast": "#2f5d8c",
  "␣hammer": "#c8462f",
};

const PAIR_ORDER: Array<{ key: string; a: ToyWord; b: ToyWord }> = [
  { key: "bread-toast", a: "␣bread", b: "␣toast" },
  { key: "bread-hammer", a: "␣bread", b: "␣hammer" },
  { key: "toast-hammer", a: "␣toast", b: "␣hammer" },
];

const INITIAL_LIVE =
  "space bread row pulled. Cell 1 is plus 0.7, cell 2 is plus 0.6.";

const CHECK_REVEAL = "A and C: 0.14 apart. Close numbers, close neighbours.";
const CHECK_NUDGE =
  "Compare the numbers cell by cell. One pair nearly matches on both.";

const MAP_CENTER = 120;
const MAP_SCALE = 84;

function fmtCoord(v: number): string {
  return v < 0 ? `−${Math.abs(v).toFixed(1)}` : v.toFixed(1);
}

function mapPos(word: string, xCell: number, yCell: number) {
  const r = rowOf(word);
  const px = MAP_CENTER + r[xCell - 1] * MAP_SCALE;
  const py = MAP_CENTER - r[yCell - 1] * MAP_SCALE;
  return { left: `${(px / 240) * 100}%`, top: `${(py / 240) * 100}%`, px, py };
}

function Dial({
  axis,
  cell,
  value,
  onRange,
  onCommit,
  onStep,
}: {
  axis: "x" | "y";
  cell: number;
  value: number;
  onRange: (raw: number) => void;
  onCommit: () => void;
  onStep: (dir: -1 | 1) => void;
}) {
  const angle = ((cell - 1) / 8) * Math.PI * 2 - Math.PI / 2;
  const kx = 60 + Math.cos(angle) * 31;
  const ky = 60 + Math.sin(angle) * 31;
  const ticks = Array.from({ length: 8 }, (_, i) => {
    const a = (i / 8) * Math.PI * 2 - Math.PI / 2;
    return {
      x1: 60 + Math.cos(a) * 41,
      y1: 60 + Math.sin(a) * 41,
      x2: 60 + Math.cos(a) * 47,
      y2: 60 + Math.sin(a) * 47,
      hot: i === cell - 1,
    };
  });
  return (
    <div className={`b2-ch3-dial b2-ch3-dial-${axis}`}>
      <div className="b2-ch3-dialface" aria-hidden="true">
        <svg viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="52" fill="#d7b166" stroke="#23201c" strokeWidth="1.8" />
          <circle cx="60" cy="60" r="46" fill="#f0e2c4" stroke="#8f6a2b" strokeWidth="1.3" />
          <circle cx="60" cy="60" r="38" fill="none" stroke="rgba(143,106,43,0.35)" strokeWidth="1" strokeDasharray="2 4" />
          {ticks.map((t, i) => (
            <line
              key={i}
              x1={t.x1}
              y1={t.y1}
              x2={t.x2}
              y2={t.y2}
              stroke={t.hot ? "#4e735f" : "#6e675e"}
              strokeWidth={t.hot ? 2.6 : 1.5}
              strokeLinecap="round"
            />
          ))}
          <line x1="60" y1="60" x2={kx} y2={ky} stroke="#4e735f" strokeWidth="2.4" strokeLinecap="round" />
          <circle cx={kx} cy={ky} r="5.5" fill="#d2a545" stroke="#23201c" strokeWidth="1.5" />
          <circle cx={kx - 1.5} cy={ky - 1.7} r="1.4" fill="rgba(255,255,255,0.7)" />
          <circle cx="60" cy="60" r="3.4" fill="#23201c" />
        </svg>
        <span className="b2-ch3-dialcenter">{axis}</span>
      </div>
      <input
        className="b2-ch3-range"
        type="range"
        min={1}
        max={8}
        step={1}
        value={cell}
        aria-label={`${axis}: choose a cell of the row`}
        aria-valuetext={`cell ${cell}, value ${speakVal(value)}`}
        onChange={(e) => onRange(Number(e.target.value))}
        onPointerUp={onCommit}
        onBlur={onCommit}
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
            onCommit();
          }
        }}
      />
      <div className="b2-ch3-steppers">
        <button
          type="button"
          className="b2-ch3-stepbtn"
          aria-label={`${axis}: previous cell`}
          onClick={() => onStep(-1)}
        >
          −
        </button>
        <span className="b2-ch3-steplabel">
          cell {cell}
        </span>
        <button
          type="button"
          className="b2-ch3-stepbtn"
          aria-label={`${axis}: next cell`}
          onClick={() => onStep(1)}
        >
          +
        </button>
      </div>
    </div>
  );
}

export default function Ch3() {
  const [word, setWord] = useState<ToyWord>("␣bread");
  const [xCell, setXCell] = useState(1);
  const [yCell, setYCell] = useState(2);
  const [visited, setVisited] = useState<ToyWord[]>(["␣bread"]);
  const [notePairs, setNotePairs] = useState<Set<string>>(() => new Set());
  const [live, setLive] = useState(INITIAL_LIVE);
  const [justSkipped, setJustSkipped] = useState<"x" | "y" | null>(null);
  const [checkPicked, setCheckPicked] = useState<string[]>([]);
  const cellsRef = useRef({ x: 1, y: 2 });
  const lastAnnouncedRef = useRef("");
  const row = rowOf(word);
  const wordId = ID_OF[word];

  const updateCells = (nx: number, ny: number) => {
    cellsRef.current = { x: nx, y: ny };
    setXCell(nx);
    setYCell(ny);
  };

  const announceCells = (x: number, y: number) => {
    const key = `${x}-${y}`;
    if (lastAnnouncedRef.current === key) return;
    lastAnnouncedRef.current = key;
    const dBT = distCells("␣bread", "␣toast", x, y).toFixed(2);
    const dHT = distCells("␣hammer", "␣toast", x, y).toFixed(2);
    const dHB = distCells("␣hammer", "␣bread", x, y).toFixed(2);
    setLive(
      `Cells ${x} and ${y}: bread and toast are ${dBT} apart; hammer is ${dHT} from toast and ${dHB} from bread.`
    );
  };

  const setCell = (
    axis: "x" | "y",
    raw: number,
    announce: boolean
  ) => {
    const cur = cellsRef.current;
    const other = axis === "x" ? cur.y : cur.x;
    const normalized = ((Math.round(raw) - 1 + 8) % 8) + 1;
    const skipped = normalized === other;
    const next = clampDistinct(axis, raw, other);
    setJustSkipped(skipped ? axis : null);
    if (next === (axis === "x" ? cur.x : cur.y)) {
      if (announce) announceCells(cur.x, cur.y);
      return;
    }
    const nx = axis === "x" ? next : cur.x;
    const ny = axis === "y" ? next : cur.y;
    updateCells(nx, ny);
    if (announce) {
      announceCells(nx, ny);
    }
  };

  const onRange = (axis: "x" | "y", raw: number) => {
    setCell(axis, raw, false);
  };
  const onCommit = () => {
    const c = cellsRef.current;
    announceCells(c.x, c.y);
  };
  const onStep = (axis: "x" | "y", dir: -1 | 1) => {
    const cur = cellsRef.current;
    const value = axis === "x" ? cur.x : cur.y;
    setCell(axis, value + dir, true);
  };

  const pairKeyFor = (a: ToyWord, b: ToyWord) =>
    PAIR_ORDER.find((p) => (p.a === a && p.b === b) || (p.a === b && p.b === a))?.key;

  const selectWord = (nextWord: ToyWord) => {
    const others = visited.filter((w) => w !== nextWord);
    const nextVisited = visited.includes(nextWord) ? visited : [...visited, nextWord];
    setWord(nextWord);
    setVisited(nextVisited);
    setJustSkipped(null);
    lastAnnouncedRef.current = "";

    setNotePairs((prev) => {
      const nextSet = new Set(prev);
      for (const other of TOY_LIST) {
        if (other === nextWord) continue;
        const k = pairKeyFor(nextWord, other);
        if (k) nextSet.add(k);
      }
      return nextSet;
    });

    const r = ROWS[nextWord];
    const x = cellsRef.current.x;
    const y = cellsRef.current.y;
    const vx = r[x - 1];
    const vy = r[y - 1];

    let liveText = "";
    if (nextWord === "␣toast") {
      liveText = `${speak(nextWord)} row: cell ${x} is ${speakVal(vx)}, cell ${y} is ${speakVal(vy)}.`;
    } else {
      liveText = `${speak(nextWord)} row pulled.`;
      if (nextWord !== "␣hammer") {
        liveText += ` Cell ${x} is ${speakVal(vx)}, cell ${y} is ${speakVal(vy)}.`;
      }
    }
    if (others.length > 0) {
      const ranked = [...others].sort(
        (a, b) => distCells(nextWord, a, x, y) - distCells(nextWord, b, x, y)
      );
      const near = ranked[0];
      const d = distCells(nextWord, near, x, y).toFixed(2);
      liveText += ` It lands ${d} from ${speak(near)}.`;
      if (nextWord === "␣hammer") {
        liveText += " Close rows land close; far rows land far.";
      }
    }
    setLive(liveText);
  };

  const distancePairs = PAIR_ORDER.filter((p) => notePairs.has(p.key));
  const showDistances = visited.length >= 2 && distancePairs.length > 0;
  const allThreeVisited = visited.length === 3;

  const readoutX = row[xCell - 1];
  const readoutY = row[yCell - 1];

  const togglePin = (id: string) => {
    const prev = checkPicked;
    let next: string[];
    if (prev.includes(id)) {
      next = prev.filter((p) => p !== id);
      setLive(`Pin ${id} put back. Pick another pin.`);
    } else if (prev.length < 2) {
      next = [...prev, id];
      if (next.length === 1) setLive(`Pin ${id} picked. Pick one more pin.`);
    } else {
      next = [prev[1], id];
    }
    if (next.length === 2) {
      const sorted = [...next].sort();
      if (sorted[0] === "A" && sorted[1] === "C") {
        setLive(CHECK_REVEAL);
      } else {
        setLive(CHECK_NUDGE);
      }
    }
    setCheckPicked(next);
  };

  const checkSorted = [...checkPicked].sort();
  const checkCorrect =
    checkPicked.length === 2 && checkSorted[0] === "A" && checkSorted[1] === "C";
  const checkWrong = checkPicked.length === 2 && !checkCorrect;

  const tapeFrame = useMemo(
    () =>
      roughRect(1, 1, 118, 428, {
        seed: "b2-230-tapecard",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.4,
      }),
    []
  );

  return (
    <div className="b2-root b2-ch3">
      <div className="b2-ch3-grid">
        {/* Left: hanging tag + measuring tape */}
        <div className="b2-ch3-left">
          <p className="b2-hand b2-ch3-handline">Pull the tag. Read the row.</p>
          <div className="b2-ch3-tagzone">
            <div className="b2-ch3-rail" aria-hidden="true">
              <span className="b2-ch3-railhook" />
            </div>
            <div className="b2-ch3-taghang">
              <svg className="b2-ch3-tagstring" viewBox="0 0 44 34" aria-hidden="true">
                <path
                  d="M22 0 C 20 10 15 18 20 28"
                  fill="none"
                  stroke="#4e735f"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                <circle cx="21" cy="27" r="5.4" fill="none" stroke="#d2a545" strokeWidth="2.4" />
                <circle cx="21" cy="27" r="5.4" fill="none" stroke="#23201c" strokeWidth="0.9" />
              </svg>
              <div className="b2-ch3-tag" key={word}>
                <span className="b2-ch3-tagword">
                  <WithNotches text={word} />
                </span>
                <span className="b2-ch3-tagid">{wordId}</span>
              </div>
            </div>
            <span className="b2-hand b2-ch3-taglabel">
              tag {wordId} → its row
            </span>
          </div>

          <div className="b2-ch3-tapewrap">
            <div className="b2-ch3-tape" key={`tape-${word}`}>
              <svg
                className="b2-ch3-tapebg"
                viewBox="0 0 120 430"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <rect x="3" y="3" width="114" height="424" fill="#fffdf7" />
                <RoughPaths paths={tapeFrame} />
                <g stroke="rgba(110,103,94,0.55)" strokeWidth="1.1">
                  {Array.from({ length: 21 }, (_, i) => (
                    <g key={i}>
                      <line x1="3" y1={12 + i * 20} x2={i % 5 === 0 ? 15 : 9} y2={12 + i * 20} />
                      <line x1="117" y1={12 + i * 20} x2={i % 5 === 0 ? 105 : 111} y2={12 + i * 20} />
                    </g>
                  ))}
                </g>
                <circle cx="60" cy="16" r="7" fill="#f0e2c4" stroke="#d2a545" strokeWidth="2.2" />
                <circle cx="60" cy="16" r="2.4" fill="#fffdf7" stroke="#6e675e" strokeWidth="1" />
              </svg>
              <div className="b2-ch3-cells" role="list" aria-label={`Row for ${speak(word)}, eight numbers`}>
                {row.map((v, i) => {
                  const idx = i + 1;
                  const isX = idx === xCell;
                  const isY = idx === yCell;
                  const barPct = Math.min(Math.abs(v), 0.8) / 0.8 * 50;
                  return (
                    <div
                      key={idx}
                      role="listitem"
                      className={`b2-ch3-cell${isX ? " is-x" : ""}${isY ? " is-y" : ""}`}
                    >
                      {isX && <span className="b2-ch3-celltab is-x">x</span>}
                      {isY && <span className="b2-ch3-celltab is-y">y</span>}
                      <span className="b2-ch3-cellidx">{idx}</span>
                      <span className={`b2-ch3-cellval${v < 0 ? " is-neg" : ""}`}>
                        {fmtSigned(v)}
                      </span>
                      <span className="b2-ch3-cellbar" aria-hidden="true">
                        <span className="b2-ch3-bartrack" />
                        <span className="b2-ch3-barzero" />
                        <span
                          className={`b2-ch3-barfill${v < 0 ? " is-neg" : ""}`}
                          style={{
                            width: `${barPct}%`,
                            left: v < 0 ? undefined : "50%",
                            right: v < 0 ? "50%" : undefined,
                          }}
                        />
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
            <p className="b2-ch3-tapecaption">one row: eight numbers on our toy shelf.</p>
            <p className="b2-ch3-twoofeight">viewing 2 of 8 cells</p>
            <p className="b2-hand b2-ch3-cellnote">
              cell {xCell} → x · cell {yCell} → y
            </p>
            <p className="b2-ch3-realnote">two numbers of eight; the real row has 768</p>
          </div>

          <div className="b2-ch3-clipping">
            <span className="b2-ch3-cliptape t1" aria-hidden="true" />
            <span className="b2-ch3-cliptape t2" aria-hidden="true" />
            <p className="b2-ch3-cliptext">GPT-2 small: 50,257 rows × 768 numbers</p>
            <p className="b2-ch3-clipsub">real GPT-2 small row: 768 numbers</p>
          </div>
        </div>

        {/* Right: word tabs, dials, map corner, distance note */}
        <div className="b2-ch3-right">
          <div className="b2-ch3-tabs" role="group" aria-label="Choose a word row">
            {TOY_WORDS.map((w) => {
              const active = w === word;
              return (
                <button
                  key={w}
                  type="button"
                  className={`b2-ch3-wordtab${active ? " is-active" : ""}`}
                  aria-pressed={active}
                  onClick={() => selectWord(w)}
                >
                  <span className="b2-ch3-tabnail" aria-hidden="true" />
                  <span className="b2-ch3-tabword">
                    <WithNotches text={w} />
                  </span>
                  <span className="b2-ch3-tabid">{ID_OF[w]}</span>
                </button>
              );
            })}
          </div>

          <div className="b2-ch3-dialplate">
            <Dial
              axis="x"
              cell={xCell}
              value={readoutX}
              onRange={(raw) => onRange("x", raw)}
              onCommit={onCommit}
              onStep={(dir) => onStep("x", dir)}
            />
            <Dial
              axis="y"
              cell={yCell}
              value={readoutY}
              onRange={(raw) => onRange("y", raw)}
              onCommit={onCommit}
              onStep={(dir) => onStep("y", dir)}
            />
          </div>
          <div className="b2-ch3-readoutwrap">
            <p className="b2-ch3-readout">
              x = cell {xCell} ({fmtSigned(readoutX)}) · y = cell {yCell} ({fmtSigned(readoutY)})
            </p>
            <p className="b2-ch3-sublabel">viewing 2 of 8 cells</p>
            <p className={`b2-hand b2-ch3-distinctnote${justSkipped ? " is-hot" : ""}`}>
              x and y use two different cells
            </p>
          </div>

          <div className="b2-ch3-dialslip">
            <p className="b2-hand b2-ch3-dialslipmain">row = shelf[{wordId}]</p>
            <p className="b2-ch3-dialslipsub">ask for address {wordId}, get its row</p>
          </div>

          <div className="b2-ch3-mapwrap">
            <div className="b2-ch3-map" role="img" aria-label={`Map corner showing ${visited.map(speak).join(", ")}`}>
              <svg viewBox="0 0 240 240" aria-hidden="true" focusable="false">
                <defs>
                  <pattern id="b2-ch3-mapdots" width="12" height="12" patternUnits="userSpaceOnUse">
                    <circle cx="1" cy="1" r="0.8" fill="rgba(110,103,94,0.35)" />
                  </pattern>
                </defs>
                <rect x="8" y="8" width="224" height="224" rx="2" fill="#fbf7ee" />
                <rect x="8" y="8" width="224" height="224" rx="2" fill="url(#b2-ch3-mapdots)" />
                <g stroke="rgba(110,103,94,0.32)" strokeWidth="1" strokeDasharray="3 5">
                  {[-1, -0.5, 0.5, 1].map((tick) => {
                    const p = MAP_CENTER + tick * MAP_SCALE;
                    return (
                      <g key={tick}>
                        <line x1={p} y1="30" x2={p} y2="210" />
                        <line x1="30" y1={p} x2="210" y2={p} />
                      </g>
                    );
                  })}
                </g>
                <g stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round">
                  <line x1="22" y1="120" x2="218" y2="120" />
                  <line x1="218" y1="120" x2="210" y2="116" />
                  <line x1="218" y1="120" x2="210" y2="124" />
                  <line x1="120" y1="218" x2="120" y2="22" />
                  <line x1="120" y1="22" x2="116" y2="30" />
                  <line x1="120" y1="22" x2="124" y2="30" />
                </g>
                <text x="28" y="114" fontSize="9" fill="#6e675e" fontFamily="system-ui, sans-serif">−1</text>
                <text x="203" y="114" fontSize="9" fill="#6e675e" fontFamily="system-ui, sans-serif">+1</text>
                <text x="126" y="213" fontSize="9" fill="#6e675e" fontFamily="system-ui, sans-serif">−1</text>
                <text x="126" y="32" fontSize="9" fill="#6e675e" fontFamily="system-ui, sans-serif">+1</text>
              </svg>
              {visited.map((w) => {
                const pos = mapPos(w, xCell, yCell);
                return (
                  <span
                    key={w}
                    className={`b2-ch3-pin is-${w === "␣bread" ? "bread" : w === "␣toast" ? "toast" : "hammer"}${
                      w === word ? " is-active" : ""
                    }`}
                    style={pos}
                  >
                    <span
                      className="b2-ch3-pinhead"
                      style={{ background: WORD_COLOR[w] }}
                      aria-hidden="true"
                    />
                    <span className="b2-ch3-pinlabel">
                      <WithNotches text={w} />
                    </span>
                  </span>
                );
              })}
            </div>
            {showDistances && (
              <div className="b2-ch3-distnote" aria-live="off">
                {distancePairs.map((p, i) => {
                  const d = distCells(p.a, p.b, xCell, yCell).toFixed(2);
                  return (
                    <span key={p.key} className="b2-ch3-distpair">
                      {i > 0 && <span className="b2-ch3-distdot"> · </span>}
                      <span className="b2-ch3-distwords">
                        <WithNotches text={p.a} /> ↔ <WithNotches text={p.b} />
                      </span>
                      : {d}
                    </span>
                  );
                })}
                {allThreeVisited && (
                  <>
                    <p className="b2-hand b2-ch3-close">close rows land close.</p>
                    <p className="b2-ch3-always">
                      whichever two different cells you pick,{" "}
                      <WithNotches text="␣bread" /> and <WithNotches text="␣toast" /> stay 0.14
                      apart; <WithNotches text="␣hammer" /> never gets closer than 0.36.
                    </p>
                  </>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Check: loose pins card (bottom-left wide, below map when stacked) */}
        <section className="b2-ch3-check" aria-label="Tap the two closest pins">
          <span className="b2-ch3-checktape t1" aria-hidden="true" />
          <span className="b2-ch3-checktape t2" aria-hidden="true" />
          <p className="b2-hand b2-ch3-checkprompt">Tap the two pins closest on a map.</p>
          <p className="b2-ch3-checkbody">Each tag shows the first two numbers of its row.</p>
          <div className={`b2-ch3-checkpins${checkCorrect ? " is-correct" : ""}`}>
            {checkCorrect && (
              <>
                <svg
                  className="b2-ch3-checktwine"
                  viewBox="0 0 300 76"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                >
                  <path
                    d="M26 38 C 4 0 296 0 274 38 C 296 72 4 72 26 38"
                    fill="none"
                    stroke="#4e735f"
                    strokeWidth="2.4"
                    strokeLinecap="round"
                  />
                </svg>
                <span className="b2-ch3-checkknot" aria-hidden="true" />
              </>
            )}
            {CHECK_PINS.map((pin) => {
              const selected = checkPicked.includes(pin.id);
              const tied = checkCorrect && selected;
              return (
                <button
                  key={pin.id}
                  type="button"
                  className={`b2-ch3-checkbtn${selected ? " is-selected" : ""}${
                    tied ? " is-tied" : ""
                  }`}
                  aria-pressed={selected}
                  onClick={() => togglePin(pin.id)}
                >
                  <span className="b2-ch3-checkpinhead" aria-hidden="true" />
                  <span className="b2-ch3-checkpinid">{pin.id}</span>
                  <span className="b2-ch3-checkpincoords">
                    ({fmtCoord(pin.x)}, {fmtCoord(pin.y)})
                  </span>
                  {tied && (
                    <span className="b2-ch3-checktiedmark" aria-hidden="true">
                      ✓
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <div className="b2-ch3-checkout">
            {checkWrong && <p className="b2-nudge b2-ch3-checknudge">{CHECK_NUDGE}</p>}
            {checkCorrect && (
              <p className="b2-ch3-checkreveal">
                <MintStamp justCheck className="b2-ch3-checkstamp" aria-hidden="true" />
                {CHECK_REVEAL}
              </p>
            )}
          </div>
        </section>
      </div>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-prose b2-ch3-prose">
        <p>
          A tag stores nothing but an address, yet it leads to a full row: eight numbers on our toy
          shelf, 768 in GPT-2 small. Read two cells as a flat coordinate and the row becomes a dot.
        </p>
        <p>
          Notice where the dots land. <WithNotches text="␣bread" /> and{" "}
          <WithNotches text="␣toast" /> crowd together; <WithNotches text="␣hammer" /> sits far
          off. Words used in similar places end up with similar numbers.
        </p>
      </div>

      <Bridge>One dot is a coincidence. A dozen dots start to look like a map.</Bridge>
    </div>
  );
}
