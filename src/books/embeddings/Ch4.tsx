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
  ALL_PINNED_MAP,
  ARROW_OFFSET,
  ARROW_SNAP_RADIUS,
  KEY_STEP,
  LOOSE,
  LOOSE_ORDER,
  MAP_PINS,
  THREAD_RINGS,
  THREAD_SLIPS,
  judgeArrow,
  judgeDrop,
  pointOf,
  project,
  unproject,
  type LooseWord,
} from "./data";
import { Bridge, MaskTape, MintStamp, RoughPaths } from "./parts";
import "./book.css";

const INITIAL_LIVE =
  "Three loose pins in the tray. Pick up a pin and place it on the map.";

const ARROW_START = { x: 0.35, y: 0.12 };

type DragState =
  | {
      kind: "pin";
      word: LooseWord;
      moved: boolean;
      startX: number;
      startY: number;
    }
  | { kind: "arrow"; moved: boolean; startX: number; startY: number }
  | null;

type ResultArrow = {
  tail: string;
  kind: "original" | "same" | "ghost";
  tip: { x: number; y: number };
  mapNote: string;
};

const THREAD_WIDE = {
  slip: { jam: { x: 482, y: 372 }, plank: { x: 530, y: 372 }, pony: { x: 578, y: 372 } },
  ring: { A: { x: 558, y: 98 }, B: { x: 46, y: 258 }, C: { x: 46, y: 98 } },
} as const;

const CAPTION_DX: Record<LooseWord, number> = { puppy: 10, butter: -8, saw: 8 };

function ThreadArrow({
  from,
  to,
  color = "#c8462f",
  dashed = false,
  strong = false,
  opacity = 1,
}: {
  from: { x: number; y: number };
  to: { x: number; y: number };
  color?: string;
  dashed?: boolean;
  strong?: boolean;
  opacity?: number;
}) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const bend = dashed ? 0 : strong ? 3 : 4.5;
  const q1 = { x: from.x + dx * 0.46 + nx * bend, y: from.y + dy * 0.46 + ny * bend };
  const q2 = { x: from.x + dx * 0.46 - nx * bend, y: from.y + dy * 0.46 - ny * bend };
  const p1 = `M${from.x} ${from.y} Q ${q1.x} ${q1.y} ${to.x} ${to.y}`;
  const p2 = `M${from.x} ${from.y} Q ${q2.x} ${q2.y} ${to.x} ${to.y}`;
  const back = { x: to.x - (dx / len) * 10, y: to.y - (dy / len) * 10 };
  const half = 5.6;
  const bl = { x: back.x + nx * half, y: back.y + ny * half };
  const br = { x: back.x - nx * half, y: back.y - ny * half };
  return (
    <g opacity={opacity}>
      <path
        d={p1}
        fill="none"
        stroke={color}
        strokeWidth={strong ? 2.6 : dashed ? 2.1 : 1.9}
        strokeLinecap="round"
        strokeDasharray={dashed ? "5 5" : undefined}
      />
      {!dashed && (
        <path
          d={p2}
          fill="none"
          stroke={color}
          strokeWidth={strong ? 2.2 : 1.5}
          strokeLinecap="round"
          opacity="0.85"
        />
      )}
      <polygon
        points={`${to.x},${to.y} ${bl.x},${bl.y} ${br.x},${br.y}`}
        fill={dashed ? "none" : color}
        stroke={color}
        strokeWidth={dashed ? 1.5 : 1.2}
        strokeLinejoin="round"
      />
      <circle cx={from.x} cy={from.y} r="6.2" fill="#fbf7ee" stroke={color} strokeWidth="1.9" />
      <circle cx={from.x} cy={from.y} r="1.6" fill={color} />
    </g>
  );
}

function ThreadControls({
  mode,
  picked,
  ties,
  onSlip,
  onRing,
}: {
  mode: "wide" | "compact";
  picked: string | null;
  ties: Record<string, string>;
  onSlip: (word: string) => void;
  onRing: (ringId: string) => void;
}) {
  const stop = (e: ReactPointerEvent<HTMLElement>) => e.stopPropagation();
  return (
    <div
      className={`b2-ch4-threads b2-ch4-threads-${mode}`}
      role="group"
      aria-label="Tie each slip to its ring"
      onPointerDown={mode === "wide" ? stop : undefined}
    >
      {mode === "wide" && (
        <svg
          className="b2-ch4-threadtwine"
          viewBox="0 0 608 400"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          {THREAD_SLIPS.map((slip) => {
            const ringId = ties[slip.word];
            if (!ringId) return null;
            const s = THREAD_WIDE.slip[slip.word];
            const r = THREAD_WIDE.ring[ringId as "A" | "B" | "C"];
            const mx = (s.x + r.x) / 2;
            const my = (s.y + r.y) / 2 + (r.x < s.x ? 42 : -30);
            return (
              <g key={slip.word} className="b2-ch4-tiedthread">
                <path
                  d={`M${s.x} ${s.y} Q ${mx} ${my} ${r.x} ${r.y}`}
                  fill="none"
                  stroke="#4e735f"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                />
                <circle cx={r.x} cy={r.y} r="3.2" fill="#4e735f" />
              </g>
            );
          })}
        </svg>
      )}
      <div className="b2-ch4-threadslips">
        {THREAD_SLIPS.map((slip) => {
          const tied = Boolean(ties[slip.word]);
          return (
            <button
              key={slip.word}
              type="button"
              className={`b2-ch4-threadslip${picked === slip.word ? " is-picked" : ""}${
                tied ? " is-tied" : ""
              }`}
              aria-pressed={picked === slip.word}
              onClick={() => onSlip(slip.word)}
              onPointerDown={(e) => e.stopPropagation()}
            >
              <span className="b2-ch4-threadslipword">{slip.word}</span>
              {picked === slip.word && (
                <span className="b2-ch4-slipend" aria-hidden="true" />
              )}
              {tied && (
                <span className="b2-ch4-slipcheck" aria-hidden="true">
                  ✓
                </span>
              )}
            </button>
          );
        })}
      </div>
      <div className="b2-ch4-threadrings">
        {THREAD_RINGS.map((ring) => {
          const tiedCount = THREAD_SLIPS.filter((s) => ties[s.word] === ring.id).length;
          return (
            <button
              key={ring.id}
              type="button"
              className={`b2-ch4-ringbtn is-${ring.id}${tiedCount ? " is-tied" : ""}`}
              aria-label={`Ring ${ring.id}: ${ring.name} neighbourhood, around ${ring.around}`}
              onClick={() => onRing(ring.id)}
              onPointerDown={(e) => e.stopPropagation()}
            >
              <span className="b2-ch4-ringcircle" aria-hidden="true">
                {ring.id}
              </span>
              <span className="b2-ch4-ringname">{ring.name}</span>
              {tiedCount > 0 && (
                <span className="b2-ch4-ringknot" aria-hidden="true">
                  {tiedCount === 1 ? "✓" : `✓${tiedCount}`}
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default function Ch4() {
  const [placed, setPlaced] = useState<Record<LooseWord, boolean>>({
    puppy: false,
    butter: false,
    saw: false,
  });
  const [selected, setSelected] = useState<LooseWord | "arrow" | null>(null);
  const [ghost, setGhost] = useState<{ x: number; y: number } | null>(null);
  const [arrowGhost, setArrowGhost] = useState<{ x: number; y: number } | null>(null);
  const [resultArrow, setResultArrow] = useState<ResultArrow | null>(null);
  const [feedback, setFeedback] = useState("");
  const [nudge, setNudge] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);
  const [focusNext, setFocusNext] = useState<LooseWord | "arrow" | null>(null);

  // Matching-thread check state
  const [threadPick, setThreadPick] = useState<string | null>(null);
  const [ties, setTies] = useState<Record<string, string>>({});
  const [threadNudge, setThreadNudge] = useState("");

  const mapRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ w: 608, h: 400 });
  const dragRef = useRef<DragState>(null);
  const pinRefs = useRef<Record<LooseWord, HTMLButtonElement | null>>({
    puppy: null,
    butter: null,
    saw: null,
  });
  const arrowRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    const el = mapRef.current;
    if (!el) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        setSize((prev) =>
          Math.abs(prev.w - r.width) < 0.5 && Math.abs(prev.h - r.height) < 0.5
            ? prev
            : { w: r.width, h: r.height }
        );
      }
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!focusNext) return;
    if (focusNext === "arrow") {
      if (arrowRef.current && !arrowRef.current.disabled) arrowRef.current.focus();
    } else {
      const el = pinRefs.current[focusNext];
      if (el && !el.disabled) el.focus();
    }
    setFocusNext(null);
  }, [focusNext, placed]);

  const allPlaced = LOOSE_ORDER.every((w) => placed[w]);

  const px = (x: number, y: number) => project(x, y, size.w, size.h);

  const clampWorld = (p: { x: number; y: number }) => ({
    x: Math.max(-1.05, Math.min(1.12, p.x)),
    y: Math.max(-0.95, Math.min(1.02, p.y)),
  });

  const clientToWorld = (clientX: number, clientY: number) => {
    const el = mapRef.current;
    if (!el) return { x: 0, y: 0 };
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return { x: 0, y: 0 };
    return unproject(clientX - r.left, clientY - r.top, r.width, r.height);
  };

  const nearestWord = (x: number, y: number, radius: number) => {
    let best: { word: string; dist: number } | null = null;
    for (const p of ALL_PINNED_MAP) {
      const d = Math.hypot(p.x - x, p.y - y);
      if (!best || d < best.dist) best = { word: p.word, dist: d };
    }
    return best && best.dist <= radius ? best.word : null;
  };

  const clearMessages = () => {
    setFeedback("");
    setNudge("");
  };

  const pickPin = (word: LooseWord) => {
    clearMessages();
    setSelected(word);
    setGhost({ x: LOOSE[word].ghostStart.x, y: LOOSE[word].ghostStart.y });
    setLive(
      `${word} picked up. Move it with the arrow keys and press Enter to drop, or tap the map.`
    );
  };

  const dropPin = (word: LooseWord, x: number, y: number) => {
    const result = judgeDrop(word, x, y, placed);
    if (result.ok) {
      const nextPlaced = { ...placed, [word]: true };
      setPlaced(nextPlaced);
      setSelected(null);
      setGhost(null);
      setFeedback(LOOSE[word].okLine);
      setNudge("");
      setLive(result.feedback);
      const nextWord = LOOSE_ORDER.find((w) => w !== word && !nextPlaced[w]);
      setFocusNext(nextWord ?? "arrow");
    } else {
      setSelected(null);
      setGhost(null);
      setFeedback("");
      setNudge(result.nudge);
      setLive(result.nudge);
    }
  };

  const onPinPointerDown = (
    word: LooseWord,
    e: ReactPointerEvent<HTMLButtonElement>
  ) => {
    if (placed[word]) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (selected !== word) {
      pickPin(word);
    } else if (!ghost) {
      setGhost({ x: LOOSE[word].ghostStart.x, y: LOOSE[word].ghostStart.y });
    }
    dragRef.current = {
      kind: "pin",
      word,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
    };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* pointer capture is a progressive enhancement */
    }
  };

  const onPinPointerMove = (
    word: LooseWord,
    e: ReactPointerEvent<HTMLButtonElement>
  ) => {
    const d = dragRef.current;
    if (!d || d.kind !== "pin" || d.word !== word) return;
    if (Math.hypot(e.clientX - d.startX, e.clientY - d.startY) > 5) {
      d.moved = true;
      setGhost(clampWorld(clientToWorld(e.clientX, e.clientY)));
    }
  };

  const onPinPointerUp = (word: LooseWord, e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    dragRef.current = null;
    if (d && d.kind === "pin" && d.word === word && d.moved) {
      const p = clampWorld(clientToWorld(e.clientX, e.clientY));
      dropPin(word, p.x, p.y);
    }
  };

  const onPinClick = (word: LooseWord, e: ReactMouseEvent<HTMLButtonElement>) => {
    if (e.detail > 0) return;
    if (placed[word]) return;
    if (selected === word && ghost) {
      dropPin(word, ghost.x, ghost.y);
    } else {
      pickPin(word);
    }
  };

  const onPinKeyDown = (
    word: LooseWord,
    e: ReactKeyboardEvent<HTMLButtonElement>
  ) => {
    if (selected !== word || !ghost) return;
    const moves: Record<string, { dx: number; dy: number }> = {
      ArrowLeft: { dx: -KEY_STEP, dy: 0 },
      ArrowRight: { dx: KEY_STEP, dy: 0 },
      ArrowUp: { dx: 0, dy: KEY_STEP },
      ArrowDown: { dx: 0, dy: -KEY_STEP },
    };
    const mv = moves[e.key];
    if (mv) {
      e.preventDefault();
      setGhost(clampWorld({ x: ghost.x + mv.dx, y: ghost.y + mv.dy }));
    } else if (e.key === "Escape") {
      e.preventDefault();
      setSelected(null);
      setGhost(null);
      setLive(`${word} back in the tray.`);
    }
  };

  const pickArrow = () => {
    if (!allPlaced) return;
    clearMessages();
    setSelected("arrow");
    setArrowGhost({ x: ARROW_START.x, y: ARROW_START.y });
    setResultArrow(null);
    setLive(
      "Twin arrow in hand. Move its tail with the arrow keys and press Enter, or tap a pinned word."
    );
  };

  const cancelArrow = () => {
    setSelected(null);
    setArrowGhost(null);
  };

  const evaluateArrow = (tail: string) => {
    const result = judgeArrow(tail);
    setSelected(null);
    setArrowGhost(null);
    if (result.kind === "same") {
      const mapNote = "same step";
      setResultArrow({ tail, kind: result.kind, tip: result.tip, mapNote });
      setFeedback(result.feedback);
      setNudge("");
      setLive(result.feedback);
    } else if (result.kind === "original") {
      setResultArrow(null);
      setFeedback("");
      setNudge(result.feedback);
      setLive(result.feedback);
    } else {
      const mapNote = `the same step from ${tail} lands on no pin`;
      setResultArrow({ tail, kind: result.kind, tip: result.tip, mapNote });
      setFeedback("");
      setNudge(result.feedback);
      setLive(result.feedback);
    }
  };

  const dropArrowAtPoint = (p: { x: number; y: number }) => {
    const word = nearestWord(p.x, p.y, ARROW_SNAP_RADIUS);
    if (word) {
      evaluateArrow(word);
    } else {
      setSelected(null);
      setArrowGhost(null);
      setFeedback("");
      setNudge("Drop the arrow's tail on a word. Try a grown pet.");
      setLive("Drop the arrow's tail on a word. Try a grown pet.");
    }
  };

  const onArrowPointerDown = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!allPlaced) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (selected !== "arrow") {
      pickArrow();
    } else if (!arrowGhost) {
      setArrowGhost({ x: ARROW_START.x, y: ARROW_START.y });
    }
    dragRef.current = { kind: "arrow", moved: false, startX: e.clientX, startY: e.clientY };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* optional */
    }
  };

  const onArrowPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d || d.kind !== "arrow") return;
    if (Math.hypot(e.clientX - d.startX, e.clientY - d.startY) > 5) {
      d.moved = true;
      setArrowGhost(clampWorld(clientToWorld(e.clientX, e.clientY)));
    }
  };

  const onArrowPointerUp = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    dragRef.current = null;
    if (d && d.kind === "arrow" && d.moved) {
      dropArrowAtPoint(clampWorld(clientToWorld(e.clientX, e.clientY)));
    }
  };

  const onArrowClick = (e: ReactMouseEvent<HTMLButtonElement>) => {
    if (e.detail > 0) return;
    if (!allPlaced) return;
    if (selected === "arrow" && arrowGhost) {
      dropArrowAtPoint(arrowGhost);
    } else {
      pickArrow();
    }
  };

  const onArrowKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (selected !== "arrow" || !arrowGhost) return;
    const moves: Record<string, { dx: number; dy: number }> = {
      ArrowLeft: { dx: -KEY_STEP, dy: 0 },
      ArrowRight: { dx: KEY_STEP, dy: 0 },
      ArrowUp: { dx: 0, dy: KEY_STEP },
      ArrowDown: { dx: 0, dy: -KEY_STEP },
    };
    const mv = moves[e.key];
    if (mv) {
      e.preventDefault();
      setArrowGhost(clampWorld({ x: arrowGhost.x + mv.dx, y: arrowGhost.y + mv.dy }));
    } else if (e.key === "Escape") {
      e.preventDefault();
      cancelArrow();
      setLive("Twin arrow back in the tray.");
    }
  };

  const onMapPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const world = clientToWorld(e.clientX, e.clientY);
    if (selected && selected !== "arrow") {
      dropPin(selected, world.x, world.y);
    } else if (selected === "arrow") {
      const word = nearestWord(world.x, world.y, 0.25);
      if (word) {
        evaluateArrow(word);
      } else {
        setLive("Tap a pinned word to set the arrow's tail.");
      }
    }
  };

  // Thread check handlers
  const onThreadSlip = (word: string) => {
    setThreadNudge("");
    if (ties[word]) {
      setTies((prev) => {
        const next = { ...prev };
        delete next[word];
        return next;
      });
      setThreadPick(word);
      setLive(`${word} untied. Now tap a ring.`);
    } else {
      setThreadPick(word);
      setLive(`${word} picked up. Now tap a ring.`);
    }
  };

  const onThreadRing = (ringId: string) => {
    if (!threadPick) {
      setLive("Pick a slip first, then tap its ring.");
      return;
    }
    const slip = THREAD_SLIPS.find((s) => s.word === threadPick);
    if (!slip) return;
    if (slip.ring === ringId) {
      const nextTies = { ...ties, [slip.word]: ringId };
      setTies(nextTies);
      setThreadPick(null);
      setThreadNudge("");
      const allTied = THREAD_SLIPS.every((s) => nextTies[s.word]);
      setLive(
        allTied
          ? `${slip.reveal} Three threads, three neighbourhoods.`
          : slip.reveal
      );
    } else {
      const ring = THREAD_RINGS.find((r) => r.id === ringId);
      const msg = `${slip.word} among the ${ring?.name ?? "that"}? Ask which words share its sentences.`;
      setThreadNudge(msg);
      setLive(msg);
    }
  };

  const threadAllTied = THREAD_SLIPS.every((s) => ties[s.word]);

  // Projection helpers
  const sizeW = size.w;
  const sizeH = size.h;

  const frame = useMemo(
    () =>
      roughRect(4, 4, Math.max(40, sizeW - 8), Math.max(40, sizeH - 8), {
        seed: "b2-240-sheet",
        stroke: "#6e675e",
        strokeWidth: 1.5,
        roughness: 1.5,
      }),
    [sizeW, sizeH]
  );

  const placedLoose = LOOSE_ORDER.filter((w) => placed[w]);

  const catPoint = pointOf("cat") ?? { x: -0.7, y: 0.35 };
  const kittenPoint = pointOf("kitten") ?? { x: -0.48, y: 0.55 };
  const catPx = px(catPoint.x, catPoint.y);
  const kittenPx = px(kittenPoint.x, kittenPoint.y);
  const originalMid = { x: (catPx.x + kittenPx.x) / 2 + 16, y: (catPx.y + kittenPx.y) / 2 + 14 };

  const ghostPx = ghost ? px(ghost.x, ghost.y) : null;
  const arrowGhostPx = arrowGhost
    ? px(arrowGhost.x, arrowGhost.y)
    : null;
  const arrowGhostTipPx = arrowGhost
    ? px(arrowGhost.x + ARROW_OFFSET.dx, arrowGhost.y + ARROW_OFFSET.dy)
    : null;

  let resultTailPx: { x: number; y: number } | null = null;
  let resultTipPx: { x: number; y: number } | null = null;
  if (resultArrow) {
    const tp = pointOf(resultArrow.tail);
    if (tp) {
      resultTailPx = px(tp.x, tp.y);
      resultTipPx = px(resultArrow.tip.x, resultArrow.tip.y);
    }
  }

  return (
    <div className="b2-root b2-ch4">
      <p className="b2-hand b2-ch4-handline">Pin the loose words. Then try the red arrow.</p>

      <div className="b2-ch4-stage">
        <div
          className="b2-ch4-map"
          ref={mapRef}
          onPointerDown={onMapPointerDown}
          role="group"
          aria-label="The meaning map: a sketch. Nine pinned words, three loose pins to place, and a red twin arrow."
        >
          <MaskTape className="b2-ch4-tape tl" />
          <MaskTape className="b2-ch4-tape tr" />
          <MaskTape className="b2-ch4-tape bl" />
          <MaskTape className="b2-ch4-tape br" />
          <span className="b2-ch4-curl" aria-hidden="true" />

          {/* paper frame */}
          <svg
            className="b2-ch4-sheetsvg"
            viewBox={`0 0 ${sizeW} ${sizeH}`}
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <RoughPaths paths={frame} />
          </svg>

          {/* arrows layer */}
          <svg
            className="b2-ch4-arrowsvg"
            viewBox={`0 0 ${sizeW} ${sizeH}`}
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            {/* green stitches to placed pins */}
            {placedLoose.map((word) =>
              LOOSE[word].neighbours.map((nb) => {
                const p1 = pointOf(word);
                const p2 = pointOf(nb);
                if (!p1 || !p2) return null;
                const a = px(p1.x, p1.y);
                const b = px(p2.x, p2.y);
                const mx = (a.x + b.x) / 2;
                const my = (a.y + b.y) / 2 - 12;
                return (
                  <g key={`${word}-${nb}`} className="b2-ch4-stitch">
                    <path
                      d={`M${a.x} ${a.y} Q ${mx} ${my} ${b.x} ${b.y}`}
                      fill="none"
                      stroke="#4e735f"
                      strokeWidth="2"
                      strokeLinecap="round"
                      pathLength={1}
                    />
                    <circle cx={a.x} cy={a.y} r="2.3" fill="#4e735f" />
                  </g>
                );
              })
            )}

            {/* original red twisted arrow cat -> kitten */}
            <ThreadArrow from={catPx} to={kittenPx} />

            {/* preview arrow while dragging / in hand */}
            {arrowGhostPx && arrowGhostTipPx && (
              <ThreadArrow from={arrowGhostPx} to={arrowGhostTipPx} dashed />
            )}

            {/* result arrows */}
            {resultArrow &&
              resultTailPx &&
              resultTipPx &&
              resultArrow.kind !== "original" && (
                <ThreadArrow
                  from={resultTailPx}
                  to={resultTipPx}
                  dashed={resultArrow.kind === "ghost"}
                  strong={resultArrow.kind === "same"}
                />
              )}
          </svg>

          {/* pinned words */}
          <div className="b2-ch4-pins">
            {MAP_PINS.map((p) => {
              const pp = px(p.x, p.y);
              return (
                <span
                  key={p.word}
                  className={`b2-ch4-pinword is-${p.word}`}
                  style={{ left: `${pp.x}px`, top: `${pp.y}px` }}
                >
                  <span className="b2-ch4-pinhead" aria-hidden="true" />
                  <span className="b2-ch4-pinlabel">{p.word}</span>
                </span>
              );
            })}
            {placedLoose.map((word) => {
              const info = LOOSE[word];
              const pp = px(info.x, info.y);
              return (
                <span
                  key={word}
                  className={`b2-ch4-pinword is-${word} is-placed`}
                  style={{ left: `${pp.x}px`, top: `${pp.y}px` }}
                >
                  <span className="b2-ch4-pinhead" aria-hidden="true" />
                  <span className="b2-ch4-pinlabel">{word}</span>
                </span>
              );
            })}
            {placedLoose.map((word) => {
              const info = LOOSE[word];
              const pp = px(info.x, info.y);
              const capX = Math.max(
                74,
                Math.min(sizeW - 74, pp.x + CAPTION_DX[word])
              );
              return (
                <span
                  key={`cap-${word}`}
                  className="b2-ch4-caption"
                  style={{ left: `${capX}px`, top: `${pp.y + 22}px` }}
                >
                  {info.company}
                </span>
              );
            })}
          </div>

          {/* ghost pin following pointer / keyboard */}
          {selected && selected !== "arrow" && ghost && ghostPx && (
            <span
              className="b2-ch4-ghostpin"
              style={{ left: `${ghostPx.x}px`, top: `${ghostPx.y}px` }}
              aria-hidden="true"
            >
              <span className="b2-ch4-ghosthead" />
              <span className="b2-ch4-ghostlabel">{selected}</span>
            </span>
          )}

          {/* labels */}
          <span className="b2-hand b2-ch4-grownlabel" style={{ left: `${originalMid.x}px`, top: `${originalMid.y}px` }}>
            grown → young
          </span>
          {resultArrow && resultTipPx && resultArrow.kind === "same" && (
            <>
              <span
                className="b2-ch4-sametick"
                style={{ left: `${resultTipPx.x + 12}px`, top: `${resultTipPx.y - 24}px` }}
                aria-hidden="true"
              >
                ✓
              </span>
              <span
                className="b2-hand b2-ch4-samelabel"
                style={{ left: `${resultTipPx.x + 6}px`, top: `${resultTipPx.y + 10}px` }}
              >
                same step
              </span>
            </>
          )}
          {resultArrow && resultTailPx && resultTipPx && resultArrow.kind === "ghost" && (
            <span
              className="b2-hand b2-ch4-ghostnote"
              style={{
                left: `${Math.max(92, Math.min(sizeW - 100, (resultTailPx.x + resultTipPx.x) / 2))}px`,
                top: `${Math.max(70, Math.min(sizeH - 48, (resultTailPx.y + resultTipPx.y) / 2 + 18))}px`,
              }}
            >
              {resultArrow.mapNote}
            </span>
          )}

          {/* title and paper notes */}
          <div className="b2-ch4-title">
            <p className="b2-hand b2-ch4-titletext">the meaning map (a sketch)</p>
            <p className="b2-hand b2-ch4-titlesub">closer = used alike</p>
          </div>
          <span className="b2-ch4-marginnote">space notches hidden on the map</span>
          <span className="b2-ch4-axisnote">2 of the 768 directions, flattened</span>
          <div className="b2-ch4-scalebar" aria-hidden="true">
            <svg viewBox="0 0 30 20">
              <rect x="1" y="6" width="21" height="7" rx="2" fill="#e9d6ae" stroke="#6e675e" strokeWidth="1.2" />
              <path d="M22 9.5h6" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
              <path d="M3 6v7M7 6v7M11 6v7M15 6v7M19 6v7" stroke="rgba(110,103,94,0.55)" strokeWidth="0.9" />
            </svg>
            <span className="b2-hand">nearer = more alike</span>
          </div>

          {/* matching thread wide overlay */}
          <ThreadControls
            mode="wide"
            picked={threadPick}
            ties={ties}
            onSlip={onThreadSlip}
            onRing={onThreadRing}
          />
        </div>

        {/* loose-pin tray + twin arrow (overlay wide, strip below map when narrow) */}
        <div className={`b2-ch4-tray${allPlaced ? " is-unlocked" : ""}`}>
          <div className="b2-ch4-traypins" role="group" aria-label="Loose pins">
            {LOOSE_ORDER.map((word) => {
              const isPlaced = placed[word];
              const isSel = selected === word;
              return (
                <button
                  key={word}
                  ref={(el) => {
                    pinRefs.current[word] = el;
                  }}
                  type="button"
                  className={`b2-ch4-pinbtn${isSel ? " is-selected" : ""}${
                    isPlaced ? " is-placed" : ""
                  }`}
                  disabled={isPlaced}
                  aria-pressed={isSel}
                  aria-label={
                    isPlaced
                      ? `${word} is pinned on the map`
                      : `${word}: pick up this loose pin and place it on the map`
                  }
                  onClick={(e) => onPinClick(word, e)}
                  onPointerDown={(e) => onPinPointerDown(word, e)}
                  onPointerMove={(e) => onPinPointerMove(word, e)}
                  onPointerUp={(e) => onPinPointerUp(word, e)}
                  onPointerCancel={() => {
                    dragRef.current = null;
                  }}
                  onKeyDown={(e) => onPinKeyDown(word, e)}
                >
                  <span className="b2-ch4-traypinhead" aria-hidden="true" />
                  <span className="b2-ch4-trayword">{word}</span>
                  {isPlaced && (
                    <span className="b2-ch4-traydone" aria-hidden="true">
                      ✓
                    </span>
                  )}
                  {isSel && !isPlaced && (
                    <span className="b2-ch4-trayhelp" aria-hidden="true">
                      in hand
                    </span>
                  )}
                  <span className="b2-ch4-pickhint" aria-hidden="true">
                    {word} — tap to pick up, then tap the map
                  </span>
                </button>
              );
            })}
          </div>
          <div className="b2-ch4-arrowtray">
            <button
              ref={arrowRef}
              type="button"
              className={`b2-ch4-arrowbtn${selected === "arrow" ? " is-selected" : ""}${
                !allPlaced ? " is-locked" : ""
              }`}
              disabled={!allPlaced}
              aria-pressed={selected === "arrow"}
              aria-label={
                !allPlaced
                  ? "Twin arrow, locked: place the pins first"
                  : selected === "arrow"
                    ? "Twin arrow in hand: move the tail with arrow keys and press Enter, or tap a pinned word"
                    : "Twin arrow: pick up to try the same step"
              }
              onClick={onArrowClick}
              onPointerDown={onArrowPointerDown}
              onPointerMove={onArrowPointerMove}
              onPointerUp={onArrowPointerUp}
              onPointerCancel={() => {
                dragRef.current = null;
              }}
              onKeyDown={onArrowKeyDown}
            >
              <svg className="b2-ch4-arrowicon" viewBox="0 0 34 22" aria-hidden="true" focusable="false">
                <path
                  d="M4 16 C 12 5 22 5 28 11"
                  fill="none"
                  stroke="#c8462f"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <path d="m23 5 7 5-8 3" fill="none" stroke="#c8462f" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                <circle cx="4" cy="16" r="3.2" fill="none" stroke="#c8462f" strokeWidth="1.8" />
              </svg>
              <span className="b2-hand b2-ch4-arrowtag">{allPlaced ? "try me" : "drag me"}</span>
            </button>
            {!allPlaced ? (
              <span className="b2-ch4-arrowsub">place the pins first</span>
            ) : (
              <span className="b2-ch4-arrowsub">tap the arrow, then tap a word</span>
            )}
          </div>
        </div>
      </div>

      <div className="b2-ch4-result">
        {feedback && <p className="b2-feedback b2-ch4-feedback">{feedback}</p>}
        {nudge && <p className="b2-nudge b2-ch4-nudge">{nudge}</p>}
      </div>

      {/* Check: matching thread */}
      <section className="b2-ch4-check" aria-label="Tie each word to its ring">
        <p className="b2-hand b2-ch4-checkprompt">Tie each word to its ring.</p>
        <p className="b2-ch4-checkbody">Which neighbourhood does each new slip belong to?</p>

        <ThreadControls
          mode="compact"
          picked={threadPick}
          ties={ties}
          onSlip={onThreadSlip}
          onRing={onThreadRing}
        />

        <div className="b2-ch4-checkout">
          {threadNudge && <p className="b2-nudge b2-ch4-checknudge">{threadNudge}</p>}
          {THREAD_SLIPS.some((s) => ties[s.word]) && (
            <ul className="b2-ch4-tiedlist">
              {THREAD_SLIPS.filter((s) => ties[s.word]).map((s) => (
                <li key={s.word}>
                  <span className="b2-ch4-tiedlabel">
                    {s.word} — {s.neighbourhood}
                  </span>
                  <span className="b2-ch4-tiedreveal">{s.reveal}</span>
                </li>
              ))}
            </ul>
          )}
          {threadAllTied && (
            <div className="b2-ch4-threaddone">
              <MintStamp>three threads, three neighbourhoods</MintStamp>
            </div>
          )}
        </div>
      </section>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-prose b2-ch4-prose">
        <p>
          Each dot is a word's row squashed onto two directions so we can see it. Words that keep
          the same company, like bread and toast or hammer and nail, land near each other.
        </p>
        <p>
          Sometimes a whole step repeats: cat to kitten matches dog to puppy in length and angle. On
          real maps some steps line up like this; plenty do not.
        </p>
      </div>

      <Bridge>So far the map has no room for order. It gets one next.</Bridge>
    </div>
  );
}
