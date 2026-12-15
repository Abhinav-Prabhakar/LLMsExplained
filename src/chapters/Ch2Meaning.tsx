import { useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { MAP_ORIGIN, MAP_SIZE, WORD_MAP } from "../lib/model";
import { clamp, nearestIndices } from "../lib/attention";
import { roughArrow, roughEllipse, roughLine } from "../lib/rough";
import { Sketch, Swoosh } from "../components/Doodle";
import { QuizCard } from "../components/QuizCard";
import { QUIZ_MEANING } from "../content/chapters";

type Pt = { word: string; x: number; y: number };

const PAD = 16;
const STEP = 6;
const DELTA: Record<string, [number, number]> = {
  ArrowLeft: [-STEP, 0],
  ArrowRight: [STEP, 0],
  ArrowUp: [0, -STEP],
  ArrowDown: [0, STEP],
};

export default function Ch2Meaning() {
  const [pts, setPts] = useState<Pt[]>(() => WORD_MAP.map((p) => ({ ...p })));
  const [sel, setSel] = useState(1); // "kitten"
  const [focused, setFocused] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef<number | null>(null);

  const axes = useMemo(
    () => [
      ...roughLine(MAP_ORIGIN.x - 14, MAP_ORIGIN.y, MAP_SIZE.w - 10, MAP_ORIGIN.y, {
        seed: "axis-x",
        stroke: "#6E675E",
        strokeWidth: 1.3,
        roughness: 1,
      }),
      ...roughLine(MAP_ORIGIN.x, MAP_SIZE.h - 10, MAP_ORIGIN.x, MAP_ORIGIN.y + 14, {
        seed: "axis-y",
        stroke: "#6E675E",
        strokeWidth: 1.3,
        roughness: 1,
      }),
    ],
    []
  );

  const near = nearestIndices(
    pts.map((p) => [p.x, p.y]),
    sel,
    2
  );

  const movePt = (i: number, x: number, y: number) =>
    setPts((prev) => prev.map((p, j) => (j === i ? { ...p, x, y } : p)));

  const toMap = (e: PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    return {
      x: clamp(((e.clientX - r.left) * MAP_SIZE.w) / r.width, PAD, MAP_SIZE.w - PAD),
      y: clamp(((e.clientY - r.top) * MAP_SIZE.h) / r.height, PAD, MAP_SIZE.h - PAD),
    };
  };

  const onDotDown = (i: number, e: PointerEvent<SVGGElement>) => {
    dragging.current = i;
    setSel(i);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onMapMove = (e: PointerEvent<SVGSVGElement>) => {
    if (dragging.current === null) return;
    const { x, y } = toMap(e);
    movePt(dragging.current, x, y);
  };

  const onDotKey = (i: number, e: KeyboardEvent<SVGGElement>) => {
    const d = DELTA[e.key];
    if (!d) return;
    e.preventDefault();
    setSel(i);
    const p = pts[i];
    movePt(i, clamp(p.x + d[0], PAD, MAP_SIZE.w - PAD), clamp(p.y + d[1], PAD, MAP_SIZE.h - PAD));
  };

  const s = pts[sel];
  const vx = ((s.x - MAP_ORIGIN.x) / 100).toFixed(2);
  const vy = ((MAP_ORIGIN.y - s.y) / 100).toFixed(2);
  const arrow = roughArrow(MAP_ORIGIN.x, MAP_ORIGIN.y, s.x, s.y, {
    seed: "vector-arrow",
    stroke: "#2F5D8C",
    strokeWidth: 2.4,
  });

  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <p className="font-hand text-2xl">Drag any word.</p>
        <p className="text-lg">
          The <Swoosh seed="nearby">nearby words</Swoosh> redraw as you go. Their neighbors are whatever sits closest on this map.
        </p>
      </div>

      <div className="relative bg-paper-2 p-3 sm:p-5" title="Keyboard: focus a word, then use the arrow keys.">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${MAP_SIZE.w} ${MAP_SIZE.h}`}
          role="group"
          aria-label="Meaning map. Words are dots; closer dots have more similar use. With a keyboard, focus a word and use the arrow keys to move it."
          className="mx-auto block w-full max-w-md touch-none select-none overflow-visible"
          onPointerMove={onMapMove}
          onPointerUp={() => (dragging.current = null)}
          onPointerCancel={() => (dragging.current = null)}
        >
          <Sketch paths={axes} />
          <text x={MAP_ORIGIN.x - 6} y={MAP_ORIGIN.y + 18} className="font-hand" fontSize="17" fill="#6E675E">
            0,0
          </text>

          {near.map((j) => (
            <Sketch
              key={`n-${sel}-${j}`}
              paths={roughLine(s.x, s.y, pts[j].x, pts[j].y, {
                seed: `near-${sel}-${j}`,
                stroke: "#6E675E",
                strokeWidth: 1.2,
                roughness: 1,
              })}
            />
          ))}

          <Sketch paths={arrow} />

          {pts.map((p, i) => (
            <g
              key={p.word}
              role="button"
              tabIndex={0}
              aria-label={`${p.word}. Use arrow keys to move it.`}
              onPointerDown={(e) => onDotDown(i, e)}
              onKeyDown={(e) => onDotKey(i, e)}
              onFocus={() => setFocused(i)}
              onBlur={() => setFocused(null)}
              className="cursor-grab outline-none"
            >
              <circle cx={p.x} cy={p.y} r={18} fill="transparent" />
              <Sketch
                paths={roughEllipse(p.x, p.y, i === sel ? 26 : 20, i === sel ? 26 : 20, {
                  seed: `dot-${p.word}`,
                  stroke: i === sel ? "#C8462F" : "#23201C",
                  strokeWidth: i === sel ? 2.6 : 1.8,
                  roughness: 1.2,
                })}
              />
              {focused === i && (
                <circle cx={p.x} cy={p.y} r={22} fill="none" stroke="#2F5D8C" strokeWidth={2} strokeDasharray="4 4" />
              )}
              <text
                x={p.x}
                y={p.y - 19}
                textAnchor="middle"
                className="font-hand"
                fontSize="20"
                fill="#23201C"
              >
                {p.word}
              </text>
            </g>
          ))}
        </svg>
      </div>

      <div aria-live="polite" className="space-y-2 font-hand text-2xl">
        <p>
          <span className="text-marker-ink">{s.word}</span> ={" "}
          <span className="tabular-nums text-pen-blue">
            [{vx}, {vy}]
          </span>
        </p>
        <p className="font-body text-lg">
          The blue arrow from the origin is the word as numbers, its <em>vector</em>. Two numbers here; real models use hundreds.
        </p>
      </div>

      <QuizCard spec={QUIZ_MEANING} />
    </div>
  );
}
