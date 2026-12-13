import { useMemo, useState } from "react";
import { CAT, IT, KEY_ANGLES, SCORE_SCALE, TOKENS } from "../lib/model";
import { angleScore } from "../lib/attention";
import { roughArrow, roughEllipse } from "../lib/rough";
import { RoughFrame, Sketch } from "../components/Doodle";
import { Slider } from "../components/Slider";
import { QuizCard } from "../components/QuizCard";
import { QK, QUIZ_QK } from "../content/chapters";

const C = 140; // dial centre
const R = 100; // dial radius

export default function Ch3QueryKey() {
  const [active, setActive] = useState(IT);
  const [theta, setTheta] = useState(0); // the query arrow's angle, in degrees

  const rad = (theta * Math.PI) / 180;
  const scores = TOKENS.map((_, j) => angleScore(rad, KEY_ANGLES[j], SCORE_SCALE));

  // Arrows are drawn once, pointing right, then rotated with a transform. No redraw, no jitter.
  const ring = useMemo(
    () => roughEllipse(C, C, R * 2, R * 2, { seed: "dial-ring", stroke: "#6E675E", strokeWidth: 1.4, roughness: 1.2 }),
    []
  );
  const queryArrow = useMemo(
    () => roughArrow(C, C, C + R + 8, C, { seed: "dial-query", stroke: "#2F5D8C", strokeWidth: 2.8 }),
    []
  );
  const keyArrow = useMemo(
    () => roughArrow(C, C, C + R + 8, C, { seed: "dial-key-cat", stroke: "#C8462F", strokeWidth: 2.4 }),
    []
  );

  const catDeg = (KEY_ANGLES[CAT] * 180) / Math.PI;
  const qLabel = { x: C + Math.cos(rad) * (R + 30), y: C - Math.sin(rad) * (R + 30) };
  const kLabel = { x: C + Math.cos(KEY_ANGLES[CAT]) * (R + 30), y: C - Math.sin(KEY_ANGLES[CAT]) * (R + 30) };

  const qk = QK[TOKENS[active]];

  return (
    <div className="space-y-8">
      <div className="space-y-3">
        <p className="font-hand text-2xl">Hover or tap a word to see its question and its name tag.</p>
        <div role="group" aria-label="Words" className="flex flex-wrap gap-2">
          {TOKENS.map((t, i) => (
            <button
              key={t + i}
              type="button"
              aria-pressed={i === active}
              onMouseEnter={() => setActive(i)}
              onFocus={() => setActive(i)}
              onClick={() => setActive(i)}
              className="doodle-btn px-3 py-1 text-xl"
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2" aria-live="polite">
        <div className="relative bg-paper-2 p-4">
          <RoughFrame seed={`q-bubble-${active}`} roughness={1.4} />
          <p className="font-body text-sm uppercase tracking-wider text-pen-blue">Q · the question</p>
          <p className="font-hand text-2xl text-pen-blue">{qk.q}</p>
        </div>
        <div className="relative bg-paper-2 p-4">
          <RoughFrame seed={`k-tag-${active}`} roughness={1.4} stroke="#C8462F" />
          <p className="font-body text-sm uppercase tracking-wider text-marker-ink">K · the name tag</p>
          <p className="font-hand text-2xl text-marker-ink">{qk.k}</p>
        </div>
      </div>

      <div className="grid items-center gap-8 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="mx-auto w-full max-w-xs">
          <svg
            viewBox="0 0 280 280"
            role="img"
            aria-label={`Query arrow for it at ${theta} degrees. Its score with cat is ${scores[CAT].toFixed(2)}.`}
            className="block w-full overflow-visible"
          >
            <Sketch paths={ring} />
            <g transform={`rotate(${-catDeg} ${C} ${C})`}>
              <Sketch paths={keyArrow} />
            </g>
            <g transform={`rotate(${-theta} ${C} ${C})`}>
              <Sketch paths={queryArrow} />
            </g>
            <text x={qLabel.x} y={qLabel.y} textAnchor="middle" dominantBaseline="middle" className="font-hand" fontSize="20" fill="#2F5D8C">
              it · Q
            </text>
            <text x={kLabel.x} y={kLabel.y} textAnchor="middle" dominantBaseline="middle" className="font-hand" fontSize="20" fill="#C8462F">
              cat · K
            </text>
          </svg>
        </div>

        <div className="space-y-5">
          <Slider
            id="dial"
            label="Turn it's question"
            min={-180}
            max={180}
            step={1}
            value={theta}
            onChange={setTheta}
            minLabel="−180°"
            maxLabel="180°"
            valueText={`${theta}°`}
          />
          <div className="font-hand text-2xl" aria-live="polite">
            score(it, cat) = <span className="tabular-nums text-pen-blue">{scores[CAT].toFixed(2)}</span>
          </div>
          <p className="text-lg">
            Same direction, high score. Sideways, zero. Opposite, negative. A score is how much two arrows point the same way.
          </p>
        </div>
      </div>

      <div>
        <p className="mb-2 font-hand text-xl text-pencil">“it” scores with every word right now:</p>
        <ul className="flex flex-wrap gap-2 font-body text-base tabular-nums">
          {TOKENS.map((t, j) => (
            <li
              key={t + j}
              className={`rounded-full border-2 px-3 py-0.5 ${
                j === CAT ? "border-pen-blue bg-highlight/60 font-bold" : "border-pencil/50"
              }`}
            >
              {t} {scores[j].toFixed(2)}
            </li>
          ))}
        </ul>
      </div>

      <QuizCard spec={QUIZ_QK} />
    </div>
  );
}
