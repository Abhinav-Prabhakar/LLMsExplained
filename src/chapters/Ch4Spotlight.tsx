import { useState } from "react";
import { CAT, IT, TOKENS, attentionRow } from "../lib/model";
import { formatWeight, rgba, sum } from "../lib/attention";
import { RoughFrame, Swoosh } from "../components/Doodle";
import { Slider } from "../components/Slider";
import { QuizCard } from "../components/QuizCard";
import { QUIZ_SPOTLIGHT } from "../content/chapters";

const HIGHLIGHT = "#F6D64A";

/**
 * The centerpiece. One query row drives the highlighter, the bars, and the sum.
 * Hover or tap a word to move the spotlight. The sharpness slider reshapes every weight live.
 */
export default function Ch4Spotlight() {
  const [active, setActive] = useState(IT);
  const [sharp, setSharp] = useState(1);

  const weights = attentionRow(active, sharp);
  const maxW = Math.max(...weights);
  const top = weights.indexOf(maxW);

  return (
    <div className="space-y-8">
      <div className="space-y-3">
        <p className="font-hand text-2xl">
          Spotlight for <span className="text-marker-ink underline decoration-2 underline-offset-4">{TOKENS[active]}</span>
        </p>
        <p className="text-pencil">Hover or tap any word. Brighter means more of its attention.</p>

        <div
          role="group"
          aria-label="Sentence. Hover or tap a word to see where it looks."
          className="relative flex flex-wrap gap-x-1 gap-y-4 bg-paper-2 px-4 pb-4 pt-8 sm:px-6"
        >
          <RoughFrame seed="spot-frame" roughness={1.3} />
          {TOKENS.map((t, i) => {
            const a = maxW > 0 ? weights[i] / maxW : 0;
            const isActive = i === active;
            return (
              <button
                key={t + i}
                type="button"
                onMouseEnter={() => setActive(i)}
                onFocus={() => setActive(i)}
                onClick={() => setActive(i)}
                aria-pressed={isActive}
                aria-label={`${t}: weight ${formatWeight(weights[i])}`}
                className={`relative rounded-md px-2 py-1 text-xl transition-colors duration-300 ${
                  isActive ? "underline decoration-marker-red decoration-2 underline-offset-4" : ""
                }`}
                style={{ backgroundColor: rgba(HIGHLIGHT, a) }}
              >
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute -top-6 left-1/2 -translate-x-1/2 whitespace-nowrap font-hand text-lg text-marker-ink"
                  >
                    looking
                  </span>
                )}
                {t}
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid gap-8 md:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] md:items-start">
        <div className="relative bg-paper-2 p-4 sm:p-5">
          <RoughFrame seed="bars-frame" roughness={1.2} />
          <p className="mb-3 font-hand text-xl">How much to look: weights that add to 1</p>
          <ol className="space-y-2" aria-label={`Attention weights for ${TOKENS[active]}`}>
            {TOKENS.map((t, i) => (
              <li key={t + i} className="grid grid-cols-[5.5rem_minmax(0,1fr)_3.25rem] items-center gap-3">
                <span className={`truncate font-body ${i === active ? "font-bold" : ""}`}>{t}</span>
                <div className="h-5 overflow-hidden rounded-[12px_4px_10px_5px] bg-paper ring-1 ring-pencil/40">
                  <div
                    className={`h-full transition-[width] duration-300 ease-out ${
                      i === CAT && active === IT ? "bg-marker-red" : "bg-pen-blue"
                    }`}
                    style={{ width: `${weights[i] * 100}%` }}
                  />
                </div>
                <span className="text-right tabular-nums">{formatWeight(weights[i])}</span>
              </li>
            ))}
          </ol>
          <p className="mt-3 text-right font-body tabular-nums text-pencil">sum = {formatWeight(sum(weights))}</p>
          <p className="mt-2 font-hand text-lg text-pencil">
            <Swoosh seed="illustrative" color="#6E675E">Illustrative numbers, real behavior.</Swoosh>
          </p>
        </div>

        <div className="space-y-6">
          <Slider
            id="sharpness"
            label="Sharpness"
            min={0.2}
            max={3}
            step={0.1}
            value={sharp}
            onChange={setSharp}
            minLabel="soft: spread out"
            maxLabel="sharp: pointed"
            valueText={`${sharp.toFixed(1)}×`}
          />
          <p className="text-lg">
            Sharpness changes how the scores become weights. The scores themselves stay put. Right now{" "}
            <span className="font-bold">{TOKENS[active]}</span> looks hardest at{" "}
            <span className="font-bold">{TOKENS[top]}</span>, with weight {formatWeight(maxW)}.
          </p>
        </div>
      </div>

      <QuizCard spec={QUIZ_SPOTLIGHT} />
    </div>
  );
}
