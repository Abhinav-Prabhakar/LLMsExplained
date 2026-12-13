import { useState } from "react";
import { IT, TOKENS, VALUE_COLORS, VALUE_RGB, attentionRow } from "../lib/model";
import { formatWeight, rgbToHex, weightedSum } from "../lib/attention";
import { roughArrow } from "../lib/rough";
import { Sketch } from "../components/Doodle";
import { Toggle } from "../components/Toggle";
import { QuizCard } from "../components/QuizCard";
import { MIX_TEXT, QUIZ_MIXING } from "../content/chapters";

export default function Ch5Mixing() {
  const [uniform, setUniform] = useState(false);

  const weights = uniform ? TOKENS.map(() => 1 / TOKENS.length) : attentionRow(IT);
  const mixed = weightedSum(weights, VALUE_RGB);
  const hex = rgbToHex(mixed);
  const arrow = roughArrow(20, 0, 20, 58, { seed: "mix-arrow", stroke: "#23201C", strokeWidth: 2 });

  return (
    <div className="space-y-8">
      <div className="space-y-4">
        <p className="font-hand text-2xl">Every word brings a paint: its value, V.</p>
        <div className="flex flex-wrap gap-3" aria-label="Value paints, one per word">
          {TOKENS.map((t, i) => (
            <div key={t + i} className="flex w-14 flex-col items-center gap-1">
              <span
                aria-hidden="true"
                className="h-9 w-9 rounded-full ring-2 ring-ink/70"
                style={{ backgroundColor: VALUE_COLORS[i] }}
              />
              <span className="font-body text-sm">{t}</span>
            </div>
          ))}
        </div>
      </div>

      <Toggle
        id="mix-mode"
        label="Mixing weights"
        checked={uniform}
        onChange={setUniform}
        offText="pointed at “cat”"
        onText="all equal"
      />

      <div className="space-y-3">
        <p className="font-hand text-xl text-pencil">How much of each paint goes in (weights for “it”):</p>
        <div className="flex h-10 overflow-hidden rounded-md ring-2 ring-ink/70" role="img" aria-label="Stacked paint bar, one segment per word">
          {TOKENS.map((t, i) => (
            <div
              key={t + i}
              className="h-full transition-[width,background-color] duration-500 ease-out"
              style={{ width: `${weights[i] * 100}%`, backgroundColor: VALUE_COLORS[i] }}
              title={`${t} ${formatWeight(weights[i])}`}
            />
          ))}
        </div>
        <ul className="grid grid-cols-2 gap-x-4 gap-y-1 font-body text-base tabular-nums sm:grid-cols-5">
          {TOKENS.map((t, i) => (
            <li key={t + i} className="flex items-center gap-2">
              <span aria-hidden="true" className="inline-block h-3 w-3 rounded-sm" style={{ backgroundColor: VALUE_COLORS[i] }} />
              {t} {formatWeight(weights[i])}
            </li>
          ))}
        </ul>
      </div>

      <div className="flex flex-col items-center gap-2">
        <svg viewBox="0 0 40 60" aria-hidden="true" focusable="false" className="h-14 w-10">
          <Sketch paths={arrow} />
        </svg>
        <p className="font-hand text-xl text-pencil">weighted sum → a new “it”</p>
      </div>

      <div key={uniform ? "uniform" : "pointed"} className="animate-flow flex flex-col items-center gap-4 sm:flex-row sm:items-center">
        <div
          aria-hidden="true"
          className="h-32 w-32 shrink-0 rounded-[46%_54%_40%_60%/55%_45%_55%_45%] ring-2 ring-ink/70 transition-colors duration-700"
          style={{ backgroundColor: hex }}
        />
        <div aria-live="polite" className="space-y-1 text-center sm:text-left">
          <p className="font-hand text-2xl">“it”, after mixing</p>
          <p className="font-body tabular-nums text-pencil">{hex}</p>
          <p className="text-lg">{uniform ? MIX_TEXT.uniform : MIX_TEXT.pointed}</p>
        </div>
      </div>

      <QuizCard spec={QUIZ_MIXING} />
    </div>
  );
}
