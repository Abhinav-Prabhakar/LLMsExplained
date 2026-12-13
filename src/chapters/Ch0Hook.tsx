import { useState } from "react";
import { HOOK } from "../content/chapters";
import { RoughFrame, Sketch, Swoosh } from "../components/Doodle";
import { StickyNote } from "../components/StickyNote";
import { roughArrow } from "../lib/rough";

export default function Ch0Hook() {
  const [pick, setPick] = useState<number | null>(null);

  return (
    <div className="space-y-8">
      <div className="relative bg-paper-2 px-6 py-8 text-center sm:px-10">
        <RoughFrame seed="hook-strip" roughness={1.2} />
        <p className="relative text-2xl leading-relaxed sm:text-3xl">
          “The trophy didn't fit in the suitcase because <Swoosh seed="hook-it">it</Swoosh> was too big.”
        </p>
      </div>

      <div>
        <p className="font-hand text-2xl">{HOOK.prompt}</p>
        <div role="group" aria-label="Choose what it refers to" className="mt-4 flex flex-wrap gap-4">
          {HOOK.choices.map((c, i) => (
            <StickyNote
              key={c}
              seed={`hook-note-${i}`}
              rotate={i === 1 ? 1.5 : -1.5}
              pressed={pick === i}
              onClick={() => setPick(i)}
              className="w-40 text-center"
            >
              {c}
            </StickyNote>
          ))}
        </div>
      </div>

      <div aria-live="polite" className="min-h-[9rem]">
        {pick !== null && (
          <div className="space-y-4">
            <p className="text-xl">
              <span className="font-hand text-2xl">{HOOK.whatItDoes}</span> {HOOK.reveal}
            </p>
            <div className="flex items-center gap-3">
              <svg viewBox="0 0 120 44" aria-hidden="true" focusable="false" className="h-11 w-28 shrink-0">
                <Sketch paths={roughArrow(4, 30, 112, 14, { seed: "hook-arrow", stroke: "#C8462F", strokeWidth: 2.2 })} />
              </svg>
              <p className="font-hand text-2xl leading-snug text-marker-ink">{HOOK.arrow}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
