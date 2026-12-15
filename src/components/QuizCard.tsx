import { useState } from "react";
import type { QuizSpec } from "../content/chapters";
import { RoughFrame } from "./Doodle";

/**
 * Predict, then reveal. Any answer is accepted. A wrong answer gets a hand-written nudge;
 * the right one gets the reveal of what the model actually does.
 */
export function QuizCard({ spec }: { spec: QuizSpec }) {
  const [picked, setPicked] = useState<number | null>(null);
  const opt = picked === null ? null : spec.options[picked];
  const solved = !!opt?.correct;
  const qid = `quiz-${spec.id}`;

  return (
    <section aria-labelledby={`${qid}-q`} className="relative bg-paper-2 p-5 pt-4 sm:p-6 sm:pt-5">
      <RoughFrame seed={`${spec.id}-frame`} roughness={1.3} />
      <p aria-hidden="true" className="relative -ml-1 mb-1 flex items-center gap-1.5 font-hand text-lg leading-none text-pencil">
        <svg viewBox="0 0 24 24" className="h-6 w-6 shrink-0 -rotate-6">
          <circle cx="12" cy="12" r="9.6" fill="#F6D64A" stroke="#23201C" strokeWidth="1.8" />
          <path
            d="M8.9 9.5c.2-1.9 1.6-3.1 3.4-3 1.8.1 3.1 1.3 3.1 3 0 2.2-2.9 2.5-3.3 4.4M12 17.2v.3"
            fill="none"
            stroke="#23201C"
            strokeWidth="1.9"
            strokeLinecap="round"
          />
        </svg>
        guess first
      </p>
      <h3 id={`${qid}-q`} className="relative font-hand text-2xl leading-snug">
        {spec.question}
      </h3>
      <div role="group" aria-labelledby={`${qid}-q`} className="relative mt-4 flex flex-col gap-3 sm:flex-row sm:flex-wrap">
        {spec.options.map((o, i) => (
          <button
            key={o.label}
            type="button"
            aria-pressed={picked === i}
            onClick={() => setPicked(i)}
            className="doodle-btn text-left"
          >
            {o.label}
          </button>
        ))}
      </div>
      <div aria-live="polite" className="relative mt-4 min-h-[4.5rem] font-hand text-xl leading-snug">
        {opt && (
          <>
            <p>
              You picked <b className="font-bold">{opt.label}</b>.
            </p>
            {solved ? (
              <p className="mt-1">
                <span className="font-bold">What the model does: </span>
                {spec.reveal}
              </p>
            ) : (
              <p className="mt-1 text-marker-ink">{opt.nudge}</p>
            )}
          </>
        )}
      </div>
    </section>
  );
}
