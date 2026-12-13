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
    <section aria-labelledby={`${qid}-q`} className="relative bg-paper-2 p-5 sm:p-6">
      <RoughFrame seed={`${spec.id}-frame`} roughness={1.3} />
      <p className="relative font-body text-sm uppercase tracking-wider text-pencil">Your guess</p>
      <h3 id={`${qid}-q`} className="relative mt-1 font-hand text-2xl leading-snug">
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
