import { useState, type ReactNode } from "react";
import { QuizCard } from "../components/QuizCard";
import { OrderIcon, PrinterIcon, RecapIcon, SheetIcon } from "../components/SketchIcons";
import {
  PIPELINE,
  PIPELINE_NUDGE,
  PIPELINE_YES,
  RECAP,
  SCRAMBLE,
} from "../content/chapters";
import CheatSheet from "./CheatSheet";

type Step = "order" | "recap" | "sheet";
const STEPS: { id: Step; num: string; label: string; name: string; icon: ReactNode }[] = [
  { id: "order", num: "1", label: "Order", name: "Order the pipeline", icon: <OrderIcon className="h-6 w-7" /> },
  { id: "recap", num: "2", label: "Recap", name: "Quick recap", icon: <RecapIcon className="h-6 w-7" /> },
  { id: "sheet", num: "3", label: "Cheat sheet", name: "Cheat sheet", icon: <SheetIcon className="h-6 w-7" /> },
];

export default function Ch7Build() {
  const [step, setStep] = useState<Step>("order");
  const [order, setOrder] = useState<number[]>(SCRAMBLE);
  const [dragFrom, setDragFrom] = useState<number | null>(null);
  const [checked, setChecked] = useState<boolean | null>(null);

  const move = (from: number, to: number) => {
    if (to < 0 || to >= order.length || from === to) return;
    setOrder((prev) => {
      const next = [...prev];
      const [item] = next.splice(from, 1);
      next.splice(to, 0, item);
      return next;
    });
    setChecked(null);
  };

  const check = () => setChecked(order.every((v, i) => v === i));

  return (
    <div className="space-y-8">
      <div role="group" aria-label="Chapter 7 sections" className="folder-tabs">
        {STEPS.map((s) => (
          <button
            key={s.id}
            type="button"
            aria-pressed={step === s.id}
            aria-label={`${s.num}. ${s.name}`}
            title={s.name}
            onClick={() => setStep(s.id)}
            className="folder-tab"
          >
            <span aria-hidden="true" className="folder-tab-num">
              {s.num}
            </span>
            <span aria-hidden="true" className="folder-tab-icon">
              {s.icon}
            </span>
            <span className="folder-tab-label">{s.label}</span>
          </button>
        ))}
      </div>

      {step === "order" && (
        <section className="space-y-6" aria-label="Order the pipeline">
          <p className="font-hand text-2xl">First step at the top.</p>
          <ol className="space-y-3">
            {order.map((idx, pos) => {
              const item = PIPELINE[idx];
              return (
                <li
                  key={item.id}
                  draggable
                  onDragStart={() => setDragFrom(pos)}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={() => {
                    if (dragFrom !== null) move(dragFrom, pos);
                    setDragFrom(null);
                  }}
                  onDragEnd={() => setDragFrom(null)}
                  className="relative flex items-center gap-3 bg-paper-2 px-3 py-3 sm:px-4"
                >
                  <span aria-hidden="true" className="w-7 shrink-0 text-center font-hand text-2xl text-pencil">
                    {pos + 1}
                  </span>
                  <div className="min-w-0 flex-1">
                    <p className="font-hand text-2xl leading-tight">{item.label}</p>
                    <p className="text-base leading-snug text-pencil">{item.note}</p>
                  </div>
                  <div className="flex shrink-0 gap-2">
                    <button
                      type="button"
                      className="doodle-btn min-h-11 min-w-11 px-2"
                      aria-label={`Move ${item.label} up`}
                      disabled={pos === 0}
                      onClick={() => move(pos, pos - 1)}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      className="doodle-btn min-h-11 min-w-11 px-2"
                      aria-label={`Move ${item.label} down`}
                      disabled={pos === order.length - 1}
                      onClick={() => move(pos, pos + 1)}
                    >
                      ↓
                    </button>
                  </div>
                </li>
              );
            })}
          </ol>
          <div className="flex flex-wrap items-center gap-4">
            <button type="button" className="doodle-btn" onClick={check}>
              Check the order
            </button>
          </div>
          <div aria-live="polite" className="min-h-[3.5rem] font-hand text-xl leading-snug">
            {checked === true && <p>{PIPELINE_YES}</p>}
            {checked === false && <p className="text-marker-ink">{PIPELINE_NUDGE}</p>}
          </div>
        </section>
      )}

      {step === "recap" && (
        <section className="space-y-6" aria-label="Recap questions">
          {RECAP.map((q) => (
            <QuizCard key={q.id} spec={q} />
          ))}
        </section>
      )}

      {step === "sheet" && (
        <section className="space-y-6" aria-label="Cheat sheet">
          <p className="font-hand text-xl text-pencil">Tear it out and keep it.</p>
          <div className="overflow-x-auto">
            <CheatSheet />
          </div>
          <button type="button" className="tool-btn" aria-label="Print this page" onClick={() => window.print()}>
            <PrinterIcon className="tool-btn-icon h-9 w-11" />
            <span>Print</span>
          </button>
        </section>
      )}
    </div>
  );
}
