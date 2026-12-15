import { useRef, useState, type PointerEvent } from "react";
import { TOKENS } from "../lib/model";
import { QuizCard } from "../components/QuizCard";
import { QUIZ_TOKENS } from "../content/chapters";
import { RoughFrame, Swoosh } from "../components/Doodle";
import { ScissorsIcon, TapeIcon } from "../components/SketchIcons";
import { Fragment } from "react";

const GAPS = TOKENS.length - 1;

export default function Ch1Tokens() {
  const [cuts, setCuts] = useState<boolean[]>(() => Array(GAPS).fill(false));
  // While the learner drags across gaps, every gap they pass takes this value.
  const drag = useRef<boolean | null>(null);

  const setCut = (i: number, value: boolean) =>
    setCuts((prev) => (prev[i] === value ? prev : prev.map((c, j) => (j === i ? value : c))));

  let piece = 0;
  const pieceOf = TOKENS.map((_, i) => {
    const p = piece;
    if (i < GAPS && cuts[i]) piece++;
    return p;
  });
  const pieces = piece + 1;

  const onGapDown = (i: number, e: PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    const value = !cuts[i];
    drag.current = value;
    setCut(i, value);
  };

  const onStripMove = (e: PointerEvent<HTMLDivElement>) => {
    if (drag.current === null) return;
    const hit = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>("[data-gap]");
    if (hit) setCut(Number(hit.dataset.gap), drag.current);
  };

  const endDrag = () => {
    drag.current = null;
  };

  return (
    <div className="space-y-8">
      <div>
        <p className="font-hand text-2xl">Cut the sentence into pieces.</p>
        <p className="text-pencil">Tap or drag across the gaps.</p>
      </div>

      <div
        className="relative touch-none select-none bg-paper-2 px-4 py-7 sm:px-6"
        onPointerMove={onStripMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onPointerLeave={endDrag}
      >
        <RoughFrame seed="strip-frame" roughness={1.3} />
        <div className="relative flex flex-wrap items-center" role="group" aria-label="Sentence split into pieces">
          {TOKENS.map((t, i) => (
            <Fragment key={`${t}-${i}`}>
              <span
                className={`rounded-lg px-2.5 py-1.5 text-xl transition-colors duration-300 ${
                  pieceOf[i] % 2 === 0 ? "bg-paper" : "bg-highlight/60"
                }`}
              >
                {t}
              </span>
              {i < GAPS && (
                <button
                  type="button"
                  data-gap={i}
                  aria-pressed={cuts[i]}
                  aria-label={`Cut between ${TOKENS[i]} and ${TOKENS[i + 1]}`}
                  onPointerDown={(e) => onGapDown(i, e)}
                  onClick={(e) => {
                    if (e.detail === 0) setCut(i, !cuts[i]);
                  }}
                  className={`relative h-11 shrink-0 rounded-full transition-all duration-200 ${
                    cuts[i] ? "w-6" : "w-2"
                  }`}
                >
                  <span
                    aria-hidden="true"
                    className={`absolute bottom-1 left-1/2 top-1 -translate-x-1/2 ${
                      cuts[i] ? "w-0.5 bg-marker-red" : "w-px border-l border-dashed border-pencil"
                    }`}
                  />
                </button>
              )}
            </Fragment>
          ))}
        </div>
      </div>

      <div aria-live="polite" className="space-y-3">
        <p className="font-hand text-2xl">
          The model sees <b className="font-bold">{pieces}</b> {pieces === 1 ? "piece" : "pieces"}.
        </p>
        <p className="text-lg">
          Notice <Swoosh seed="tired-piece">“tired.”</Swoosh> stays one piece, full stop and all. The model never reads letters. It gets an ID for each piece.
        </p>
        <div className="flex flex-wrap items-start gap-6 pt-1">
          <button type="button" className="tool-btn" onClick={() => setCuts(cuts.map(() => true))}>
            <ScissorsIcon className="tool-btn-icon h-9 w-11" />
            <span>Cut every gap</span>
          </button>
          <button type="button" className="tool-btn" onClick={() => setCuts(cuts.map(() => false))}>
            <TapeIcon className="tool-btn-icon h-9 w-11" />
            <span>Tape it back up</span>
          </button>
        </div>
      </div>

      <QuizCard spec={QUIZ_TOKENS} />
    </div>
  );
}
