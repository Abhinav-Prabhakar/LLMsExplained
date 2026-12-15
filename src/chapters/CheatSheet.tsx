import { CAT, IT, SCORES, TIRED, TOKENS, attentionRow } from "../lib/model";
import { formatWeight } from "../lib/attention";
import { roughArrow } from "../lib/rough";
import { RoughFrame, Sketch } from "./../components/Doodle";
import { ScissorsIcon } from "../components/SketchIcons";
import { CHEAT_SENTENCES, SENTENCE } from "../content/chapters";

/** One screen that stands alone as a screenshot. Every number comes from the same model as the chapters. */
export default function CheatSheet() {
  const row = attentionRow(IT);

  const steps = [
    { label: "Tokens", detail: TOKENS.join(" · ") },
    { label: "Vectors", detail: "each piece becomes a list of numbers: its place on the meaning map" },
    { label: "Q / K / V", detail: "“it” asks (Q), “cat” wears a name tag (K), and “cat” carries its content (V)" },
    { label: "Scores", detail: `Q · K for it → cat = ${SCORES[IT][CAT].toFixed(2)}` },
    {
      label: "Softmax",
      detail: `weights for it: cat ${formatWeight(row[CAT])}, tired. ${formatWeight(row[TIRED])}, the rest share what's left`,
    },
    { label: "Weighted sum", detail: "Σ weight × value: each paint in proportion to its weight" },
    { label: "Output", detail: "a new “it” that carries “cat” along with it" },
  ];

  return (
    <article id="cheat-sheet" className="relative bg-paper px-5 py-8 sm:px-10 sm:py-10">
      <RoughFrame seed="cheat-frame" roughness={1.2} />

      <header className="relative">
        <div aria-hidden="true" className="mb-1 flex items-center gap-2">
          <ScissorsIcon className="h-5 w-7 shrink-0 -rotate-6" />
          <span className="h-0 flex-1 border-t-2 border-dashed border-pencil/45" />
        </div>
        <h2 className="font-title text-5xl leading-tight sm:text-6xl">Attention, on one page</h2>
      </header>

      <div className="relative mt-8 grid gap-10 md:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <ol className="space-y-0" aria-label="The pipeline, in order">
          {steps.map((s, i) => (
            <li key={s.label}>
              <div className="relative bg-paper-2 px-4 py-3">
                <RoughFrame seed={`cheat-step-${i}`} roughness={1.3} />
                <p className="relative font-hand text-2xl">
                  {i + 1}. {s.label}
                </p>
                <p className="relative text-base leading-snug">{s.detail}</p>
              </div>
              {i < steps.length - 1 && (
                <svg viewBox="0 0 40 24" aria-hidden="true" focusable="false" className="mx-auto block h-6 w-10">
                  <Sketch paths={roughArrow(20, 0, 20, 22, { seed: `cheat-arrow-${i}`, stroke: "#2F5D8C", strokeWidth: 2 })} />
                </svg>
              )}
            </li>
          ))}
        </ol>

        <div className="space-y-5">
          <div className="relative bg-highlight/30 px-5 py-5">
            <RoughFrame seed="cheat-keys" roughness={1.3} />
            <p className="relative font-hand text-2xl">Five sentences to keep</p>
            <ol className="relative mt-2 space-y-2 font-hand text-xl leading-snug">
              {CHEAT_SENTENCES.map((s) => (
                <li key={s} className="flex gap-3">
                  <span aria-hidden="true" className="text-pen-blue">•</span>
                  <span>{s}</span>
                </li>
              ))}
            </ol>
          </div>
          <p className="font-body text-base text-pencil">
            Sentence used throughout: <span className="italic">“{SENTENCE}”</span>
          </p>
        </div>
      </div>
    </article>
  );
}
