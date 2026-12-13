import { useState } from "react";
import { HEADS, IT, TOKENS, attentionRow, type HeadId } from "../lib/model";
import { formatWeight, rgba } from "../lib/attention";
import { Toggle } from "../components/Toggle";
import { StickyNote } from "../components/StickyNote";
import { HEAD_NAMES, HEAD_NOTES, HEAD_NUDGE, PATTERN_OPTIONS } from "../content/chapters";

export default function Ch6Heads() {
  const [multi, setMulti] = useState(false);
  const [headId, setHeadId] = useState<HeadId>("B");
  const [query, setQuery] = useState(IT);
  const [picks, setPicks] = useState<Record<HeadId, string>>({ A: "", B: "", C: "", D: "" });
  const [checked, setChecked] = useState(false);

  const visible = multi ? HEADS : HEADS.filter((h) => h.id === headId);

  return (
    <div className="space-y-8">
      <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_auto] md:items-center">
        <div className="space-y-3">
          <p className="font-hand text-2xl">Look through one head, or all four at once.</p>
          <Toggle
            id="head-mode"
            label="Number of heads shown"
            checked={multi}
            onChange={setMulti}
            offText="1 head"
            onText="4 heads"
          />
        </div>
        <div role="group" aria-label="Choose a head" className="flex flex-wrap gap-2">
          {HEADS.map((h) => (
            <button
              key={h.id}
              type="button"
              aria-pressed={headId === h.id}
              onClick={() => setHeadId(h.id)}
              className="doodle-btn gap-2 px-3"
            >
              <span aria-hidden="true" className="inline-block h-4 w-4 rounded-full ring-1 ring-ink" style={{ backgroundColor: h.color }} />
              Head {h.id}
            </button>
          ))}
        </div>
      </div>

      <div>
        <p className="mb-2 font-hand text-xl text-pencil">Which word is looking? Pick one:</p>
        <div role="group" aria-label="Query word" className="flex flex-wrap gap-2">
          {TOKENS.map((t, i) => (
            <button
              key={t + i}
              type="button"
              aria-pressed={query === i}
              onClick={() => setQuery(i)}
              className="doodle-btn px-3 py-1 text-lg"
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-5 bg-paper-2 p-4 sm:p-6" aria-live="polite">
        {visible.map((h) => {
          const w = attentionRow(query, 1, h.id);
          const mx = Math.max(...w);
          const top = w.indexOf(mx);
          return (
            <div key={h.id} className="space-y-2">
              <p className="font-hand text-xl">
                <span aria-hidden="true" className="mr-2 inline-block h-3.5 w-3.5 rounded-full ring-1 ring-ink" style={{ backgroundColor: h.color }} />
                Head {h.id}
                <span className="ml-3 font-body text-base text-pencil">
                  top for {TOKENS[query]}: {TOKENS[top]} {formatWeight(mx)}
                </span>
              </p>
              <div className="flex flex-wrap gap-x-1 gap-y-2 text-xl">
                {TOKENS.map((t, i) => (
                  <span
                    key={t + i}
                    className="rounded-md px-2 py-0.5 transition-colors duration-300"
                    style={{ backgroundColor: rgba(h.color, mx > 0 ? w[i] / mx : 0) }}
                  >
                    {t}
                  </span>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      <div className="grid gap-6 sm:grid-cols-2">
        <StickyNote seed="note-many" rotate={-1.5}>
          {HEAD_NOTES.many}
        </StickyNote>
        <StickyNote seed="note-causal" rotate={1.2}>
          {HEAD_NOTES.causal}
        </StickyNote>
      </div>

      <section aria-labelledby="match-title" className="space-y-4 border-t-2 border-dashed border-pencil/50 pt-8">
        <h3 id="match-title" className="font-hand text-2xl">
          Match each head to the pattern it seems to track.
        </h3>
        <p className="text-pencil">Try different query words above to see each head's habit.</p>
        <div className="grid gap-3">
          {HEADS.map((h) => {
            const pick = picks[h.id];
            return (
              <div key={h.id} className="grid gap-2 sm:grid-cols-[9rem_minmax(0,1fr)] sm:items-center">
                <label htmlFor={`match-${h.id}`} className="font-hand text-xl">
                  <span aria-hidden="true" className="mr-2 inline-block h-3.5 w-3.5 rounded-full ring-1 ring-ink" style={{ backgroundColor: h.color }} />
                  Head {h.id}
                </label>
                <select
                  id={`match-${h.id}`}
                  value={pick}
                  onChange={(e) => {
                    setPicks({ ...picks, [h.id]: e.target.value });
                    setChecked(false);
                  }}
                  className="min-h-11 border-2 border-ink bg-paper px-3 font-body text-lg"
                >
                  <option value="">Choose a pattern</option>
                  {PATTERN_OPTIONS.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </div>
            );
          })}
        </div>
        <button type="button" className="doodle-btn" onClick={() => setChecked(true)}>
          Check my matches
        </button>
        <div aria-live="polite" className="space-y-2 font-hand text-xl">
          {checked &&
            HEADS.map((h) => {
              const pick = picks[h.id];
              if (pick === "") return <p key={h.id}>Head {h.id}: pick a pattern first.</p>;
              if (pick === HEAD_NAMES[h.id]) return <p key={h.id}>Head {h.id}: matches. “{pick}” is right.</p>;
              return (
                <p key={h.id} className="text-marker-ink">
                  Head {h.id}: not quite. {HEAD_NUDGE[h.id]}
                </p>
              );
            })}
        </div>
      </section>
    </div>
  );
}
