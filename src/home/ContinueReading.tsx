import { countVisited, progressStore, useProgress } from "../lib/progress";
import { findEntry, SEARCH_INDEX } from "../lib/searchIndex";

/**
 * Homepage bookmark slip: shown only after this browser has opened at least
 * one chapter. Resolves the saved hash to its live title via the search index,
 * so renaming a chapter can never leave stale copy behind.
 */
export function ContinueReading() {
  const progress = useProgress();
  const entry = progress.last ? findEntry(progress.last) : undefined;
  if (!entry) return null;
  const opened = countVisited(
    progress,
    SEARCH_INDEX.map((item) => item.hash)
  );

  return (
    <section aria-labelledby="continue-title" className="continue-slip">
      <div className="continue-head">
        <p className="continue-kicker">Saved in this browser</p>
        <button type="button" className="continue-clear" onClick={() => progressStore.clear()}>
          Clear progress
        </button>
      </div>
      <h2 id="continue-title" className="continue-title">
        Continue where you left off
      </h2>
      <a href={entry.hash} className="continue-link">
        <span className="continue-meta">
          {entry.group} · {entry.context}
        </span>
        <span className="continue-chapter">
          <span className="continue-tab">{entry.tab}</span>
          <span className="continue-name">{entry.title}</span>
        </span>
        <span className="continue-cta">
          Resume reading
          <svg aria-hidden="true" focusable="false" viewBox="0 0 24 14">
            <path
              d="M1 7h19M15 1.8 20.5 7 15 12.2"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
      </a>
      <p className="continue-count">
        {opened} of {SEARCH_INDEX.length} chapters opened · stored only on this device
      </p>
    </section>
  );
}
