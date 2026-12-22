import { progressStore, useProgress } from "../lib/progress";
import { findEntry } from "../lib/searchIndex";

/**
 * Homepage bookmark line: shown only after this browser has opened at least
 * one chapter. Resolves the saved hash to its live title via the library
 * index, so renaming a chapter can never leave stale copy behind.
 */
export function ContinueReading() {
  const progress = useProgress();
  const entry = progress.last ? findEntry(progress.last) : undefined;
  if (!entry) return null;

  return (
    <section aria-labelledby="continue-title" className="continue-slip">
      <span className="continue-mark" aria-hidden="true">
        <svg viewBox="0 0 12 18" focusable="false">
          <path
            d="M2 1.8h8v14.4L6 13.2l-4 3Z"
            fill="currentColor"
            fillOpacity="0.12"
            stroke="currentColor"
            strokeWidth="1.4"
            strokeLinejoin="round"
          />
        </svg>
      </span>
      <h2 id="continue-title" className="continue-kicker">
        Continue where you left off
      </h2>
      <a href={entry.hash} className="continue-link" title={`${entry.group} · ${entry.context}`}>
        <span className="continue-tab">{entry.tab}</span>
        <span className="continue-sep" aria-hidden="true">
          ·
        </span>
        <span className="continue-name">{entry.title}</span>
        <svg className="continue-arrow" aria-hidden="true" focusable="false" viewBox="0 0 18 12">
          <path
            d="M1 6h14M10.5 1.5 15 6l-4.5 4.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </a>
      <button
        type="button"
        className="continue-clear"
        onClick={() => progressStore.clear()}
        aria-label="Clear saved reading progress"
      >
        Clear
      </button>
    </section>
  );
}
