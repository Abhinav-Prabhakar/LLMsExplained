import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { closeSearch, openSearch, useSearchOpen } from "../lib/searchOverlay";
import { searchEntries, type SearchEntry } from "../lib/searchIndex";

/** Header/button trigger that opens the global library search. */
export function SearchButton({ className = "" }: { className?: string }) {
  return (
    <button
      type="button"
      className={`search-trigger${className ? ` ${className}` : ""}`}
      aria-label="Search the library"
      title="Search the library (⌘K or /)"
      onClick={() => openSearch()}
    >
      <svg aria-hidden="true" focusable="false" viewBox="0 0 20 20" className="search-trigger-icon">
        <circle cx="8.6" cy="8.6" r="5.3" fill="none" stroke="currentColor" strokeWidth="2" />
        <path d="m12.7 12.7 4.4 4.4" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
      </svg>
      <span className="search-trigger-text">Search</span>
      <kbd className="search-trigger-kbd" aria-hidden="true">
        ⌘K
      </kbd>
    </button>
  );
}

function resultId(index: number): string {
  return `library-search-option-${index}`;
}

/**
 * Global search / contents dialog over every Field Notes book and Building LLM
 * course. Opens from any header trigger, Ctrl/Cmd+K, or "/" while reading.
 */
export function SearchOverlay() {
  const open = useSearchOpen();
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const titleId = useId();
  const listId = useId();
  const hintId = useId();

  const results = useMemo(() => searchEntries(query, { limit: 14 }), [query]);
  const trimmed = query.trim();
  const empty = trimmed.length === 0;

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setActive(0);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const timer = window.setTimeout(() => inputRef.current?.focus(), 0);
    return () => {
      window.clearTimeout(timer);
      document.body.style.overflow = previousOverflow;
    };
  }, [open]);

  useEffect(() => {
    if (active >= results.length) setActive(Math.max(0, results.length - 1));
  }, [active, results.length]);

  const go = useCallback(
    (entry: SearchEntry | undefined) => {
      if (!entry) return;
      const same = window.location.hash === entry.hash;
      closeSearch(same);
      if (same) {
        // Same hash does not fire hashchange; return focus to the page title.
        window.requestAnimationFrame(() => {
          const heading = document.querySelector<HTMLElement>("main.chapter h1");
          heading?.focus({ preventScroll: true });
        });
      } else {
        window.location.hash = entry.hash;
      }
    },
    []
  );

  const onDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (results.length > 0) setActive((index) => (index + 1) % results.length);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (results.length > 0) setActive((index) => (index - 1 + results.length) % results.length);
    } else if (event.key === "Home") {
      event.preventDefault();
      setActive(0);
    } else if (event.key === "End") {
      event.preventDefault();
      setActive(Math.max(0, results.length - 1));
    } else if (event.key === "Enter" && event.target === inputRef.current) {
      event.preventDefault();
      go(results[active]);
    }
  };

  // Escape closes, Tab stays inside the dialog, and the page behind can't take focus.
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeSearch();
        return;
      }
      if (event.key !== "Tab") return;
      const root = dialogRef.current;
      if (!root) return;
      const focusables = Array.from(
        root.querySelectorAll<HTMLElement>(
          'input, button:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])'
        )
      ).filter((el) => el.getClientRects().length > 0);
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const current = document.activeElement;
      if (event.shiftKey && (current === first || !root.contains(current))) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && (current === last || !root.contains(current))) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown, true);
    return () => document.removeEventListener("keydown", onKeyDown, true);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const el = document.getElementById(resultId(active));
    el?.scrollIntoView({ block: "nearest" });
  }, [active, open, results]);

  if (!open || typeof document === "undefined") return null;

  const statusText = empty
    ? `Start here — ${results.length} featured chapters across the library.`
    : results.length === 0
      ? `No chapters match “${trimmed}”. Try a tab like RoPE, or a model like Llama.`
      : `${results.length} chapter${results.length === 1 ? "" : "s"} for “${trimmed}”.`;

  return createPortal(
    <div
      className="search-scrim"
      onPointerDown={(event) => {
        if (event.target === event.currentTarget) closeSearch();
      }}
    >
      <div
        ref={dialogRef}
        className="search-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={hintId}
        onKeyDown={onDialogKeyDown}
      >
        <header className="search-head">
          <div className="search-head-text">
            <h2 id={titleId} className="search-title">
              Search the library
            </h2>
            <p id={hintId} className="search-hint">
              Every Field Notes book and Building LLM lesson.
            </p>
          </div>
          <button type="button" className="search-close" onClick={() => closeSearch()} aria-label="Close search">
            <svg aria-hidden="true" focusable="false" viewBox="0 0 16 16">
              <path d="m3 3 10 10M13 3 3 13" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" />
            </svg>
          </button>
        </header>

        <div className="search-field">
          <svg aria-hidden="true" focusable="false" viewBox="0 0 20 20" className="search-field-icon">
            <circle cx="8.6" cy="8.6" r="5.3" fill="none" stroke="currentColor" strokeWidth="2" />
            <path d="m12.7 12.7 4.4 4.4" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
          </svg>
          <input
            ref={inputRef}
            type="search"
            className="search-input"
            role="combobox"
            aria-expanded="true"
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={results[active] ? resultId(active) : undefined}
            aria-label="Search chapters, lessons and tabs"
            placeholder="Search a model, lesson, tab or idea…"
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setActive(0);
            }}
          />
          <kbd className="search-kbd" aria-hidden="true">
            esc
          </kbd>
        </div>

        <p className="search-status" role="status" aria-live="polite">
          {statusText}
        </p>

        {results.length > 0 ? (
          <div id={listId} className="search-results" role="listbox" aria-label="Search results">
            {results.map((entry, index) => (
              <a
                key={entry.id}
                id={resultId(index)}
                href={entry.hash}
                role="option"
                aria-selected={index === active}
                className={`search-result${index === active ? " is-active" : ""}`}
                tabIndex={-1}
                onMouseEnter={() => setActive(index)}
                onMouseMove={() => setActive(index)}
                onClick={() => go(entry)}
              >
                <span className="search-result-arrow" aria-hidden="true">
                  <svg viewBox="0 0 20 12" focusable="false">
                    <path
                      d="M1 6h17M12.5 1.5 17 6l-4.5 4.5"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.9"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </span>
                <span className="search-result-main">
                  <span className="search-result-eyebrow">
                    <span>{entry.group}</span>
                    <span aria-hidden="true"> · </span>
                    <span>{entry.context}</span>
                  </span>
                  <span className="search-result-line">
                    <span className="search-result-tab">{entry.tab}</span>
                    <span className="search-result-title">{entry.title}</span>
                  </span>
                  <span className="search-result-intro">{entry.intro}</span>
                </span>
              </a>
            ))}
          </div>
        ) : (
          <div className="search-empty">
            <p className="search-empty-title">Nothing on this shelf yet.</p>
            <p className="search-empty-copy">
              Try a chapter tab like <strong>RoPE</strong> or <strong>router</strong>, or a model name like{" "}
              <strong>BERT</strong> or <strong>Gemma</strong>.
            </p>
          </div>
        )}

        <footer className="search-foot" aria-hidden="true">
          <span>
            <kbd>↑</kbd>
            <kbd>↓</kbd> choose
          </span>
          <span>
            <kbd>↵</kbd> open
          </span>
          <span>
            <kbd>esc</kbd> close
          </span>
        </footer>
      </div>
    </div>,
    document.body
  );
}
