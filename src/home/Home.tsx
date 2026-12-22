import { useCallback, useState } from "react";
import { SearchButton } from "../components/SearchOverlay";
import { BookMark } from "./BookMark";
import { BuildShelf } from "./BuildShelf";
import { Checkout } from "./Checkout";
import { ContinueReading } from "./ContinueReading";
import { HeroBook } from "./HeroBook";
import { InsideBook } from "./InsideBook";
import { Method } from "./Method";
import { SeriesPoster } from "./SeriesPoster";
import { Shelf } from "./Shelf";
import { usePrefersReducedMotion } from "./useReducedMotion";

/** The landing page: one open notebook on a desk, then the shelf, the contents, and the way in. */
export function Home() {
  const reduced = usePrefersReducedMotion();
  const [paused, setPaused] = useState(false);

  const scrollTo = useCallback(
    (id: string) => {
      const behavior: ScrollBehavior = reduced ? "auto" : "smooth";
      if (id === "top") {
        window.scrollTo({ top: 0, behavior });
        return;
      }
      document.getElementById(id)?.scrollIntoView({ behavior, block: "start" });
    },
    [reduced]
  );

  return (
    <div className={`home${paused ? " motion-paused" : ""}`} id="home">
      <header className="home-top">
        <button type="button" className="home-brand" onClick={() => scrollTo("top")} aria-label="Field Notes, back to top">
          <BookMark className="h-8 w-9" />
          <span className="home-brand-name">Field Notes</span>
        </button>
        <nav aria-label="Home" className="home-nav">
          <button type="button" className="home-nav-link" onClick={() => scrollTo("shelf")}>
            The shelf
          </button>
          <button type="button" className="home-nav-link" onClick={() => scrollTo("method")}>
            How it works
          </button>
          <button type="button" className="home-nav-link" onClick={() => scrollTo("build")}>
            Building LLM
          </button>
          <SearchButton />
          <a href="#attention/0" className="home-nav-cta">
            Start reading
            <svg aria-hidden="true" focusable="false" viewBox="0 0 18 12">
              <path
                d="M1 6h14M10.5 1.5 15 6l-4.5 4.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </a>
        </nav>
      </header>

      <main>
        <ContinueReading />
        <section className="home-hero" aria-label="Build an LLM from the ground up">
          <HeroBook paused={paused} onSection={scrollTo} />
        </section>
        <Shelf />
        <BuildShelf />
        <SeriesPoster />
        <InsideBook />
        <Method />
        <Checkout reduced={reduced} />
      </main>

      <footer className="home-footer">
        <div className="home-footer-brand">
          <BookMark className="h-6 w-7" />
          <span>Field Notes</span>
        </div>
        <p className="home-footer-line">
          Hand-drawn notebooks on how language models learn. Set in Caveat, Patrick Hand and Atkinson Hyperlegible.
        </p>
        <a
          className="home-footer-link"
          href="https://github.com/Abhinav-Prabhakar/LLMsExplained"
          target="_blank"
          rel="noreferrer"
        >
          Source on GitHub ↗
        </a>
      </footer>

      <button
        type="button"
        className="motion-toggle"
        aria-pressed={paused}
        aria-label={paused ? "Play animations" : "Pause animations"}
        title={paused ? "Play animations" : "Pause animations"}
        onClick={() => setPaused((v) => !v)}
      >
        {paused ? (
          <svg aria-hidden="true" focusable="false" viewBox="0 0 16 18" className="h-4 w-4">
            <path d="M2.5 1.8 14 9 2.5 16.2Z" fill="currentColor" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
          </svg>
        ) : (
          <svg aria-hidden="true" focusable="false" viewBox="0 0 16 18" className="h-4 w-4">
            <path d="M4.5 3v12M11.5 3v12" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" />
          </svg>
        )}
      </button>
    </div>
  );
}
