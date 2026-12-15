import { useEffect, useRef, useState, type ComponentType } from "react";
import { CHAPTERS } from "./content/chapters";
import { RoughFrame } from "./components/Doodle";
import Ch0Hook from "./chapters/Ch0Hook";
import Ch1Tokens from "./chapters/Ch1Tokens";
import Ch2Meaning from "./chapters/Ch2Meaning";
import Ch3QueryKey from "./chapters/Ch3QueryKey";
import Ch4Spotlight from "./chapters/Ch4Spotlight";
import Ch5Mixing from "./chapters/Ch5Mixing";
import Ch6Heads from "./chapters/Ch6Heads";
import Ch7Build from "./chapters/Ch7Build";

const VIEWS: ComponentType[] = [Ch0Hook, Ch1Tokens, Ch2Meaning, Ch3QueryKey, Ch4Spotlight, Ch5Mixing, Ch6Heads, Ch7Build];

function readHash(): number {
  const n = Number.parseInt(window.location.hash.slice(1), 10);
  return Number.isInteger(n) && n >= 0 && n < VIEWS.length ? n : 0;
}

export default function App() {
  const [index, setIndex] = useState<number>(readHash);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const tabRef = useRef<HTMLButtonElement>(null);
  const compactNavRef = useRef<HTMLElement>(null);
  const lastIndex = useRef(index);

  const View = VIEWS[index];
  const meta = CHAPTERS[index];
  const isLast = index === VIEWS.length - 1;

  useEffect(() => {
    const onHash = () => setIndex(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Move focus to the new chapter title so keyboard and screen-reader users land on the change.
  useEffect(() => {
    if (lastIndex.current === index) return;
    lastIndex.current = index;
    headingRef.current?.focus();
    window.scrollTo({ top: 0 });
  }, [index]);

  useEffect(() => {
    document.title = `${meta.tab} · Field Notes: How Attention Works`;
  }, [meta.tab]);

  // Escape or a tap outside closes the compact chapter index; Escape also hands focus back to its tab.
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setDrawerOpen(false);
        tabRef.current?.focus();
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      if (!compactNavRef.current?.contains(e.target as Node)) setDrawerOpen(false);
    };
    const onFocusOut = (e: FocusEvent) => {
      if (!compactNavRef.current?.contains(e.relatedTarget as Node)) setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointerDown);
    compactNavRef.current?.addEventListener("focusout", onFocusOut);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointerDown);
      compactNavRef.current?.removeEventListener("focusout", onFocusOut);
    };
  }, [drawerOpen]);

  const go = (n: number) => {
    const next = Math.max(0, Math.min(VIEWS.length - 1, n));
    setDrawerOpen(false);
    setIndex(next);
    history.replaceState(null, "", `#${next}`);
  };

  return (
    <div className="notebook-stage">
      <div className="notebook">
        <nav aria-label="Chapters" className="index-rail">
          <ol>
            {CHAPTERS.map((c, i) => (
              <li key={c.num}>
                <button
                  type="button"
                  aria-current={i === index ? "step" : undefined}
                  onClick={() => go(i)}
                  className="index-tab"
                >
                  <span className="w-4 shrink-0 font-title text-xl leading-none opacity-65">{c.num}</span>
                  <span>{c.tab}</span>
                </button>
              </li>
            ))}
          </ol>
        </nav>

        <div className="sheet">
          <div aria-hidden="true" className="sheet-rule" />

          <nav ref={compactNavRef} aria-label="Chapters" className="compact-index">
            <button
              ref={tabRef}
              type="button"
              className="chapter-tab"
              aria-expanded={drawerOpen}
              aria-controls={drawerOpen ? "chapter-drawer" : undefined}
              aria-label={`Chapters — current chapter: ${meta.num} ${meta.tab}`}
              title="Open chapters"
              onClick={() => setDrawerOpen((v) => !v)}
            >
              <span className="font-title text-xl leading-none">{meta.num}</span>
              <span>{meta.tab}</span>
              <svg
                aria-hidden="true"
                focusable="false"
                viewBox="0 0 12 8"
                className={`h-2 w-3 transition-transform duration-200 ${drawerOpen ? "rotate-180" : ""}`}
              >
                <path d="M1 1.5 6 6.5l5-5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>

            {drawerOpen && (
              <div id="chapter-drawer" className="index-drawer">
                <RoughFrame seed="chapter-index" roughness={1.4} />
                <p className="relative px-2 pb-1.5 font-hand text-lg leading-none text-pencil">Contents</p>
                <ol className="relative">
                  {CHAPTERS.map((c, i) => (
                    <li key={c.num} className="border-b border-dashed border-pencil/25 last:border-b-0">
                      <button
                        type="button"
                        aria-current={i === index ? "step" : undefined}
                        onClick={() => go(i)}
                        className={`grid w-full grid-cols-[1.1rem_minmax(0,1fr)] items-baseline gap-x-2 rounded-[4px] px-2 py-2 text-left transition-colors duration-150 ${
                          i === index ? "bg-highlight/80" : "hover:bg-paper"
                        }`}
                      >
                        <span className="font-title text-2xl leading-none text-pencil">{c.num}</span>
                        <span className={`font-hand text-xl leading-tight ${i === index ? "font-bold" : ""}`}>{c.tab}</span>
                        <span className="col-start-2 font-body text-sm leading-snug text-pencil">{c.title}</span>
                      </button>
                    </li>
                  ))}
                </ol>
              </div>
            )}
          </nav>

          <header className="flex items-end justify-between gap-3">
            <p className="font-hand text-xl leading-none text-pencil">Field notes · how attention works</p>
            <p className="hidden font-hand text-lg leading-none text-pencil md:block">a sentence, a notebook, a few numbers</p>
          </header>

          <main key={index} className="chapter page-enter">
            <p className="font-hand text-xl text-pencil">Chapter {meta.num} of {CHAPTERS.length - 1}</p>
            <h1
              ref={headingRef}
              tabIndex={-1}
              className="mt-1 font-title text-5xl leading-[1.05] outline-none sm:text-6xl"
            >
              {meta.title}
            </h1>
            <p className="mt-3 max-w-prose text-lg text-pencil">{meta.intro}</p>
            <div className="mt-8">
              <View />
            </div>
          </main>

          <footer className="page-turn">
            <button type="button" className="doodle-btn" onClick={() => go(index - 1)} disabled={index === 0}>
              ← Back
            </button>
            <div aria-hidden="true" className="hidden items-center gap-1.5 sm:flex">
              {CHAPTERS.map((c, i) => (
                <span
                  key={c.num}
                  className={`h-2.5 rounded-full transition-all duration-200 ${
                    i === index
                      ? "w-5 border-[1.5px] border-ink bg-highlight"
                      : i < index
                        ? "w-2.5 bg-pencil/55"
                        : "w-2.5 border border-pencil/50"
                  }`}
                />
              ))}
            </div>
            <button type="button" className="doodle-btn turn-next" onClick={() => go(isLast ? 0 : index + 1)}>
              {isLast ? "Start over" : `Next: ${CHAPTERS[index + 1].tab} →`}
            </button>
          </footer>
        </div>
      </div>
    </div>
  );
}
