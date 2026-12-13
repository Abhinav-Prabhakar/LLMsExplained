import { useEffect, useRef, useState, type ComponentType } from "react";
import { CHAPTERS } from "./content/chapters";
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
  const headingRef = useRef<HTMLHeadingElement>(null);
  const mounted = useRef(false);

  useEffect(() => {
    const onHash = () => setIndex(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Move focus to the new chapter title so keyboard and screen-reader users land on the change.
  useEffect(() => {
    if (!mounted.current) {
      mounted.current = true;
      return;
    }
    headingRef.current?.focus();
    window.scrollTo({ top: 0 });
  }, [index]);

  const go = (n: number) => {
    const next = Math.max(0, Math.min(VIEWS.length - 1, n));
    setIndex(next);
    history.replaceState(null, "", `#${next}`);
  };

  const View = VIEWS[index];
  const meta = CHAPTERS[index];
  const isLast = index === VIEWS.length - 1;

  return (
    <div className="relative mx-auto min-h-screen max-w-3xl px-5 pb-16 pt-6 sm:px-10">
      <div aria-hidden="true" className="pointer-events-none absolute bottom-0 left-6 top-0 hidden w-px bg-marker-red/40 sm:block" />

      <header className="flex flex-wrap items-end justify-between gap-2">
        <p className="font-hand text-xl text-pencil">Field notes · how attention works</p>
        <p className="font-hand text-lg text-pencil">a sentence, a notebook, a few numbers</p>
      </header>

      <nav aria-label="Chapters" className="-mx-1 mt-5">
        <ol className="flex flex-wrap items-end gap-x-0.5 gap-y-1.5 px-1 md:flex-nowrap md:gap-y-0">
          {CHAPTERS.map((c, i) => (
            <li key={c.num}>
              <button
                type="button"
                aria-current={i === index ? "step" : undefined}
                onClick={() => go(i)}
                className="tab-btn rounded-t-lg border-2 border-ink bg-paper-2 px-1.5 py-2 font-body text-[15px] leading-tight transition-colors aria-[current=step]:bg-highlight aria-[current=step]:font-bold md:border-b-0 max-md:rounded-lg"
              >
                <span className="mr-1 font-hand text-base">{c.num}</span>
                {c.tab}
              </button>
            </li>
          ))}
        </ol>
        <div aria-hidden="true" className="hidden h-0 border-t-2 border-ink md:block" />
      </nav>

      <main className="relative bg-paper pb-4 pt-8 sm:pl-10 sm:pr-10">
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

      <footer className="mt-14 flex items-center justify-between gap-4 border-t-2 border-dashed border-pencil/50 pt-6">
        <button
          type="button"
          className="doodle-btn"
          onClick={() => go(index - 1)}
          disabled={index === 0}
        >
          ← Back
        </button>
        <p className="hidden font-hand text-lg text-pencil sm:block">{CHAPTERS[index].tab}</p>
        <button
          type="button"
          className="doodle-btn"
          onClick={() => go(isLast ? 0 : index + 1)}
        >
          {isLast ? "Start over" : `Next: ${CHAPTERS[index + 1].tab}`} {isLast ? "" : "→"}
        </button>
      </footer>
    </div>
  );
}
