import { useCallback, useEffect, useRef, useState, type ComponentType } from "react";
import { CHAPTERS } from "./content/chapters";
import { getFieldBook, getFieldChapter } from "./content/fieldnotes";
import { getGpt2Chapter } from "./content/gpt2";
import { getBertChapter } from "./content/bert";
import { getLlama3Chapter } from "./content/llama3";
import { getMixtralChapter } from "./content/mixtral";
import { getQwenChapter } from "./content/qwen";
import { getGemmaChapter } from "./content/gemma";
import { RoughFrame } from "./components/Doodle";
import { ReadTick } from "./components/ProgressMarks";
import { SearchButton, SearchOverlay } from "./components/SearchOverlay";
import { FieldBook } from "./books/FieldBook";
import { BookMark } from "./home/BookMark";
import { Home } from "./home/Home";
import { Gpt2Course } from "./gpt2/Gpt2Course";
import { BertCourse } from "./bert/BertCourse";
import { Llama3Course } from "./llama3/Llama3Course";
import { MixtralCourse } from "./mixtral/MixtralCourse";
import { QwenCourse } from "./qwen/QwenCourse";
import { GemmaCourse } from "./gemma/GemmaCourse";
import {
  BUILD_COURSE_IDS,
  bookHash,
  buildCourseHash,
  lessonHash,
  parseRoute,
  type BuildCourseId,
  type Route,
} from "./lib/route";
import { hasVisited, progressStore, useProgress } from "./lib/progress";
import { closeSearch, isSearchOpen, openSearch, toggleSearch } from "./lib/searchOverlay";
import Ch0Hook from "./chapters/Ch0Hook";
import Ch1Tokens from "./chapters/Ch1Tokens";
import Ch2Meaning from "./chapters/Ch2Meaning";
import Ch3QueryKey from "./chapters/Ch3QueryKey";
import Ch4Spotlight from "./chapters/Ch4Spotlight";
import Ch5Mixing from "./chapters/Ch5Mixing";
import Ch6Heads from "./chapters/Ch6Heads";
import Ch7Build from "./chapters/Ch7Build";

const VIEWS: ComponentType[] = [Ch0Hook, Ch1Tokens, Ch2Meaning, Ch3QueryKey, Ch4Spotlight, Ch5Mixing, Ch6Heads, Ch7Build];
const HOME_TITLE = "Field Notes — build an LLM from the ground up";

function readRoute(): Route {
  return parseRoute(window.location.hash);
}

type BuildRoute = Extract<Route, { kind: BuildCourseId }>;

function isBuildRoute(route: Route): route is BuildRoute {
  return (BUILD_COURSE_IDS as readonly string[]).includes(route.kind);
}

function keyOf(route: Route): string {
  if (route.kind === "home") return "home";
  if (isBuildRoute(route)) return `${route.kind}-${route.lesson}-${route.chapter}`;
  if (route.kind === "book") return `book-${route.book}-${route.chapter}`;
  return `lesson-${route.chapter}`;
}

/** Canonical hash recorded in reading progress for the current route. */
function hashOfRoute(route: Route): string | null {
  if (route.kind === "home") return null;
  if (isBuildRoute(route)) return buildCourseHash(route.kind, route.lesson, route.chapter);
  if (route.kind === "book") return bookHash(route.book, route.chapter);
  return lessonHash(route.chapter);
}

export default function App() {
  const [route, setRoute] = useState<Route>(readRoute);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const tabRef = useRef<HTMLButtonElement>(null);
  const compactNavRef = useRef<HTMLElement>(null);
  const lastKey = useRef(keyOf(route));
  const progress = useProgress();

  const isHome = route.kind === "home";
  const index = route.kind === "lesson" ? route.chapter : 0;
  const routeKey = keyOf(route);
  const View = VIEWS[index];
  const meta = CHAPTERS[index];
  const isLast = index === VIEWS.length - 1;

  useEffect(() => {
    const onHash = () => {
      setRoute(readRoute());
      setDrawerOpen(false);
      if (isSearchOpen()) closeSearch(false);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Reading progress: remember every chapter opened, with its canonical hash.
  useEffect(() => {
    const hash = hashOfRoute(route);
    if (hash) progressStore.mark(hash);
  }, [route]);

  // Global search shortcuts: Ctrl/Cmd+K toggles; "/" opens while not typing.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        toggleSearch();
        return;
      }
      if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
        const target = e.target as HTMLElement | null;
        const tag = target?.tagName;
        const editing =
          tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable === true;
        if (!editing) {
          e.preventDefault();
          openSearch();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Move focus to the new page's title so keyboard and screen-reader users land on the change.
  useEffect(() => {
    if (lastKey.current === routeKey) return;
    lastKey.current = routeKey;
    // The course shells and Field Notes book shell manage their own focus and scroll.
    if (isBuildRoute(route) || route.kind === "book") return;
    if (route.kind === "home") {
      document.getElementById("home-title")?.focus({ preventScroll: true });
    } else {
      headingRef.current?.focus({ preventScroll: true });
    }
    window.scrollTo({ top: 0 });
  }, [route, routeKey]);

  useEffect(() => {
    if (route.kind === "home") {
      document.title = HOME_TITLE;
    } else if (route.kind === "gpt2") {
      document.title = `${getGpt2Chapter(route.lesson, route.chapter).tab} · GPT-2 from scratch — Field Notes`;
    } else if (route.kind === "llama3") {
      document.title = `${getLlama3Chapter(route.lesson, route.chapter).tab} · Llama 3 from scratch — Field Notes`;
    } else if (route.kind === "bert") {
      document.title = `${getBertChapter(route.lesson, route.chapter).tab} · BERT from scratch — Field Notes`;
    } else if (route.kind === "mixtral") {
      document.title = `${getMixtralChapter(route.lesson, route.chapter).tab} · Mixtral from scratch — Field Notes`;
    } else if (route.kind === "qwen") {
      document.title = `${getQwenChapter(route.lesson, route.chapter).tab} · Qwen 2.5 from scratch — Field Notes`;
    } else if (route.kind === "gemma") {
      document.title = `${getGemmaChapter(route.lesson, route.chapter).tab} · Gemma 2 from scratch — Field Notes`;
    } else if (route.kind === "book") {
      const book = getFieldBook(route.book);
      document.title = `${getFieldChapter(route.book, route.chapter).tab} · ${book.title} — Field Notes`;
    } else {
      document.title = `${CHAPTERS[route.chapter].tab} · How Attention Works — Field Notes`;
    }
  }, [route]);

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

  const go = useCallback((n: number) => {
    const next = Math.max(0, Math.min(VIEWS.length - 1, n));
    setDrawerOpen(false);
    const hash = lessonHash(next);
    if (window.location.hash === hash) {
      setRoute(parseRoute(hash));
    } else {
      window.location.hash = hash;
    }
  }, []);

  const readChapters = CHAPTERS.map((chapter) => hasVisited(progress, lessonHash(chapter.num)));

  if (isHome) {
    return (
      <>
        <Home />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "gpt2") {
    return (
      <>
        <Gpt2Course lesson={route.lesson} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "llama3") {
    return (
      <>
        <Llama3Course lesson={route.lesson} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "bert") {
    return (
      <>
        <BertCourse lesson={route.lesson} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "mixtral") {
    return (
      <>
        <MixtralCourse lesson={route.lesson} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "qwen") {
    return (
      <>
        <QwenCourse lesson={route.lesson} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "gemma") {
    return (
      <>
        <GemmaCourse lesson={route.lesson} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }
  if (route.kind === "book") {
    return (
      <>
        <FieldBook book={route.book} chapter={route.chapter} />
        <SearchOverlay />
      </>
    );
  }

  return (
    <>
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
                  {readChapters[i] ? <ReadTick className="index-tab-tick" /> : null}
                  {readChapters[i] ? <span className="visually-hidden"> (read)</span> : null}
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
                        <span className={`drawer-tab-line font-hand text-xl leading-tight ${i === index ? "font-bold" : ""}`}>
                          <span>{c.tab}</span>
                          {readChapters[i] ? <ReadTick /> : null}
                          {readChapters[i] ? <span className="visually-hidden"> (read)</span> : null}
                        </span>
                        <span className="col-start-2 font-body text-sm leading-snug text-pencil">{c.title}</span>
                      </button>
                    </li>
                  ))}
                </ol>
              </div>
            )}
          </nav>

          <header className="flex items-center justify-between gap-3">
            <a href="#home" className="shelf-crumb" aria-label="Back to the shelf">
              <BookMark className="h-7 w-8" />
              <span>The shelf</span>
            </a>
            <div className="flex items-center gap-2">
              <p className="hidden text-right font-hand text-lg leading-none text-pencil sm:block">
                Book 01 · How attention works
              </p>
              <SearchButton />
            </div>
          </header>

          <main key={index} className="chapter page-enter">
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
                      : readChapters[i]
                        ? "w-2.5 bg-pencil/55"
                        : "w-2.5 border border-pencil/50"
                  }`}
                />
              ))}
            </div>
            {isLast ? (
              <a href="#home" className="doodle-btn turn-next">
                Back to the shelf →
              </a>
            ) : (
              <button type="button" className="doodle-btn turn-next" onClick={() => go(index + 1)}>
                Next: {CHAPTERS[index + 1].tab} →
              </button>
            )}
          </footer>
        </div>
      </div>
    </div>
    <SearchOverlay />
    </>
  );
}
