import { useCallback, useEffect, useRef, useState } from "react";
import { GPT2_COURSE, GPT2_LESSONS, getGpt2Chapter, getGpt2Lesson } from "../content/gpt2";
import { BookMark } from "../home/BookMark";
import { RoughFrame } from "../components/Doodle";
import { gpt2Hash, GPT2_CHAPTERS, GPT2_LESSONS as LESSON_COUNT } from "../lib/route";
import { getGpt2View } from "./registry";

/**
 * The Building LLM course shell. Same notebook-on-a-desk as Field Notes, with
 * two layers of navigation: six lesson dividers across the top edge, and four
 * chapter tabs on the right edge of the active lesson. On compact widths the
 * chapter tab and lesson pill open one Contents drawer holding both.
 */
export function Gpt2Course({ lesson: lessonNum, chapter: chapterNum }: { lesson: number; chapter: number }) {
  const lesson = getGpt2Lesson(lessonNum);
  const chapter = getGpt2Chapter(lessonNum, chapterNum);
  const View = getGpt2View(lesson.num, chapter.num);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const chapterTabRef = useRef<HTMLButtonElement>(null);
  const lessonPillRef = useRef<HTMLButtonElement>(null);
  const navRef = useRef<HTMLDivElement>(null);
  const lastKey = useRef(`${lesson.num}-${chapter.num}`);

  const isFirst = lesson.num === 1 && chapter.num === 0;
  const isLast = lesson.num === LESSON_COUNT && chapter.num === GPT2_CHAPTERS - 1;
  const nextLesson = GPT2_LESSONS.find((l) => l.num === lesson.num + 1);
  const nextChapter = lesson.chapters.find((c) => c.num === chapter.num + 1);

  const go = useCallback((l: number, c: number) => {
    setDrawerOpen(false);
    window.location.hash = gpt2Hash(l, c);
  }, []);

  // Route change: focus the new title, return to the top, and close the drawer.
  useEffect(() => {
    const key = `${lesson.num}-${chapter.num}`;
    if (lastKey.current === key) return;
    lastKey.current = key;
    setDrawerOpen(false);
    headingRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }, [lesson.num, chapter.num]);

  // Escape or a tap outside closes the drawer; Escape hands focus back.
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setDrawerOpen(false);
        const active = document.activeElement;
        if (navRef.current?.contains(active as Node) && active !== lessonPillRef.current) {
          chapterTabRef.current?.focus();
        }
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node;
      const inDrawer = document.getElementById("gpt2-drawer")?.contains(target);
      const inTrigger =
        chapterTabRef.current?.contains(target) || lessonPillRef.current?.contains(target);
      if (!inDrawer && !inTrigger) setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointerDown);
    };
  }, [drawerOpen]);

  const prev = () => {
    if (chapter.num > 0) go(lesson.num, chapter.num - 1);
    else if (lesson.num > 1) go(lesson.num - 1, GPT2_CHAPTERS - 1);
  };

  const next = () => {
    if (chapter.num < GPT2_CHAPTERS - 1) go(lesson.num, chapter.num + 1);
    else if (nextLesson) go(nextLesson.num, 0);
  };

  return (
    <div className="notebook-stage gpt2-stage">
      <div className="gpt2-wrap">
        <nav aria-label="Lessons" className="lesson-tabs">
          {GPT2_LESSONS.map((l) => (
            <a
              key={l.num}
              href={gpt2Hash(l.num, 0)}
              aria-current={l.num === lesson.num ? "page" : undefined}
              className="lesson-tab"
              title={`Lesson ${l.num}: ${l.title}`}
            >
              <span className="lesson-tab-num">{String(l.num).padStart(2, "0")}</span>
              <span className="lesson-tab-name">{l.tab}</span>
            </a>
          ))}
        </nav>

        <div className="notebook gpt2-notebook" ref={navRef}>
          <nav aria-label={`Lesson ${lesson.num} chapters`} className="index-rail">
            <ol>
              {lesson.chapters.map((c) => (
                <li key={c.num}>
                  <button
                    type="button"
                    aria-current={c.num === chapter.num ? "step" : undefined}
                    onClick={() => go(lesson.num, c.num)}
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

            <nav aria-label="Course contents" className="compact-index">
              <button
                ref={chapterTabRef}
                type="button"
                className="chapter-tab"
                aria-expanded={drawerOpen}
                aria-controls={drawerOpen ? "gpt2-drawer" : undefined}
                aria-label={`Contents — current chapter: ${chapter.num} ${chapter.tab}`}
                title="Open contents"
                onClick={() => setDrawerOpen((v) => !v)}
              >
                <span className="font-title text-xl leading-none">{chapter.num}</span>
                <span>{chapter.tab}</span>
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
                <div id="gpt2-drawer" className="index-drawer gpt2-drawer">
                  <RoughFrame seed="gpt2-index" roughness={1.4} />
                  <div className="relative">
                    <p className="px-2 pb-1.5 font-hand text-lg leading-none text-pencil">Lessons</p>
                    <div className="gpt2-drawer-lessons">
                      {GPT2_LESSONS.map((l) => (
                        <button
                          key={l.num}
                          type="button"
                          aria-current={l.num === lesson.num ? "page" : undefined}
                          onClick={() => go(l.num, 0)}
                          className="gpt2-drawer-lesson"
                        >
                          <span className="font-title text-xl leading-none">{String(l.num).padStart(2, "0")}</span>
                          <span>{l.tab}</span>
                        </button>
                      ))}
                    </div>

                    <p className="mt-3 px-2 pb-1.5 font-hand text-lg leading-none text-pencil">
                      Lesson {lesson.num} · {lesson.title}
                    </p>
                    <ol>
                      {lesson.chapters.map((c) => (
                        <li key={c.num} className="border-b border-dashed border-pencil/25 last:border-b-0">
                          <button
                            type="button"
                            aria-current={c.num === chapter.num ? "step" : undefined}
                            onClick={() => go(lesson.num, c.num)}
                            className={`grid w-full grid-cols-[1.1rem_minmax(0,1fr)] items-baseline gap-x-2 rounded-[4px] px-2 py-2 text-left transition-colors duration-150 ${
                              c.num === chapter.num ? "bg-highlight/80" : "hover:bg-paper"
                            }`}
                          >
                            <span className="font-title text-2xl leading-none text-pencil">{c.num}</span>
                            <span className={`font-hand text-xl leading-tight ${c.num === chapter.num ? "font-bold" : ""}`}>
                              {c.tab}
                            </span>
                            <span className="col-start-2 font-body text-sm leading-snug text-pencil">{c.title}</span>
                          </button>
                        </li>
                      ))}
                    </ol>
                  </div>
                </div>
              )}
            </nav>

            <header className="gpt2-header">
              <a href="#home" className="shelf-crumb" aria-label="Back to the library">
                <BookMark className="h-7 w-8" />
                <span>The library</span>
              </a>
              <p className="gpt2-runhead">
                {GPT2_COURSE.series} · {GPT2_COURSE.title}
              </p>
              <button
                ref={lessonPillRef}
                type="button"
                className="gpt2-lesson-pill"
                aria-expanded={drawerOpen}
                aria-controls={drawerOpen ? "gpt2-drawer" : undefined}
                aria-label={`Change lesson — currently lesson ${lesson.num} of ${LESSON_COUNT}: ${lesson.title}`}
                onClick={() => setDrawerOpen((v) => !v)}
              >
                <span>
                  Lesson {lesson.num}/{LESSON_COUNT}
                  <span className="gpt2-lesson-pill-tab hidden min-[380px]:inline"> · {lesson.tab}</span>
                </span>
                <svg aria-hidden="true" focusable="false" viewBox="0 0 12 8" className={`h-2 w-3 transition-transform duration-200 ${drawerOpen ? "rotate-180" : ""}`}>
                  <path d="M1 1.5 6 6.5l5-5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </button>
            </header>

            <main key={`${lesson.num}-${chapter.num}`} className="chapter page-enter">
              <h1
                ref={headingRef}
                tabIndex={-1}
                className="mt-1 font-title text-5xl leading-[1.05] outline-none sm:text-6xl"
              >
                {chapter.title}
              </h1>
              <p className="mt-3 max-w-prose text-lg text-pencil">{chapter.intro}</p>
              <div className="mt-8">
                <View />
              </div>
            </main>

            <footer className="page-turn">
              <button type="button" className="doodle-btn" onClick={prev} disabled={isFirst}>
                ← Back
              </button>

              <div aria-hidden="true" className="gpt2-progress">
                {GPT2_LESSONS.map((l) => (
                  <span key={l.num} className="gpt2-progress-lesson">
                    {l.chapters.map((c) => {
                      const done = l.num < lesson.num || (l.num === lesson.num && c.num < chapter.num);
                      const active = l.num === lesson.num && c.num === chapter.num;
                      return (
                        <span
                          key={c.num}
                          className={`gpt2-tick${active ? " is-active" : done ? " is-done" : ""}`}
                        />
                      );
                    })}
                  </span>
                ))}
              </div>

              {isLast ? (
                <a href="#home" className="doodle-btn turn-next">
                  Back to the library →
                </a>
              ) : nextChapter ? (
                <button type="button" className="doodle-btn turn-next" onClick={next}>
                  Next: {nextChapter.tab} →
                </button>
              ) : (
                <button
                  type="button"
                  className="doodle-btn turn-next"
                  onClick={next}
                  aria-label={`Next lesson: ${nextLesson?.title ?? ""}`}
                >
                  Next: {nextLesson?.tab} →
                </button>
              )}
            </footer>
          </div>
        </div>
      </div>
    </div>
  );
}
