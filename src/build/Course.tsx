import { useCallback, useEffect, useRef, useState, type ComponentType } from "react";
import { BookMark } from "../home/BookMark";
import { RoughFrame } from "../components/Doodle";
import { ReadTick } from "../components/ProgressMarks";
import { SearchButton } from "../components/SearchOverlay";
import { SeriesBridge } from "../components/SeriesBridge";
import { hasVisited, useProgress } from "../lib/progress";

export interface BuildChapterMeta {
  /** 0-based within the lesson, matching the edge tabs and the route. */
  num: number;
  tab: string;
  title: string;
  intro: string;
}

export interface BuildLessonMeta {
  /** 1-based, matching the route. */
  num: number;
  tab: string;
  title: string;
  promise: string;
  chapters: BuildChapterMeta[];
}

export interface BuildCourseMeta {
  id: string;
  series: string;
  seriesNo: string;
  title: string;
  shortTitle: string;
  blurb: string;
}

export interface BuildCourseSource {
  meta: BuildCourseMeta;
  lessons: BuildLessonMeta[];
  hash: (lesson: number, chapter: number) => string;
  getView: (lesson: number, chapter: number) => ComponentType;
}

/**
 * Generic Building LLM course shell. Same notebook-on-a-desk as Field Notes
 * and the GPT-2 build, with two layers of navigation: six lesson dividers
 * across the top edge, and four chapter tabs on the right edge of the active
 * lesson. On compact widths the chapter tab and lesson pill open one Contents
 * drawer holding both. Drawer ids and labels are scoped to the course so the
 * six courses can coexist in one app.
 */
export function BuildCourse({
  course,
  lesson: lessonNum,
  chapter: chapterNum,
}: {
  course: BuildCourseSource;
  lesson: number;
  chapter: number;
}) {
  const { meta, lessons, hash, getView } = course;
  const lessonCount = lessons.length;
  const chapterCount = lessonCount > 0 ? lessons[0].chapters.length : 0;
  const progress = useProgress();

  const lesson = lessons.find((l) => l.num === lessonNum) ?? lessons[0];
  const chapter = lesson.chapters.find((c) => c.num === chapterNum) ?? lesson.chapters[0];
  const View = getView(lesson.num, chapter.num);
  const drawerId = `${meta.id}-drawer`;
  const isRead = (l: number, c: number) => hasVisited(progress, hash(l, c));
  const lessonDone = (entry: BuildLessonMeta) =>
    entry.chapters.length > 0 && entry.chapters.every((c) => isRead(entry.num, c.num));
  const lessonReadCount = (entry: BuildLessonMeta) =>
    entry.chapters.filter((c) => isRead(entry.num, c.num)).length;

  const [drawerOpen, setDrawerOpen] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const chapterTabRef = useRef<HTMLButtonElement>(null);
  const lessonPillRef = useRef<HTMLButtonElement>(null);
  const navRef = useRef<HTMLDivElement>(null);
  const lastKey = useRef(`${meta.id}-${lesson.num}-${chapter.num}`);

  const isFirst = lesson.num === 1 && chapter.num === 0;
  const isLast = lesson.num === lessonCount && chapter.num === chapterCount - 1;
  const nextLesson = lessons.find((l) => l.num === lesson.num + 1);
  const nextChapter = lesson.chapters.find((c) => c.num === chapter.num + 1);

  const go = useCallback(
    (l: number, c: number) => {
      setDrawerOpen(false);
      window.location.hash = hash(l, c);
    },
    [hash]
  );

  // Route change: focus the new title, return to the top, and close the drawer.
  useEffect(() => {
    const key = `${meta.id}-${lesson.num}-${chapter.num}`;
    if (lastKey.current === key) return;
    lastKey.current = key;
    setDrawerOpen(false);
    headingRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }, [meta.id, lesson.num, chapter.num]);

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
      const inDrawer = document.getElementById(drawerId)?.contains(target);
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
  }, [drawerOpen, drawerId]);

  const prev = () => {
    if (chapter.num > 0) go(lesson.num, chapter.num - 1);
    else if (lesson.num > 1) go(lesson.num - 1, chapterCount - 1);
  };

  const next = () => {
    if (chapter.num < chapterCount - 1) go(lesson.num, chapter.num + 1);
    else if (nextLesson) go(nextLesson.num, 0);
  };

  return (
    <div className="notebook-stage gpt2-stage" data-course={meta.id}>
      <div className="gpt2-wrap">
        <nav aria-label="Lessons" className="lesson-tabs">
          {lessons.map((l) => {
            const done = lessonDone(l);
            return (
              <a
                key={l.num}
                href={hash(l.num, 0)}
                aria-current={l.num === lesson.num ? "page" : undefined}
                className="lesson-tab"
                title={`Lesson ${l.num}: ${l.title}${done ? " (all chapters opened)" : ""}`}
              >
                <span className="lesson-tab-num">{String(l.num).padStart(2, "0")}</span>
                <span className="lesson-tab-name">{l.tab}</span>
                {done ? <ReadTick className="lesson-tab-tick" /> : null}
                {done ? <span className="visually-hidden"> (all chapters opened)</span> : null}
              </a>
            );
          })}
        </nav>

        <div className="notebook gpt2-notebook" ref={navRef}>
          <nav aria-label={`Lesson ${lesson.num} chapters`} className="index-rail">
            <ol>
              {lesson.chapters.map((c) => {
                const read = isRead(lesson.num, c.num);
                return (
                  <li key={c.num}>
                    <button
                      type="button"
                      aria-current={c.num === chapter.num ? "step" : undefined}
                      onClick={() => go(lesson.num, c.num)}
                      className="index-tab"
                    >
                      <span className="w-4 shrink-0 font-title text-xl leading-none opacity-65">{c.num}</span>
                      <span>{c.tab}</span>
                      {read ? <ReadTick className="index-tab-tick" /> : null}
                      {read ? <span className="visually-hidden"> (read)</span> : null}
                    </button>
                  </li>
                );
              })}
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
                aria-controls={drawerOpen ? drawerId : undefined}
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
                <div id={drawerId} className="index-drawer gpt2-drawer">
                  <RoughFrame seed={`${meta.id}-index`} roughness={1.4} />
                  <div className="relative">
                    <p className="px-2 pb-1.5 font-hand text-lg leading-none text-pencil">Lessons</p>
                    <div className="gpt2-drawer-lessons">
                      {lessons.map((l) => {
                        const done = lessonDone(l);
                        const readCount = lessonReadCount(l);
                        return (
                          <button
                            key={l.num}
                            type="button"
                            aria-current={l.num === lesson.num ? "page" : undefined}
                            onClick={() => go(l.num, 0)}
                            className="gpt2-drawer-lesson"
                            title={`Lesson ${l.num}: ${l.title} — ${readCount} of ${l.chapters.length} chapters opened`}
                          >
                            <span className="font-title text-xl leading-none">{String(l.num).padStart(2, "0")}</span>
                            <span>{l.tab}</span>
                            {done ? <ReadTick /> : <span className="read-count">{readCount}/{l.chapters.length}</span>}
                            {done ? <span className="visually-hidden"> (all chapters opened)</span> : null}
                          </button>
                        );
                      })}
                    </div>

                    <p className="mt-3 px-2 pb-1.5 font-hand text-lg leading-none text-pencil">
                      Lesson {lesson.num} · {lesson.title}
                    </p>
                    <ol>
                      {lesson.chapters.map((c) => {
                        const read = isRead(lesson.num, c.num);
                        return (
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
                              <span className={`drawer-tab-line font-hand text-xl leading-tight ${c.num === chapter.num ? "font-bold" : ""}`}>
                                <span>{c.tab}</span>
                                {read ? <ReadTick /> : null}
                                {read ? <span className="visually-hidden"> (read)</span> : null}
                              </span>
                              <span className="col-start-2 font-body text-sm leading-snug text-pencil">{c.title}</span>
                            </button>
                          </li>
                        );
                      })}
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
              <div className="gpt2-header-right">
                <p className="gpt2-runhead">
                  {meta.series} · {meta.title}
                </p>
                <SearchButton />
                <button
                  ref={lessonPillRef}
                  type="button"
                  className="gpt2-lesson-pill"
                  aria-expanded={drawerOpen}
                  aria-controls={drawerOpen ? drawerId : undefined}
                  aria-label={`Change lesson — currently lesson ${lesson.num} of ${lessonCount}: ${lesson.title}`}
                  onClick={() => setDrawerOpen((v) => !v)}
                >
                  <span>
                    Lesson {lesson.num}/{lessonCount}
                    <span className="gpt2-lesson-pill-tab hidden min-[380px]:inline"> · {lesson.tab}</span>
                  </span>
                  <svg aria-hidden="true" focusable="false" viewBox="0 0 12 8" className={`h-2 w-3 transition-transform duration-200 ${drawerOpen ? "rotate-180" : ""}`}>
                    <path d="M1 1.5 6 6.5l5-5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </button>
              </div>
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
              {lesson.num === 1 && chapter.num === 0 ? <SeriesBridge course={meta.id} /> : null}
              <div className="mt-8">
                <View />
              </div>
            </main>

            <footer className="page-turn">
              <button type="button" className="doodle-btn" onClick={prev} disabled={isFirst}>
                ← Back
              </button>

              <div aria-hidden="true" className="gpt2-progress">
                {lessons.map((l) => (
                  <span key={l.num} className="gpt2-progress-lesson">
                    {l.chapters.map((c) => {
                      const read = isRead(l.num, c.num);
                      const active = l.num === lesson.num && c.num === chapter.num;
                      return (
                        <span
                          key={c.num}
                          className={`gpt2-tick${active ? " is-active" : read ? " is-done" : ""}`}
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
