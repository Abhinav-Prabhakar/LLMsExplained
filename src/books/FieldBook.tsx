import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import { RoughFrame } from "../components/Doodle";
import { ReadTick } from "../components/ProgressMarks";
import { SearchButton } from "../components/SearchOverlay";
import { FIELD_BOOKS, getFieldBook, getFieldChapter } from "../content/fieldnotes";
import { BookMark } from "../home/BookMark";
import { bookHash, BOOK_CHAPTERS, type BookId } from "../lib/route";
import { hasVisited, useProgress } from "../lib/progress";
import { getFieldView } from "./registry";

/**
 * The shell for Field Notes Books 02–07. Same notebook-on-a-desk as Book 01:
 * eight chapter tabs on the right edge (a compact contents drawer on smaller
 * screens), the library breadcrumb, and a footer that can carry on into the
 * next book on the shelf.
 */
export function FieldBook({ book: bookId, chapter: chapterNum }: { book: BookId; chapter: number }) {
  const book = getFieldBook(bookId);
  const chapter = getFieldChapter(bookId, chapterNum);
  const View = getFieldView(book.id, chapter.num);
  const progress = useProgress();
  const isRead = (num: number) => hasVisited(progress, bookHash(book.id, num));

  const [drawerOpen, setDrawerOpen] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const tabRef = useRef<HTMLButtonElement>(null);
  const compactNavRef = useRef<HTMLElement>(null);
  const lastKey = useRef(`${book.id}-${chapter.num}`);

  const bookIndex = FIELD_BOOKS.findIndex((b) => b.id === book.id);
  const nextBook = FIELD_BOOKS[bookIndex + 1];
  const nextChapter = book.chapters.find((c) => c.num === chapter.num + 1);

  const go = useCallback((c: number) => {
    setDrawerOpen(false);
    const clamped = Math.max(0, Math.min(BOOK_CHAPTERS - 1, c));
    const hash = bookHash(book.id, clamped);
    if (window.location.hash === hash) {
      // Same hash: nothing to do; the route is already here.
      return;
    }
    window.location.hash = hash;
  }, [book.id]);

  // Route change: focus the new title, return to the top, close the drawer.
  useEffect(() => {
    const key = `${book.id}-${chapter.num}`;
    if (lastKey.current === key) return;
    lastKey.current = key;
    setDrawerOpen(false);
    headingRef.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }, [book.id, chapter.num]);

  // Escape or a tap outside closes the compact contents drawer.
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
    const nav = compactNavRef.current;
    nav?.addEventListener("focusout", onFocusOut);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointerDown);
      nav?.removeEventListener("focusout", onFocusOut);
    };
  }, [drawerOpen]);

  const bookVars = { "--book-cloth": book.cloth, "--book-cloth-dark": book.clothDark } as CSSProperties;

  return (
    <div className="notebook-stage fieldbook-stage" style={bookVars}>
      <div className="notebook fieldbook-notebook">
        <nav aria-label={`Book ${book.book} chapters`} className="index-rail">
          <ol>
            {book.chapters.map((c) => {
              const read = isRead(c.num);
              return (
                <li key={c.num}>
                  <button
                    type="button"
                    aria-current={c.num === chapter.num ? "step" : undefined}
                    onClick={() => go(c.num)}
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

          <nav ref={compactNavRef} aria-label={`Book ${book.book} chapters`} className="compact-index">
            <button
              ref={tabRef}
              type="button"
              className="chapter-tab"
              aria-expanded={drawerOpen}
              aria-controls={drawerOpen ? "fieldbook-drawer" : undefined}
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
              <div id="fieldbook-drawer" className="index-drawer fieldbook-drawer" style={bookVars}>
                <RoughFrame seed={`fieldbook-index-${book.id}`} roughness={1.4} />
                <div className="relative">
                  <p className="fieldbook-drawer-head">
                    <span className="fieldbook-cloth-dot" aria-hidden="true" />
                    Book {book.book} · {book.title}
                  </p>
                  <p className="fieldbook-drawer-promise">{book.promise}</p>
                  <ol className="mt-1">
                    {book.chapters.map((c) => {
                      const read = isRead(c.num);
                      return (
                        <li key={c.num} className="border-b border-dashed border-pencil/25 last:border-b-0">
                          <button
                            type="button"
                            aria-current={c.num === chapter.num ? "step" : undefined}
                            onClick={() => go(c.num)}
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

          <header className="fieldbook-header">
            <a href="#home" className="shelf-crumb" aria-label="Back to the library">
              <BookMark className="h-7 w-8" />
              <span>The shelf</span>
            </a>
            <div className="fieldbook-header-right">
              <p className="fieldbook-runhead">
                <span className="fieldbook-cloth-dot" aria-hidden="true" />
                Book {book.book} · {book.title}
              </p>
              <SearchButton />
            </div>
          </header>

          <main key={`${book.id}-${chapter.num}`} className="chapter page-enter">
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
            <button
              type="button"
              className="doodle-btn"
              onClick={() => go(chapter.num - 1)}
              disabled={chapter.num === 0}
            >
              ← Back
            </button>

            <div aria-hidden="true" className="fieldbook-progress">
              {book.chapters.map((c) => {
                const done = isRead(c.num);
                const active = c.num === chapter.num;
                return (
                  <span
                    key={c.num}
                    className={`fieldbook-tick${active ? " is-active" : done ? " is-done" : ""}`}
                  />
                );
              })}
            </div>

            {nextChapter ? (
              <button type="button" className="doodle-btn turn-next" onClick={() => go(nextChapter.num)}>
                Next: {nextChapter.tab} →
              </button>
            ) : nextBook ? (
              <a href={bookHash(nextBook.id, 0)} className="doodle-btn turn-next">
                Next: Book {nextBook.book} →
              </a>
            ) : (
              <a href="#home" className="doodle-btn turn-next">
                Back to the shelf →
              </a>
            )}
          </footer>
        </div>
      </div>
    </div>
  );
}
