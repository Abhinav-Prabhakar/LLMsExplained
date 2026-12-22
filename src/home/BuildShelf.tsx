import type { CSSProperties } from "react";
import { BUILD_COURSES, BUILD_SERIES, type BuildCourse } from "../content/buildCourses";
import { BuildMark, Vignette } from "./Vignettes";

/**
 * The "Building LLM" boxed set: six cloth-bound workshop volumes standing on
 * one wooden bench shelf, each with its own cloth, cover mark and vignette,
 * followed by a ruled lesson index and start CTA. Takes no props so Home can
 * drop it in as `<BuildShelf />`, with the fold-out comparison poster below.
 */

function clothVars(course: BuildCourse): CSSProperties {
  return {
    "--cloth": course.cloth,
    "--cloth-dark": course.clothDark,
    "--ribbon": course.ribbon,
  } as CSSProperties;
}

/** Keeps hyphenated model names like "GPT-2" from splitting across lines. */
function TitleWords({ text }: { text: string }) {
  const words = text.split(" ");
  return (
    <>
      {words.map((word, i) => (
        <span key={`${word}-${i}`}>
          {i > 0 ? " " : null}
          {word.includes("-") ? <span className="build-nowrap">{word}</span> : word}
        </span>
      ))}
    </>
  );
}

function MetaFacts({ meta }: { meta: string }) {
  const facts = meta.split(" · ");
  return (
    <>
      {facts.map((fact, i) => (
        <span key={fact}>
          {i > 0 ? <span aria-hidden="true">{" · "}</span> : null}
          <span className="build-meta-fact">{fact}</span>
        </span>
      ))}
    </>
  );
}

function BuildCover({ course }: { course: BuildCourse }) {
  return (
    <div className="book-cover build-cover" data-course={course.id}>
      <span aria-hidden="true" className="book-spine" />
      <span aria-hidden="true" className="build-cover-motif" />
      <span aria-hidden="true" className="build-corner build-corner-tl" />
      <span aria-hidden="true" className="build-corner build-corner-tr" />
      <span aria-hidden="true" className="build-corner build-corner-bl" />
      <span aria-hidden="true" className="build-corner build-corner-br" />

      <p className="build-cover-band">
        <span className="build-cover-series">Building LLM</span>
        <span className="build-cover-id">
          <BuildMark kind={course.vignette} />
          <span className="build-cover-no">No. {course.no}</span>
        </span>
      </p>

      <div className="book-plate build-plate" aria-hidden="true">
        <Vignette kind={course.vignette} />
      </div>

      <p className="book-title build-cover-title">
        <span className="build-cover-lead">{course.cover.lead}</span>
        <span className="build-cover-model">{course.cover.model}</span>
        {course.cover.tail ? <span className="build-cover-tail">{course.cover.tail}</span> : null}
      </p>

      <span aria-hidden="true" className="book-rule build-cover-rule" />
      <span className="build-cover-foot">Python + NumPy</span>
    </div>
  );
}

/** Crossed ruler and pencil: the series crest beside the section title. */
function BenchMark() {
  return (
    <svg className="build-head-mark" viewBox="0 0 104 56" aria-hidden="true" focusable="false">
      <g transform="translate(52 28) rotate(-24)">
        <rect x="-42" y="-5" width="84" height="10" rx="2" fill="#F2DC9B" stroke="#23201C" strokeWidth="1.9" />
        <path
          d="M-34-5v5M-26-5v3.4M-18-5v5M-10-5v3.4M-2-5v5M6-5v3.4M14-5v5M22-5v3.4M30-5v5M38-5v3.4"
          stroke="#23201C"
          strokeWidth="1.3"
          strokeLinecap="round"
        />
      </g>
      <g transform="translate(52 28) rotate(24)">
        <path d="M-26 0-8 5.5H4V-5.5H-8Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.9" strokeLinejoin="round" />
        <path d="M-26 0-19 2.2v-4.4Z" fill="#23201C" />
        <rect x="4" y="-5.5" width="30" height="11" fill="#F6D64A" stroke="#23201C" strokeWidth="1.9" />
        <rect x="34" y="-5.5" width="6" height="11" fill="#BEB6AA" stroke="#23201C" strokeWidth="1.6" />
        <rect x="40" y="-5.5" width="7" height="11" rx="2.5" fill="#E9A9A0" stroke="#23201C" strokeWidth="1.9" />
      </g>
    </svg>
  );
}

function stampClass(course: BuildCourse): string {
  if (course.status === "live") return "status-stamp build-stamp-live";
  const tone = course.stamp === "up next" ? "status-stamp-next" : "status-stamp-soon";
  return `status-stamp build-stamp-upcoming ${tone}`;
}

function CourseVolume({ course, first }: { course: BuildCourse; first: boolean }) {
  const titleId = `build-${course.id}-title`;
  const isLive = course.status === "live";

  const cover = (
    <>
      <span aria-hidden="true" className="build-book-pages" />
      <BuildCover course={course} />
      {isLive ? (
        <span aria-hidden="true" className="build-ribbon-wrap">
          <span className="build-ribbon" />
        </span>
      ) : null}
    </>
  );

  return (
    <li className="build-course" data-course={course.id} data-status={course.status} style={clothVars(course)}>
      <div className="build-stage">
        {isLive ? (
          <a href={course.href} className="build-book" aria-label={`Open Course ${course.no}: ${course.title}`}>
            {cover}
          </a>
        ) : (
          <div className="build-book build-book-upcoming">{cover}</div>
        )}
        <div aria-hidden="true" className="build-plank">
          {first ? <span className="build-plank-label">boxed set</span> : null}
        </div>
      </div>

      <div className="build-note">
        <div className="build-kicker">
          <span className="build-volume">
            <span aria-hidden="true" className="build-seal">
              <BuildMark kind={course.vignette} />
            </span>
            <span className="build-volume-no">No. {course.no}</span>
          </span>
          <span className={stampClass(course)}>{course.stamp}</span>
        </div>

        <h3 id={titleId} className="build-course-title">
          <TitleWords text={course.title} />
        </h3>
        <p className="build-course-blurb">{course.blurb}</p>
        <p className="build-course-meta">
          <MetaFacts meta={course.meta} />
        </p>

        <div className="build-actions">
          {isLive ? (
            <a href={course.href} className="shelf-cta build-cta">
              Start {course.cover.model}
              <svg aria-hidden="true" focusable="false" viewBox="0 0 26 16" className="shelf-cta-arrow">
                <path
                  d="M2 8h20M16 2.5 22 8l-6 5.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </a>
          ) : (
            <span className="build-cta-soon">In the bindery</span>
          )}
        </div>

        {isLive ? (
          <nav className="build-index" aria-label={`${course.cover.model} lessons`}>
            <p className="build-index-label">
              <span>Inside the build</span>
              <span>start anywhere</span>
            </p>
            <ol className="build-index-list">
              {course.lessons.map((lesson) => (
                <li key={lesson.num}>
                  <a
                    href={`#${course.id}/${lesson.num}/0`}
                    className="build-lesson"
                    aria-label={`Lesson ${lesson.num}: ${lesson.tab} — ${lesson.title}`}
                    title={`Lesson ${lesson.num}: ${lesson.title}`}
                  >
                    <span className="build-lesson-num">{String(lesson.num).padStart(2, "0")}</span>
                    <span className="build-lesson-tab">{lesson.tab}</span>
                    <span aria-hidden="true" className="build-lesson-leader" />
                    <svg aria-hidden="true" focusable="false" viewBox="0 0 20 12" className="build-lesson-arrow">
                      <path
                        d="M1 6h16M12.5 1.5 17 6l-4.5 4.5"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.9"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </a>
                </li>
              ))}
            </ol>
          </nav>
        ) : (
          <p className="build-index-soon">Lesson index arrives with the first printing.</p>
        )}
      </div>
    </li>
  );
}

export function BuildShelf() {
  return (
    <section id="build" aria-labelledby="build-title" className="home-section build-section">
      <div className="section-head build-head">
        <h2 id="build-title" className="section-title">
          {BUILD_SERIES.title}
        </h2>
        <p className="section-note">{BUILD_SERIES.tagline}</p>
        <BenchMark />
      </div>

      <ol className="build-grid" aria-label="Building LLM courses">
        {BUILD_COURSES.map((course, index) => (
          <CourseVolume key={course.id} course={course} first={index === 0} />
        ))}
      </ol>
    </section>
  );
}
