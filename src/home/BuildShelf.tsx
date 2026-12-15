import type { CSSProperties } from "react";
import {
  BUILD_LIVE,
  BUILD_LIVE_META,
  BUILD_SERIES,
  BUILD_UPCOMING,
  type BuildCourse,
} from "../content/buildCourses";
import { GPT2_LESSONS } from "../content/gpt2";
import { Vignette } from "./Vignettes";

/**
 * The "Building LLM" series: a workshop corner of the same notebook library.
 * One live build (GPT-2) with a cloth-bound cover, a ruled lesson index, and
 * three upcoming replicas sitting on a shared bench board. Rendered below the
 * Field Notes shelf; takes no props so Home can drop it in as `<BuildShelf />`.
 */

function clothVars(course: BuildCourse): CSSProperties {
  return { "--cloth": course.cloth, "--cloth-dark": course.clothDark } as CSSProperties;
}

function stampClass(course: BuildCourse): string {
  if (course.status === "live") return "status-stamp build-stamp-live";
  return `status-stamp ${course.stamp === "up next" ? "status-stamp-next" : "status-stamp-soon"}`;
}

/** Keeps hyphenated words like "Re-building" and "GPT-2" from splitting across lines. */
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

function BuildCover({ course, hero = false }: { course: BuildCourse; hero?: boolean }) {
  return (
    <div className={`book-cover build-cover${hero ? " build-cover-hero" : ""}`}>
      <span aria-hidden="true" className="book-spine" />
      <span aria-hidden="true" className="build-corner build-corner-tl" />
      <span aria-hidden="true" className="build-corner build-corner-tr" />
      <span aria-hidden="true" className="build-corner build-corner-bl" />
      <span aria-hidden="true" className="build-corner build-corner-br" />

      <p className="build-cover-band">
        <span className="build-cover-series">Building LLM</span>
        <span className="build-cover-no">No. {course.no}</span>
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
      {hero ? <span className="build-cover-foot">Python + NumPy</span> : null}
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

/** A stubby pencil resting on the bench board. */
function BenchPencil() {
  return (
    <svg className="build-tool-pencil" viewBox="0 0 120 26" aria-hidden="true" focusable="false">
      <g transform="rotate(-4 60 13)">
        <rect x="28" y="6" width="72" height="14" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="2" />
        <path d="M28 6 8 13l20 7V6Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="2" strokeLinejoin="round" />
        <path d="M16 10.6 8 13l8 2.4V10.6Z" fill="#23201C" />
        <rect x="100" y="6" width="7" height="14" fill="#BEB6AA" stroke="#23201C" strokeWidth="1.6" />
        <rect x="107" y="6" width="9" height="14" rx="3" fill="#E9A9A0" stroke="#23201C" strokeWidth="2" />
        <path d="M28 11h72M28 15h72" stroke="#23201C" strokeWidth="0.9" opacity=".28" />
      </g>
    </svg>
  );
}

export function BuildShelf() {
  const live = BUILD_LIVE;
  const liveHref = live.href ?? "#gpt2/1/0";

  return (
    <section id="build" aria-labelledby="build-title" className="home-section build-section">
      <div className="section-head build-head">
        <h2 id="build-title" className="section-title">
          {BUILD_SERIES.title}
        </h2>
        <p className="section-note">{BUILD_SERIES.tagline}</p>
        <BenchMark />
      </div>

      <div className="build-feature">
        <div className="build-feature-stage">
          <div className="build-plan" aria-hidden="true">
            <span className="build-plan-tape build-plan-tape-a" />
            <span className="build-plan-tape build-plan-tape-b" />
          </div>

          <a
            href={liveHref}
            className="book-link book-link-live build-feature-book"
            style={clothVars(live)}
            aria-label={`Open ${live.title}`}
          >
            <span aria-hidden="true" className="book-card" />
            <BuildCover course={live} hero />
            <span aria-hidden="true" className="build-ribbon-wrap">
              <span className="book-ribbon build-ribbon" />
            </span>
          </a>
          <div aria-hidden="true" className="shelf-board build-board-feature" />
          <BenchPencil />
        </div>

        <div className="build-feature-info">
          <div className="build-kicker">
            <span className={stampClass(live)}>{live.stamp}</span>
          </div>

          <h3 className="build-feature-title">
            <TitleWords text={live.title} />
          </h3>
          <p className="build-feature-blurb">{live.blurb}</p>
          <p className="build-feature-meta">{BUILD_LIVE_META}</p>

          <div className="build-actions">
            <a href={liveHref} className="shelf-cta build-cta">
              Open the course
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
          </div>

          <nav className="build-syllabus" aria-label="GPT-2 lessons">
            <p className="build-syllabus-label">
              <span>Inside the build</span>
              <span>start anywhere</span>
            </p>
            <ol className="build-syllabus-list">
              {GPT2_LESSONS.map((lesson) => (
                <li key={lesson.num}>
                  <a
                    href={`#gpt2/${lesson.num}/0`}
                    className="build-lesson"
                    aria-label={`Lesson ${lesson.num}: ${lesson.title}`}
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
        </div>
      </div>

      <div className="build-bench">
        <div className="build-bench-head">
          <h3 className="build-next-title">Next on the bench</h3>
          <p className="build-next-note">Three more replicas in the works.</p>
        </div>

        <ul className="build-grid">
          {BUILD_UPCOMING.map((course) => (
            <li key={course.id} className="build-item">
              <div className="build-stand">
                <div className="book-link book-link-upcoming build-upcoming-book" style={clothVars(course)}>
                  <span aria-hidden="true" className="book-card" />
                  <BuildCover course={course} />
                </div>
                <div aria-hidden="true" className="shelf-board build-board-cell" />
              </div>
              <div className="build-caption">
                <p className="build-blurb">{course.blurb}</p>
                <span className={stampClass(course)}>{course.stamp}</span>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
