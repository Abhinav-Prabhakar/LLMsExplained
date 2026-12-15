import type { CSSProperties } from "react";
import { COURSES, type Course } from "../content/courses";
import { Vignette } from "./Vignettes";

function Cover({ course }: { course: Course }) {
  return (
    <div className="book-cover">
      <span aria-hidden="true" className="book-spine" />
      <span aria-hidden="true" className="book-num">
        {course.book}
      </span>
      <div className="book-plate" aria-hidden="true">
        <Vignette kind={course.vignette} />
      </div>
      <p className="book-title">{course.title}</p>
      <span aria-hidden="true" className="book-rule" />
    </div>
  );
}

function clothVars(course: Course): CSSProperties {
  return { "--cloth": course.cloth, "--cloth-dark": course.clothDark } as CSSProperties;
}

export function Shelf() {
  const [live, ...others] = COURSES;

  return (
    <section id="shelf" aria-labelledby="shelf-title" className="home-section shelf-section">
      <div className="section-head">
        <h2 id="shelf-title" className="section-title">
          The shelf
        </h2>
        <p className="section-note">Seven thin books, read in order. All seven are ready.</p>
      </div>

      <div className="shelf-feature">
        <a
          href={live.href ?? "#attention/0"}
          className="book-link book-link-live shelf-feature-book"
          style={clothVars(live)}
          aria-label={`Open Book 01: ${live.title}`}
        >
          <span aria-hidden="true" className="book-card" />
          <Cover course={live} />
          <span aria-hidden="true" className="book-ribbon" />
        </a>

        <div className="shelf-feature-info">
          <span className="status-stamp status-stamp-live" aria-hidden="true">
            read it
          </span>
          <h3 className="shelf-feature-title">{live.title}</h3>
          <p className="shelf-feature-blurb">{live.blurb}</p>
          <a href={live.href ?? "#attention/0"} className="shelf-cta">
            Read Book 01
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
      </div>
      <div aria-hidden="true" className="shelf-board shelf-board-feature" />

      <ul className="shelf-grid">
        {others.map((course) => (
          <li key={course.id} className="shelf-item">
            <a
              href={course.href ?? `#${course.id}/0`}
              className="book-link book-link-live"
              style={clothVars(course)}
              aria-label={`Open Book ${course.book}: ${course.title}`}
            >
              <span aria-hidden="true" className="book-card" />
              <Cover course={course} />
              <span aria-hidden="true" className="book-ribbon" />
            </a>
            <div aria-hidden="true" className="shelf-board shelf-board-cell" />
            <div className="shelf-caption">
              <p className="shelf-blurb">{course.blurb}</p>
              <span className="status-stamp status-stamp-live" aria-hidden="true">
                read it
              </span>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
