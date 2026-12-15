import { CHAPTERS } from "../content/chapters";
import { CHAPTER_TEASERS } from "../content/courses";
import { RoughFrame } from "../components/Doodle";
import { ChapterGlyph } from "./ChapterGlyph";

/** The contents page of Book 01: every chapter one click away. */
export function InsideBook() {
  return (
    <section id="inside" aria-labelledby="inside-title" className="home-section inside-section">
      <div className="section-head">
        <h2 id="inside-title" className="section-title">
          Inside Book 01
        </h2>
        <p className="section-note">Eight short chapters. Jump to any tab.</p>
      </div>

      <div className="toc-card">
        <RoughFrame seed="home-toc" roughness={1.25} />
        <span aria-hidden="true" className="toc-stamp">
          8 chapters
        </span>
        <ol className="toc-list">
          {CHAPTERS.map((c, i) => {
            const teaser = CHAPTER_TEASERS[i];
            return (
              <li key={c.num}>
                <a href={`#attention/${c.num}`} className="toc-row">
                  <span className="toc-num">{c.num}</span>
                  <span className="toc-icon" aria-hidden="true">
                    <ChapterGlyph icon={teaser.icon} />
                  </span>
                  <span className="toc-text">
                    <span className="toc-name">{c.tab}</span>
                    <span className="toc-line">{teaser.line}</span>
                  </span>
                  <svg aria-hidden="true" focusable="false" viewBox="0 0 24 14" className="toc-arrow">
                    <path
                      d="M1 7h20M15.5 1.5 21 7l-5.5 5.5"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </a>
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
