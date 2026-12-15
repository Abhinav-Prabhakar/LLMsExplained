import { CHAPTERS } from "../content/chapters";
import { AttentionPlayground } from "./AttentionPlayground";
import { DeskPencil } from "./BookMark";

export function HeroBook({
  paused,
  onSection,
}: {
  paused: boolean;
  onSection: (id: string) => void;
}) {
  return (
    <div className="hero-book-wrap">
      <div className="hero-book">
        <div className="hero-cover">
          <div className="hero-pages">
            <section className="hero-leaf hero-leaf-copy" aria-labelledby="home-title">
              <h1 id="home-title" tabIndex={-1} className="hero-title">
                <span className="hero-title-line">Build an LLM,</span>
                <span className="hero-title-line hero-title-hl">
                  <svg
                    aria-hidden="true"
                    focusable="false"
                    className="hero-hl-swipe"
                    viewBox="0 0 300 26"
                    preserveAspectRatio="none"
                  >
                    <path d="M3 16 C 52 5, 142 4, 297 11 L 294 25 C 198 18, 86 19, 4 24 Z" fill="#F6D64A" />
                  </svg>
                  <span className="hero-hl-text">from the ground up.</span>
                </span>
              </h1>

              <p className="hero-sub">
                Hand-drawn, interactive notebooks that take you from one sentence to a language model.
              </p>

              <div className="hero-cta-block">
                <span aria-hidden="true" className="hero-start">
                  <svg viewBox="0 0 48 36" focusable="false">
                    <path
                      d="M42 5C27 3 14 11 8 26"
                      fill="none"
                      stroke="#C8462F"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                    />
                    <path
                      d="m3 19 5.4 8 8.2-4.2"
                      fill="none"
                      stroke="#C8462F"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                  <span>start here</span>
                </span>

                <div className="hero-actions">
                  <a href="#attention/0" className="hero-cta">
                    Open Book 01
                    <svg aria-hidden="true" focusable="false" viewBox="0 0 26 16" className="hero-cta-arrow">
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
                  <button type="button" className="hero-secondary" onClick={() => onSection("shelf")}>
                    Browse the shelf
                    <svg aria-hidden="true" focusable="false" viewBox="0 0 16 22" className="hero-down">
                      <path
                        d="M8 2v16M2.5 13 8 18.5 13.5 13"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </button>
                </div>
              </div>
            </section>

            <section className="hero-leaf hero-leaf-demo" aria-label="Try a page: how attention works">
              <span aria-hidden="true" className="hero-dogear" />
              <p className="hero-demo-title">
                <span aria-hidden="true" className="hero-demo-dot" />
                Book 01 · How attention works
              </p>
              <AttentionPlayground paused={paused} />
            </section>
          </div>
          <div aria-hidden="true" className="hero-ribbon" />
        </div>

        <nav aria-label="Book 01 chapters" className="hero-tabs">
          {CHAPTERS.map((c) => (
            <a
              key={c.num}
              href={`#attention/${c.num}`}
              className="hero-tab"
              aria-label={`Chapter ${c.num}: ${c.tab}`}
              title={`${c.num} · ${c.tab}`}
            >
              <span className="hero-tab-num">{c.num}</span>
              <span className="hero-tab-name">{c.tab}</span>
            </a>
          ))}
        </nav>
      </div>

      <DeskPencil className="hero-pencil" />
    </div>
  );
}
