import { useEffect, useRef, useState, type CSSProperties } from "react";
import { CHAPTERS } from "../content/chapters";

/**
 * The closing moment: a library-card pocket on the back cover. When the section
 * comes into view, the card slides out, eight chapter boxes tick themselves off
 * in blue ink, and a red "start" stamp lands. Under reduced motion the card is
 * simply handed to you already stamped.
 */
export function Checkout({ reduced }: { reduced: boolean }) {
  const ref = useRef<HTMLElement>(null);
  const [dealt, setDealt] = useState(reduced);

  useEffect(() => {
    if (reduced) {
      setDealt(true);
      return;
    }
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      setDealt(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setDealt(true);
          io.disconnect();
        }
      },
      { threshold: 0.35 }
    );
    io.observe(el);
    return () => io.disconnect();
  }, [reduced]);

  return (
    <section
      id="start"
      ref={ref}
      aria-labelledby="start-title"
      className={`home-section checkout-section${dealt ? " is-dealt" : ""}`}
    >
      <div className="checkout-head">
        <h2 id="start-title" className="section-title checkout-title">
          Start with one sentence.
        </h2>
        <p className="section-note checkout-note">Pull out a card and open Book 01.</p>
      </div>

      <a href="#attention/0" className="pocket" aria-label="Open Book 01: How Attention Works">
        <div className="pocket-window">
        <div className="pocket-card" aria-hidden="true">
          <div className="pocket-card-head">
            <span>Field Notes · Lending Library</span>
            <span>No. 01</span>
          </div>
          <p className="pocket-card-title">How Attention Works</p>
          <ol className="pocket-checks">
            {CHAPTERS.map((c, i) => (
              <li key={c.num} style={{ "--d": `${300 + i * 60}ms` } as CSSProperties}>
                <span className="pocket-box">
                  <svg viewBox="0 0 16 16" focusable="false">
                    <path
                      d="m3 8.6 3.2 3.2L13 4.6"
                      fill="none"
                      stroke="#2F5D8C"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </span>
                <span className="pocket-check-num">{c.num}</span>
              </li>
            ))}
          </ol>
          <div className="pocket-card-foot">
            <span className="pocket-free">free · eight short chapters</span>
            <span className="pocket-stamp">start</span>
          </div>
        </div>
        </div>

        <div className="pocket-front" aria-hidden="true">
          <svg viewBox="0 0 460 172" preserveAspectRatio="none" focusable="false">
            <path
              d="M4 18 230 50 456 18v140a10 10 0 0 1-10 10H14a10 10 0 0 1-10-10Z"
              fill="#E3C58E"
              stroke="#23201C"
              strokeWidth="2.4"
              vectorEffect="non-scaling-stroke"
              strokeLinejoin="round"
            />
            <path
              d="M22 40 230 66 438 40"
              fill="none"
              stroke="#8C6A3A"
              strokeWidth="1.6"
              strokeDasharray="6 5"
              opacity=".7"
              vectorEffect="non-scaling-stroke"
            />
            <path
              d="M26 156h408"
              fill="none"
              stroke="#8C6A3A"
              strokeWidth="1.5"
              strokeDasharray="6 5"
              opacity=".55"
              vectorEffect="non-scaling-stroke"
            />
            <path
              d="M40 22 230 48 420 22"
              fill="none"
              stroke="#FBF7EE"
              strokeWidth="5"
              opacity=".35"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <span className="pocket-tag">Field Notes</span>
        </div>
      </a>
    </section>
  );
}
