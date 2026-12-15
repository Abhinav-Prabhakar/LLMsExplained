import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../kit/ui";
import { SEAT_STAMPS } from "./data";
import "./lesson.css";

type Token = "dog" | "bites" | "man";
type Tab = "bites" | "dog" | "man";

const TOKENS: Token[] = ["dog", "bites", "man"];
const SEATS = [0, 1, 2];
const BASE: Record<Token, number> = { dog: 1, bites: 2, man: 3 };
const TOKEN_ID: Record<Token, number> = { dog: 100, bites: 98, man: 109 };
const STAMPS = [10, 20, 30];
const STAMP_ROT = [-3, 2, -2];
const TABS: Tab[] = ["bites", "dog", "man"];

const NUDGE: Record<Exclude<Tab, "bites">, string> = {
  dog: "Dog moved from seat 0 to seat 2, so its stamp changed from +10 to +30.",
  man: "Man moved from seat 2 to seat 0, so its stamp changed from +30 to +10.",
};

const POS_CODE = `import numpy as np

wte = np.zeros((256, 64), dtype=np.float32)
wte[[100, 98, 109], 0] = [1.0, 2.0, 3.0]    # toy rows: dog, bites, man (dim 0)
wpe = np.zeros((64, 64), dtype=np.float32)
wpe[:3, 0] = [10.0, 20.0, 30.0]             # dim 0 of seat stamps 0, 1, 2

ids = np.array([[100, 98, 109]])            # dog bites man, (1, 3)
ids_swapped = np.array([[109, 98, 100]])    # man bites dog, (1, 3)
x = wte[ids] + wpe[:3]                      # (1, 3, 64)
x_swapped = wte[ids_swapped] + wpe[:3]

same_bag = np.array_equal(
    np.sort(wte[ids], axis=1), np.sort(wte[ids_swapped], axis=1))
print(x[0, :, 0], x_swapped[0, :, 0])
print(same_bag, np.array_equal(x, x_swapped))`;

const POS_OUT = `[11. 22. 33.] [13. 22. 31.]
True False`;

function Tick({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className={`l2-tick ${className}`.trim()}>
      <path d="M3.5 13.2 9.2 18.6 20.5 5.4" fill="none" stroke="#2f6b45" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M5.2 14.8 9.4 17.4" fill="none" stroke="#bfe3c6" strokeWidth="3.2" strokeLinecap="round" />
    </svg>
  );
}

function MiniStamp({ seat }: { seat: number }) {
  const vals = SEAT_STAMPS[seat];
  const maxAbs = Math.max(...vals.map((v) => Math.abs(v)), 1);
  return (
    <span className="l2-mini-stamp" aria-hidden="true">
      {vals.map((v, i) => (
        <span key={i} className="l2-mini-stamp-cell" style={{ opacity: 0.12 + (0.88 * Math.abs(v)) / maxAbs }} />
      ))}
    </span>
  );
}

export default function Ch2_1Position() {
  const [swapped, setSwapped] = useState(false);
  const [stamped, setStamped] = useState(true);
  const [picked, setPicked] = useState<Tab | null>(null);
  const [missed, setMissed] = useState(false);

  const order: Token[] = swapped ? ["man", "bites", "dog"] : ["dog", "bites", "man"];
  const sentence = order.join(" ");
  const seatOf: Record<Token, number> = swapped
    ? { man: 0, bites: 1, dog: 2 }
    : { dog: 0, bites: 1, man: 2 };
  const values = SEATS.map((seat) => (stamped ? BASE[order[seat]] + STAMPS[seat] : BASE[order[seat]]));

  const announcement = !stamped
    ? "Stamps off: same bag {1, 2, 3}. dog bites man reads 1, 2, 3; man bites dog reads 3, 2, 1."
    : swapped
      ? "Now man bites dog: man 3 + 10 = 13, bites 2 + 20 = 22, dog 1 + 30 = 31."
      : "Stamps on: dog 1 + 10 = 11, bites 2 + 20 = 22, man 3 + 30 = 33.";

  const swapLabel = swapped
    ? "Swap seats 0 and 2: move man to seat 2 and dog to seat 0"
    : "Swap seats 0 and 2: move dog to seat 2 and man to seat 0";

  const solved = picked === "bites";
  const pick = (tab: Tab) => {
    if (solved) return;
    setPicked(tab);
    if (tab !== "bites") setMissed(true);
  };

  return (
    <div className="l2-root l2-position">
      <div className="l2-prose">
        <h2 className="l2-subhead">Stamp every seat.</h2>
        <p>
          A row says what a token is, not where it sat. Tiny GPT-2 keeps a second table,{" "}
          <Py>wpe</Py>, with one 64-number stamp for each seat from 0 to 63. It adds{" "}
          <Py>wpe[seat]</Py> to whichever token sits there.
        </p>
      </div>

      <section className="l2-stage" aria-label="Position stamps rail">
        <div className="l2-top">
          <div className="l2-rail-col">
            <div className="l2-rail-tape">
              <span className="l2-tape-text">seats hold the stamps, not the cards</span>
              <svg aria-hidden="true" focusable="false" viewBox="0 0 24 22" className="l2-tape-arrow">
                <path d="M4 4 C 8 12, 12 15, 19 17" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
                <path d="M13 17.5 19 17 16.5 11.5" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>

            <div className="l2-rail">
              <div className="l2-rail-head">
                <span className="l2-rail-sentence">{sentence}</span>
                <span className="l2-rail-dim">dim 0 of 64 shown</span>
              </div>

              <div className="l2-track">
                <div className="l2-track-grid" aria-hidden="true">
                  {SEATS.map((seat) => (
                    <div key={seat} className="l2-pocket" />
                  ))}
                </div>
                <div className="l2-cards-layer">
                  {TOKENS.map((tok) => (
                    <div
                      key={tok}
                      className="l2-card-slot"
                      style={{ "--seat": seatOf[tok] } as CSSProperties}
                    >
                      <div className="l2-token-card">
                        <span className="l2-token-word">{tok}</span>
                        <span className="l2-token-id">{TOKEN_ID[tok]}</span>
                      </div>
                    </div>
                  ))}
                </div>
                <div className="l2-rail-line" aria-hidden="true" />
              </div>

              <div className="l2-stubs">
                {SEATS.map((seat) => (
                  <div key={seat} className={`l2-stub${stamped ? " is-stamped" : " is-bare"}`}>
                    <span className="l2-stub-seat">seat {seat}</span>
                    <div className={`l2-stamp-slot${stamped ? " is-on" : " is-off"}`}>
                      <div className="l2-stamp-live" aria-hidden={!stamped}>
                        <MiniStamp seat={seat} />
                        <span
                          className="l2-stamp-badge"
                          style={{ "--rot": `${STAMP_ROT[seat]}deg` } as CSSProperties}
                        >
                          <span className="l2-stamp-wpe">+ wpe[{seat}]</span>
                          <span className="l2-stamp-val">+{STAMPS[seat]}</span>
                        </span>
                      </div>
                      <span className="l2-stamp-ghost" aria-hidden={stamped}>
                        stamp
                      </span>
                    </div>
                  </div>
                ))}
              </div>

              <div className="l2-swap-indicator" aria-hidden="true">
                <svg viewBox="0 0 300 24" preserveAspectRatio="none" className="l2-swap-arrow">
                  <path d="M18 15 C 84 6, 216 6, 282 15" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                  <path d="M10 10 18 15 11 20" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                  <path d="M290 10 282 15 289 20" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span className="l2-swap-word">swap</span>
              </div>
            </div>

            <p className="l2-rail-note">Word labels are stand-ins; Tiny GPT-2 stamps bytes.</p>
            <MarginNote tone="pencil" className="l2-wpe-compact">
              wpe: 64 seat tickets × 64 numbers
            </MarginNote>
          </div>

          <aside className="l2-ticketbook" aria-label="wpe ticket book: 64 seat tickets × 64 numbers">
            <span className="l2-tb-title">wpe</span>
            <span className="l2-tb-sub">64 seat tickets × 64 numbers</span>
            <div className="l2-tb-tickets" aria-hidden="true">
              {[0, 1, 2].map((n) => (
                <span key={n} className={`l2-tb-ticket l2-tb-ticket-${n}`}>
                  {n}
                </span>
              ))}
            </div>
          </aside>
        </div>

        <div className="l2-controls">
          <button
            type="button"
            role="switch"
            aria-checked={stamped}
            className="l2-switch"
            onClick={() => setStamped((v) => !v)}
          >
            <span className="l2-switch-label">Position stamps</span>
            <span className="l2-switch-track" aria-hidden="true">
              <span className="l2-switch-thumb" />
            </span>
            <span className="l2-switch-state" aria-hidden="true">
              {stamped ? "on" : "off"}
            </span>
          </button>
          <button
            type="button"
            className="l2-btn l2-swap-btn"
            aria-label={swapLabel}
            onClick={() => setSwapped((v) => !v)}
          >
            Swap seats 0 &lt;-&gt; 2
          </button>
        </div>

        <div className="l2-output">
          <div className="l2-output-row">
            <div className="l2-out-left">
              <span className="l2-out-label">first number at each seat · dim 0 of 64</span>
              <div className="l2-chips-wrap">
                <div className="l2-chips" role="group" aria-label={`First number at each seat: ${values.join(", ")}`}>
                  {values.map((v, i) => (
                    <span key={i} className="l2-chip">
                      [{v}]
                    </span>
                  ))}
                </div>
                <div className="l2-brace-row" aria-hidden="true">
                  <svg viewBox="0 0 120 12" preserveAspectRatio="none" className="l2-brace">
                    <path d="M2 3 C 18 3, 24 9, 60 9 C 96 9, 102 3, 118 3" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
                  </svg>
                  <span className="l2-brace-label">dim 0 only</span>
                </div>
              </div>
            </div>
            <div className="l2-equation">
              <code className="l2-eq-code">x = wte[ids] + wpe[:3]</code>
              <ShapeTag tone="blue">(1, 3, 64)</ShapeTag>
            </div>
          </div>

          <div className="l2-verdict">
            {stamped ? (
              <div className="l2-verdict-on">
                <svg aria-hidden="true" focusable="false" viewBox="0 0 16 30" className="l2-red-bracket">
                  <path d="M12 2 C 5 2, 6 10, 6 15 C 6 20, 5 28, 12 28" fill="none" stroke="#c8462f" strokeWidth="2.2" strokeLinecap="round" />
                </svg>
                <MarginNote tone="red">seat stamps differ · rows change</MarginNote>
              </div>
            ) : (
              <div className="l2-bag">
                <svg aria-hidden="true" focusable="false" viewBox="0 0 136 62" className="l2-bag-svg">
                  <path
                    d="M30 20 L106 20 L114 54 C 115 58, 112 59, 108 59 L28 59 C 24 59, 21 58, 22 54 Z"
                    fill="rgba(47, 93, 140, 0.07)"
                    stroke="#2f5d8c"
                    strokeWidth="2"
                    strokeLinejoin="round"
                  />
                  <path d="M48 20 C 46 9, 58 6, 68 13 M88 20 C 90 9, 78 6, 68 13" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
                  <text x="40" y="46" className="l2-bag-num">1</text>
                  <text x="63" y="46" className="l2-bag-num">2</text>
                  <text x="86" y="46" className="l2-bag-num">3</text>
                  <path d="M6 51 C 42 56, 92 10, 130 15" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" strokeDasharray="5 4" />
                  <path d="M122 9 130 15 121 19" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span className="l2-bag-caption">same bag {"{1, 2, 3}"} · order changed</span>
              </div>
            )}
            <span className="l2-mini-stamp-label">illustrative numbers, real behavior</span>
          </div>
        </div>

        <div aria-live="polite" className="l2-sr-only">
          {announcement}
        </div>
      </section>

      <section className="l2-ticketcheck" aria-label="Check yourself: which token keeps its row?">
        <p className="l2-check-prompt">
          Stamps are on. After dog and man swap seats, which token keeps the exact same row?
        </p>
        <div className="l2-check-tabs" role="group" aria-label="Pick a token">
          {TABS.map((tab) => (
            <button
              key={tab}
              type="button"
              aria-pressed={picked === tab}
              aria-expanded={picked === tab}
              aria-controls="l2-pos-check-feedback"
              className={`l2-check-tab${picked === tab ? " is-picked" : ""}${solved && tab === "bites" ? " is-correct" : ""}`}
              onClick={() => pick(tab)}
            >
              <span className="l2-check-tab-label">{tab}</span>
              {solved && tab === "bites" && <Tick />}
            </button>
          ))}
        </div>
        <div id="l2-pos-check-feedback" className="l2-check-feedback" aria-live="polite">
          {picked && picked !== "bites" && !solved && (
            <p className="l2-feedback l2-feedback-nudge">{NUDGE[picked]}</p>
          )}
          {solved && (
            <p className="l2-feedback l2-feedback-good">
              <Tick />
              <span>bites keeps row 2 + 20 = 22: same token, same seat 1, same stamp.</span>
            </p>
          )}
        </div>
        {missed && !solved && (
          <button type="button" className="l2-linkbtn" onClick={() => setPicked("bites")}>
            Show me
          </button>
        )}
      </section>

      <div className="l2-prose">
        <p>
          Turn stamps off and swap dog with man. The bag of rows stays the same. Turn stamps on:
          seat 0 and seat 2 carry different stamps, so the rows change.
        </p>
        <p className="l2-bridge">Now the model can tell who bit whom.</p>
      </div>

      <section className="l2-code" aria-label="Python: seat stamps">
        <CodeBlock label="embed.py" code={POS_CODE} output={POS_OUT} highlightLines={[10, 14]} />
        <ul className="l2-points">
          <li>
            <Py>x = wte[ids] + wpe[:3]</Py> — the <code>(3, 64)</code> table slice broadcasts over
            the batch axis of <code>(1, 3, 64)</code>.
          </li>
          <li>
            <Py>np.sort(..., axis=1)</Py> in <code>same_bag</code> — ignoring order makes the two
            base-row bags equal, while the stamped arrays differ.
          </li>
        </ul>
      </section>
    </div>
  );
}
