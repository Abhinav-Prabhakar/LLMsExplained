import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { CANONICAL, PROMPT, TINY } from "../../data";
import { Rough, TickStamp } from "./parts";
import "./lesson.css";

const DRY_CODE = `import numpy as np

words  = ["mat", "rug", "floor", "sofa", "porch", "moon"]
logits = np.array([2.8, 2.2, 1.6, 1.2, 0.8, 0.1])
p = np.exp(logits - logits.max())
p /= p.sum()
for i in np.argsort(p)[::-1]:
    print(f"{words[i]:5s} {p[i]:.3f}")
loss = -np.log(p[0])
print(f"loss {loss:.3f}  ppl {np.exp(loss):.2f}")`;

const DRY_OUT = `mat   0.444
rug   0.243
floor 0.134
sofa  0.090
porch 0.060
moon  0.030
loss 0.813  ppl 2.25`;

const TOKEN_WORDS = PROMPT.split(" ");
const TOKEN_IDS = [257, 220, 43, 187, 153, 220, 259, 258];
const TOKEN_POS = TOKEN_WORDS.map((_, i) => i);
const TOKEN_SEGS = TOKEN_WORDS.map(() => 0);

const IDS_TAG = `ids (1, ${TOKEN_WORDS.length})`;
const X_TAG = `x (1, ${TOKEN_WORDS.length}, ${TINY.embd})`;
const H_ROW_TAG = `h[0, 6] (1, ${TINY.embd})`;
const Z_TAG = `z (1, ${TINY.embd})`;
const LOGITS_TAG = `logits (1, ${TINY.vocab}) → top six`;
const TOP_NOTE = `${TINY.vocab} logits → top six shown`;

type StationN = 1 | 2 | 3 | 4;

const STATIONS: { n: StationN; title: string; label: string; tag: string }[] = [
  { n: 1, title: "Tokenize + stamps", label: "1 · Tokenize + stamps", tag: IDS_TAG },
  { n: 2, title: `${TINY.layers} encoder layers`, label: `2 · ${TINY.layers} encoder layers`, tag: X_TAG },
  { n: 3, title: "MLM head at slot 6", label: "3 · MLM head at slot 6", tag: H_ROW_TAG },
  { n: 4, title: "Softmax + proof", label: "4 · Softmax + proof", tag: LOGITS_TAG },
];

const NUDGES: Record<string, string> = {
  mat: "Top of the sheet (0.444). The runner-up is the second bar.",
  floor: "Third (0.134) — one step too low.",
  sofa: "Fourth (0.090) — keep climbing.",
  porch: "Fifth (0.060) — higher.",
  moon: "Last (0.030) — much higher.",
};

const CORRECT_1 = `Yes — rug ${CANONICAL.probs[1].toFixed(3)} sits second, behind mat ${CANONICAL.probs[0].toFixed(3)}.`;
const REVEAL = `${CANONICAL.tokens
  .map((word, i) => `${word} ${CANONICAL.probs[i].toFixed(3)}`)
  .join(" → ")}.`;

function StationMini({ n }: { n: StationN }) {
  return (
    <span className="b4-3-mini" aria-hidden="true">
      {n === 1 && (
        <svg viewBox="0 0 66 26" focusable="false">
          {TOKEN_WORDS.map((_, i) => (
            <rect
              key={i}
              x={3 + i * 7.6}
              y={7}
              width={5.6}
              height={12}
              rx={1}
              fill={i === 6 ? "#F6D64A" : "#FBF7EE"}
              stroke="#23201c"
              strokeWidth="1"
            />
          ))}
          <ellipse cx={3 + 6 * 7.6 + 2.8} cy={13} rx={5.6} ry={9} fill="none" stroke="#23201c" strokeWidth="1.6" />
        </svg>
      )}
      {n === 2 && (
        <span className="b4-3-mini-rollers">
          <svg viewBox="0 0 46 26" focusable="false">
            <rect x="7" y="4" width="32" height="7" rx="3.5" fill="#E3CDA4" stroke="#23201c" strokeWidth="1.2" />
            <rect x="7" y="15" width="32" height="7" rx="3.5" fill="#E3CDA4" stroke="#23201c" strokeWidth="1.2" />
            <path d="M12 7.5 H34 M12 18.5 H34" stroke="#8a6a3f" strokeWidth="1" />
          </svg>
          <span className="b4-3-mini-x2">×2</span>
        </span>
      )}
      {n === 3 && (
        <svg viewBox="0 0 66 26" focusable="false">
          <rect x="2" y="8" width="6" height="10" rx="1" fill="#FBF7EE" stroke="#23201c" strokeWidth="1" />
          <rect x="10" y="8" width="6" height="10" rx="1" fill="#FBF7EE" stroke="#23201c" strokeWidth="1" />
          <rect x="18" y="8" width="6" height="10" rx="1" fill="#F6D64A" stroke="#23201c" strokeWidth="1.3" />
          <path d="M27 13 H36" stroke="#2f5d8c" strokeWidth="1.5" />
          <path d="M36 13 L32 10 M36 13 L32 16" fill="none" stroke="#2f5d8c" strokeWidth="1.5" strokeLinecap="round" />
          <rect x="39" y="6" width="9" height="14" rx="2" fill="#E3CDA4" stroke="#23201c" strokeWidth="1.1" />
          <rect x="50" y="6" width="9" height="14" rx="2" fill="#E3CDA4" stroke="#23201c" strokeWidth="1.1" />
          <path d="M61 13 H65" stroke="#2f5d8c" strokeWidth="1.5" />
        </svg>
      )}
      {n === 4 && (
        <svg viewBox="0 0 52 26" focusable="false">
          {CANONICAL.probs.map((p, i) => {
            const w = Math.max(4, (p / CANONICAL.probs[0]) * 32);
            return (
              <rect
                key={i}
                x={2}
                y={2 + i * 4}
                width={w}
                height={2.6}
                rx={0.6}
                fill={i === 0 ? "#23201c" : "#6e675e"}
              />
            );
          })}
        </svg>
      )}
    </span>
  );
}

function StationDetail({ station }: { station: StationN }) {
  if (station === 1) {
    return (
      <div className="b4-3-detail-art" key="detail-1">
        <div className="b4-3-tokens" role="list" aria-label="Token slots">
          {TOKEN_WORDS.map((word, i) => (
            <div
              key={`${word}-${i}`}
              role="listitem"
              className={`b4-3-token${i === 6 ? " is-mask" : ""}`}
            >
              {i === 6 && <span className="b4-3-slot-ring" aria-hidden="true" />}
              <span className="b4-3-token-word">{word}</span>
              <span className="b4-3-token-id">{TOKEN_IDS[i]}</span>
            </div>
          ))}
        </div>
        <div className="b4-3-slot-note">slot 6 ringed</div>
        <div className="b4-3-stamps">
          <div className="b4-3-stamp-row">ids: {TOKEN_IDS.join(" ")}</div>
          <div className="b4-3-stamp-row">pos: {TOKEN_POS.join(" ")}</div>
          <div className="b4-3-stamp-row">seg: {TOKEN_SEGS.join(" ")}</div>
        </div>
        <div className="b4-3-detail-shapes">
          <ShapeTag tone="plain">{IDS_TAG}</ShapeTag>
          <span className="b4-3-detail-arrow" aria-hidden="true">
            →
          </span>
          <ShapeTag tone="blue">{X_TAG}</ShapeTag>
        </div>
      </div>
    );
  }

  if (station === 2) {
    return (
      <div className="b4-3-detail-art" key="detail-2">
        <div className="b4-3-rollers">
          <div className="b4-3-roller-pair">
            <svg viewBox="0 0 96 70" aria-hidden="true" focusable="false">
              <rect x="10" y="8" width="76" height="22" rx="11" fill="#E3CDA4" stroke="#23201c" strokeWidth="2" />
              <path d="M20 19 H76" stroke="#8a6a3f" strokeWidth="1.4" />
              <circle cx="48" cy="19" r="5" fill="#FBF7EE" stroke="#23201c" strokeWidth="1.4" />
              <rect x="10" y="40" width="76" height="22" rx="11" fill="#E3CDA4" stroke="#23201c" strokeWidth="2" />
              <path d="M20 51 H76" stroke="#8a6a3f" strokeWidth="1.4" />
              <circle cx="48" cy="51" r="5" fill="#FBF7EE" stroke="#23201c" strokeWidth="1.4" />
              <path d="M8 8 V62 M88 8 V62" stroke="#23201c" strokeWidth="2.4" strokeLinecap="round" />
            </svg>
            <span className="b4-3-x2-plate">×2</span>
          </div>
          <div className="b4-3-layer-flow">
            <ShapeTag tone="plain">{X_TAG}</ShapeTag>
            <svg className="b4-3-s2-arrow" viewBox="0 0 220 22" preserveAspectRatio="none" aria-hidden="true">
              <path d="M4 11 H204" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
              <path d="M206 11 L197 6 M206 11 L197 16" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
            </svg>
            <div className="b4-3-layers">
              {[1, 2].map((layer) => (
                <div key={layer} className="b4-3-layer-block">
                  <div className="b4-3-layer-title">Layer {layer}</div>
                  <div className="b4-3-layer-line">attention → add → LayerNorm</div>
                  <div className="b4-3-layer-line">feed-forward → add → LayerNorm</div>
                </div>
              ))}
            </div>
            <div className="b4-3-s2-out">
              <span className="b4-3-s2-out-arrow" aria-hidden="true">
                →
              </span>
              <ShapeTag tone="blue">{`h (1, ${TOKEN_WORDS.length}, ${TINY.embd})`}</ShapeTag>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (station === 3) {
    return (
      <div className="b4-3-detail-art" key="detail-3">
        <div className="b4-3-s3">
          <div className="b4-3-tray" aria-hidden="true">
            {TOKEN_WORDS.map((_, i) => (
              <span key={i} className={`b4-3-tray-slot${i === 6 ? " is-pulled" : ""}`} />
            ))}
          </div>
          <div className="b4-3-s3-pulled">h[0, 6]</div>
          <div className="b4-3-s3-path">h[0, 6] → Wd → GELU → LN → z @ E.T + b_dec</div>
          <div className="b4-3-detail-shapes">
            <ShapeTag tone="plain">{H_ROW_TAG}</ShapeTag>
            <span className="b4-3-detail-arrow" aria-hidden="true">
              →
            </span>
            <ShapeTag tone="blue">{Z_TAG}</ShapeTag>
            <span className="b4-3-detail-arrow" aria-hidden="true">
              →
            </span>
            <ShapeTag tone="blue">{LOGITS_TAG}</ShapeTag>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="b4-3-detail-art" key="detail-4">
      <div className="b4-3-s4">
        <div className="b4-3-s4-path">{LOGITS_TAG} → softmax → proof sheet</div>
        <div className="b4-3-s4-line">{LOGITS_TAG}</div>
      </div>
    </div>
  );
}

function RegistrationMark({ className }: { className: string }) {
  return (
    <span className={`b4-3-reg ${className}`} aria-hidden="true">
      <svg viewBox="0 0 26 26" focusable="false">
        <circle cx="13" cy="13" r="8" fill="none" stroke="#23201c" strokeWidth="1.1" />
        <path d="M13 1 V25 M1 13 H25" stroke="#23201c" strokeWidth="1.1" />
        <circle cx="13" cy="13" r="2" fill="#23201c" />
      </svg>
    </span>
  );
}

export default function Ch4_3DryRun() {
  const [station, setStation] = useState<StationN>(4);
  const [picked, setPicked] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [feedbackKind, setFeedbackKind] = useState<"idle" | "nudge" | "ok">("idle");
  const [liveSeq, setLiveSeq] = useState(0);

  const announce = (text: string, kind: "nudge" | "ok") => {
    setFeedback(text);
    setFeedbackKind(kind);
    setLiveSeq((n) => n + 1);
  };

  const pickSlug = (word: string) => {
    if (solved) {
      if (word === "rug") announce(`${CORRECT_1} ${REVEAL}`, "ok");
      return;
    }
    setPicked(word);
    if (word === "rug") {
      setSolved(true);
      announce(`${CORRECT_1} ${REVEAL}`, "ok");
    } else {
      announce(NUDGES[word], "nudge");
    }
  };

  return (
    <div className="b4-root b4-3">
      <p className="b4-prose">
        Follow one sentence all the way through Tiny BERT. Tokenize and add the three stamps; run two encoder layers;
        take the hidden row at slot 6 and send it through the MLM head; softmax the six candidate logits. The proof
        sheet comes back with mat at the top — 0.444 — and a loss of 0.813.
      </p>

      <div className="b4-3-press">
        <div className="b4-3-bed">
          <div className="b4-3-stations" role="group" aria-label="Press stations">
            {STATIONS.map((st) => (
              <button
                key={st.n}
                type="button"
                className={`b4-3-station b4-3-station-${st.n}${station === st.n ? " is-selected" : ""}`}
                aria-pressed={station === st.n}
                aria-label={`Station ${st.n}: ${st.title}`}
                onClick={() => setStation(st.n)}
              >
                <span className="b4-3-num" aria-hidden="true">
                  {st.n}
                </span>
                <span className="b4-3-station-body">
                  <span className="b4-3-station-label">{st.label}</span>
                  <ShapeTag tone={station === st.n ? "blue" : "plain"} className="b4-3-station-tag">
                    {st.tag}
                  </ShapeTag>
                </span>
                <StationMini n={st.n} />
              </button>
            ))}
          </div>
          <svg className="b4-3-bed-wood" viewBox="0 0 608 18" preserveAspectRatio="none" aria-hidden="true">
            <Rough
              paths={[
                ...roughLine(4, 7, 604, 6, { seed: "b4-3-bed", stroke: "#8a6a3f", strokeWidth: 1.8, roughness: 1.2 }),
                ...roughLine(4, 13, 604, 14, { seed: "b4-3-bed-2", stroke: "#8a6a3f", strokeWidth: 1.3, roughness: 1.4 }),
              ]}
            />
          </svg>
          <div className="b4-3-bed-rail">
            <button
              type="button"
              className="b4-3-step"
              disabled={station === 1}
              onClick={() => setStation((s) => Math.max(1, s - 1) as StationN)}
            >
              Back
            </button>
            <button
              type="button"
              className="b4-3-step"
              disabled={station === 4}
              onClick={() => setStation((s) => Math.min(4, s + 1) as StationN)}
            >
              Next
            </button>
          </div>
        </div>

        <div className="b4-3-stage">
          <div className={`b4-3-detail b4-3-detail-${station}`}>
            <StationDetail station={station} />
          </div>

          <aside className="b4-3-proof" aria-label="Proof sheet">
            <div className={`b4-3-sheet${solved ? " is-solved" : ""}`}>
              <RegistrationMark className="b4-3-reg-1" />
              <RegistrationMark className="b4-3-reg-2" />
              <div className="b4-3-sheet-note">{TOP_NOTE}</div>
              <ol className="b4-3-bars" role="list" aria-label="Top six candidate probabilities">
                {CANONICAL.tokens.map((word, i) => {
                  const p = CANONICAL.probs[i];
                  const pct = (p / CANONICAL.probs[0]) * 100;
                  return (
                    <li
                      key={word}
                      role="listitem"
                      className={`b4-3-bar-row${word === "rug" ? " is-rug" : ""}`}
                      aria-label={`${word} ${p.toFixed(3)}`}
                    >
                      <span className={`b4-3-rank${solved ? " is-shown" : ""}`} aria-hidden="true">
                        {solved ? i + 1 : ""}
                      </span>
                      <span className="b4-3-bar-word">{word}</span>
                      <span className="b4-3-bar-track" aria-hidden="true">
                        <span className="b4-3-bar" style={{ width: `${pct}%` }} />
                        {word === "rug" && solved && (
                          <svg
                            className="b4-3-rug-circle"
                            viewBox="0 0 100 26"
                            preserveAspectRatio="none"
                            aria-hidden="true"
                          >
                            <Rough
                              draw
                              paths={roughEllipse(50, 13, 96, 20, {
                                seed: "b4-3-circle-rug",
                                stroke: "#23201c",
                                strokeWidth: 1.6,
                                roughness: 1.6,
                              })}
                            />
                          </svg>
                        )}
                      </span>
                      <span className="b4-3-bar-val">{p.toFixed(3)}</span>
                    </li>
                  );
                })}
              </ol>
              <div className="b4-3-sheet-foot">
                <span className="b4-3-loss">loss {CANONICAL.loss.toFixed(3)}</span>
                <span className="b4-3-ppl">ppl {CANONICAL.perplexity.toFixed(2)}</span>
              </div>
              <MarginNote tone="pencil" className="b4-3-sheet-margin">
                same recipe as 4.2, now with probs
              </MarginNote>
              <span className="b4-3-curl" aria-hidden="true" />
            </div>
          </aside>
        </div>

        <div className="b4-3-ledge">
          <p className="b4-3-prompt">From the proof sheet, tap the second most likely word.</p>
          <div
            className="b4-3-slugs"
            role="group"
            aria-label="From the proof sheet, tap the second most likely word."
          >
            {CANONICAL.tokens.map((word) => (
              <div key={word} className="b4-3-slug-wrap">
                <button
                  type="button"
                  className={`b4-3-slug${picked === word ? " is-picked" : ""}`}
                  aria-pressed={picked === word}
                  onClick={() => pickSlug(word)}
                >
                  {word}
                </button>
                {word === "rug" && solved && <TickStamp className="b4-3-tick" />}
              </div>
            ))}
          </div>
          <div
            className={`b4-3-feedback${feedbackKind === "ok" ? " is-ok" : feedbackKind === "idle" ? "" : " is-nudge"}`}
          >
            {feedbackKind === "ok" && feedback ? (
              <>
                <p className="b4-3-feedback-line">{CORRECT_1}</p>
                <p className="b4-3-feedback-line">{REVEAL}</p>
              </>
            ) : feedback ? (
              <p className="b4-3-feedback-line">{feedback}</p>
            ) : null}
          </div>
          <div className="b4-live" role="status" aria-live="polite">
            {feedback && liveSeq > 0 ? <span key={liveSeq}>{feedback}</span> : null}
          </div>
        </div>
      </div>

      <div className="b4-3-code">
        <p className="b4-point">
          Point at <Py>p = np.exp(logits - logits.max()); p /= p.sum()</Py> — stable max-subtracted softmax over the
          six canonical logits; and <Py>loss = -np.log(p[0])</Py> — cross-entropy of the target <Py>mat</Py> (index 0),
          with <Py>ppl = np.exp(loss)</Py> its perplexity. The printed 3dp probabilities are rounded; the full-precision
          values sum to 1.
        </p>
        <CodeBlock code={DRY_CODE} label="dry_run.py" highlightLines={[5, 6, 9]} output={DRY_OUT} />
      </div>
    </div>
  );
}
