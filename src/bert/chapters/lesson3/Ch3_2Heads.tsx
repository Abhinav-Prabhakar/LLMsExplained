import { useState, type CSSProperties } from "react";
import { Toggle } from "../../../components/Toggle";
import { Sketch, Swoosh } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, ShapeTag } from "../../../gpt2/kit/ui";
import { roughLine } from "../../../lib/rough";
import { BERT_BASE, TINY } from "../../data";
import { HEADS, HEADS_CODE, HEADS_OUT, TOKENS } from "./parts";
import "./lesson.css";

const TARGET_X = TOKENS.map((_, i) => 34 + i * ((340 - 68) / 6));
const ARC_LABEL_POS = [
  { x: 96, y: 18 },
  { x: 88, y: 136 },
  { x: 122, y: 112 },
  { x: 166, y: 94 },
  { x: 214, y: 112 },
  { x: 248, y: 134 },
  { x: 294, y: 152 },
];

const TRAY_STAND = [
  ...roughLine(6, 5, 300, 6, {
    seed: "b3-heads-tray-rail",
    stroke: "#7C5A32",
    strokeWidth: 2.6,
    roughness: 1.2,
  }),
  ...roughLine(26, 6, 16, 22, {
    seed: "b3-heads-tray-leg-l",
    stroke: "#7C5A32",
    strokeWidth: 2.2,
    roughness: 1.2,
  }),
  ...roughLine(280, 6, 292, 22, {
    seed: "b3-heads-tray-leg-r",
    stroke: "#7C5A32",
    strokeWidth: 2.2,
    roughness: 1.2,
  }),
];

function arcPath(head: number, i: number): string {
  const tx = TARGET_X[i];
  const dx = tx - 170;
  const k = Math.abs(i - 3.5);
  const cy = 78 + k * 4;
  const wobble = Math.sin((head + 1) * (i + 1)) * 3;
  const c1x = 170 + dx * 0.28 + wobble;
  const c2x = 170 + dx * 0.72 - wobble;
  return `M 170 48 C ${c1x.toFixed(2)} ${cy.toFixed(2)}, ${c2x.toFixed(2)} ${cy.toFixed(2)}, ${tx.toFixed(2)} 166`;
}

function ArcLabel({ x, y, text }: { x: number; y: number; text: string }) {
  const w = Math.max(40, text.length * 5.25 + 9);
  const cx = Math.min(340 - w / 2, Math.max(w / 2, x));
  return (
    <g className="b3-heads-arclabel">
      <rect x={cx - w / 2} y={y - 10} width={w} height={15} rx="3" />
      <text x={cx} y={y + 1} textAnchor="middle">
        {text}
      </text>
    </g>
  );
}

const NUDGES: Record<"the" | "cat" | "it", string> = {
  the: "Look at the pinned Head 4 row: the gets 0.08. Which cell is the brightest?",
  cat: "cat is 0.05. Head 4's [CLS] is almost fixed on one token.",
  it: "it is 0.04. Follow the 0.62.",
};
const CORRECT =
  "Yes — Head 4's [CLS] spends 0.62 on itself; that is one reason [CLS] can summarise the sentence.";
const REVEAL =
  "Head 4, row [CLS]: [CLS] 0.62, the 0.08, cat 0.05, [SEP] 0.10, it 0.04, slept 0.06, [SEP] 0.05.";
const OPTIONS = ["the", "cat", "it", "[CLS]"] as const;
type Option = (typeof OPTIONS)[number];

function barToken(i: number): string {
  if (i === 3) return "[SEP] 3";
  if (i === 6) return "[SEP] 6";
  return TOKENS[i];
}

export default function Ch3_2Heads() {
  const [head, setHead] = useState(4);
  const [merged, setMerged] = useState(false);
  const [picked, setPicked] = useState<Option | null>(null);
  const [solved, setSolved] = useState(false);
  const [announceKey, setAnnounceKey] = useState(0);

  const row = HEADS[head];
  const rowSum = row.reduce((a, b) => a + b, 0);
  const valueLine = TOKENS.map((token, i) => `${token} ${row[i].toFixed(2)}`).join(" · ");
  const arcLabel = `Head ${head} [CLS] row: ${TOKENS.map(
    (token, i) => `${token} ${row[i].toFixed(2)}`
  ).join(", ")}`;

  const pick = (option: Option) => {
    setPicked(option);
    if (option === "[CLS]") setSolved(true);
    setAnnounceKey((k) => k + 1);
  };

  let feedback: string | null = null;
  if (picked === "[CLS]") feedback = CORRECT;
  else if (picked !== null) feedback = NUDGES[picked];

  return (
    <section className="b3-heads" aria-label="Twelve attention heads">
      <p className="b3-copy b3-heads-copy">
        One attention pattern is not enough. BERT-base runs{" "}
        <Swoosh seed="b3-heads-swoosh" color="#2F5D8C">
          12 heads
        </Swoosh>{" "}
        side by side: each takes the same 768-wide row, looks through its own 64-wide slice, and
        attends differently. Head 4 pins almost all of its [CLS] weight on [CLS] itself. Afterwards the
        12 outputs (12 × 64) are stitched back into 768 and mixed by Wo.
      </p>

      <div className="b3-heads-stage">
        <div className="b3-heads-tray">
          <div className="b3-heads-trayhead">
            <span className="b3-heads-traytitle">heads 0–11</span>
          </div>
          <div className="b3-heads-traygrid" role="group" aria-label="Choose a head lens">
            {HEADS.map((_, i) => {
              const active = head === i;
              return (
                <button
                  key={i}
                  type="button"
                  className={`b3-heads-lens${active ? " is-active" : ""}`}
                  aria-label={`head ${i}`}
                  aria-pressed={active}
                  onClick={() => setHead(i)}
                >
                  <span className="b3-heads-lensart" aria-hidden="true">
                    <svg viewBox="0 0 64 64" focusable="false">
                      {active && <circle cx="28" cy="26" r="24" fill="#F6D64A" opacity="0.45" />}
                      <line x1="41" y1="41" x2="56" y2="56" stroke="#8A6A2F" strokeWidth="5" strokeLinecap="round" />
                      <circle cx="28" cy="26" r="18" fill="#FBF7EE" stroke="#B08A3E" strokeWidth="4" />
                      <circle cx="28" cy="26" r="14" fill="#DCE8F4" stroke="#2F5D8C" strokeWidth="1.3" opacity="0.45" />
                      {active && (
                        <>
                          <circle cx="28" cy="26" r="22" fill="none" stroke="#23201C" strokeWidth="2.1" />
                          <circle cx="28" cy="26" r="19.2" fill="none" stroke="#23201C" strokeWidth="1" />
                        </>
                      )}
                      <text x="28" y="31" textAnchor="middle" className="b3-heads-lensnum">
                        {i}
                      </text>
                    </svg>
                  </span>
                  {active && (
                    <span className="b3-heads-lensribbon" aria-hidden="true">
                      selected head {i}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <svg
            className="b3-heads-tray-stand"
            viewBox="0 0 306 26"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <Sketch paths={TRAY_STAND} />
          </svg>
        </div>

        <div className="b3-heads-arcwrap">
          <span className="b3-heads-caption">
            selected head <b>{head}</b>
          </span>
          <svg
            className="b3-heads-arcsvg"
            viewBox="0 0 340 220"
            role="img"
            aria-label={arcLabel}
            focusable="false"
          >
            <text x="170" y="40" textAnchor="middle" className="b3-heads-source">
              [CLS]
            </text>
            <path
              d="M 154 38 C 132 4, 88 18, 116 46 C 132 62, 158 58, 164 48"
              fill="none"
              stroke="#2F5D8C"
              strokeWidth={1.2 + 5.5 * row[0]}
              strokeLinecap="round"
              pathLength={1}
              className="b3-heads-arc"
              style={{ "--b3-heads-i": 0 } as CSSProperties}
            />
            {TOKENS.map((_, i) => {
              if (i === 0) return null;
              return (
                <path
                  key={`${head}-${i}`}
                  d={arcPath(head, i)}
                  fill="none"
                  stroke="#2F5D8C"
                  strokeWidth={1.2 + 5.5 * row[i]}
                  strokeLinecap="round"
                  pathLength={1}
                  className="b3-heads-arc"
                  style={{ "--b3-heads-i": i } as CSSProperties}
                />
              );
            })}
            {TOKENS.map((token, i) => (
              <ArcLabel
                key={`${head}-label-${i}`}
                x={ARC_LABEL_POS[i].x}
                y={ARC_LABEL_POS[i].y}
                text={`${token} ${row[i].toFixed(2)}`}
              />
            ))}
            {TOKENS.map((token, i) => (
              <g key={`${token}-${i}`} className="b3-heads-seatmark">
                <text x={TARGET_X[i]} y="184" textAnchor="middle" className="b3-heads-seatnum">
                  {i}
                </text>
                <text x={TARGET_X[i]} y="198" textAnchor="middle" className="b3-heads-seattoken">
                  {token}
                </text>
              </g>
            ))}
          </svg>
          <p className="b3-heads-valueline">{valueLine}</p>
        </div>

        <div className="b3-heads-barlist">
          {TOKENS.map((_, i) => (
            <div key={`${barToken(i)}-${i}`} className="b3-heads-bar-row">
              <span className="b3-heads-bar-token">{barToken(i)}</span>
              <span className="b3-heads-bar-track">
                <span className="b3-heads-bar-fill" style={{ width: `${Math.max(4, row[i] * 100)}%` }} />
              </span>
              <span className="b3-heads-bar-val">{row[i].toFixed(2)}</span>
            </div>
          ))}
        </div>

        <aside className="b3-heads-pin" aria-label="Head 9 pinned second lens">
          <div className="b3-heads-pinhead">
            <span className="b3-heads-pinbrass" aria-hidden="true" />
            <span>Head 9 · pinned second lens</span>
          </div>
          <ul className="b3-heads-pinlist">
            {HEADS[9].map((w, i) => (
              <li key={`${TOKENS[i]}-${i}`} className={i === 6 ? "is-top" : undefined}>
                {TOKENS[i]} {w.toFixed(2)}
              </li>
            ))}
          </ul>
          <svg className="b3-heads-pin-arrow" viewBox="0 0 60 32" aria-hidden="true" focusable="false">
            <path d="M56 26 C 38 30, 20 18, 8 8 M17 8 L7 7 L9 17" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
          </svg>
        </aside>
      </div>

      <div className="b3-heads-bottom">
        <div className="b3-heads-togglewrap">
          <Toggle
            id="b3-heads-merge"
            label="Merge heads"
            checked={merged}
            onChange={setMerged}
            offText="Split heads"
            onText="Merged"
          />
        </div>

        <div className={`b3-heads-shapes${merged ? " is-merged" : ""}`}>
          <div className="b3-heads-slivers" aria-hidden="true">
            {merged ? (
              <span className="b3-heads-mergedbar" />
            ) : (
              Array.from({ length: 12 }, (_, i) => (
                <span key={i} className="b3-heads-sliver">
                  {i}
                </span>
              ))
            )}
          </div>
          <div className="b3-heads-trail">
            <ShapeTag tone={merged ? "plain" : "blue"}>{`(T, ${BERT_BASE.heads}, ${BERT_BASE.headDim})`}</ShapeTag>
            <span className="b3-heads-arrow" aria-hidden="true">
              →
            </span>
            <ShapeTag tone={merged ? "blue" : "plain"}>{`(T, ${BERT_BASE.embd})`}</ShapeTag>
            <span className="b3-heads-arrow" aria-hidden="true">
              →
            </span>
            <ShapeTag>@ Wo + bo</ShapeTag>
          </div>
          <MarginNote tone="pencil">12 × 64 = 768</MarginNote>
        </div>

        <div className="b3-heads-meta">
          <span className="b3-heads-tiny">
            Tiny: {TINY.heads} heads × {TINY.headDim}
          </span>
          <span className="b3-heads-rowsum">[CLS] row sum {rowSum.toFixed(3)}</span>
        </div>

        <div className="b3-heads-marginwrap">
          <MarginNote tone="pencil">same row, 12 slices of 64</MarginNote>
          <span className="b3-heads-slicebar" aria-hidden="true">
            {Array.from({ length: 12 }, (_, i) => (
              <span key={i} />
            ))}
          </span>
        </div>
      </div>

      <div className="b3-code-wrap">
        <CodeBlock label="heads.py" code={HEADS_CODE} output={HEADS_OUT} />
      </div>

      <div className="b3-heads-check">
        <p className="b3-heads-checkhead">Head 4 · [CLS] row</p>
        <p className="b3-heads-checkrow">
          [CLS] 0.62 · the 0.08 · cat 0.05 · [SEP] 0.10 · it 0.04 · slept 0.06 · [SEP] 0.05
        </p>
        <p className="b3-heads-prompt">
          In the pinned Head 4 card, which token gets the most weight in the [CLS] row?
        </p>
        <div
          className="b3-heads-options"
          role="group"
          aria-label="Choose the token with the most weight in Head 4's CLS row"
        >
          {OPTIONS.map((option) => {
            const showTick = solved && option === "[CLS]";
            const showCircle = picked === option && option !== "[CLS]";
            return (
              <button
                key={option}
                type="button"
                className={`b3-heads-option${picked === option ? " is-picked" : ""}${
                  showTick ? " is-correct" : ""
                }${showCircle ? " is-nudge" : ""}`}
                aria-pressed={picked === option}
                onClick={() => pick(option)}
              >
                {option}
                {showTick && (
                  <span className="b3-heads-tick" aria-hidden="true">
                    <svg viewBox="0 0 28 28" focusable="false">
                      <path d="M5 15 L11 21 L23 6" fill="none" stroke="#2F7A55" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <div className="b3-heads-result">
          <div role="status" aria-live="polite" aria-atomic="true">
            {feedback && (
              <p
                key={`${picked}-${announceKey}`}
                className={`b3-heads-feedback${picked === "[CLS]" ? " is-good" : " is-nudge"}`}
              >
                <span>{feedback}</span>
                {picked === "[CLS]" && (
                  <span className="b3-heads-stamp">
                    <svg viewBox="0 0 26 26" aria-hidden="true" focusable="false">
                      <path d="M4 14 L10 20 L22 5" fill="none" stroke="#2F7A55" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                    stamped
                  </span>
                )}
              </p>
            )}
          </div>
          {solved && <p className="b3-heads-reveal">{REVEAL}</p>}
        </div>
      </div>
    </section>
  );
}
