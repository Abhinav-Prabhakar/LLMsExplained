import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Toggle } from "../../../components/Toggle";
import {
  PAIR_CARDS,
  PAIR_WEIGHTS,
  PAIRS_OUT,
  PAIRS_PY,
  maskOf,
  pairTokens,
  positionOf,
  segmentOf,
  weightSums,
} from "./parts";
import "./lesson.css";

type Pick61 = "cls" | "sep1" | "it" | "mat" | null;

const OPTIONS_61 = [
  { id: "cls", label: "[CLS]" },
  { id: "sep1", label: "first [SEP]" },
  { id: "it", label: "it" },
  { id: "mat", label: "mat" },
] as const;

const NUDGES_61: Record<"sep1" | "it" | "mat", string> = {
  sep1: "The first [SEP] closes sentence A. The pooler reads slot 0 — the [CLS] row.",
  it: "it is an ordinary token in sentence B. Only one slot is set aside as the summary.",
  mat: "mat ends sentence A; the summary token sits before it at slot 0.",
};

const CORRECT_61 =
  "Yes — pooled [CLS] (tanh([CLS] @ Wp + bp)) feeds the NSP / pair head.";
const REVEAL_61 =
  "Slot 0 [CLS] holds the pair summary; the head is pooled @ Wn + bn with 1,538 numbers (768 × 2 + 2).";

const SUM_AB = weightSums();

export default function Ch6_1Pairs() {
  const [card, setCard] = useState<0 | 1 | 2>(0);
  const [slot, setSlot] = useState(0);
  const [stamps, setStamps] = useState(true);
  const [pick, setPick] = useState<Pick61>(null);

  const active = PAIR_CARDS[card];
  const tokens = pairTokens(active.b);
  const selToken = tokens[slot];
  const selSeg = segmentOf(slot);
  const selPos = positionOf(slot);
  const selMask = maskOf(slot);

  const pickCorrect = pick === "cls";
  const feedback =
    pick === null ? null : pick === "cls" ? CORRECT_61 : NUDGES_61[pick];
  const statusText =
    pick === null ? "" : pick === "cls" ? `${CORRECT_61} ${REVEAL_61}` : NUDGES_61[pick];

  return (
    <div className="b6-ch1">
      <p className="b6-sr" role="status" aria-live="polite" aria-atomic="true">
        {statusText}
      </p>

      <div className="b6-ch1-spread">
        <div className="b6-ch1-page b6-ch1-page-l">
          <div className="b6-ch1-toprow">
            <span className="b6-ch1-toggle-label" aria-hidden="true">
              Segment stamps
            </span>
            <div className="b6-ch1-toggle">
              <Toggle
                id="b6-stamps"
                label="Segment stamps"
                checked={stamps}
                onChange={setStamps}
                offText="Off"
                onText="On"
              />
            </div>
          </div>

          <div className="b6-ch1-slots">
            {tokens.map((token, i) => {
              const special = token === "[CLS]" || token === "[SEP]";
              const seg = segmentOf(i);
              const isOn = slot === i;
              return (
                <button
                  key={i}
                  type="button"
                  className={`b6-ch1-slot${isOn ? " is-on" : ""}${special ? " is-special" : ""}`}
                  aria-pressed={isOn}
                  aria-label={`slot ${i}: ${token}, segment ${seg}, position ${i}, mask 1${
                    isOn ? ", selected" : ""
                  }`}
                  onClick={() => setSlot(i)}
                >
                  <span className="b6-ch1-slot-pos" aria-hidden="true">
                    {i}
                  </span>
                  <span className="b6-ch1-slot-tok">{token}</span>
                  {stamps && (
                    <span
                      className={`b6-ch1-segstamp${seg === 0 ? " is-round" : " is-square"}`}
                      aria-hidden="true"
                    >
                      {seg}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          <div className="b6-ch1-notes">
            <p className="b6-ch1-pos-note">positions 0–13 · slot 0 [CLS]</p>
            <p className="b6-ch1-seg-note">
              <svg className="b6-ch1-bracket" viewBox="0 0 28 24" aria-hidden="true" focusable="false">
                <path
                  d="M4 3 V11 H19 V18 M15 14 L19 18.5 L23 14"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>segment 1 starts after the first [SEP]</span>
            </p>
          </div>

          <dl className="b6-ch1-readout">
            <div className="b6-ch1-field">
              <dt>token</dt>
              <dd>{selToken}</dd>
            </div>
            <div className="b6-ch1-field">
              <dt>segment</dt>
              <dd>{selSeg}</dd>
            </div>
            <div className="b6-ch1-field">
              <dt>position</dt>
              <dd>{selPos}</dd>
            </div>
            <div className="b6-ch1-field">
              <dt>mask</dt>
              <dd>{selMask}</dd>
            </div>
          </dl>

          <div className="b6-ch1-arrow" aria-hidden="true">
            <svg viewBox="0 0 320 54" preserveAspectRatio="none" focusable="false">
              <path
                d="M10 13 C 76 42, 206 46, 286 24"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                d="M268 12 L290 23 L264 34"
                fill="none"
                stroke="#2F5D8C"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>

        <div className="b6-ch1-gutter" aria-hidden="true">
          <svg viewBox="0 0 20 430" preserveAspectRatio="none" focusable="false">
            <path
              d="M4 0 H16 V408 L10 425 L4 408 Z"
              fill="#C8462F"
              stroke="#23201C"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            <path d="M7.5 0 V404" stroke="#A43B27" strokeWidth="1" opacity="0.55" />
          </svg>
        </div>

        <div className="b6-ch1-page b6-ch1-page-r">
          <div className="b6-ch1-cards">
            {PAIR_CARDS.map((c, i) => (
              <button
                key={c.b}
                type="button"
                className={`b6-ch1-bcard${card === i ? " is-on" : ""}`}
                aria-pressed={card === i}
                onClick={() => setCard(i as 0 | 1 | 2)}
              >
                {c.b}
              </button>
            ))}
          </div>

          <div className="b6-ch1-verdict" aria-label="Pinned pair verdict">
            <div className="b6-ch1-vrow">
              <span className="b6-ch1-vlabel">IsNext</span>
              <span className="b6-ch1-vtrack" aria-hidden="true">
                <span
                  className="b6-ch1-vfill"
                  style={{ width: `${active.isNext * 100}%` }}
                />
              </span>
              <span className="b6-ch1-vnum">{active.isNext.toFixed(3)}</span>
            </div>
            <div className="b6-ch1-vrow">
              <span className="b6-ch1-vlabel">NotNext</span>
              <span className="b6-ch1-vtrack" aria-hidden="true">
                <span
                  className="b6-ch1-vfill"
                  style={{ width: `${active.notNext * 100}%` }}
                />
              </span>
              <span className="b6-ch1-vnum">{active.notNext.toFixed(3)}</span>
            </div>
          </div>

          <div className="b6-ch1-weights">
            <div className="b6-ch1-weights-head">
              <h3 className="b6-ch1-weights-title">[CLS] weights · pinned</h3>
              <span className="b6-ch1-weights-note">fixed illustrative weights</span>
            </div>
            <div className="b6-ch1-grid">
              {PAIR_WEIGHTS.map((w, i) => (
                <div key={i} className={`b6-ch1-cell${i === 0 ? " is-c0" : ""}`}>
                  <span className="b6-ch1-widx">{i} · </span>
                  <span className="b6-ch1-wval">{w.toFixed(2)}</span>
                </div>
              ))}
            </div>
            <div className="b6-ch1-totals">
              <span className="b6-ch1-total">
                <svg viewBox="0 0 64 11" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                  <path
                    d="M2 2 V5 Q2 8 8 8 H29 Q32 8 32 10.5 Q32 8 35 8 H56 Q62 8 62 5 V2"
                    fill="none"
                    stroke="#6E675E"
                    strokeWidth="1.4"
                    strokeLinecap="round"
                  />
                </svg>
                <span>
                  A <span className="b6-ch1-total-num">{SUM_AB.a.toFixed(2)}</span>
                </span>
              </span>
              <span className="b6-ch1-total">
                <svg viewBox="0 0 64 11" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                  <path
                    d="M2 2 V5 Q2 8 8 8 H29 Q32 8 32 10.5 Q32 8 35 8 H56 Q62 8 62 5 V2"
                    fill="none"
                    stroke="#6E675E"
                    strokeWidth="1.4"
                    strokeLinecap="round"
                  />
                </svg>
                <span>
                  B <span className="b6-ch1-total-num">{SUM_AB.b.toFixed(2)}</span>
                </span>
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="b6-ch1-check">
        <p className="b6-ch1-prompt">Tap the token whose pooled row feeds the pair head.</p>
        <div className="b6-ch1-tabs" role="group" aria-label="Token that feeds the pair head">
          {OPTIONS_61.map((o) => (
            <button
              key={o.id}
              type="button"
              className={`b6-ch1-tab${pick === o.id ? " is-on" : ""}`}
              aria-pressed={pick === o.id}
              aria-label={o.label}
              onClick={() => setPick(o.id)}
            >
              <span>{o.label}</span>
              {o.id === "cls" && pick === "cls" && (
                <svg className="b6-ch1-tick" viewBox="0 0 34 34" aria-hidden="true" focusable="false">
                  <path
                    d="M17 3 C 26 2.6, 31 8, 31 17 C 31 26, 25 31, 16 31 C 8 31, 3 25, 3 16 C 3 8, 8 3, 17 3 Z"
                    fill="#BFE3C6"
                    stroke="#23201C"
                    strokeWidth="1.8"
                  />
                  <path
                    d="M10 18 L15 23 L25 11"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="2.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              )}
            </button>
          ))}
        </div>

        {feedback !== null && (
          <div className={`b6-ch1-feedback${pickCorrect ? " is-good" : " is-nudge"}`}>
            {!pickCorrect && (
              <svg className="b6-nudge-arrow" viewBox="0 0 26 16" aria-hidden="true" focusable="false">
                <path
                  d="M2 12 C 8 3, 15 4, 22 8 M17 3 L23 8 L16 11"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
            <p>{feedback}</p>
          </div>
        )}
        {pickCorrect && (
          <p className="b6-ch1-reveal">
            Slot 0 [CLS] holds the pair summary; the head is pooled @ Wn + bn with 1,538 numbers
            (768 × 2 + 2).
          </p>
        )}
      </div>

      <p className="b6-body">
        Some tasks need two sentences together. Put sentence A first, then{" "}
        <code className="b6-inline">[SEP]</code>, then sentence B — same packed row, same encoder.
        The segment stamp changes from 0 to 1 at B. A single{" "}
        <code className="b6-inline">[CLS]</code> row reads across both pages; its pooled vector
        feeds a tiny head that decides IsNext / NotNext, or entailment. Same reader, new question.
      </p>

      <p className="b6-code-note">
        Point at <code className="b6-inline">segs = np.array([0, 0, 0, 0, 1, 1, 1])</code> — segment
        1 begins immediately after the first <code className="b6-inline">[SEP]</code> (slot 4 in the
        toy 7-token pair; slot 8 in the 14-slot UI pair);{" "}
        <code className="b6-inline">pooled @ Wn + bn</code> — the pair head reads the same pooled{" "}
        <code className="b6-inline">[CLS]</code> row and holds{" "}
        <code className="b6-inline">768 × 2 + 2 = 1,538</code> numbers. The snippet is a 7-token toy
        pair with random weights; its logits{" "}
        <code className="b6-inline">[-0.14, 0.15]</code> are a shape demo, not the UI verdicts
        (pinned above).
      </p>
      <CodeBlock
        code={PAIRS_PY}
        label="pairs.py"
        className="b6-code"
        highlightLines={[4, 8]}
        output={PAIRS_OUT}
      />
    </div>
  );
}
