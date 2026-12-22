import { useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { QWEN25_7B, TINY, fmt } from "../../data";
import { SketchArrow, TickStamp } from "./parts";
import "./lesson.css";

const TOY_ROWS = 12;
const TOY_D = 8;
const DEFAULT_IDS: readonly [number, number, number] = [4, 9, 4];

const rowFor = (id: number): number[] =>
  Array.from({ length: TOY_D }, (_, c) => id * TOY_D + c);

const CODE = `import numpy as np

emb = np.arange(12 * 8).reshape(12, 8)            # 12 tokens × 8 numbers
ids = np.array([4, 9, 4])                         # token 4 appears twice
x = emb[ids]                                      # (3, 8) rows pulled by id
print(emb.shape, x.shape, emb.size)
print(np.array_equal(x[0], x[2]))`;

const OUT = `(12, 8) (3, 8) 96
True`;

const CHECK_PROMPT = "Tap the id whose lantern lights twice for ids [4, 9, 4].";

const CHECK_OPTIONS = [
  { key: "id0", label: "id 0", nudge: "0 isn't in the list. Read the ids again." },
  { key: "id4", label: "id 4", nudge: "" },
  { key: "id9", label: "id 9", nudge: "9 lights once. Which id repeats?" },
] as const;

type CheckKey = (typeof CHECK_OPTIONS)[number]["key"];
const CORRECT_KEY: CheckKey = "id4";
const REVEAL = "Id 4 repeats, so x[0] equals x[2].";

const DIAL_LABELS = ["id 1", "id 2", "id 3"] as const;

export default function Ch2_0Lookup() {
  const reduce = usePrefersReducedMotion();
  const [ids, setIds] = useState<[number, number, number]>([4, 9, 4]);
  const [pulled, setPulled] = useState(false);
  const [pullKey, setPullKey] = useState(0);

  const [pick, setPick] = useState<CheckKey | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "idle" | "miss" | "hit"; text: string }>({
    kind: "idle",
    text: "",
  });
  const feedbackRef = useRef<HTMLParagraphElement>(null);

  const changeId = (index: number, value: number) => {
    setIds((prev) => {
      const next: [number, number, number] = [prev[0], prev[1], prev[2]];
      next[index] = value;
      return next;
    });
    setPulled(false);
  };

  const light = () => {
    setPulled(true);
    setPullKey((k) => k + 1);
  };

  const reset = () => {
    setIds([DEFAULT_IDS[0], DEFAULT_IDS[1], DEFAULT_IDS[2]]);
    setPulled(false);
  };

  const attempt = (key: CheckKey) => {
    setPick(key);
    if (key === CORRECT_KEY) {
      setFeedback({ kind: "hit", text: REVEAL });
      feedbackRef.current?.focus();
    } else {
      const option = CHECK_OPTIONS.find((o) => o.key === key);
      setFeedback({ kind: "miss", text: option ? option.nudge : "" });
    }
  };

  const dupId = ids.find((v, i) => ids.indexOf(v) !== i) ?? null;
  const sameEnds = pulled && ids[0] === ids[2];
  const animate = pulled && !reduce;

  return (
    <div className="qw2-0">
      <p className="qw2-prose">
        Each token is an integer. A wooden rack holds one numbered paper lantern per row of the
        embedding table: 12 in the toy, {TINY.vocab} byte ids in Tiny Qwen, {fmt(QWEN25_7B.vocab)}{" "}
        pieces in 7B. Dial an id, press Light, and one lantern drops into the tray. Repeat the id
        and the same row drops twice. No arithmetic yet — a lookup.
      </p>

      <section className="qw2-0-scene" aria-label="Lantern embedding rack">
        <div className="qw2-0-top">
          <div
            className={`qw2-0-rack${animate ? " is-flaring" : ""}`}
            role="img"
            aria-label="Wooden rack of twelve numbered paper lanterns on three bamboo rails, ids 0 to 11"
          >
            <span className="qw2-0-post qw2-0-post-l" aria-hidden="true" />
            <span className="qw2-0-post qw2-0-post-r" aria-hidden="true" />
            <span className="qw2-0-eave" aria-hidden="true" />
            <span className="qw2-0-chalk" aria-hidden="true">
              12 rows, 8 numbers each
            </span>
            <div className="qw2-0-rails" key={`rails-${pullKey}`} aria-hidden="true">
              {[0, 1, 2].map((rail) => (
                <div className="qw2-0-rail" key={rail}>
                  <span className="qw2-0-bamboo" />
                  <div className="qw2-0-lanterns">
                    {[0, 1, 2, 3].map((col) => {
                      const id = rail * 4 + col;
                      const lit = pulled && ids.includes(id);
                      return (
                        <span
                          key={id}
                          className={`qw2-0-lantern${lit ? " is-lit" : ""}`}
                        >
                          <span className="qw2-0-hook" />
                          <span className="qw2-0-pod">
                            <span className="qw2-0-num">{id}</span>
                          </span>
                          <span className="qw2-0-tassel" />
                        </span>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="qw2-0-controls">
            <div className="qw2-0-dials">
              {DIAL_LABELS.map((label, i) => {
                const inputId = `qw2-0-id-${i + 1}`;
                return (
                  <div className="qw2-0-dial" key={label}>
                    <label htmlFor={inputId} className="qw2-0-dial-label">
                      {label}
                    </label>
                    <output htmlFor={inputId} className="qw2-0-dial-val">
                      {ids[i]}
                    </output>
                    <div className="qw2-0-dial-track">
                      <span className="qw2-0-ticks" aria-hidden="true" />
                      <input
                        id={inputId}
                        type="range"
                        min={0}
                        max={TOY_ROWS - 1}
                        step={1}
                        value={ids[i]}
                        aria-valuetext={`${label}: ${ids[i]}`}
                        onChange={(e) => changeId(i, Number(e.target.value))}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="qw2-0-actions">
              <button type="button" className="doodle-btn qw2-0-light" onClick={light}>
                Light
              </button>
              <button type="button" className="doodle-btn qw2-0-reset" onClick={reset}>
                Reset
              </button>
            </div>
            <p className="qw2-0-arrownote" aria-hidden="true">
              <SketchArrow className="qw2-0-arrownote-svg" />
              <span>id → row, in order</span>
            </p>
          </div>
        </div>

        <div className="qw2-0-bottom">
          <div className="qw2-0-tray" role="group" aria-label="Drop tray with three row slots">
            <div className="qw2-0-slots">
              {[0, 1, 2].map((slot) => {
                const id = ids[slot];
                const row = rowFor(id);
                return (
                  <div
                    key={slot}
                    className={`qw2-0-slot${pulled ? " is-filled" : ""}${
                      pulled && ids[0] === ids[2] && (slot === 0 || slot === 2)
                        ? " is-twin"
                        : ""
                    }`}
                  >
                    {pulled ? (
                      <div
                        key={`${pullKey}-${slot}`}
                        className={`qw2-0-slip${animate ? " is-dropping" : ""}`}
                        style={
                          animate ? { animationDelay: `${slot * 90}ms` } : undefined
                        }
                      >
                        <span className="qw2-0-slip-id">id {id}</span>
                        <span
                          className="qw2-0-slip-row"
                          role="group"
                          aria-label={`row ${id}: ${row.join(" ")}`}
                        >
                          {row.map((v, j) => (
                            <span key={j} className="qw2-0-slip-num" aria-hidden="true">
                              {v}
                            </span>
                          ))}
                        </span>
                      </div>
                    ) : (
                      <span className="qw2-0-slot-empty" aria-hidden="true" />
                    )}
                  </div>
                );
              })}
            </div>
            {sameEnds && (
              <p className="qw2-0-same" aria-hidden="true">
                <span className="qw2-0-same-line" />
                <span>same id, same row</span>
              </p>
            )}
          </div>

          <div className="qw2-0-readout" role="group" aria-label="Embedding lookup readout">
            <span className="qw2-0-tape" aria-hidden="true" />
            <span className="qw2-0-ro-main">emb (12, 8)</span>
            {pulled ? (
              <>
                <span className="qw2-0-dot" aria-hidden="true">
                  ·
                </span>
                <span>x (3, 8)</span>
                <span className="qw2-0-dot" aria-hidden="true">
                  ·
                </span>
                <span>96 numbers</span>
                <span className="qw2-0-dot" aria-hidden="true">
                  ·
                </span>
                <span>x[0] = x[2]: True</span>
              </>
            ) : (
              <span className="qw2-0-hint">Press Light</span>
            )}
            {pulled && dupId !== null && (
              <span className="qw2-0-repeatstamp">
                <span className="qw2-0-repeatmark" aria-hidden="true">
                  <svg viewBox="0 0 18 18" focusable="false">
                    <circle
                      cx="9"
                      cy="9"
                      r="7.4"
                      fill="rgba(191,227,198,0.55)"
                      stroke="#3f7a55"
                      strokeWidth="1.5"
                    />
                    <path
                      d="M4.8 9.3 7.7 12.2 13.2 5.8"
                      fill="none"
                      stroke="#275a3a"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </span>
                <span>row {dupId} pulled twice</span>
              </span>
            )}
          </div>
        </div>

        <div className="qw2-0-check">
          <p className="qw2-0-check-prompt">{CHECK_PROMPT}</p>
          <div className="qw2-0-tags" role="group" aria-label="Choose an id">
            {CHECK_OPTIONS.map((opt) => {
              const isPicked = pick === opt.key;
              const isHit = feedback.kind === "hit" && pick === opt.key;
              return (
                <button
                  key={opt.key}
                  type="button"
                  className={`qw2-0-tag${isPicked ? " is-picked" : ""}${
                    isHit ? " is-correct" : ""
                  }`}
                  aria-pressed={isPicked}
                  onClick={() => attempt(opt.key)}
                >
                  <span className="qw2-0-tag-cap" aria-hidden="true" />
                  <span className="qw2-0-tag-body">{opt.label}</span>
                  <span className="qw2-0-tag-tassel" aria-hidden="true" />
                  {isHit && <TickStamp className="qw2-0-tag-stamp" />}
                </button>
              );
            })}
          </div>
          <p
            ref={feedbackRef}
            tabIndex={-1}
            aria-live="polite"
            className={`qw2-0-feedback${
              feedback.kind === "miss"
                ? " is-miss"
                : feedback.kind === "hit"
                  ? " is-hit"
                  : ""
            }`}
          >
            {feedback.text}
          </p>
        </div>
      </section>

      <section className="qw2-code" aria-label="Python: embedding lookup">
        <CodeBlock label="2.0_lookup.py" code={CODE} output={OUT} />
      </section>
    </div>
  );
}
