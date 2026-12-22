import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { MIXTRAL_8X7B, TINY } from "../../data";
import { fmt2, RoughPaths, Squiggle, Tick, withCommas } from "./parts";
import "./lesson.css";

const IDS = [3, 7, 3] as const;

const EMB: readonly (readonly number[])[] = [
  [0.13, -0.13, 0.64, 0.10, -0.54, 0.36, 1.30, 0.95],
  [-0.70, -1.27, -0.62, 0.04, -2.33, -0.22, -1.25, -0.73],
  [-0.54, -0.32, 0.41, 1.04, -0.13, 1.37, -0.67, 0.35],
  [0.90, 0.09, -0.74, -0.92, -0.46, 0.22, -1.01, -0.21],
  [-0.16, 0.54, 0.21, 0.36, -0.65, -0.13, 0.78, 1.49],
  [-1.26, 1.51, 1.35, 0.78, 0.26, -0.31, 1.46, 1.96],
  [1.80, 1.32, 0.36, -1.21, 0.00, 0.66, -1.29, 0.40],
  [0.43, 0.70, -1.18, -0.66, -0.44, -1.17, 1.74, -0.50],
  [0.33, -0.26, 1.58, 1.32, 0.63, -2.20, 0.05, 0.68],
  [1.00, -0.62, 1.82, -1.32, -0.66, 0.94, 0.05, 2.00],
  [0.19, -0.63, -0.38, -1.09, -1.28, 0.63, 0.58, 1.29],
  [-0.75, 1.69, -0.29, 1.57, -0.43, -0.74, 0.25, 1.03],
];

const CHECK_PROMPT =
  "Token id 3 appears twice in [3, 7, 3]. After the embedding lookup, are its two rows identical?";
const CHECK_OPTIONS = [
  "Yes — same id, same row",
  "No — different seats, different rows",
  "Only if positions match",
] as const;
const CORRECT = 0;
const NUDGES = [
  "",
  "Position isn't added yet — lookup happens before RoPE.",
  "RoPE comes later in the layer; the lookup table doesn't know seats.",
] as const;
const REVEAL =
  "Yes. x = emb[ids] fetches row 3 twice: same 8 numbers, same vector; np.allclose(x[0], x[2]) is True.";
const DEFAULT_LIVE = "Stub 0: id 3 → row 3, 8 numbers; x shape (3, 8).";

const TICKETS_CODE = `import numpy as np

rng = np.random.default_rng(0)
emb = rng.normal(size=(12, 8))      # 12 rows, 8 numbers each: 96 params
ids = np.array([3, 7, 3])           # the same token id appears twice
x = emb[ids]                        # (3, 8) every token reads this shared table
print(emb.shape, x.shape, emb.size)
print(np.allclose(x[0], x[2]))`;

const TICKETS_OUT = `(12, 8) (3, 8) 96
True`;

function stubMessage(i: number, nextStamped: readonly boolean[]): string {
  const id = IDS[i];
  let msg = `Stub ${i}: id ${id} → row ${id}, 8 numbers; x shape (3, 8).`;
  const other = IDS.findIndex((v, j) => j !== i && v === id);
  if (other >= 0 && nextStamped[other]) {
    msg += ` Same row as stub ${other}: both copy emb[${id}].`;
  }
  return msg;
}

export default function Ch2_0Tickets() {
  const [activeStub, setActiveStub] = useState<0 | 1 | 2>(0);
  const [stamped, setStamped] = useState<boolean[]>([false, false, false]);
  const [showTable, setShowTable] = useState(false);
  const [batch, setBatch] = useState(false);
  const [check, setCheck] = useState<"idle" | "miss" | "solved" | "revealed">("idle");
  const [picked, setPicked] = useState<number | null>(null);
  const [liveMsg, setLiveMsg] = useState(DEFAULT_LIVE);

  const paths = useMemo(
    () => ({
      tray: roughRect(2, 2, 300, 204, {
        seed: "mx2-rack-tray",
        stroke: "#8a8072",
        strokeWidth: 1.4,
        roughness: 1.5,
      }),
      smudge: roughEllipse(16, 6, 30, 8, {
        seed: "mx2-smudge-3",
        stroke: "#3b352f",
        strokeWidth: 1.8,
        roughness: 2.2,
        fill: "#4a433b",
      }),
      blot: roughEllipse(12, 11, 18, 14, {
        seed: "mx2-blot-stub2",
        stroke: "#23201c",
        strokeWidth: 1,
        roughness: 2,
        fill: "#3b352f",
      }),
      drop: roughArrow(9, 1, 9, 22, {
        seed: "mx2-drop-arrow",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.2,
      }),
      stream: roughLine(2, 7, 606, 7, {
        seed: "mx2-residual-stream",
        stroke: "#2f5d8c",
        strokeWidth: 2.2,
        roughness: 1.4,
      }),
    }),
    []
  );

  const activeId = IDS[activeStub];
  const bothSame = stamped[0] && stamped[2];
  const anyStamped = stamped.some(Boolean);

  const tapStub = (i: 0 | 1 | 2) => {
    const next = stamped.map((s, j) => (j === i ? true : s));
    setActiveStub(i);
    setStamped(next);
    setBatch(false);
    setLiveMsg(stubMessage(i, next));
  };

  const stampAll = () => {
    setStamped([true, true, true]);
    setBatch(true);
    setLiveMsg(
      "All stamped: ids [3, 7, 3] → x shape (3, 8). Rows 0 and 2 match: both are emb[3]."
    );
  };

  const toggleTable = (on: boolean) => {
    setShowTable(on);
    setLiveMsg(
      on
        ? `Table open: 12 rows × 8 numbers, 96 weights. Row ${activeId} is boxed.`
        : "Table closed."
    );
  };

  const attempt = (idx: number) => {
    setPicked(idx);
    if (idx === CORRECT) {
      setCheck("solved");
      setLiveMsg(REVEAL);
    } else {
      setCheck("miss");
      setLiveMsg(NUDGES[idx]);
    }
  };

  const showAnswer = () => {
    setPicked(CORRECT);
    setCheck("revealed");
    setLiveMsg(REVEAL);
  };

  return (
    <div className="mx2-tickets">
      <div className="mx2-prose">
        <h2 className="mx2-subhead">One table, every id.</h2>
        <p>
          Real Mixtral keeps {withCommas(MIXTRAL_8X7B.vocab)} rows of{" "}
          {withCommas(MIXTRAL_8X7B.dModel)} numbers; Tiny Mixtral keeps {TINY.vocab} ×{" "}
          {TINY.dModel}. Here, 12 stamps of 8 numbers keep the sums readable.
        </p>
      </div>

      <section className="mx2-stage" aria-label="Embedding lookup workbench">
        <div className="mx2-bench">
          <div className="mx2-rack-col">
            <p className="mx2-rack-head">
              emb · 12 stamps × 8 numbers = 96
            </p>
            <div className="mx2-rack" aria-hidden="true">
              <RoughPaths
                paths={paths.tray}
                className="mx2-tray-svg"
                viewBox="0 0 304 208"
                preserveAspectRatio="none"
              />
              <div className="mx2-stamps">
                {Array.from({ length: 12 }, (_, i) => {
                  const lifted = i === activeId;
                  return (
                    <div
                      key={i}
                      className={`mx2-stamp${lifted ? " mx2-is-lifted" : ""}${
                        i === 3 ? " mx2-has-smudge" : ""
                      }`}
                    >
                      <span className="mx2-stamp-handle">{i}</span>
                      <span className="mx2-stamp-pad" />
                      {i === 3 && (
                        <RoughPaths
                          paths={paths.smudge}
                          className="mx2-smudge"
                          viewBox="0 0 34 12"
                        />
                      )}
                      {lifted && <span className="mx2-stamp-tag">row {activeId} lifted</span>}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="mx2-stub-col">
            <div className="mx2-stub-list">
              {IDS.map((id, i) => {
                const idx = i as 0 | 1 | 2;
                const isStamped = stamped[i];
                const ticks = bothSame && (i === 0 || i === 2);
                return (
                  <div key={i} className="mx2-stub-row">
                    <button
                      type="button"
                      className="mx2-stub-btn"
                      aria-pressed={activeStub === i}
                      aria-label={`Stub ${i}: seat ${i}, id ${id}, stamp row ${id}`}
                      aria-describedby="mx2-live"
                      onClick={() => tapStub(idx)}
                    >
                      <span className="mx2-stub-text">
                        stub {i} · seat {i} · id {id}
                      </span>
                      {i === 2 && (
                        <RoughPaths
                          paths={paths.blot}
                          className="mx2-blot"
                          viewBox="0 0 24 22"
                        />
                      )}
                    </button>
                    <div
                      className={`mx2-strip${isStamped ? " mx2-is-stamped" : ""}${
                        ticks ? " mx2-has-ticks" : ""
                      }`}
                    >
                      {isStamped ? (
                        <div
                          key={`nums-${i}`}
                          className="mx2-strip-nums"
                          style={batch ? { animationDelay: `${i * 120}ms` } : undefined}
                        >
                          {EMB[id].map((v, k) => (
                            <span key={k} className="mx2-strip-num">
                              {fmt2(v)}
                              {ticks && (
                                <svg
                                  aria-hidden="true"
                                  focusable="false"
                                  viewBox="0 0 12 10"
                                  className="mx2-num-tick"
                                >
                                  <path
                                    d="M1.5 5.4 4.4 8.2 10.4 1.5"
                                    fill="none"
                                    stroke="#6e675e"
                                    strokeWidth="1.8"
                                    strokeLinecap="round"
                                    strokeLinejoin="round"
                                  />
                                </svg>
                              )}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <span className="mx2-strip-empty" aria-hidden="true" />
                      )}
                    </div>
                  </div>
                );
              })}
              {bothSame && (
                <svg
                  className="mx2-bracket"
                  aria-hidden="true"
                  focusable="false"
                  viewBox="0 0 16 120"
                  preserveAspectRatio="none"
                >
                  <path
                    d="M2 2 C 12 2 8 18 8 34 L 8 50 C 8 57 11 59 14 60 C 11 61 8 63 8 70 L 8 86 C 8 102 12 118 2 118"
                    fill="none"
                    stroke="#2f5d8c"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
              )}
            </div>

            {bothSame && <p className="mx2-bracket-note">same row 3 — same 8 numbers</p>}

            <div className="mx2-stub-actions">
              <button type="button" className="mx2-stampall" onClick={stampAll}>
                Stamp all
              </button>
              <div className="mx2-toggle-wrap">
                <Toggle
                  id="mx2-table"
                  label="Table"
                  checked={showTable}
                  onChange={toggleTable}
                  offText="Table hidden"
                  onText="Table shown"
                />
              </div>
            </div>
            {!anyStamped && <p className="mx2-hint">tap a stub to print its row</p>}
          </div>
        </div>

        {showTable && (
          <div className="mx2-sheet" role="group" aria-label="Embedding table reference sheet">
            <p className="mx2-sheet-title">emb · 12 rows × 8 numbers = 96</p>
            <div className="mx2-sheet-rows">
              {EMB.map((row, r) => {
                const isActive = r === activeId;
                const usedBy = [0, 1, 2].filter((i) => stamped[i] && IDS[i] === r);
                return (
                  <div
                    key={r}
                    className={`mx2-sheet-row${isActive ? " mx2-is-active" : ""}`}
                  >
                    <span className="mx2-sheet-idx">{r}</span>
                    <span className="mx2-sheet-nums">
                      {row.map((v, k) => (
                        <span key={k}>{fmt2(v)}</span>
                      ))}
                    </span>
                    <span className="mx2-sheet-note">
                      {isActive && <span className="mx2-sheet-rowlab">row {activeId}</span>}
                      {usedBy.length > 0 && (
                        <span className="mx2-sheet-used">
                          ← {usedBy.map((i) => `stub ${i}`).join(", ")}
                        </span>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <div className="mx2-stream">
          <div className="mx2-stream-drops" aria-hidden="true">
            <span className="mx2-drop-slots">
              {stamped.map((s, i) =>
                s ? (
                  <RoughPaths
                    key={i}
                    paths={paths.drop}
                    className="mx2-drop"
                    viewBox="0 0 18 24"
                  />
                ) : (
                  <span key={i} className="mx2-drop-blank" />
                )
              )}
            </span>
            {anyStamped && <span className="mx2-joins">joins the stream</span>}
          </div>
          <div className="mx2-stream-line">
            <RoughPaths
              paths={paths.stream}
              className="mx2-stream-svg"
              viewBox="0 0 608 14"
              preserveAspectRatio="none"
            />
            <span className="mx2-stream-label mx2-stream-wide">residual stream →</span>
            <span className="mx2-stream-label mx2-stream-mid">x (3, 8) → residual stream</span>
            <span className="mx2-stream-label mx2-stream-narrow">residual stream →</span>
            <ShapeTag tone="mint" className="mx2-stream-shape">
              x (3, 8)
            </ShapeTag>
          </div>
        </div>

        <section className="mx2-slip" aria-label="Check yourself: claim slip">
          <p className="mx2-slip-title">claim slip</p>
          <p className="mx2-check-prompt">{CHECK_PROMPT}</p>
          <div className="mx2-answers" role="group" aria-label="Claim slip answers">
            {CHECK_OPTIONS.map((opt, i) => {
              const isPicked = picked === i;
              const isCorrect = i === CORRECT && (check === "solved" || check === "revealed");
              return (
                <button
                  key={opt}
                  type="button"
                  className={`mx2-answer${isPicked ? " mx2-is-picked" : ""}${
                    isCorrect ? " mx2-is-correct" : ""
                  }`}
                  aria-describedby="mx2-live"
                  onClick={() => attempt(i)}
                >
                  <span className="mx2-answer-text">{opt}</span>
                  {isPicked && !isCorrect && <Squiggle className="mx2-answer-squiggle" />}
                  {isCorrect && (
                    <span className="mx2-answer-ok">
                      <Tick />
                      <span>stamped</span>
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <div className="mx2-check-row">
            <p id="mx2-live" role="status" aria-live="polite" className="mx2-live">
              {liveMsg}
            </p>
            {check === "miss" && (
              <button type="button" className="mx2-linkbtn" onClick={showAnswer}>
                Show answer
              </button>
            )}
          </div>
        </section>

        <div className="mx2-stage-notes">
          <span className="mx2-footer">
            toy 12 × 8 table · tiny emb {TINY.vocab} × {TINY.dModel} ={" "}
            {withCommas(TINY.vocab * TINY.dModel)}
          </span>
          <MarginNote tone="pencil" className="mx2-realnote">
            real emb {withCommas(MIXTRAL_8X7B.vocab)} × {withCommas(MIXTRAL_8X7B.dModel)} ={" "}
            {withCommas(MIXTRAL_8X7B.vocab * MIXTRAL_8X7B.dModel)}{" "}
            <span className="mx2-untied">untied head too</span>
          </MarginNote>
        </div>
      </section>

      <div className="mx2-prose">
        <p>
          Row 3 is stored once. Both id-3 stubs copy the same eight numbers: same vector, two seats.
        </p>
        <p className="mx2-bridge">Same row, same start. Next, every sublayer levels it.</p>
      </div>

      <section className="mx2-code" aria-label="Python: embedding lookup">
        <CodeBlock label="tickets.py" code={TICKETS_CODE} output={TICKETS_OUT} />
        <ul className="mx2-points">
          <li>
            <Py>emb = rng.normal(size=(12, 8))</Py> — 12 rows × 8 numbers = 96 weights, the whole
            toy table.
          </li>
          <li>
            <Py>x = emb[ids]</Py> — fancy indexing copies one whole row per id and stacks them into
            (3, 8).
          </li>
          <li>
            <Py>np.allclose(x[0], x[2])</Py> — True: stub 0 and stub 2 both copy row 3, so their
            eight numbers match exactly.
          </li>
        </ul>
      </section>
    </div>
  );
}
