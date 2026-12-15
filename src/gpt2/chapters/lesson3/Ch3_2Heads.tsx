import { Fragment, useMemo, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py, ShapeTag } from "../../kit/ui";
import { roughLine } from "../../../lib/rough";
import { EndSwitch, RoughPaths, Tok, hexA } from "./parts";
import {
  FOUR_HEADS_CODE,
  FOUR_HEADS_OUTPUT,
  HEAD_ANNOUNCE,
  HEAD_ROW5_DISPLAY,
  HEAD_STRONGEST,
  HEAD_W,
  HEADS,
  HABIT_CORRECT,
  HABIT_FEEDBACK,
  HABIT_OPTIONS,
  TOKENS,
  U,
} from "./data";
import "./lesson.css";

/** Staircase boundary between the allowed lower triangle and the future. */
const STAIR_PATH =
  "M 16.667 0 L 16.667 16.667 L 33.333 16.667 L 33.333 33.333 L 50 33.333 L 50 50 L 66.667 50 L 66.667 66.667 L 83.333 66.667 L 83.333 83.333 L 100 83.333";

function tileAria(h: number): string {
  const rows = TOKENS.map((_, r) => {
    let best = 0;
    for (let c = 1; c <= r; c++) {
      if (HEAD_W[h][r][c] > HEAD_W[h][r][best]) best = c;
    }
    return `row ${r} ${TOKENS[r]}: ${TOKENS[best]} ${HEAD_W[h][r][best].toFixed(2)}`;
  }).join("; ");
  return `Head ${HEADS[h].letter} pattern tile, 6 by 6, rows ask and columns answer. Top cell of each row: ${rows}. Future cells are hatched.`;
}

function PatternTile({
  h,
  mini = false,
  className = "",
}: {
  h: number;
  mini?: boolean;
  className?: string;
}) {
  const color = HEADS[h].lamp;
  const weights = HEAD_W[h];
  return (
    <div
      className={`l3-tile${mini ? " is-mini" : ""} ${className}`.trim()}
      role="img"
      aria-label={mini ? `Mini pattern tile for ${HEADS[h].name}` : tileAria(h)}
      style={{ "--l3-lamp": color } as CSSProperties}
    >
      <div className="l3-tile-grid" aria-hidden="true">
        {weights.map((row, r) =>
          row.map((val, c) => {
            const future = c > r;
            return (
              <span
                key={`${r}-${c}`}
                className={`l3-tcell${future ? " is-future" : ""}`}
                style={future ? undefined : { backgroundColor: hexA(color, 0.1 + 0.85 * val) }}
              >
                {!future && <span className="l3-tnum">{val.toFixed(2)}</span>}
              </span>
            );
          })
        )}
      </div>
      <svg
        className="l3-tile-stair"
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        aria-hidden="true"
        focusable="false"
      >
        <path
          d={STAIR_PATH}
          fill="none"
          stroke={mini ? "rgba(35, 32, 28, 0.55)" : "#3d3832"}
          strokeWidth={mini ? 1.2 : 1.8}
          vectorEffect="non-scaling-stroke"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
}

function HandArrow({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`l3-harrow ${className}`.trim()}
      viewBox="0 0 34 14"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M2 7 C 10 5.8, 19 8.2, 30 7 M24 2.3 L31 7 L24 11.7"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CutMark() {
  return (
    <svg className="l3-cut" viewBox="0 0 18 22" aria-hidden="true" focusable="false">
      <path d="M9 1 V21" stroke="#6E675E" strokeWidth="1.2" strokeDasharray="2 3" strokeLinecap="round" />
      <circle cx="5.6" cy="16.6" r="2.2" fill="none" stroke="#6E675E" strokeWidth="1.2" />
      <circle cx="12.4" cy="16.6" r="2.2" fill="none" stroke="#6E675E" strokeWidth="1.2" />
      <path d="M7.2 15.2 12.8 5.5M10.8 15.2 5.2 5.5" fill="none" stroke="#6E675E" strokeWidth="1.2" strokeLinecap="round" />
    </svg>
  );
}

function HeadHeadline({ h }: { h: number }) {
  return (
    <>
      <Tok i={5} /> is asking ·{" "}
      {h === 0 && (
        <>
          strongest look: <Tok i={4} /> (0.413)
        </>
      )}
      {h === 1 && (
        <>
          strongest look: <Tok i={1} /> (0.748)
        </>
      )}
      {h === 2 && (
        <>
          strongest look: <Tok i={5} /> (0.688)
        </>
      )}
      {h === 3 && <>no favourite: 1/6 each</>}
    </>
  );
}

function Slab({ h }: { h: number }) {
  const color = HEADS[h].lamp;
  return (
    <div className="l3-slab-rows" aria-hidden="true">
      {Array.from({ length: 6 }, (_, r) => (
        <span key={r} className="l3-slab-ticks">
          {Array.from({ length: 16 }, (_, j) => {
            const v = U[5][(r * 16 + j) % 64];
            const alpha = 0.22 + Math.min(0.68, Math.abs(v) * 0.17);
            return (
              <span
                key={j}
                className="l3-slab-tick"
                style={{ backgroundColor: hexA(color, alpha) }}
              />
            );
          })}
        </span>
      ))}
    </div>
  );
}

export default function Ch3_2Heads() {
  const [head, setHead] = useState(0);
  const [merged, setMerged] = useState(false);
  const [status, setStatus] = useState("");
  const [picks, setPicks] = useState<string[]>(["", "", "", ""]);

  const lampColor = HEADS[head].lamp;
  const lampInk = HEADS[head].ink;

  const beams = useMemo(
    () =>
      HEADS.map((_, h) => ({
        left: roughLine(38, 1, 7, 33, {
          seed: `beam-l-${h}`,
          stroke: "#6E675E",
          strokeWidth: 1.15,
          roughness: 1.5,
        }),
        right: roughLine(62, 1, 93, 33, {
          seed: `beam-r-${h}`,
          stroke: "#6E675E",
          strokeWidth: 1.15,
          roughness: 1.5,
        }),
      })),
    []
  );

  const pickLamp = (h: number) => {
    if (h === head) return;
    setHead(h);
    setStatus(HEAD_ANNOUNCE[h]);
  };

  const pickMode = (next: boolean) => {
    if (next === merged) return;
    setMerged(next);
    setStatus(
      next
        ? "Merged: four (6, 16) outputs concatenate into (6, 64), then c_proj returns (6, 64)."
        : "Split: (6, 64) becomes (6, 4, 16): four heads of 16."
    );
  };

  const pickHabit = (i: number, value: string) => {
    setPicks((prev) => {
      const next = [...prev];
      next[i] = value;
      return next;
    });
  };

  const allDone = picks.every((v, i) => v !== "" && Number(v) === HABIT_CORRECT[i]);

  return (
    <div className="l3-root l3-heads">
      <p className="l3-sr" role="status" aria-live="polite">
        {status}
      </p>

      <h2 className="l3-scene-head">Four lamps on one sentence.</h2>

      {/* Lamp rail + four pattern tiles */}
      <div className="l3-rail">
        <div className="l3-lamps" role="group" aria-label="Pick a reading lamp">
          {HEADS.map((hd, h) => (
            <button
              key={hd.letter}
              type="button"
              className={`l3-lamp-btn${head === h ? " is-on" : ""}`}
              aria-pressed={head === h}
              onClick={() => pickLamp(h)}
              style={{ "--l3-lamp": hd.lamp, "--l3-lamp-ink": hd.ink } as CSSProperties}
            >
              <span className="l3-shade" aria-hidden="true">
                <svg viewBox="0 0 44 40" focusable="false">
                  <path
                    d="M14 15 C 15 8, 29 8, 30 15 L 35 29 C 25 32, 19 32, 9 29 Z"
                    fill={hd.lamp}
                    stroke="#23201C"
                    strokeWidth="1.8"
                    strokeLinejoin="round"
                  />
                  <path
                    d="M20 9 V 4 M24 9 V 4"
                    fill="none"
                    stroke="#23201C"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                  />
                  <path
                    d="M22 30 V 34"
                    fill="none"
                    stroke="#6E675E"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                  />
                  <ellipse cx="22" cy="35" rx="3.2" ry="1.5" fill="#F6D64A" stroke="#6E675E" strokeWidth="1" />
                </svg>
              </span>
              <span className="l3-lamp-label">{hd.name}</span>
            </button>
          ))}
        </div>

        <div className="l3-tiles">
          {HEADS.map((hd, h) => (
            <div
              key={hd.letter}
              className={`l3-tile-col${head === h ? " is-on" : ""}`}
              style={{ "--l3-lamp": hd.lamp } as CSSProperties}
            >
              <div className="l3-beam" aria-hidden="true">
                <svg viewBox="0 0 100 34" preserveAspectRatio="none" focusable="false">
                  <polygon points="39,0 61,0 96,33 4,33" fill={hd.lamp} opacity="0.9" />
                  <RoughPaths paths={beams[h].left} />
                  <RoughPaths paths={beams[h].right} />
                </svg>
              </div>
              <PatternTile h={h} />
            </div>
          ))}
        </div>
      </div>

      <p className="l3-body">
        One 64-number vector is a long conversation. GPT-2 slices <Py>q</Py>, <Py>k</Py> and <Py>v</Py> into
        four 16-number heads and lets each run its own attention.
      </p>
      <p className="l3-body">
        Each lamp has its own habit. Pick one, see where <Py>mat</Py> looks, then merge all four back into 64
        numbers.
      </p>

      {/* Sentence strip for query mat */}
      <div
        className="l3-sentence-wrap"
        style={{ "--l3-lamp": lampColor, "--l3-lamp-ink": lampInk } as CSSProperties}
      >
        <p className="l3-sentence-headline">
          <HeadHeadline h={head} />
        </p>
        <div
          className="l3-sentence l3-sentence-weights"
          role="img"
          aria-label={`Sentence: the cat sat on the mat. Weights for mat under ${HEADS[head].name}: ${TOKENS.map(
            (w, c) => `${w} ${HEAD_ROW5_DISPLAY[head][c]}`
          ).join(", ")}.`}
        >
          {TOKENS.map((word, c) => {
            const alpha = Math.min(1, HEAD_W[head][5][c] / 0.75);
            const isTop = HEAD_STRONGEST[head] === c;
            return (
              <div
                key={c}
                className={`l3-sw${isTop ? " is-top" : ""}`}
                style={{ backgroundColor: hexA(lampColor, alpha) }}
                aria-hidden="true"
              >
                <span className="l3-sw-word">
                  {word}
                  <sub className="l3-sub">{c}</sub>
                </span>
                <span className="l3-sw-w">{HEAD_ROW5_DISPLAY[head][c]}</span>
              </div>
            );
          })}
        </div>
      </div>

      <EndSwitch
        title="Split or merge the heads"
        leftLabel="split"
        rightLabel="merge"
        checked={merged}
        onChange={pickMode}
        ariaLabel="Split or merge the heads"
      />

      {/* Shape lane — desktop */}
      <div className="l3-lane l3-lane-desktop" key={merged ? "merge" : "split"}>
        <div className="l3-lane-flow" aria-hidden="true">
          <span className="l3-ticket">x (6, 64)</span>
          <HandArrow />
          <span className="l3-block-mini">c_attn</span>
          <HandArrow />
          <span className="l3-ticket">q · k · v (6, 64)</span>
        </div>

        {!merged ? (
          <div className="l3-split-wrap">
            <div className="l3-split-left">
              <div className="l3-unpacked">
                <span className="l3-unpacked-bracket" aria-hidden="true">
                  one row unpacked: 4 × 16
                </span>
                <div
                  className="l3-row-strip"
                  role="img"
                  aria-label={`One row of mat unpacked into four coloured sections of 16 numbers: ${HEADS.map(
                    (hd) => hd.name
                  ).join(", ")}.`}
                >
                  {HEADS.map((hd, h) => (
                    <Fragment key={hd.letter}>
                      <div className="l3-row-sec" style={{ "--l3-lamp": hd.lamp } as CSSProperties}>
                        {Array.from({ length: 16 }, (_, j) => {
                          const v = U[5][h * 16 + j];
                          const hgt = Math.round(6 + Math.min(14, Math.abs(v) * 4.6));
                          return (
                            <span
                              key={j}
                              className="l3-row-tick"
                              style={{ height: `${hgt}px`, backgroundColor: hexA(hd.lamp, 0.85) }}
                            />
                          );
                        })}
                      </div>
                      {h < 3 && <CutMark />}
                    </Fragment>
                  ))}
                </div>
              </div>
              <div className="l3-split-drop" aria-hidden="true">
                {HEADS.map((_, h) => (
                  <HandArrow key={h} className="l3-drop-arrow" />
                ))}
              </div>
              <div className="l3-slabs">
                {HEADS.map((hd, h) => (
                  <div key={hd.letter} className="l3-slab-row">
                    <div
                      className="l3-slab"
                      role="img"
                      aria-label={`${hd.name} slab, 6 rows by 16 numbers, ready to merge`}
                      style={{ "--l3-lamp": hd.lamp } as CSSProperties}
                    >
                      <Slab h={h} />
                    </div>
                    <span className="l3-slab-label">
                      {hd.name} (6, 16)
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="l3-split-right">
              <div className="l3-cont-dash" aria-hidden="true">
                <span className="l3-dash-arrow" />
                <div className="l3-cproj is-dashed">
                  <span className="l3-cproj-name">c_proj</span>
                  <span className="l3-cproj-dim">64 × 64</span>
                </div>
                <span className="l3-dash-arrow" />
                <div className="l3-ticket is-dashed">out (6, 64)</div>
              </div>
              <p className="l3-pencil-note">
                <span className="l3-flag-arrow" aria-hidden="true">
                  ↳
                </span>{" "}
                c_proj waits for the merge
              </p>
            </div>
          </div>
        ) : (
          <div className="l3-merge-wrap">
            <div className="l3-merge-left">
              <div className="l3-merge-bracket" aria-hidden="true">
                concat → (T, 64)
              </div>
              <div className="l3-merged-line">
                <div
                  className="l3-merged"
                  role="img"
                  aria-label="Four heads zipped into one merged slab of 6 rows by 64 numbers, with four coloured quarters."
                >
                  {HEADS.map((hd, h) => (
                    <div
                      key={hd.letter}
                      className="l3-quarter"
                      style={
                        {
                          "--l3-lamp": hd.lamp,
                          "--l3-zip-from": `${(h - 1.5) * 8}px`,
                        } as CSSProperties
                      }
                    >
                      <span className="l3-quarter-grid" />
                    </div>
                  ))}
                  <svg className="l3-zip" viewBox="0 0 260 78" aria-hidden="true" focusable="false">
                    <path
                      d="M 130 2 V 66"
                      pathLength={1}
                      fill="none"
                      stroke="#5f574d"
                      strokeWidth="1.6"
                      strokeDasharray="4 4"
                    />
                    <rect x="126" y="64" width="8" height="11" rx="2" fill="#F6D64A" stroke="#23201C" strokeWidth="1.2" />
                    <circle cx="130" cy="71" r="1.4" fill="#23201C" />
                  </svg>
                </div>
                <ShapeTag className="l3-merged-tag">(6, 64)</ShapeTag>
              </div>
            </div>

            <div className="l3-merge-right">
              <HandArrow className="l3-merge-arrow" />
              <div className="l3-cproj is-solid">
                <span className="l3-cproj-name">c_proj</span>
                <span className="l3-cproj-dim">64 × 64</span>
                <span className="l3-threads" aria-hidden="true">
                  {HEADS.map((hd) => (
                    <span key={hd.letter} style={{ backgroundColor: hd.lamp }} />
                  ))}
                </span>
              </div>
              <HandArrow className="l3-merge-arrow l3-merge-arrow-2" />
              <div className="l3-out-ticket" aria-label="out, 6 by 64, freshly stamped">
                out (6, 64)
              </div>
            </div>
            <p className="l3-pencil-note l3-merge-note">
              each output number hears all four heads
            </p>
          </div>
        )}
      </div>

      {/* Shape lane — compact mobile */}
      <div className="l3-lane-mobile">
        <div className="l3-trail">
          <span>(6, 64)</span>
          <span aria-hidden="true">→</span>
          <span>(6, 4, 16)</span>
          <span aria-hidden="true">→</span>
          <span>(6, 64)</span>
          <span aria-hidden="true">→</span>
          <span>c_proj</span>
          <span aria-hidden="true">→</span>
          <span>(6, 64)</span>
        </div>
        {!merged ? (
          <div className="l3-msplit">
            {HEADS.map((hd) => (
              <div
                key={hd.letter}
                className="l3-mbar"
                style={{ "--l3-lamp": hd.lamp } as CSSProperties}
                aria-hidden="true"
              >
                <span className="l3-mbar-name">{hd.name} (6, 16)</span>
                <span className="l3-mbar-tag">×6 rows · 16</span>
              </div>
            ))}
            <p className="l3-pencil-note">c_proj waits for the merge</p>
          </div>
        ) : (
          <div className="l3-mmerge">
            <div className="l3-mbar-merged" aria-hidden="true">
              {HEADS.map((hd) => (
                <span key={hd.letter} style={{ backgroundColor: hexA(hd.lamp, 0.75) }} />
              ))}
            </div>
            <HandArrow />
            <div className="l3-mcproj">
              c_proj <span>64 × 64</span>
            </div>
            <HandArrow />
            <div className="l3-mout">out (6, 64)</div>
            <p className="l3-pencil-note">each output number hears all four heads</p>
          </div>
        )}
      </div>

      {merged && (
        <p className="l3-body l3-merge-para">
          Side by side, the four answers make <Py>(T, 64)</Py> again. <Py>c_proj</Py> mixes them so each output
          number hears all four heads.
        </p>
      )}

      <div className="l3-code">
        <CodeBlock code={FOUR_HEADS_CODE} label="four_heads.py" output={FOUR_HEADS_OUTPUT} />
        <p className="l3-code-note">
          <Py>np.concatenate(gs, axis=-1)</Py> is the merge: the four <Py>(B, T, 16)</Py> blocks sit side by side,
          not averaged. <Py>merged @ c_proj_w</Py> is the learned 64 × 64 mix (64 × 64 + 64 = 4,160 parameters
          with its bias). This snippet's weights are bias-free stand-ins; 3.3 restores the biases.
        </p>
      </div>

      <p className="l3-body l3-bridge">Four heads, twenty lines. Time to read the whole function.</p>

      {/* Reading log */}
      <section className="l3-log" aria-label="Reading log">
        <div className="l3-log-head">
          <h3 className="l3-log-title">Reading log</h3>
          {allDone && (
            <span className="l3-log-done" role="status" aria-live="polite">
              <svg viewBox="0 0 24 22" aria-hidden="true" focusable="false">
                <path
                  d="M3 11.5 C 6 13.5, 8.2 16.5, 9.8 19 C 13 12.5, 17.5 6.5, 22 3.5"
                  fill="none"
                  stroke="#3F7A55"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              All four habits logged.
            </span>
          )}
        </div>
        <p className="l3-check-prompt">Fill in each lamp's habit from its pattern.</p>
        <p className="l3-pencil-note l3-log-margin">rows ask, columns answer</p>

        {HEADS.map((hd, i) => {
          const val = picks[i];
          const answered = val !== "";
          const right = answered && Number(val) === HABIT_CORRECT[i];
          const fb = !answered ? "" : right ? HABIT_FEEDBACK[i].right : HABIT_FEEDBACK[i].wrong;
          const selId = `l3-habit-${i}`;
          return (
            <div key={hd.letter} className="l3-log-row">
              <div className="l3-log-line">
                <label
                  className="l3-log-label"
                  htmlFor={selId}
                  style={{ "--l3-lamp": hd.lamp } as CSSProperties}
                >
                  {`Lamp ${hd.letter} mostly reads`}
                </label>
                <select
                  id={selId}
                  className={`l3-select${answered ? " is-answered" : ""}`}
                  value={val}
                  aria-label={`Lamp ${hd.letter}'s habit`}
                  onChange={(e) => pickHabit(i, e.target.value)}
                >
                  <option value="">choose one</option>
                  {HABIT_OPTIONS.map((opt, oi) => (
                    <option key={oi} value={String(oi)}>
                      {opt}
                    </option>
                  ))}
                </select>
                <PatternTile h={i} mini className="l3-log-tile" />
              </div>
              <p
                className={`l3-log-fb g-feedback${right ? " g-feedback-good" : answered ? " g-feedback-nudge" : ""}`}
                aria-live="polite"
              >
                {fb}
              </p>
            </div>
          );
        })}
      </section>
    </div>
  );
}
