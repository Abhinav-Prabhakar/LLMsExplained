import { useEffect, useId, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py } from "../../kit/ui";
import { roughEllipse, roughLine, type PathSpec } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { EndSwitch, RoughPaths, Tok, hexA } from "./parts";
import {
  MASKED_CODE,
  MASKED_OUTPUT,
  S_SCALED,
  TOKENS,
  W_MASK,
  W_UNMASKED_ROW2,
  tokenAria,
} from "./data";
import "./lesson.css";

type Phase = "scores" | "weights";

// Folding screen geometry in a 300 x 264 viewBox (six 50 x 44 cells).
const STAIR_POINTS = "50,0 300,0 300,220 250,220 250,176 200,176 200,132 150,132 150,88 100,88 100,44 50,44";

const PANELS = [
  { x: 50, w: 60, fill: "#dbc59f" },
  { x: 110, w: 65, fill: "#e3cea9" },
  { x: 175, w: 65, fill: "#d6be94" },
  { x: 240, w: 60, fill: "#dfc9a2" },
];

interface ScreenParts {
  slats: PathSpec[];
  folds: PathSpec[];
  outline: PathSpec[];
  hinges: { x: number; y: number }[];
}

function buildScreen(): ScreenParts {
  const slats: PathSpec[] = [];
  for (let y = 11; y < 220; y += 11) {
    slats.push(
      ...roughLine(49, y, 301, y, {
        seed: `mask-slat-${y}`,
        stroke: "#8a6f4a",
        strokeWidth: 1.1,
        roughness: 1.5,
      })
    );
  }
  const folds = [110, 175, 240].flatMap((x) =>
    roughLine(x, 0, x, 264, {
      seed: `mask-fold-${x}`,
      stroke: "#6b5233",
      strokeWidth: 2.1,
      roughness: 1.1,
    })
  );
  const edges: [number, number, number, number][] = [
    [50, 0, 300, 0],
    [300, 0, 300, 220],
    [300, 220, 250, 220],
    [250, 220, 250, 176],
    [250, 176, 200, 176],
    [200, 176, 200, 132],
    [200, 132, 150, 132],
    [150, 132, 150, 88],
    [150, 88, 100, 88],
    [100, 88, 100, 44],
    [100, 44, 50, 44],
    [50, 44, 50, 0],
  ];
  const outline = edges.flatMap(([x1, y1, x2, y2], i) =>
    roughLine(x1, y1, x2, y2, {
      seed: `mask-edge-${i}`,
      stroke: "#5f4a2d",
      strokeWidth: 2,
      roughness: 1.4,
    })
  );
  const hinges = [
    { x: 110, y: 20 },
    { x: 110, y: 58 },
    { x: 175, y: 20 },
    { x: 175, y: 104 },
    { x: 240, y: 20 },
    { x: 240, y: 150 },
  ];
  return { slats, folds, outline, hinges };
}

const SCREEN = buildScreen();

function ScreenOverlay({ clipId, className = "" }: { clipId: string; className?: string }) {
  return (
    <svg
      className={`l3-screen ${className}`.trim()}
      viewBox="0 0 300 264"
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      <defs>
        <clipPath id={clipId}>
          <polygon points={STAIR_POINTS} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${clipId})`}>
        <polygon points={STAIR_POINTS} fill="#d9c39c" opacity="0.94" />
        {PANELS.map((p) => (
          <rect key={p.x} x={p.x} y={0} width={p.w} height={264} fill={p.fill} opacity="0.92" />
        ))}
        <RoughPaths paths={SCREEN.slats} />
        <RoughPaths paths={SCREEN.folds} />
        {SCREEN.hinges.map((h, i) => (
          <circle key={i} cx={h.x} cy={h.y} r="3" fill="#c79a3a" stroke="#6b5233" strokeWidth="1.1" />
        ))}
        <RoughPaths paths={SCREEN.outline} />
      </g>
    </svg>
  );
}

function rowPairs(row: number, phase: Phase): string {
  return TOKENS.slice(0, row + 1)
    .map((w, c) => `${w} ${phase === "weights" ? W_MASK[row][c].toFixed(3) : S_SCALED[row][c].toFixed(1)}`)
    .join(", ");
}

function rowAnnouncement(row: number, phase: Phase): string {
  if (row === 0) return "the 0 is asking. Only itself is allowed, so its weight is 1.000.";
  if (phase === "scores") return `Before softmax, ${TOKENS[row]}: ${rowPairs(row, "scores")}; future cells hidden.`;
  return `After softmax, ${TOKENS[row]}: ${rowPairs(row, "weights")}. Sum 1.000.`;
}

export default function Ch3_1Mask() {
  const [row, setRow] = useState(2);
  const [phase, setPhase] = useState<Phase>("scores");
  const [status, setStatus] = useState("");
  const [cgFocus, setCgFocus] = useState({ r: 3, c: 0 });
  const [cgSolved, setCgSolved] = useState(false);
  const [cgFold, setCgFold] = useState<{ r: number; c: number } | null>(null);
  const [cgFb, setCgFb] = useState<"" | "correct" | "written" | "self" | "other">("");
  const [cgWrong, setCgWrong] = useState<{ r: number; c: number } | null>(null);
  const rowRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const cellRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const wrongTimer = useRef<number | null>(null);
  const reduced = usePrefersReducedMotion();
  const rawId = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const clipId = `l3-clip-${rawId}`;

  const scaleRing = useMemo(
    () => roughEllipse(13, 12, 26, 22, { seed: "l3-scale-ring", stroke: "#C8462F", strokeWidth: 1.7, roughness: 1.8 }),
    []
  );

  useEffect(
    () => () => {
      if (wrongTimer.current !== null) window.clearTimeout(wrongTimer.current);
    },
    []
  );

  const pickRow = (r: number) => {
    setRow(r);
    setStatus(rowAnnouncement(r, phase));
  };

  const onRowsKey = (e: KeyboardEvent<HTMLDivElement>) => {
    let next = row;
    if (e.key === "ArrowDown") next = Math.min(5, row + 1);
    else if (e.key === "ArrowUp") next = Math.max(0, row - 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 5;
    else return;
    e.preventDefault();
    pickRow(next);
    rowRefs.current[next]?.focus();
  };

  const pickPhase = (next: boolean) => {
    const nextPhase: Phase = next ? "weights" : "scores";
    if (nextPhase === phase) return;
    setPhase(nextPhase);
    setStatus(rowAnnouncement(row, nextPhase));
  };

  const showGhost = row === 2 && phase === "weights";

  const gridAria = (() => {
    const phaseText = phase === "weights" ? "after softmax, weights" : "before softmax, scaled scores";
    const vals = TOKENS.map((w, c) => {
      if (c > row) return `${w} ${phase === "weights" ? "zero (hidden)" : "hidden"}`;
      return `${w} ${phase === "weights" ? W_MASK[row][c].toFixed(2) : S_SCALED[row][c].toFixed(1)}`;
    }).join(", ");
    return `Query row ${TOKENS[row]} (${row}), ${phaseText}. ${vals}.`;
  })();

  const pickCell = (r: number, c: number) => {
    if (cgSolved) return;
    setCgFocus({ r, c });
    if (wrongTimer.current !== null) {
      window.clearTimeout(wrongTimer.current);
      wrongTimer.current = null;
    }
    if (r === 3 && (c === 4 || c === 5)) {
      setCgSolved(true);
      setCgFold({ r, c });
      setCgFb("correct");
      setCgWrong(null);
      return;
    }
    if (r === 3 && c <= 2) setCgFb("written");
    else if (r === 3 && c === 3) setCgFb("self");
    else setCgFb("other");

    if (reduced) {
      setCgWrong(null);
    } else {
      setCgWrong({ r, c });
      wrongTimer.current = window.setTimeout(() => {
        setCgWrong(null);
        wrongTimer.current = null;
      }, 460);
    }
  };

  const onCellKey = (e: KeyboardEvent<HTMLButtonElement>, r: number, c: number) => {
    let nr = r;
    let nc = c;
    if (e.key === "ArrowRight") nc = Math.min(5, c + 1);
    else if (e.key === "ArrowLeft") nc = Math.max(0, c - 1);
    else if (e.key === "ArrowDown") nr = Math.min(5, r + 1);
    else if (e.key === "ArrowUp") nr = Math.max(0, r - 1);
    else if (e.key === "Home") nc = 0;
    else if (e.key === "End") nc = 5;
    else return;
    e.preventDefault();
    setCgFocus({ r: nr, c: nc });
    cellRefs.current[`${nr}-${nc}`]?.focus();
  };

  const cgFbClass = cgFb === "correct" ? "g-feedback-good" : cgFb ? "g-feedback-nudge" : "";

  return (
    <div className={`l3-root l3-mask${phase === "weights" ? " is-weights" : ""}`}>
      <p className="l3-sr" role="status" aria-live="polite">
        {status}
      </p>

      <h2 className="l3-scene-head">A writer can't read what it hasn't written yet.</h2>

      {/* Scale strip */}
      <div className="l3-scale-strip">
        <div className="l3-scale-wide" role="img" aria-label="Raw 5.6 divided by root 16 equals divided by 4, scaled 1.4. Root 16 equals 4. Scores = q dot k transpose divided by 4.">
          <span className="l3-scale-term">raw 5.6</span>
          <span className="l3-scale-arrow" aria-hidden="true">
            →
          </span>
          <span className="l3-scale-expr">
            ÷ √16 = ÷{" "}
            <span className="l3-ring4">
              4
              <svg viewBox="0 0 26 24" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughPaths paths={scaleRing} />
              </svg>
            </span>
          </span>
          <span className="l3-scale-stamp" aria-hidden="true">
            √16 = 4
          </span>
          <span className="l3-scale-arrow" aria-hidden="true">
            →
          </span>
          <span className="l3-scale-term">scaled 1.4</span>
          <span className="l3-scale-cap">scores = q · kᵀ ÷ 4</span>
        </div>
        <div className="l3-scale-tight" role="img" aria-label="Raw 5.6 divided by root 16, which is divided by 4, equals 1.4.">
          raw 5.6 ÷ √16 (= ÷ 4) → 1.4
        </div>
      </div>

      <p className="l3-body">
        Each head compares 16-number slices of <Py>q</Py> and <Py>k</Py>, so divide by √16 = 4. That keeps softmax
        from turning jumpy.
      </p>

      <EndSwitch
        title={`Softmax: ${phase === "weights" ? "after weights" : "before scores"}`}
        leftLabel="before softmax"
        rightLabel="after softmax"
        leftCaption="scores"
        rightCaption="weights"
        checked={phase === "weights"}
        onChange={pickPhase}
        ariaLabel={`Softmax: ${phase === "weights" ? "after weights" : "before scores"}`}
      />

      <div className="l3-main">
        <div className="l3-grid-side">
          <p className="l3-grid-note-mobile">rows ask · columns answer</p>
          <div className="l3-grid">
            <div className="l3-grid-labels">
              <div className="l3-grid-corner">rows ask · columns answer</div>
              <div className="l3-grid-btns" role="group" aria-label="Choose the query row" onKeyDown={onRowsKey}>
                {TOKENS.map((word, i) => (
                  <button
                    key={i}
                    ref={(el) => {
                      rowRefs.current[i] = el;
                    }}
                    type="button"
                    className={`l3-rowbtn${row === i ? " is-on" : ""}`}
                    aria-pressed={row === i}
                    aria-label={`query row: ${tokenAria(i)}`}
                    onClick={() => pickRow(i)}
                  >
                    {word}
                    <sub className="l3-sub">{i}</sub>
                  </button>
                ))}
              </div>
            </div>

            <div className="l3-grid-cells" role="img" aria-label={gridAria}>
              <div className="l3-grid-head" aria-hidden="true">
                {TOKENS.map((_, c) => (
                  <span key={c} className="l3-colhead">
                    <Tok i={c} />
                  </span>
                ))}
              </div>
              <div className="l3-grid-body">
                <div
                  className="l3-grid-wash"
                  style={{ "--l3-row": row } as CSSProperties}
                  aria-hidden="true"
                />
                <ScreenOverlay clipId={clipId} />
                {TOKENS.map((_, r) =>
                  TOKENS.map((__, c) => {
                    const covered = c > r;
                    const allowed = !covered;
                    const w = W_MASK[r][c];
                    const isWeights = phase === "weights";
                    const alpha = 0.1 + 0.75 * w;
                    const text = covered
                      ? isWeights
                        ? "0"
                        : "−∞"
                      : isWeights
                        ? w.toFixed(2)
                        : S_SCALED[r][c].toFixed(1);
                    return (
                      <div
                        key={`${r}-${c}`}
                        className={`l3-cell${covered ? " is-covered" : ""}${r === row ? " is-row-on" : " is-dim"}${
                          allowed && isWeights && w >= 0.45 ? " is-light" : ""
                        }`}
                        style={
                          allowed && isWeights
                            ? ({ backgroundColor: hexA("#2F5D8C", alpha) } as CSSProperties)
                            : undefined
                        }
                        aria-hidden="true"
                      >
                        <span className="l3-cell-val">{text}</span>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
          <p className="l3-footnote">
            The grid writes −∞. The code writes <Py>-1e10</Py>.
          </p>
        </div>

        <aside className="l3-strip" aria-label={`Zoomed row for ${TOKENS[row]}`}>
          <p className="l3-strip-title">
            <Tok i={row} /> is asking
          </p>
          {row === 0 && <p className="l3-only-self">only itself is allowed</p>}
          <div className={`l3-strip-cols${showGhost ? " has-ghost" : ""}`}>
            {TOKENS.map((_, c) => {
              const hidden = c > row;
              const w = W_MASK[row][c];
              const isGhost = showGhost && c === 5;
              return (
                <div key={c} className={`l3-strip-col${hidden ? " is-hidden" : ""}${isGhost ? " is-ghost" : ""}`}>
                  <span className="l3-strip-word">
                    {hidden && (
                      <span className="l3-strip-screen" aria-hidden="true">
                        screen
                      </span>
                    )}
                    <span className={hidden ? "l3-word-screened" : ""}>
                      <Tok i={c} />
                    </span>
                  </span>
                  {phase === "weights" && (
                    <span className="l3-bar-track" aria-hidden="true">
                      {isGhost && (
                        <span
                          className="l3-ghost-bar"
                          style={{ height: `${W_UNMASKED_ROW2[5] * 100}%` }}
                        />
                      )}
                      {!hidden && w > 0 && (
                        <span
                          key={`${row}-${c}-bar`}
                          className={`l3-bar${w >= 0.45 ? " is-big" : ""}`}
                          style={{ height: `${w * 100}%` }}
                        />
                      )}
                    </span>
                  )}
                  <span className={`l3-strip-val${hidden ? " is-inf" : ""}`}>
                    {hidden
                      ? phase === "weights"
                        ? "0.000"
                        : "−∞"
                      : phase === "weights"
                        ? w.toFixed(3)
                        : S_SCALED[row][c].toFixed(1)}
                  </span>
                  {isGhost && <span className="l3-ghost-tag">no screen: 0.327</span>}
                </div>
              );
            })}
          </div>
          <div className="l3-strip-bracket-row" aria-hidden="true">
            <div
              className={`l3-strip-bracket${phase === "weights" ? " is-sum" : ""}`}
              style={{ "--l3-span": phase === "weights" ? row + 1 : 6 } as CSSProperties}
            >
              <span>{phase === "weights" ? "Σ = 1.000" : "scores = q · kᵀ ÷ 4"}</span>
            </div>
          </div>
          {showGhost && (
            <div className="l3-ghost-note">
              <svg viewBox="0 0 26 22" aria-hidden="true" focusable="false">
                <path
                  d="M4 19 C 8 9, 14 5, 22 4"
                  fill="none"
                  stroke="#C8462F"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
                <path d="M15.5 2 L22.5 4 L18 10" fill="none" stroke="#C8462F" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <p className="l3-body">No screen, sat would hand 0.327 to mat.</p>
            </div>
          )}
        </aside>
      </div>

      <p className="l3-body">
        A token reads itself and everything to its left. The screen hides the future, stamping those scores{" "}
        <Py>−∞</Py>; softmax hands them nothing.
      </p>

      <div className="l3-code">
        <CodeBlock code={MASKED_CODE} label="masked_softmax.py" output={MASKED_OUTPUT} />
        <p className="l3-code-note">
          <Py>k=1</Py> keeps the diagonal (a token may read itself) and masks only cells strictly to the right;
          renormalising after masking makes the allowed shares add back up to 1.
        </p>
      </div>

      <p className="l3-body l3-bridge">
        That was one 16-number slice. The same 64 numbers hold four.
      </p>

      {/* Check yourself — click the cell the screen must hide */}
      <section className="l3-check" aria-label="Check yourself">
        <p className="l3-check-prompt" id={`${clipId}-prompt`}>
          <Py>on</Py> is asking. Click one cell the screen must hide from it.
        </p>
        <span className="l3-cg-tag" aria-hidden="true">
          <Py>on</Py> is asking
        </span>
        <div className="l3-cg-wrap" role="grid" aria-labelledby={`${clipId}-prompt`}>
          <div className="l3-cg-head" role="row">
            <span className="l3-cg-corner" role="presentation" />
            {TOKENS.map((_, c) => (
              <span
                key={c}
                className="l3-cg-colhead"
                role="columnheader"
                aria-label={`${TOKENS[c]} ${c}`}
              >
                <Tok i={c} />
              </span>
            ))}
          </div>
          <div className="l3-cg-body" role="rowgroup">
            {cgSolved && (
              <div className="l3-cg-screenwrap" aria-hidden="true">
                <ScreenOverlay clipId={`${clipId}-cg`} />
              </div>
            )}
            {TOKENS.map((_, r) => (
              <div key={r} className={`l3-cg-row${r === 3 ? " is-ask" : ""}`} role="row">
                <span
                  className={`l3-cg-rowhead${r === 3 ? " is-ask" : ""}`}
                  role="rowheader"
                  aria-label={`${TOKENS[r]} ${r}`}
                >
                  <Tok i={r} />
                </span>
                {TOKENS.map((__, c) => {
                  const covered = r === 3 && c > r && cgSolved;
                  const isFold = cgSolved && cgFold?.r === r && cgFold?.c === c;
                  const isWiggle = cgWrong?.r === r && cgWrong?.c === c;
                  return (
                    <button
                      key={c}
                      ref={(el) => {
                        cellRefs.current[`${r}-${c}`] = el;
                      }}
                      type="button"
                      role="gridcell"
                      tabIndex={cgFocus.r === r && cgFocus.c === c ? 0 : -1}
                      className={`l3-cg-cell${r === 3 && c > 3 ? " is-future" : ""}${
                        cgSolved && c > r ? " is-covered" : ""
                      }${isFold ? " is-fold" : ""}${isWiggle ? " is-wiggle" : ""}`}
                      aria-label={`row ${TOKENS[r]}${TOKENS[r] === "the" ? ` ${r}` : ""}, column ${TOKENS[c]}${
                        TOKENS[c] === "the" ? ` ${c}` : ""
                      }, score ${S_SCALED[r][c].toFixed(1)}`}
                      onClick={() => pickCell(r, c)}
                      onKeyDown={(e) => onCellKey(e, r, c)}
                      onFocus={() => setCgFocus({ r, c })}
                    >
                      <span className="l3-cg-val">{covered ? "−∞" : S_SCALED[r][c].toFixed(1)}</span>
                      {isFold && <span className="l3-fold-mark" aria-hidden="true" />}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
        <p className={`l3-check-fb g-feedback ${cgFbClass}`} aria-live="polite">
          {cgFb === "correct" && (
            <>
              Yes. <Py>on</Py> may read the, cat, sat and itself. Nothing after it: the₄ and mat₅ are hidden.
            </>
          )}
          {cgFb === "written" && (
            <>
              That word is already written, so <Py>on</Py> may read it. Look to the right of <Py>on</Py>.
            </>
          )}
          {cgFb === "self" && (
            <>
              <Py>on</Py> may read itself. The screen only hides the words that come after it.
            </>
          )}
          {cgFb === "other" && (
            <>
              Stay in the <Py>on</Py> row; that is the token asking. Which cells sit right of its diagonal?
            </>
          )}
        </p>
      </section>
    </div>
  );
}
