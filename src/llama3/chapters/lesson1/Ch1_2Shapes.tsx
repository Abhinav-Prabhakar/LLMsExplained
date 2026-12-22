import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { TINY } from "../../data";
import {
  PANELS,
  SHAPE_CHIPS,
  SHAPES_CODE,
  SHAPES_OUTPUT,
  RoughPaths,
  TickMark,
  Tok,
  panelSentence,
  shapeFor,
  type ShapeChip,
} from "./parts";
import "./lesson.css";

const REVEAL_TEXT =
  "Right: w_gate lifts each 64-wide row to the 176-wide SwiGLU hidden size, the same shape as x @ w_up.";

const CHECK_LINK_PATHS = roughArrow(12, 38, 24, 6, {
  seed: "ll12-check-link",
  stroke: "#2f5d8c",
  strokeWidth: 2,
  roughness: 1.6,
});

function RightArrow() {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 28 14" className="ll1-12-conn-svg">
      <path
        d="M2 7 H21"
        fill="none"
        stroke="#2f5d8c"
        strokeWidth="2"
        strokeLinecap="round"
        strokeDasharray="4 4"
      />
      <path d="M17 3 23 7 17 11" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function DownArrow() {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 14 28" className="ll1-12-conn-svg">
      <path
        d="M7 2 V21"
        fill="none"
        stroke="#2f5d8c"
        strokeWidth="2"
        strokeLinecap="round"
        strokeDasharray="4 4"
      />
      <path d="M3 17 7 23 11 17" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function Ch1_2Shapes() {
  const reduce = usePrefersReducedMotion();
  const [b, setB] = useState<1 | 2>(2);
  const [t, setT] = useState<3 | 5>(5);
  const [active, setActive] = useState(1);
  const [reached, setReached] = useState(1);
  const [newlySeated, setNewlySeated] = useState<number | null>(null);
  const [instant, setInstant] = useState(false);
  const [sceneStatus, setSceneStatus] = useState(panelSentence(1, 2, 5));

  const [checkPick, setCheckPick] = useState<ShapeChip | null>(null);
  const [checkSolved, setCheckSolved] = useState(false);
  const [checkTick, setCheckTick] = useState(0);
  const [wrong, setWrong] = useState<{ chip: ShapeChip; tick: number } | null>(null);

  const activePanel = PANELS[active - 1];

  const onToggleB = (on: boolean) => {
    const nextB: 1 | 2 = on ? 2 : 1;
    setB(nextB);
    setInstant(false);
    const s = shapeFor(active, nextB, t);
    setSceneStatus(
      `B = ${nextB}, T = ${t}. ${activePanel.name}: shape ${s}. B and T change the front slots; head, hidden and vocab sizes stay fixed.`
    );
  };

  const onToggleT = (on: boolean) => {
    const nextT: 3 | 5 = on ? 5 : 3;
    setT(nextT);
    setInstant(false);
    const s = shapeFor(active, b, nextT);
    setSceneStatus(
      `B = ${b}, T = ${nextT}. ${activePanel.name}: shape ${s}. B and T change the front slots; head, hidden and vocab sizes stay fixed.`
    );
  };

  const nextPanel = () => {
    setInstant(false);
    if (active === 6) {
      setActive(1);
      setNewlySeated(null);
      setSceneStatus(panelSentence(1, b, t));
      return;
    }
    const n = active + 1;
    setActive(n);
    setNewlySeated(n > reached ? n : null);
    setReached((r) => Math.max(r, n));
    setSceneStatus(panelSentence(n, b, t));
  };

  const jumpTo = (id: number) => {
    setInstant(false);
    setActive(id);
    setNewlySeated(id > reached ? id : null);
    setReached((r) => Math.max(r, id));
    setSceneStatus(panelSentence(id, b, t));
  };

  const resetStrip = () => {
    setB(2);
    setT(5);
    setActive(1);
    setReached(1);
    setNewlySeated(null);
    setInstant(true);
    setSceneStatus("Back to panel 1, ids: shape (2, 5).");
  };

  const tapChip = (chip: ShapeChip) => {
    setCheckPick(chip);
    if (chip === "(T, 176)") {
      setCheckSolved(true);
    } else if (!checkSolved) {
      setWrong({ chip, tick: (wrong?.tick ?? 0) + 1 });
    }
    setCheckTick((n) => n + 1);
  };

  const wrongNudge =
    !checkSolved && checkPick && checkPick !== "(T, 176)" ? checkPick : null;
  const checkAnnouncement = checkSolved
    ? REVEAL_TEXT
    : wrongNudge === "(T, 64)"
      ? "That's the row going in. w_gate widens it to 176."
      : wrongNudge === "(T, 32)"
        ? "That's K/V's width. The gate widens the row to 176."
        : "";

  return (
    <div
      className={`ll1-root ll1-c12${reduce ? " ll1-12-no-motion" : ""}${instant ? " ll1-is-instant" : ""}`}
    >
      <p className="ll1-hand-line">Follow the route panel by panel.</p>

      <div className="ll1-12-controls">
        <div className="ll1-12-toggles">
          <div className="ll1-12-toggle">
            <Toggle
              id="ll1-12-toggle-b"
              label="Batch prompts"
              checked={b === 2}
              onChange={onToggleB}
              offText="B = 1"
              onText="B = 2"
            />
          </div>
          <div className="ll1-12-toggle">
            <Toggle
              id="ll1-12-toggle-t"
              label="Sequence seats"
              checked={t === 5}
              onChange={onToggleT}
              offText="T = 3"
              onText="T = 5"
            />
          </div>
          <span className="ll1-12-margin-note">B = prompts, T = seats</span>
        </div>
        <div className="ll1-12-buttons">
          <button type="button" className="ll1-12-btn ll1-12-next" onClick={nextPanel}>
            {active === 6 ? "Start over" : "Next panel →"}
          </button>
          <button type="button" className="ll1-12-btn ll1-12-reset" onClick={resetStrip}>
            Reset strip
          </button>
        </div>
      </div>

      <section className="ll1-12-map" aria-label="Folded route map with paper sleeves">
        <div className="ll1-12-grid">
          <span className="ll1-12-crease ll1-12-crease-a" aria-hidden="true" />
          <span className="ll1-12-crease ll1-12-crease-b" aria-hidden="true" />

          {PANELS.map((p) => {
            const isActive = active === p.id;
            const visited = reached >= p.id;
            const shape = shapeFor(p.id, b, t);
            return (
              <article
                key={p.id}
                className={`ll1-12-panel ll1-12-panel-${p.id}${isActive ? " ll1-is-active" : ""}${visited ? " ll1-is-visited" : ""}`}
              >
                {isActive && (
                  <span className="ll1-12-flag" aria-hidden="true">
                    you are here
                    <svg viewBox="0 0 16 18" className="ll1-12-flag-pin" focusable="false">
                      <path d="M8 10 V17" stroke="#23201c" strokeWidth="1.5" strokeLinecap="round" />
                      <circle cx="8" cy="6.4" r="5" fill="#c8462f" stroke="#23201c" strokeWidth="1.3" />
                      <circle cx="6.4" cy="4.9" r="1.3" fill="#f7d9d1" opacity="0.9" />
                    </svg>
                  </span>
                )}

                <button
                  type="button"
                  className="ll1-12-panel-head"
                  aria-current={isActive ? "step" : undefined}
                  aria-label={`Panel ${p.id}: ${p.name}, symbolic shape ${p.symbolic}`}
                  onClick={() => jumpTo(p.id)}
                >
                  <span className="ll1-12-num">{p.id}</span>
                  <span className="ll1-12-name">{p.name}</span>
                  <span className="ll1-12-symbolic">{p.symbolic}</span>
                </button>

                <div className="ll1-12-panel-body">
                  <div className="ll1-12-formula">{p.formula}</div>
                  <p className="ll1-12-job">{p.job}</p>
                  {p.note && (
                    <p className={`ll1-12-note${p.id === 4 ? " ll1-is-red" : ""}`}>{p.note}</p>
                  )}

                  <div className="ll1-12-sleeve-row">
                    <div
                      className={`ll1-12-sleeve${visited ? " ll1-is-filled" : ""}`}
                      role="img"
                      aria-label={
                        visited ? `Seated shape tag ${shape}` : "Empty sleeve, dotted slip with question mark"
                      }
                    >
                      {visited ? (
                        <span className={`ll1-12-tag${newlySeated === p.id ? " ll1-is-new" : ""}`}>
                          <span key={shape} className="ll1-12-tag-text">
                            {shape}
                          </span>
                        </span>
                      ) : (
                        <span className="ll1-12-ghost" aria-hidden="true">
                          ?
                        </span>
                      )}
                      <span className="ll1-12-pocket" aria-hidden="true" />
                    </div>
                    {p.id === 1 && (
                      <span className="ll1-12-slide-note" aria-hidden="true">
                        <span>shape tags slide in</span>
                        <svg focusable="false" viewBox="0 0 24 30" className="ll1-12-slide-arrow">
                          <path d="M18 4 C 14 12, 9 18, 9 26" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" />
                          <path d="M4 20 9 27 15 22" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      </span>
                    )}
                  </div>
                </div>

                {(p.id === 1 || p.id === 2 || p.id === 4 || p.id === 5) && (
                  <span className="ll1-12-conn-r" aria-hidden="true">
                    <RightArrow />
                  </span>
                )}
                {p.id <= 5 && (
                  <span className="ll1-12-conn-d" aria-hidden="true">
                    <DownArrow />
                  </span>
                )}
              </article>
            );
          })}

          <div className="ll1-12-bend ll1-12-bend-a" aria-hidden="true">
            <svg viewBox="0 0 100 36" preserveAspectRatio="none" className="ll1-12-bend-svg">
              <path
                d="M 84 0 V 17 H 16 V 33"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="2"
                strokeDasharray="5 5"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
            <span className="ll1-12-bend-head">
              <span className="ll1-12-bend-chevron" />
            </span>
            <span className="ll1-12-fold-tag">fold</span>
          </div>

          <div className="ll1-12-bend ll1-12-bend-b" aria-hidden="true">
            <svg viewBox="0 0 100 36" preserveAspectRatio="none" className="ll1-12-bend-svg">
              <path
                d="M 75 0 V 17 H 25 V 33"
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="2"
                strokeDasharray="5 5"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
            <span className="ll1-12-bend-head">
              <span className="ll1-12-bend-chevron" />
            </span>
            <span className="ll1-12-fold-tag">fold</span>
          </div>
        </div>
      </section>

      <p className="ll1-sr-only" aria-live="polite">
        {sceneStatus}
      </p>

      <section className="ll1-12-check" aria-label="Check yourself: the shape that seats in w_gate's sleeve">
        <div className="ll1-12-slip">
          <span className="ll1-12-slip-tape" aria-hidden="true" />
          <div className="ll1-12-check-link" aria-hidden="true">
            <RoughPaths paths={CHECK_LINK_PATHS} viewBox="0 0 36 44" className="ll1-12-check-link-svg" />
          </div>
          <p className="ll1-12-check-prompt">
            Five seats, one prompt: tap the shape that slides into <Tok>w_gate</Tok>&apos;s sleeve.
          </p>
          <div className="ll1-12-slip-row">
            <div className="ll1-12-slip-sleeve-wrap">
              <span className="ll1-12-slip-label">one prompt only — B dropped</span>
              <span className="ll1-12-slip-label ll1-12-slip-label-b">w_gate → (T, __)</span>
              <div
                className={`ll1-12-slip-sleeve${checkSolved ? " ll1-is-filled" : ""}`}
                role="img"
                aria-label={checkSolved ? "Seated shape tag (T, 176)" : "Dotted sleeve waiting for a shape"}
              >
                {checkSolved && (
                  <span key="seated" className="ll1-12-slip-tag">
                    (T, 176)
                  </span>
                )}
                <span className="ll1-12-slip-pocket" aria-hidden="true" />
              </div>
            </div>

            <div className="ll1-12-chips" role="group" aria-label="Choose the shape for w_gate">
              {SHAPE_CHIPS.map((chip) => {
                const picked = checkPick === chip;
                const isCorrect = chip === "(T, 176)";
                const quivering = !checkSolved && wrong?.chip === chip;
                return (
                  <button
                    key={chip}
                    type="button"
                    className={`ll1-12-chip${picked ? " ll1-is-picked" : ""}${checkSolved && isCorrect ? " ll1-is-correct" : ""}`}
                    aria-pressed={picked}
                    onClick={() => tapChip(chip)}
                  >
                    <span
                      key={quivering ? `quiver-${wrong?.tick}` : "steady"}
                      className={`ll1-12-chip-inner${quivering ? " ll1-is-quivering" : ""}`}
                    >
                      {chip}
                      {checkSolved && isCorrect && <TickMark />}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {wrongNudge && (
            <div className="ll1-12-nudge">
              <svg aria-hidden="true" focusable="false" viewBox="0 0 36 28" className="ll1-12-nudge-arrow">
                <path d="M4 24 C 10 16, 18 11, 31 7" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" />
                <path d="M24 4 32 7 27 14" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span className="ll1-12-nudge-text">
                {wrongNudge === "(T, 64)" ? (
                  <>
                    That&apos;s the row going in. <Tok>w_gate</Tok> widens it to 176.
                  </>
                ) : (
                  <>That&apos;s K/V&apos;s width. The gate widens the row to 176.</>
                )}
              </span>
            </div>
          )}

          {checkSolved && (
            <p className="ll1-12-reveal">
              <TickMark />
              <span>
                Right: <Tok>w_gate</Tok> lifts each {TINY.dModel}-wide row to the {TINY.hidden}-wide
                SwiGLU hidden size, the same shape as <Tok>x @ w_up</Tok>.
              </span>
            </p>
          )}

          <div className="ll1-sr-only" aria-live="polite">
            <span key={checkTick}>{checkAnnouncement}</span>
          </div>
        </div>
      </section>

      <div className="ll1-prose">
        <p>B prompts ride in front; T seats follow. Only the last axes widen as the road turns.</p>
        <p>
          RoPE turns pairs inside each {TINY.headDim}-number head; GQA keeps just {TINY.kvHeads} KV
          heads and copies them later.
        </p>
        <p className="ll1-bridge">Six stops, one machine. Next: its parts list, weighed.</p>
      </div>

      <section className="ll1-code" aria-label="Python: shapes along the pipeline">
        <CodeBlock label="shapes.py" code={SHAPES_CODE} output={SHAPES_OUTPUT} highlightLines={[12, 13]} />
        <ul className="ll1-points">
          <li>
            <Py>q = (x @ wq).reshape(B, T, H, D)</Py> — same 64 numbers per seat, split into{" "}
            {TINY.heads} heads of {TINY.headDim}.
          </li>
          <li>
            <Py>k = (x @ wk).reshape(B, T, KV, D)</Py> — only {TINY.kvHeads} KV heads: GQA&apos;s
            narrower turn.
          </li>
        </ul>
      </section>
    </div>
  );
}
