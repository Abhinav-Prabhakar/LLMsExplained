import { Fragment, useRef, useState, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../kit/ui";
import {
  ATTENTION_LINES,
  BUGS,
  BUG_ORDER,
  LINE_NOTES,
  LINE_STAGE,
  STAGES,
  VERIFY_ANNOUNCE,
  VERIFY_RESULTS,
  type BugId,
  type StageDef,
} from "./data";
import "./lesson.css";

const STAIR_GLYPH =
  "M10 6 H35 V29 H29 V23 H23 V17 H17 V12 H10 Z";

function MintTick({ className = "" }: { className?: string }) {
  return (
    <svg className={`l3-mint-tick ${className}`.trim()} viewBox="0 0 22 20" aria-hidden="true" focusable="false">
      <path
        d="M3 10.5 C 5.6 12.4, 7.5 15, 8.8 17.2 C 11.6 11.4, 15.2 6.2, 19.2 3.4"
        fill="none"
        stroke="#3F7A55"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function StageGlyph({ id }: { id: number }) {
  switch (id) {
    case 1:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <path d="M11 5 H28 L31 8 V31 H11 Z" fill="#F6F0E3" stroke="#23201C" strokeWidth="1.6" strokeLinejoin="round" />
          <path d="M15 12 H27 M15 17 H27 M15 22 H24" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
          <path d="M15 26.5 H22" fill="none" stroke="#2F5D8C" strokeWidth="1.9" strokeLinecap="round" />
        </svg>
      );
    case 2:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <rect x="4.5" y="8" width="15" height="20" rx="2" fill="#F6F0E3" stroke="#23201C" strokeWidth="1.6" />
          <path d="M8 13 H16 M8 17 H16 M8 21 H14 M8 25 H12" fill="none" stroke="#6E675E" strokeWidth="1.2" strokeLinecap="round" />
          <path d="M22 18 H34 M29.5 13.5 L34.5 18 L29.5 22.5" fill="none" stroke="#23201C" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 3:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <path d="M20 3 V33" fill="none" stroke="#6E675E" strokeWidth="1.2" strokeDasharray="2.5 3" />
          <circle cx="13.5" cy="24.5" r="4.1" fill="none" stroke="#23201C" strokeWidth="1.6" />
          <circle cx="24.5" cy="24.5" r="4.1" fill="none" stroke="#23201C" strokeWidth="1.6" />
          <path d="M16.2 21.4 30 8 M21.8 21.4 6 8" fill="none" stroke="#C8462F" strokeWidth="1.7" strokeLinecap="round" />
        </svg>
      );
    case 4:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          {["#F6D64A", "#F4A3B8", "#8EC5E8", "#C2B0E6"].map((c, i) => (
            <rect key={c} x={4.5 + i * 9} y={5} width="5.5" height="12" rx="1.2" fill={c} stroke="#23201C" strokeWidth="1.1" />
          ))}
          <path
            d="M7.2 17 V25 M16.3 17 V25 M25.3 17 V25 M34.3 17 V25 M7.2 25 H34.3 M20.7 25 V33 M17 29.3 L20.7 33 L24.4 29.3"
            fill="none"
            stroke="#23201C"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 5: {
      const cells: [number, number][] = [
        [5, 4],
        [22, 4],
        [5, 19],
        [22, 19],
      ];
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          {cells.map(([x, y], i) => (
            <g key={i}>
              <rect x={x} y={y} width="13" height="12.5" rx="1" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.1" />
              <path
                d={`M${x + 4.33} ${y} V${y + 12.5} M${x + 8.66} ${y} V${y + 12.5} M${x} ${y + 4.15} H${x + 13} M${x} ${y + 8.3} H${x + 13}`}
                fill="none"
                stroke="#6E675E"
                strokeWidth="0.75"
              />
              <circle cx={x + [2.2, 6.5, 10.8, 6.5][i]} cy={y + [2.1, 6.2, 8.3, 10.4][i]} r="1.35" fill="#C8462F" />
            </g>
          ))}
        </svg>
      );
    }
    case 6:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <path d={STAIR_GLYPH} fill="#E3CEA9" stroke="#5F4A2D" strokeWidth="1.6" strokeLinejoin="round" />
          <path
            d="M16.5 6 V18 M23 6 V24 M29 6 V29"
            fill="none"
            stroke="#8A6F4A"
            strokeWidth="1.3"
          />
          <circle cx="16.5" cy="9" r="1.2" fill="#C79A3A" />
          <circle cx="23" cy="12" r="1.2" fill="#C79A3A" />
          <circle cx="29" cy="15" r="1.2" fill="#C79A3A" />
        </svg>
      );
    case 7:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <rect x="4" y="13" width="32" height="11" rx="2" fill="#F6F0E3" stroke="#23201C" strokeWidth="1.6" />
          <path
            d="M8 13 V18 M12 13 V20 M16 13 V18 M20 13 V20 M24 13 V18 M28 13 V20 M32 13 V18"
            fill="none"
            stroke="#6E675E"
            strokeWidth="1.3"
            strokeLinecap="round"
          />
          <path
            d="M8 29 C 12 24.5, 16 24.5, 20 26.5 C 23 28, 27 27.5, 32 24"
            fill="none"
            stroke="#2F5D8C"
            strokeWidth="1.7"
            strokeLinecap="round"
          />
        </svg>
      );
    case 8:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <path d="M6 5 H34 L23.5 18 V27 L16.5 30 V18 Z" fill="#DFF0E2" stroke="#23201C" strokeWidth="1.7" strokeLinejoin="round" />
          <path d="M12 10 H28 M15 14 H25" fill="none" stroke="#3F7A55" strokeWidth="1.4" strokeLinecap="round" />
          <path d="M20 20 V25" fill="none" stroke="#6E675E" strokeWidth="1.3" strokeDasharray="2 2.5" />
        </svg>
      );
    case 9:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          {["#F6D64A", "#F4A3B8", "#8EC5E8", "#C2B0E6"].map((c, i) => (
            <rect key={c} x={4 + i * 9} y={5} width="5.5" height="10" rx="1.2" fill={c} stroke="#23201C" strokeWidth="1" />
          ))}
          <path
            d="M6.8 15 C 6.8 22, 9 23, 12 23 M15.8 15 C 15.8 21, 16.2 23, 18 23 M24.3 15 C 24.3 21, 24 23, 22 23 M33.3 15 C 33.3 22, 31 23, 28 23"
            fill="none"
            stroke="#6E675E"
            strokeWidth="1.2"
            strokeLinecap="round"
          />
          <rect x="4" y="24" width="32" height="8" rx="2" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.5" />
          {["#F6D64A", "#F4A3B8", "#8EC5E8", "#C2B0E6"].map((c, i) => (
            <rect key={c} x={5.6 + i * 7.6} y={25.6} width="6.2" height="4.8" fill={c} opacity="0.9" />
          ))}
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 40 36" aria-hidden="true" focusable="false">
          <rect x="4" y="6" width="22" height="24" rx="2" fill="#F6F0E3" stroke="#23201C" strokeWidth="1.6" />
          <path
            d="M11.3 6 V30 M18.7 6 V30 M4 14 H26 M4 22 H26"
            fill="none"
            stroke="#6E675E"
            strokeWidth="0.9"
          />
          <path
            d="M29 18 H36.5 M33 14 L36.8 18 L33 22"
            fill="none"
            stroke="#23201C"
            strokeWidth="1.7"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      );
  }
}

export default function Ch3_3InNumpy() {
  const [activeLine, setActiveLine] = useState(12);
  const [bug, setBug] = useState<BugId | null>(null);
  const [revealed, setRevealed] = useState(false);
  const [fixedNote, setFixedNote] = useState(false);
  const [pulse, setPulse] = useState(0);
  const [status, setStatus] = useState("");
  const codeWrapRef = useRef<HTMLDivElement | null>(null);
  const checkParity = useRef(0);

  const lines = [...ATTENTION_LINES];
  if (bug) lines[BUGS[bug].line - 1] = BUGS[bug].replacement;
  const displayCode = lines.join("\n");

  const activeStage = STAGES[LINE_STAGE[activeLine - 1] - 1];
  const note = LINE_NOTES[activeLine - 1];

  const selectLine = (n: number) => {
    setActiveLine(n);
    const st = STAGES[LINE_STAGE[n - 1] - 1];
    setStatus(`Line ${n}. ${st.name}. Shape ${st.announceShape}.`);
  };

  const selectStage = (st: StageDef) => {
    selectLine(st.reprLine);
  };

  const onCodeKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    const btn = target.closest<HTMLButtonElement>(".code-line-btn");
    if (!btn) return;
    let next = activeLine;
    if (e.key === "ArrowDown") next = Math.min(20, activeLine + 1);
    else if (e.key === "ArrowUp") next = Math.max(1, activeLine - 1);
    else if (e.key === "Home") next = 1;
    else if (e.key === "End") next = 20;
    else return;
    e.preventDefault();
    selectLine(next);
    const buttons = codeWrapRef.current?.querySelectorAll<HTMLButtonElement>(".code-line-btn");
    buttons?.[next - 1]?.focus();
  };

  const pickBug = (id: BugId) => {
    if (bug === id) {
      setBug(null);
      setRevealed(false);
      setFixedNote(true);
      setStatus("Fixed. Checks pass, and now the maths does too.");
      return;
    }
    setBug(id);
    setRevealed(false);
    setFixedNote(false);
    setActiveLine(BUGS[id].line);
    setStatus("Bug planted. Checks still pass. Open 'show what changed' to see what broke.");
  };

  const runCheck = () => {
    setPulse((p) => p + 1);
    checkParity.current ^= 1;
    setStatus(VERIFY_ANNOUNCE + (checkParity.current ? "\u200b" : ""));
  };

  const toggleReveal = () => setRevealed((r) => !r);

  return (
    <div className="l3-root l3-numpy">
      <p className="l3-sr" role="status" aria-live="polite">
        {status}
      </p>

      <h2 className="l3-scene-head">Twenty lines from (B, T, 64) back to (B, T, 64).</h2>

      <p className="l3-body">
        Every step so far lives in this function. Click a line: its stage lights up and its shape stamps in.
      </p>

      {/* Two-column spread: code slip left, fold-out schematic right */}
      <div className="l3-spread">
        <div className="l3-code-col">
          <div
            ref={codeWrapRef}
            className={`l3-numpy-code${bug ? ` is-bug-${bug}` : ""}`}
            onKeyDown={onCodeKeyDown}
          >
            <CodeBlock
              code={displayCode}
              label="attention.py"
              activeLine={activeLine}
              onLineClick={selectLine}
            />
          </div>
        </div>

        <div className="l3-hinges" aria-hidden="true">
          <span className="l3-hinge l3-hinge-1" />
          <span className="l3-hinge l3-hinge-2" />
        </div>

        <div className="l3-schematic-col">
          <div className="l3-stages" role="group" aria-label="Attention stages — jump to a line">
            {STAGES.map((st, idx) => {
              const lit = st.id === activeStage.id;
              return (
                <Fragment key={st.id}>
                  <button
                    type="button"
                    className={`l3-stage${lit ? " is-lit" : ""}`}
                    aria-pressed={lit}
                    onClick={() => selectStage(st)}
                  >
                    <span className="l3-stage-glyph" aria-hidden="true">
                      <StageGlyph id={st.id} />
                    </span>
                    <span className="l3-stage-main">
                      <span className="l3-stage-top">
                        <span className="l3-stage-name">{st.name}</span>
                        <span className="l3-stage-tickets">
                          {st.tickets.map((ticket, ti) => (
                            <ShapeTag key={ti} tone="plain" className="l3-stage-ticket">
                              {ticket}
                            </ShapeTag>
                          ))}
                        </span>
                      </span>
                      <span className="l3-stage-formula">
                        {st.id === 5 ? (
                          <>
                            <span className="l3-mono">{st.formula}</span>{" "}
                            <span className="l3-redstamp">÷ √16 = ÷ 4</span>
                          </>
                        ) : st.id === 6 ? (
                          <>
                            <span className="l3-mono">triu(..., k=1)</span>{" "}
                            <span className="l3-mono">+ where(-1e10)</span>
                          </>
                        ) : (
                          <span className="l3-mono">{st.formula}</span>
                        )}
                      </span>
                      {st.sub && (
                        <span className="l3-stage-subs">
                          {st.id === 1 ? (
                            <>
                              one row per token · after <Py>ln_1</Py>
                            </>
                          ) : st.id === 10 ? (
                            <>
                              returns <Py>out, w</Py>
                            </>
                          ) : (
                            st.sub
                          )}
                        </span>
                      )}
                    </span>
                  </button>
                  {idx < STAGES.length - 1 && (
                    <span className="l3-stage-arrow" aria-hidden="true">
                      <svg viewBox="0 0 14 14" focusable="false">
                        <path
                          d="M7 1 C 6 4, 8 8, 7 11.5 M3.2 8.4 L7 12.2 L10.8 8.4"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="1.5"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </span>
                  )}
                </Fragment>
              );
            })}
          </div>

          <p className="l3-stage-note">
            <span className="l3-stage-note-tag">L{activeLine}</span> {note}
          </p>

          {/* Verify card */}
          <aside className="l3-verify" aria-label="Verify card">
            <div className="l3-verify-head">
              <span className="l3-verify-title">verify card · fixed input</span>
              <button type="button" className="l3-run-btn" onClick={runCheck}>
                Run check
              </button>
            </div>
            <p className="l3-verify-meta">x (2, 5, 64) · seed 0</p>
            <p className="l3-verify-meta l3-verify-params">
              c_attn_w (64, 192) · c_attn_b (192,) · c_proj_w (64, 64) · c_proj_b (64,)
            </p>
            <div className="l3-verify-replay" key={pulse}>
              <ul className="l3-verify-list">
                {VERIFY_RESULTS.map((line, i) => (
                  <li key={i} className="l3-verify-item">
                    <MintTick />
                    <span>{line.replace(" ✓", "")}</span>
                  </li>
                ))}
              </ul>
              <div className="l3-verify-stampwrap" aria-hidden="true">
                <span className="l3-verify-stamp">out (2, 5, 64) · rows = 1</span>
              </div>
            </div>
            {bug && <p className="l3-bug-tag">checks pass · bug still inside</p>}
            <p className="l3-w-note">
              <span className="l3-w-arrow" aria-hidden="true">
                ↳
              </span>{" "}
              w is what makes the row check possible.
            </p>
          </aside>
        </div>
      </div>

      <p className="l3-body">
        In the block, <Py>x</Py> arrives as <Py>ln_1(x)</Py>. Nothing else changes: this same function runs
        inside both layers.
      </p>

      {/* Break it on purpose */}
      <section className="l3-breakit" aria-label="Break it on purpose">
        <h3 className="l3-scene-head l3-break-head">Break it on purpose.</h3>
        <p className="l3-body">Pick a bug. Both checks still pass, so find what broke.</p>

        <div className="l3-bugchips" role="group" aria-label="Plant a bug">
          {BUG_ORDER.map((id) => {
            const bd = BUGS[id];
            const on = bug === id;
            return (
              <button
                key={id}
                type="button"
                className={`l3-bugchip${on ? " is-on" : ""}`}
                aria-pressed={on}
                onClick={() => pickBug(id)}
              >
                {bd.label}
              </button>
            );
          })}
        </div>

        {fixedNote && !bug && (
          <MarginNote tone="ink" className="l3-fix-note">
            Fixed. Checks pass, and now the maths does too.
          </MarginNote>
        )}

        {bug && (
          <div className="l3-bug-panel">
            <div className="l3-bug-promptrow">
              <div className="l3-bug-qwrap">
                <p className="l3-bug-q">Shape still (2, 5, 64). Rows still sum to 1. What changed?</p>
                <span className="l3-still-ticks" aria-hidden="true">
                  <span className="l3-still-tick">
                    <MintTick /> still ✓
                  </span>
                  <span className="l3-still-tick">
                    <MintTick /> still ✓
                  </span>
                </span>
              </div>
              <button
                type="button"
                className="l3-reveal-btn"
                aria-expanded={revealed}
                aria-controls="l3-symptoms"
                onClick={toggleReveal}
              >
                {revealed ? "hide" : "show what changed"}
              </button>
            </div>

            {revealed && (
              <div className="l3-symptoms" id="l3-symptoms" key={bug} aria-live="polite">
                <div className="l3-symptom-strip">
                  {BUGS[bug].symptoms.map((symptom, i) => (
                    <code key={i} className="l3-symptom-line">
                      {symptom}
                    </code>
                  ))}
                </div>
                <p className="l3-reveal-note">{BUGS[bug].reveal}</p>
              </div>
            )}
          </div>
        )}
      </section>

      <p className="l3-body l3-bridge">
        Tokens have talked. Next: wrap this in LayerNorm, a shortcut and a small MLP — the transformer block.
      </p>
    </div>
  );
}
