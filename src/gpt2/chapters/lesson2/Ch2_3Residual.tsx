import { useState } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../kit/ui";
import {
  ADD_STATES,
  fmt2,
  REPLACE_STATES,
  STRIP_STATES,
  X0,
  type ResidualState,
} from "./data";
import "./lesson.css";

type Mode = "add" | "replace";
type BugLine = "A" | "B";

const STEP_META = [
  { index: 0, title: "0 · start", aria: "Step 0: start" },
  { index: 1, title: "1 · attn · layer 1", aria: "Step 1: attention, layer 1" },
  { index: 2, title: "2 · MLP · layer 1", aria: "Step 2: MLP, layer 1" },
  { index: 3, title: "3 · attn · layer 2", aria: "Step 3: attention, layer 2" },
  { index: 4, title: "4 · MLP · layer 2", aria: "Step 4: MLP, layer 2" },
] as const;

const SUBLAYER = ["", "attn(ln_1(x))", "mlp(ln_2(x))", "attn(ln_1(x))", "mlp(ln_2(x))"];

const X0_HEAD = `${X0.slice(0, 4).map(fmt2).join(", ")}, ...`;

const BLOCK_CODE = `import numpy as np

rng = np.random.default_rng(21)
v = rng.normal(0, 1, 64)
x0 = np.round(9.0 * v / np.linalg.norm(v), 2)      # one token's starting row
x = x0[None, None, :].copy()                       # (B=1, T=1, C=64)

def cos(a, b):
    return round(float((a.ravel() @ b) / (np.linalg.norm(a) * np.linalg.norm(b))), 2)

for step in range(4):                              # 2 layers × (attn/ln_1, MLP/ln_2)
    e = rng.normal(0, 1, 64)
    e = e - x0 * (e @ x0) / (x0 @ x0)              # edit is orthogonal to x0
    strip = np.round(1.5 * e / np.linalg.norm(e), 2)
    x = x + strip                                  # ADD: x0 stays in x
    print(step + 1, round(float(np.linalg.norm(x)), 2), cos(x, x0))
x_replace = strip[None, None, :]                   # REPLACE bug: x0 is gone
print(x.shape, x_replace.shape, round(float(np.linalg.norm(x_replace)), 2), cos(x_replace, x0))`;

const BLOCK_OUT = `1 9.13 0.99
2 9.19 0.98
3 9.31 0.97
4 9.48 0.95
(1, 1, 64) (1, 1, 64) 1.5 0.0`;

function Tick({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className={`l2-tick ${className}`.trim()}>
      <path d="M3.5 13.2 9.2 18.6 20.5 5.4" fill="none" stroke="#2f6b45" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M5.2 14.8 9.4 17.4" fill="none" stroke="#bfe3c6" strokeWidth="3.2" strokeLinecap="round" />
    </svg>
  );
}

function Squiggle() {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 22 16" className="l2-squiggle">
      <path d="M2 11 C 5 4, 8 4, 9 9 S 14 15, 16 8 S 19 5, 21 7" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

function announcementFor(mode: Mode, step: number): string {
  if (mode === "replace") {
    if (step === 0) return "Step forward to see what replacing erases.";
    const st = REPLACE_STATES[step];
    return `Step ${step} of 4, replace: norm ${fmt2(st.norm)}, cos ${fmt2(st.cos)} with x0. Original row erased.`;
  }
  const st = ADD_STATES[step];
  if (step === 0) {
    return "Step 0 of 4, start: norm 9.00, cos 1.00 with x0. Original signal still in the row.";
  }
  return `Step ${step} of 4, add: norm ${fmt2(st.norm)}, cos ${fmt2(st.cos)} with x0. Original signal still in the row.`;
}

function Gauge({
  label,
  stamp,
  value,
  ghost,
  max,
  minLabel,
  maxLabel,
  ghostAtEnd = false,
}: {
  label: string;
  stamp: string;
  value: number;
  ghost: number;
  max: number;
  minLabel: string;
  maxLabel: string;
  ghostAtEnd?: boolean;
}) {
  const pos = (v: number) => `${Math.max(0, Math.min(1, v / max)) * 100}%`;
  return (
    <div className="l2-gauge">
      <div className="l2-gauge-head">
        <span className="l2-gauge-label">{label}</span>
        <span className="l2-gauge-stamp">
          {stamp} {fmt2(value)}
        </span>
      </div>
      <div className="l2-gauge-track-wrap">
        <div className="l2-gauge-track" aria-hidden="true">
          <span
            className={`l2-gauge-ghost${ghostAtEnd ? " is-end" : ""}`}
            style={{ left: pos(ghost) }}
          >
            <span className="l2-gauge-ghost-label">{fmt2(ghost)}</span>
          </span>
          <span className="l2-gauge-live" style={{ left: pos(value) }} />
        </div>
      </div>
      <div className="l2-gauge-scale" aria-hidden="true">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
    </div>
  );
}

function formulaContent(step: number, mode: Mode) {
  if (step === 0) {
    return <code className="l2-formula-code">x = x0</code>;
  }
  if (mode === "add") {
    return (
      <code className="l2-formula-code">
        x = x + {SUBLAYER[step]}
      </code>
    );
  }
  return (
    <>
      <code className="l2-formula-code" aria-hidden="true">
        x = <s className="l2-erased-term">x + </s>
        {SUBLAYER[step]}
      </code>
      <span className="l2-sr-only">x = {SUBLAYER[step]}</span>
    </>
  );
}

function StripTab({ k, crossed, ghost }: { k: number; crossed: boolean; ghost: boolean }) {
  const st: ResidualState = STRIP_STATES[k - 1];
  return (
    <div className={`l2-strip-tab${ghost ? " is-ghost" : ""}`} aria-hidden={ghost}>
      <span className="l2-strip-tape" aria-hidden="true" />
      <div className="l2-strip-head">
        <span className="l2-strip-tag">
          {crossed ? (
            <>
              <s className="l2-plus-cross">+</s> strip {k}
            </>
          ) : (
            <>+ strip {k}</>
          )}
        </span>
        <span className="l2-strip-norm">norm {fmt2(st.norm)}</span>
      </div>
      <span className="l2-strip-nums">{st.first4.join(", ")}, ...</span>
    </div>
  );
}

export default function Ch2_3Residual() {
  const [mode, setMode] = useState<Mode>("add");
  const [step, setStep] = useState(4);
  const [announcement, setAnnouncement] = useState(announcementFor("add", 4));

  const [bugPick, setBugPick] = useState<BugLine | null>(null);
  const [bugMissed, setBugMissed] = useState(false);

  const states = mode === "add" ? ADD_STATES : REPLACE_STATES;
  const current = states[step];
  const headerCrossed = mode === "replace" && step >= 1;
  const showsErased = mode === "replace" && step >= 1;

  const goStep = (raw: number) => {
    const s = Math.max(0, Math.min(4, raw));
    setStep(s);
    setAnnouncement(announcementFor(mode, s));
  };

  const changeMode = (next: Mode) => {
    if (next === mode) return;
    setMode(next);
    setAnnouncement(announcementFor(next, step));
  };

  const samplePreview =
    step === 0 ? X0_HEAD : `${STRIP_STATES[step - 1].first4.join(", ")}, ...`;

  const bugSolved = bugPick === "B";
  const pickBug = (line: BugLine) => {
    if (bugSolved) return;
    setBugPick(line);
    if (line === "A") setBugMissed(true);
  };

  return (
    <div className="l2-root l2-residual">
      <div className="l2-prose">
        <h2 className="l2-subhead">The page keeps every mark.</h2>
        <p>
          One token&apos;s row is the page. Attention writes a small change; the MLP writes another.
          Each change is added to the running row, so the original numbers are still in the sum.
        </p>
        <p>
          Two Tiny GPT-2 layers make four edits: attention, MLP, attention, MLP. After the last one,{" "}
          <Py>ln_f</Py> reads a row that still carries the start.
        </p>
      </div>

      <section className="l2-stage l2-res" aria-label="Residual stream receipt">
        <div className="l2-res-grid">
          <div className="l2-receipt-col">
            <div className="l2-receipt">
              <div className="l2-receipt-paper" aria-hidden="true" />
              <div className="l2-receipt-head">
                <div className="l2-receipt-title">
                  token &quot;cat&quot; · id 99 ·{" "}
                  <span className={headerCrossed ? "l2-crossed" : ""}>start x0</span>
                </div>
                <div className="l2-receipt-flags">
                  {mode === "add" && <span className="l2-note-mint">x0 still here</span>}
                  {showsErased && <span className="l2-erased-stamp l2-x0-erased">x0 erased</span>}
                </div>
                <div className="l2-receipt-x0">
                  <span className="l2-rc-label">first 4 of 64 numbers</span>
                  <span className="l2-rc-nums">{X0_HEAD}</span>
                </div>
                <div className="l2-rc-stats">
                  <span>norm 9.00</span>
                  <span>cos(x, x0) 1.00</span>
                </div>
              </div>

              <div className="l2-receipt-lines">
                {STEP_META.map((meta) => {
                  const k = meta.index;
                  const isFuture = k > step;
                  const isErased = showsErased && k < step;
                  const isCurrent = k === step;
                  const st = states[k];
                  if (isFuture) {
                    return (
                      <div key={k} className="l2-rline is-future">
                        <div className="l2-rline-top">
                          <span className="l2-rline-title">{meta.title}</span>
                        </div>
                        <span className="l2-rline-stub" aria-hidden="true">
                          · · · · · · · · · ·
                        </span>
                      </div>
                    );
                  }
                  const xText =
                    k === 0
                      ? `${st.first4.join(", ")}, ...`
                      : mode === "replace"
                        ? `x = strip ${k}`
                        : `${st.first4.join(", ")}, ...`;
                  return (
                    <div
                      key={k}
                      className={`l2-rline${isCurrent ? " is-current" : ""}${isErased ? " is-erased" : ""}`}
                    >
                      <div className="l2-rline-top">
                        <span className="l2-rline-title">{meta.title}</span>
                        <span className="l2-rline-stats">
                          norm {fmt2(st.norm)} · cos {fmt2(st.cos)}
                        </span>
                      </div>
                      <div className="l2-rline-body">
                        <span className="l2-rline-x">{xText}</span>
                        {isErased && (
                          <span className="l2-erased-stamp l2-rline-erased" aria-label="ERASED">
                            ERASED
                          </span>
                        )}
                        {k >= 1 && (
                          <StripTab k={k} crossed={mode === "replace"} ghost={isErased} />
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="l2-receipt-end">
                <span className="l2-receipt-end-line" aria-hidden="true" />
                <span className="l2-receipt-end-text">ln_f reads this</span>
              </div>
              <section className="l2-bug" aria-label="Check yourself: spot the bug">
                <div className="l2-bug-paper">
                  <span className="l2-bug-tape" aria-hidden="true" />
                  <p className="l2-check-prompt">One of these lines erases the scratchpad. Tap the bug.</p>
                  <div className="l2-bug-lines" role="group" aria-label="Two candidate lines">
                    <button
                      type="button"
                      aria-pressed={bugPick === "A"}
                      className={`l2-bug-line${bugPick === "A" ? " is-picked" : ""}`}
                      onClick={() => pickBug("A")}
                    >
                      <span className="l2-bug-margin" aria-hidden="true">
                        {bugPick === "A" && !bugSolved && <Squiggle />}
                      </span>
                      <span className="l2-bug-tag">A</span>
                      <code className="l2-bug-code">x = x + attn(ln_1(x))</code>
                    </button>
                    <button
                      type="button"
                      aria-pressed={bugPick === "B"}
                      className={`l2-bug-line${bugPick === "B" ? " is-picked" : ""}${bugSolved ? " is-correct" : ""}`}
                      onClick={() => pickBug("B")}
                    >
                      <span className="l2-bug-margin" aria-hidden="true">
                        {bugSolved && <Tick />}
                      </span>
                      <span className="l2-bug-tag">B</span>
                      <code className="l2-bug-code">x = attn(ln_1(x))</code>
                    </button>
                  </div>
                  <div className="l2-bug-feedback" aria-live="polite">
                    {bugPick === "A" && !bugSolved && (
                      <p className="l2-feedback l2-feedback-nudge">
                        x + keeps the old page. Which line drops everything left of the plus?
                      </p>
                    )}
                    {bugSolved && (
                      <p className="l2-feedback l2-feedback-good">
                        <Tick />
                        <span>
                          Found it. Line B overwrites x with the attention output, so x0 and every earlier
                          edit disappear: norm 1.50, cos 0.00. Line A keeps them: after step 1, norm 9.13,
                          cos 0.99.
                        </span>
                      </p>
                    )}
                  </div>
                  {bugMissed && !bugSolved && (
                    <button type="button" className="l2-linkbtn" onClick={() => setBugPick("B")}>
                      Show the bug
                    </button>
                  )}
                </div>
              </section>
            </div>

            <div className="l2-tiny-extra">
              <p className="l2-tiny-sample">
                <span className="l2-tiny-tag">sample strip</span> {samplePreview}
              </p>
              <p className="l2-tiny-formula">{formulaContent(step, mode)}</p>
            </div>
          </div>

          <div className="l2-res-side">
            <div className="l2-lever" role="group" aria-label="Residual mode">
              <button
                type="button"
                aria-pressed={mode === "add"}
                className={`l2-lever-btn${mode === "add" ? " is-active" : ""}`}
                onClick={() => changeMode("add")}
              >
                {mode === "add" && (
                  <svg aria-hidden="true" focusable="false" viewBox="0 0 22 14" className="l2-lever-arrow">
                    <path d="M2 8 C 7 3, 12 4, 18 8" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                    <path d="M13 3 19 8 12 11" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                )}
                <span className="l2-lever-text">Add to scratchpad</span>
              </button>
              <button
                type="button"
                aria-pressed={mode === "replace"}
                className={`l2-lever-btn${mode === "replace" ? " is-active" : ""}`}
                onClick={() => changeMode("replace")}
              >
                {mode === "replace" && (
                  <svg aria-hidden="true" focusable="false" viewBox="0 0 22 14" className="l2-lever-arrow">
                    <path d="M2 8 C 7 3, 12 4, 18 8" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
                    <path d="M13 3 19 8 12 11" fill="none" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                )}
                <span className="l2-lever-text">Replace scratchpad</span>
              </button>
            </div>

            {mode === "replace" && step === 0 && (
              <p className="l2-res-nudge">Step forward to see what replacing erases.</p>
            )}

            <div className="l2-gauges">
              <Gauge
                label="norm ||x||"
                stamp="norm"
                value={current.norm}
                ghost={9}
                max={12}
                minLabel="0"
                maxLabel="12"
              />
              <Gauge
                label="cos(x, x0)"
                stamp="cos"
                value={current.cos}
                ghost={1}
                max={1}
                minLabel="0.00"
                maxLabel="1.00"
                ghostAtEnd
              />
            </div>

            <div className="l2-same-dir" aria-hidden="true">
              <svg focusable="false" viewBox="0 0 38 22">
                <path d="M3 19 C 10 7, 22 4, 34 6" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M28 2.5 34 6 29 11" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <MarginNote tone="blue">same direction</MarginNote>
            </div>

            <div className="l2-formula">{formulaContent(step, mode)}</div>
            <span className="l2-mini-stamp-label l2-res-stamp">
              illustrative strips, real residual rule
            </span>
          </div>
        </div>

        <div className="l2-res-controls">
          <div className="l2-res-nav">
            <button
              type="button"
              className="l2-btn"
              disabled={step === 0}
              onClick={() => goStep(step - 1)}
            >
              Back
            </button>
            <button
              type="button"
              className="l2-btn"
              disabled={step === 4}
              onClick={() => goStep(step + 1)}
            >
              Next
            </button>
          </div>
          <div className="l2-ticks" role="group" aria-label="Residual steps">
            {STEP_META.map((m) => (
              <button
                key={m.index}
                type="button"
                aria-label={m.aria}
                aria-current={step === m.index ? "step" : undefined}
                className={`l2-step-tick${step === m.index ? " is-active" : ""}`}
                onClick={() => goStep(m.index)}
              >
                {m.index}
              </button>
            ))}
          </div>
          <span className="l2-step-count">step {step} of 4</span>
        </div>

        <div aria-live="polite" className="l2-sr-only">
          {announcement}
        </div>
      </section>

      <div className="l2-prose">
        <p>
          Replacing throws the page away after every step. Adding lets the signal survive.
        </p>
        <p className="l2-bridge">This running page is the residual stream.</p>
      </div>

      <section className="l2-code" aria-label="Python: residual adds">
        <CodeBlock label="block.py" code={BLOCK_CODE} output={BLOCK_OUT} highlightLines={[15, 17]} />
        <ul className="l2-points">
          <li>
            <Py>x = x + strip</Py> — same shape <code>(1, 1, 64)</code> before and after; the add
            keeps <code>x0</code> in the sum, so <code>cos</code> stays near 1 and norm grows slowly.
          </li>
          <li>
            <Py>x_replace = strip[None, None, :]</Py> — the replace bug: shape stays valid but the
            start row is gone, norm drops to 1.5 and cosine to 0.0.
          </li>
        </ul>
        <div className="l2-code-shapes">
          <ShapeTag tone="blue">x (B, T, 64)</ShapeTag>
          <ShapeTag>strip (B, T, 64)</ShapeTag>
          <ShapeTag tone="mint">ln_f reads x</ShapeTag>
        </div>
      </section>
    </div>
  );
}
