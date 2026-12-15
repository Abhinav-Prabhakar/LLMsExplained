import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../kit/ui";
import {
  fmt2,
  ROWS_AFTER,
  ROWS_BEFORE,
  WORD_ID,
  WORD_LIST,
  type Word,
} from "./data";
import "./lesson.css";

type Stage = "before" | "after";

const STAGE_LIST: Stage[] = ["before", "after"];

const EMBED_CODE = `import numpy as np

rng = np.random.default_rng(0)
wte = rng.normal(0, 0.02, (256, 64)).astype(np.float32)  # (vocab, C)
ids = np.array([[2, 5, 2], [7, 5, 1]])                    # (B=2, T=3)
x = wte[ids]                                              # (2, 3, 64)

dx = np.ones_like(x)                                      # dL/dx, (2, 3, 64)
dwte = np.zeros_like(wte)                                 # same shape as wte
np.add.at(dwte, ids, dx)                                  # scatter-add rows

print(x.shape, dwte.shape)
print(dwte[[2, 5, 7, 1], 0])
print(dwte.sum(), np.count_nonzero(dwte.sum(axis=1)))`;

const EMBED_OUT = `(2, 3, 64) (256, 64)
[2. 2. 1. 1.]
384.0 4`;

const TICKS = Array.from({ length: 16 }, (_, i) => i * 16);
const CARDINAL_TICKS = new Set([0, 128, 240]);

function Tick({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className={`l2-tick ${className}`.trim()}>
      <path d="M3.5 13.2 9.2 18.6 20.5 5.4" fill="none" stroke="#2f6b45" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M5.2 14.8 9.4 17.4" fill="none" stroke="#bfe3c6" strokeWidth="3.2" strokeLinecap="round" />
    </svg>
  );
}

function useRovingGroup<T extends string>(items: readonly T[], value: T, onChange: (next: T) => void) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    const idx = items.indexOf(value);
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") nextIdx = (idx + 1) % items.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") nextIdx = (idx - 1 + items.length) % items.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = items.length - 1;
    if (nextIdx === null) return;
    e.preventDefault();
    const next = items[nextIdx];
    onChange(next);
    refs.current[next]?.focus();
  };
  return {
    setRef: (key: T) => (el: HTMLButtonElement | null) => {
      refs.current[key] = el;
    },
    onKeyDown,
    tabIndex: (key: T) => (key === value ? 0 : -1),
  };
}

function MiniTile({ word, stage, active }: { word: Word; stage: Stage; active: boolean }) {
  const row = (stage === "before" ? ROWS_BEFORE : ROWS_AFTER)[word];
  const maxAbs = Math.max(...row.map((v) => Math.abs(v)), 0.01);
  const sum = row.reduce((a, b) => a + b, 0);
  const sign = sum >= 0 ? "+" : "−";
  return (
    <span className={`l2-mini-wrap${active ? " is-active" : ""}`}>
      <span
        className="l2-mini"
        role="img"
        aria-label={`${word}, ${stage} training: ${sign} sign, 64 numbers`}
      >
        <span className="l2-mini-grid" aria-hidden="true">
          {row.map((v, i) => (
            <span
              key={i}
              className="l2-mini-cell"
              style={{ opacity: 0.12 + (0.88 * Math.abs(v)) / maxAbs }}
            />
          ))}
        </span>
      </span>
      <span className="l2-mini-word" aria-hidden="true">
        {word}
      </span>
    </span>
  );
}

function Bracket({ tone }: { tone: "blue" | "red" }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 100 12" preserveAspectRatio="none" className={`l2-bracket l2-bracket-${tone}`}>
      <path d="M4 3 C 4 9, 12 9, 18 9 L 82 9 C 88 9, 96 9, 96 3" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
    </svg>
  );
}

function Snapshot({ stage, activeWord }: { stage: Stage; activeWord: Word }) {
  const isAfter = stage === "after";
  return (
    <div className={`l2-snap l2-snap-${stage}`}>
      <div className="l2-snap-side">
        <span className="l2-snap-title">{isAfter ? "AFTER TRAINING" : "BEFORE TRAINING"}</span>
        {isAfter && (
          <span className="l2-drift">
            rows used alike{" "}
            <span className="l2-drift-underline">
              drift together
              <svg aria-hidden="true" focusable="false" viewBox="0 0 120 8" preserveAspectRatio="none">
                <path d="M2 5 C 26 1, 52 7, 78 3 S 108 2, 118 4" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </span>
          </span>
        )}
      </div>
      <div className="l2-snap-main">
        <div className="l2-minis-row">
          <div className="l2-pair">
            <div className="l2-pair-tiles">
              <MiniTile word="cat" stage={stage} active={activeWord === "cat"} />
              <MiniTile word="kitten" stage={stage} active={activeWord === "kitten"} />
            </div>
            {isAfter && <Bracket tone="blue" />}
            <span className="l2-pair-tag l2-pair-tag-blue">
              cat &lt;-&gt; kitten{" "}
              {isAfter ? <strong className="l2-pair-val">0.82</strong> : <span>0.03</span>}
            </span>
          </div>
          {!isAfter && (
            <span className="l2-pair-dash" aria-hidden="true">
              – –
            </span>
          )}
          <div className="l2-pair">
            <div className="l2-pair-tiles">
              <MiniTile word="dog" stage={stage} active={activeWord === "dog"} />
              <MiniTile word="puppy" stage={stage} active={activeWord === "puppy"} />
            </div>
            {isAfter && <Bracket tone="red" />}
            <span className="l2-pair-tag l2-pair-tag-red">
              dog &lt;-&gt; puppy{" "}
              {isAfter ? <strong className="l2-pair-val">0.79</strong> : <span>-0.05</span>}
            </span>
          </div>
        </div>
        {isAfter && <div className="l2-catdog">cat &lt;-&gt; dog: 0.02 -&gt; 0.00</div>}
      </div>
    </div>
  );
}

export default function Ch2_0Lookup() {
  const [word, setWord] = useState<Word>("dog");
  const [stage, setStage] = useState<Stage>("after");

  // Withdrawal-slip check state.
  const [bA, setBA] = useState("");
  const [bB, setBB] = useState("");
  const [bC, setBC] = useState("");
  const [bD, setBD] = useState("");
  const [status, setStatus] = useState<"idle" | "nudge" | "correct" | "shown">("idle");
  const [nudge, setNudge] = useState("");
  const revealRef = useRef<HTMLParagraphElement>(null);

  useEffect(() => {
    if (status === "correct") revealRef.current?.focus();
  }, [status]);

  const wordGroup = useRovingGroup(WORD_LIST, word, setWord);
  const stageGroup = useRovingGroup(STAGE_LIST, stage, setStage);

  const id = WORD_ID[word];
  const row = (stage === "before" ? ROWS_BEFORE : ROWS_AFTER)[word];
  const announcement = `"${word}", id ${id}, ${stage} training. Row ${id} pulled: 64 numbers.`;

  const editBlank = (setter: (v: string) => void) => (value: string) => {
    setter(value.replace(/[^0-9]/g, "").slice(0, 3));
    if (status !== "idle") {
      setStatus("idle");
      setNudge("");
    }
  };

  const checkSlip = () => {
    const vals = [bA, bB, bC, bD];
    if (vals.some((v) => v.trim() === "")) {
      setStatus("nudge");
      setNudge("Pencil a number in each blank, or show the answer.");
      return;
    }
    const [a, b, c, d] = vals.map(Number);
    if (a !== 2 || b !== 3) {
      setStatus("nudge");
      setNudge("ids keeps both axes (B, T); wte[ids] only adds the row length at the end.");
      return;
    }
    if (c !== 64 || d !== 64) {
      setStatus("nudge");
      setNudge("256 is the number of drawers. One drawer holds one row of 64 numbers.");
      return;
    }
    setStatus("correct");
  };

  const showAnswer = () => {
    setBA("2");
    setBB("3");
    setBC("64");
    setBD("64");
    setStatus("shown");
  };

  const blankProps = (label: string) => ({
    type: "text" as const,
    inputMode: "numeric" as const,
    pattern: "[0-9]*",
    maxLength: 3,
    autoComplete: "off",
    "aria-label": label,
    title: label,
    className: "l2-blank",
  });

  return (
    <div className="l2-root l2-lookup">
      <div className="l2-prose">
        <h2 className="l2-subhead">Pick a word. Pull its row.</h2>
        <p>
          Tiny GPT-2 has 256 drawers, one per byte. Each row holds 64 learned numbers; the id is
          just the drawer number.
        </p>
      </div>

      <section className="l2-stage" aria-label="Embedding lookup">
        <div className="l2-top">
          <div className="l2-cab-col">
            <div className="l2-wordtabs" role="group" aria-label="Pick a word drawer">
              {WORD_LIST.map((w) => (
                <button
                  key={w}
                  type="button"
                  ref={wordGroup.setRef(w)}
                  tabIndex={wordGroup.tabIndex(w)}
                  aria-pressed={word === w}
                  aria-label={`${w} ${WORD_ID[w]}`}
                  className={`l2-wordtab${word === w ? " is-active" : ""}`}
                  onClick={() => setWord(w)}
                  onKeyDown={wordGroup.onKeyDown}
                >
                  <span className="l2-hl">
                    {w} <span className="l2-wordtab-id">{WORD_ID[w]}</span>
                  </span>
                </button>
              ))}
            </div>
            <p className="l2-standin">Here four drawers wear word labels as stand-ins.</p>

            <div className="l2-cab-head">
              <span className="l2-cab-label">wte · 256 drawers</span>
              <span className="l2-cab-dims">256 drawers = 16 × 16</span>
            </div>

            <div
              className="l2-cabinet"
              role="img"
              aria-label={`Embedding table wte: 256 drawers in a 16 by 16 cabinet; drawer ${id} is pulled.`}
            >
              <div className="l2-cab-body" aria-hidden="true">
                <div className="l2-cab-corner" />
                <div className="l2-cab-top">
                  {TICKS.map((t) => (
                    <span key={t} className={`l2-ticknum${CARDINAL_TICKS.has(t) ? " is-cardinal" : ""}`}>
                      {t}
                    </span>
                  ))}
                </div>
                <div className="l2-cab-left">
                  {TICKS.map((t) => (
                    <span key={t} className={`l2-ticknum${CARDINAL_TICKS.has(t) ? " is-cardinal" : ""}`}>
                      {t}
                    </span>
                  ))}
                </div>
                <div className="l2-cab-grid">
                  {Array.from({ length: 256 }, (_, i) => (
                    <span key={i} className={`l2-cell${i === id ? " is-active" : ""}`} />
                  ))}
                </div>
              </div>
            </div>
            <div className="l2-drawer-note">
              <svg aria-hidden="true" focusable="false" viewBox="0 0 40 22" className="l2-drawer-arrow">
                <path d="M3 19 C 10 8, 22 4, 35 6" fill="none" stroke="#a43b27" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M29 2.5 35 6 30 11" fill="none" stroke="#a43b27" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <MarginNote tone="red">one drawer, one row</MarginNote>
            </div>
          </div>

          <div className="l2-card-col">
            <div className="l2-arrow-note" aria-hidden="true">
              <svg focusable="false" viewBox="0 0 74 26" className="l2-pen-arrow-svg">
                <path d="M70 6 C 52 2, 28 6, 8 18" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
                <path d="M16 10 8 18 19 19" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>id {id} -&gt; drawer {id} -&gt; one row</span>
            </div>

            <div key={word} className="l2-card">
              <span className="l2-tape" aria-hidden="true">
                64 numbers
              </span>
              <div className="l2-card-head">
                <h3 className="l2-card-title">
                  drawer {id} · &quot;{word}&quot;
                </h3>
                <span className="l2-card-stamp">{stage} training</span>
              </div>
              <p className="l2-card-view">4 × 16 view</p>
              <div
                key={`grid-${word}-${stage}`}
                className="l2-card-grid"
                role="group"
                aria-label={`Row ${id}, 64 numbers in an 8 by 8 grid`}
              >
                {row.map((v, i) => (
                  <span key={i} className="l2-card-num">
                    {fmt2(v)}
                  </span>
                ))}
              </div>
              <div className="l2-card-foot">ids = [[{id}]] -&gt; x (1, 1, 64)</div>
            </div>
            <div className="l2-card-note">
              <MarginNote tone="blue">one row = 64 numbers</MarginNote>
            </div>
          </div>
        </div>

        <div className="l2-strip">
          <div className="l2-strip-rail">
            <span className="l2-strip-cardlabel">Card:</span>
            <div className="l2-stage-toggle" role="group" aria-label="Card stage">
              {STAGE_LIST.map((s) => (
                <button
                  key={s}
                  type="button"
                  ref={stageGroup.setRef(s)}
                  tabIndex={stageGroup.tabIndex(s)}
                  aria-pressed={stage === s}
                  aria-label={`Card: ${s === "before" ? "Before" : "After"}`}
                  className={`l2-stage-btn${stage === s ? " is-active" : ""}`}
                  onClick={() => setStage(s)}
                  onKeyDown={stageGroup.onKeyDown}
                >
                  <span className="l2-hl">{s === "before" ? "Before" : "After"}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="l2-snaps">
            <Snapshot stage="before" activeWord={word} />
            <Snapshot stage="after" activeWord={word} />
            <span className="l2-strip-stamp">illustrative rows, real behavior</span>
          </div>
        </div>

        <div aria-live="polite" className="l2-sr-only">
          {announcement}
        </div>
      </section>

      <section className="l2-slip-wrap" aria-label="Check yourself: withdrawal slip">
        <form
          className="l2-slip"
          onSubmit={(e) => {
            e.preventDefault();
            checkSlip();
          }}
        >
          <svg aria-hidden="true" focusable="false" viewBox="0 0 26 44" className="l2-clip">
            <path d="M8 12 v20 a5 5 0 0 0 10 0 V8 a7 7 0 0 0 -14 0 v24 a9 9 0 0 0 18 0 V13" fill="none" stroke="#6e675e" strokeWidth="2.2" strokeLinecap="round" />
          </svg>
          <p className="l2-slip-title">Withdrawal slip</p>
          <p className="l2-slip-prompt">
            A batch has 2 sentences of 3 tokens each: ids.shape == (2, 3). Fill the blanks:
            x = wte[ids] has shape ({" "}
            <input {...blankProps("batch size")} value={bA} onChange={(e) => editBlank(setBA)(e.target.value)} />,{" "}
            <input {...blankProps("sequence length")} value={bB} onChange={(e) => editBlank(setBB)(e.target.value)} />,{" "}
            <input {...blankProps("row width")} value={bC} onChange={(e) => editBlank(setBC)(e.target.value)} /> ), and one row
            has{" "}
            <input {...blankProps("numbers per row")} value={bD} onChange={(e) => editBlank(setBD)(e.target.value)} />{" "}
            numbers.
          </p>
          <div className="l2-slip-actions">
            <button type="submit" className="l2-btn">
              Check slip
            </button>
            <button type="button" className="l2-linkbtn" onClick={showAnswer}>
              Show answer
            </button>
          </div>
          <div className="l2-slip-feedback" aria-live="polite">
            {status === "nudge" && <p className="l2-feedback l2-feedback-nudge">{nudge}</p>}
            {(status === "correct" || status === "shown") && (
              <p ref={revealRef} tabIndex={-1} className="l2-reveal">
                {status === "correct" && <Tick />}
                <span>
                  x has shape (2, 3, 64): six selected rows × 64 numbers = 384 numbers, all from
                  wte.
                </span>
              </p>
            )}
          </div>
        </form>
      </section>

      <div className="l2-prose">
        <p>
          At first the rows are noise. Training nudges rows used alike toward each other: cat with
          kitten, dog with puppy. The row gives a token meaning. It still has no idea where it sits.
        </p>
      </div>

      <section className="l2-code" aria-label="Python: embedding lookup">
        <CodeBlock label="embed.py" code={EMBED_CODE} output={EMBED_OUT} highlightLines={[6, 10]} />
        <ul className="l2-points">
          <li>
            <Py>x = wte[ids]</Py> — one row copied into every <code>(b, t)</code> slot.
          </li>
          <li>
            <Py>np.add.at(dwte, ids, dx)</Py> — tokens that appear twice, ids 2 and 5, collect two
            copies of their gradient; column 0 reads 2, 2, 1, 1 for rows 2, 5, 7, 1; all 64 columns
            sum to 384.0 across 4 used rows.
          </li>
        </ul>
        <div className="l2-code-shapes">
          <ShapeTag tone="blue">wte (256, 64)</ShapeTag>
          <ShapeTag>ids (B, T)</ShapeTag>
          <ShapeTag tone="mint">x (B, T, 64)</ShapeTag>
        </div>
      </section>
    </div>
  );
}
