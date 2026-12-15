import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import {
  PROMPT,
  RECIPES,
  SAMPLER_RULES,
  SPOT_BUG,
  SPOT_BUG_LINES,
  STOP,
  generateParagraph,
  type GenResult,
} from "./sampler";
import { FanGlyph, MintStamp, SeedStepper, TempDial } from "./parts";
import "./book.css";

type Choice = 1 | 2 | 3 | null;

const K_VALUES = [1, 2, 3, 4, 5];

function RecipeLine({ recipe }: { recipe: (typeof RECIPES)[number] }) {
  return <>{`${recipe.label} · T ${recipe.T.toFixed(1)} · k ${recipe.k} · seed ${recipe.seed}`}</>;
}

function uniformRandomSeed(): number {
  if (typeof crypto !== "undefined" && "getRandomValues" in crypto) {
    const buf = new Uint32Array(1);
    // Rejection sampling keeps 0–99 exactly uniform.
    const limit = Math.floor(4294967296 / 100) * 100;
    for (let tries = 0; tries < 8; tries++) {
      crypto.getRandomValues(buf);
      if (buf[0] < limit) return buf[0] % 100;
    }
  }
  return Math.floor(Math.random() * 100);
}

function RuleDoodle({ index }: { index: number }) {
  if (index === 0) return <FanGlyph />;
  if (index === 1) {
    return (
      <svg viewBox="0 0 32 32" aria-hidden="true" focusable="false">
        <circle cx="16" cy="16" r="13" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.6" />
        <path d="M8 11l2 1M24 11l-2 1M16 4v1.5" stroke="#6E675E" strokeWidth="1.1" strokeLinecap="round" />
        <path d="M16 16 7 9" stroke="#C8462F" strokeWidth="2" strokeLinecap="round" />
        <circle cx="16" cy="16" r="2" fill="#23201C" />
      </svg>
    );
  }
  if (index === 2) {
    return (
      <svg viewBox="0 0 34 32" aria-hidden="true" focusable="false">
        <rect x="2" y="6" width="8" height="18" rx="1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.5" />
        <rect x="12" y="6" width="8" height="18" rx="1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.5" />
        <rect x="22" y="6" width="8" height="18" rx="1" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.5" />
        <path d="M21 4v24" stroke="#C8462F" strokeWidth="2" strokeLinecap="round" />
        <path d="M21 4l-3 3h6z" fill="#C8462F" />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 36 32" aria-hidden="true" focusable="false">
      <path d="M3 9c6-5 12-5 18 0v11c-6 5-12 5-18 0z" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.4" />
      <path d="M7 14h10M7 18h7" stroke="#2F5D8C" strokeWidth="1.3" />
      <rect x="23" y="4" width="9" height="11" rx="1" fill="#F4EEE0" stroke="#3F6E72" strokeWidth="1.4" />
      <path d="M25.5 8h4M25.5 11h3" stroke="#6E675E" strokeWidth="1" />
      <rect x="25" y="19" width="8" height="8" rx="1.3" fill="#E7C98C" stroke="#23201C" strokeWidth="1.2" />
      <circle cx="27.5" cy="21.5" r="0.9" fill="#23201C" />
      <circle cx="30.5" cy="24.5" r="0.9" fill="#23201C" />
    </svg>
  );
}

export default function Ch7() {
  const reduced = usePrefersReducedMotion();
  const [T, setT] = useState(1.0);
  const [k, setK] = useState(5);
  const [seed, setSeed] = useState(2);
  const [kFocus, setKFocus] = useState(4);
  const [printed, setPrinted] = useState<GenResult | null>(null);
  const [printedFor, setPrintedFor] = useState<{ T: number; k: number; seed: number } | null>(null);
  const [visible, setVisible] = useState(0);
  const [printing, setPrinting] = useState(false);
  const [live, setLive] = useState("");
  const [choice, setChoice] = useState<Choice>(null);
  const [solved, setSolved] = useState(false);
  const timer = useRef<number | null>(null);
  const liveTimer = useRef<number | null>(null);
  const chipRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const cancel = () => {
    if (timer.current !== null) {
      window.clearInterval(timer.current);
      timer.current = null;
    }
    if (liveTimer.current !== null) {
      window.clearTimeout(liveTimer.current);
      liveTimer.current = null;
    }
  };

  useEffect(() => cancel, []);

  const printWith = (t: number, kk: number, s: number) => {
    cancel();
    const result = generateParagraph(s, t, kk);
    setPrinted(result);
    setPrintedFor({ T: t, k: kk, seed: s });
    setVisible(reduced ? result.tokens.length : 0);
    setPrinting(!reduced);
    setLive("");
    const announcement = `Paragraph printed: ${result.text}`;

    if (reduced) {
      // A fresh tick lets a repeated paragraph re-announce in the live region.
      liveTimer.current = window.setTimeout(() => {
        liveTimer.current = null;
        setLive(announcement);
      }, 0);
      return;
    }

    let i = 0;
    timer.current = window.setInterval(() => {
      i += 1;
      setVisible(i);
      if (i >= result.tokens.length) {
        cancel();
        setPrinting(false);
        setLive(announcement);
      }
    }, 140);
  };

  const changeK = (next: number, focus = true) => {
    const value = Math.max(1, Math.min(5, next));
    setK(value);
    if (focus) {
      setKFocus(value - 1);
      requestAnimationFrame(() => chipRefs.current[value - 1]?.focus());
    }
  };

  const onChipKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const dir = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
      changeK(K_VALUES[(i + dir + K_VALUES.length) % K_VALUES.length]);
    } else if (e.key === "Home") {
      e.preventDefault();
      changeK(1);
    } else if (e.key === "End") {
      e.preventDefault();
      changeK(5);
    }
  };

  const activeRecipe = RECIPES.find(
    (r) => Math.abs(T - r.T) < 0.001 && k === r.k && seed === r.seed
  );
  const dirty =
    printed !== null &&
    printedFor !== null &&
    (Math.abs(printedFor.T - T) > 0.001 || printedFor.k !== k || printedFor.seed !== seed);

  const shownTokens = printed === null ? [] : printed.tokens.slice(0, visible);
  const printedTokens = shownTokens.filter((token) => token.word !== STOP);
  const finalToken = printed && visible > 0 ? printed.tokens[Math.min(visible, printed.tokens.length) - 1] : null;
  const rollText = finalToken
    ? `roll ${finalToken.u.toFixed(3)} → ${finalToken.word === STOP ? "stop card" : finalToken.word}`
    : "—";

  const applyRecipe = (recipe: (typeof RECIPES)[number]) => {
    setT(recipe.T);
    setK(recipe.k);
    setKFocus(recipe.k - 1);
    setSeed(recipe.seed);
    printWith(recipe.T, recipe.k, recipe.seed);
  };

  const randomSeed = () => {
    const next = uniformRandomSeed();
    setSeed(next);
    printWith(T, k, next);
  };

  const selectLine = (n: 1 | 2 | 3) => {
    setChoice(n);
    setSolved(n === SPOT_BUG.answer);
  };

  const clearCheck = () => {
    setChoice(null);
    setSolved(false);
  };

  return (
    <div className="b5-root b5-ch7">
      <p className="b5-handline b5-hand">
        Set the dial. Pick a seed. Print.
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch7-bench">
        <div className="b5-ch7-controls">
          <div className="b5-ch7-temp">
            <span className="b5-hand b5-ch7-control-label">Temperature</span>
            <TempDial id="b5-ch7-temp" value={T} onChange={(v) => setT(v)} compact />
          </div>

          <div className="b5-ch7-k">
            <span className="b5-hand b5-ch7-control-label">Top-k</span>
            <div className="b5-ch7-kchips" role="radiogroup" aria-label="Top-k cards kept">
              {K_VALUES.map((v, i) => (
                <button
                  key={v}
                  ref={(el) => {
                    chipRefs.current[i] = el;
                  }}
                  type="button"
                  role="radio"
                  aria-checked={k === v}
                  tabIndex={kFocus === i ? 0 : -1}
                  className="b5-ch7-chip"
                  onClick={() => changeK(v)}
                  onKeyDown={(e) => onChipKey(e, i)}
                >
                  {v}
                  {k === v ? (
                    <span className="b5-hand b5-ch7-kepttag" aria-hidden="true">
                      kept
                    </span>
                  ) : null}
                </button>
              ))}
            </div>
          </div>

          <div className="b5-ch7-seedrow">
            <SeedStepper id="b5-ch7-seed" label="Seed" value={seed} onChange={setSeed} />
            <button type="button" className="b5-textbtn b5-ch7-random" onClick={randomSeed}>
              <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                <rect x="3.5" y="3.5" width="17" height="17" rx="3" fill="#F4EEE0" stroke="currentColor" strokeWidth="1.5" />
                <circle cx="8.5" cy="8.5" r="1.2" fill="currentColor" />
                <circle cx="15.5" cy="15.5" r="1.2" fill="currentColor" />
                <circle cx="15.5" cy="8.5" r="1.2" fill="currentColor" />
                <circle cx="8.5" cy="15.5" r="1.2" fill="currentColor" />
              </svg>
              Random
            </button>
          </div>

          <div className="b5-ch7-recipes" role="group" aria-label="Recipes">
            {RECIPES.map((recipe) => {
              const active = activeRecipe?.id === recipe.id;
              return (
                <button
                  key={recipe.id}
                  type="button"
                  className={`b5-ch7-recipe b5-hand${active ? " b5-is-active" : ""}`}
                  aria-pressed={active}
                  onClick={() => applyRecipe(recipe)}
                >
                  <RecipeLine recipe={recipe} />
                  {active ? (
                    <span className="b5-ch7-here" aria-hidden="true">
                      here ↓
                    </span>
                  ) : null}
                </button>
              );
            })}
          </div>

          <button type="button" className="b5-btn b5-ch7-print" onClick={() => printWith(T, k, seed)}>
            <svg viewBox="0 0 28 24" aria-hidden="true" focusable="false">
              <path d="M7 8V3h14v5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
              <rect x="3" y="8" width="22" height="10" rx="2" fill="#E7C98C" stroke="currentColor" strokeWidth="1.8" />
              <path d="M7 14h14v7H7z" fill="#FBF7EE" stroke="currentColor" strokeWidth="1.8" />
              <path d="M10 17h8" stroke="currentColor" strokeWidth="1.4" />
            </svg>
            Print paragraph
          </button>
          <p className="b5-pencil-note b5-ch7-samenote">same seed + same knobs → same paragraph</p>
        </div>

        <div className="b5-ch7-printer">
          <div className="b5-ch7-box">
            <FanGlyph className="b5-ch7-boxfan" />
            <span className="b5-ch7-crank" aria-hidden="true">
              <svg
                className="b5-ch7-crank-arm"
                viewBox="0 0 44 44"
                style={{ transform: `rotate(${visible * 90}deg)` }}
              >
                <circle cx="22" cy="22" r="13" fill="#E7C98C" stroke="#23201C" strokeWidth="2" />
                <circle cx="22" cy="22" r="4.5" fill="#B4842C" stroke="#23201C" strokeWidth="1.6" />
                <path d="M22 22V8h10" fill="none" stroke="#23201C" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span className="b5-hand">maybe</span>
            </span>
            <span className="b5-ch7-slot" aria-hidden="true" />
          </div>

          <div className={`b5-ch7-tape${printing ? " b5-is-printing" : ""}`} aria-busy={printing}>
            <div className="b5-ch7-tape-holes" aria-hidden="true" />
            <p className="b5-ch7-paper">
              <span className="b5-ch7-prompt">{PROMPT}</span>
              {printedTokens.length > 0 ? (
                <span className="b5-ch7-generated">
                  {printedTokens.map((token, i) => (
                    <span key={`${i}-${token.word}`} className="b5-ch7-word">
                      {token.word === "." ? "." : ` ${token.word}`}
                    </span>
                  ))}
                </span>
              ) : (
                <span className="b5-ch7-blank" aria-hidden="true" />
              )}
            </p>
            {dirty ? <p className="b5-pencil-note b5-ch7-dirty">settings changed — press Print paragraph</p> : null}
            <span className="b5-ch7-zig" aria-hidden="true" />
          </div>

          <div className="b5-ch7-lastroll" aria-hidden="true">
            <span className="b5-ch7-rolltext b5-hand">{rollText}</span>
            <span className="b5-ch7-miniruler" aria-hidden="true">
              {finalToken ? <span style={{ left: `${finalToken.u * 100}%` }} /> : null}
            </span>
          </div>
        </div>
      </div>

      <div className="b5-ch7-bottom">
        <div className="b5-ch7-card">
          <span className="b5-ch7-card-hole" aria-hidden="true" />
          <div className="b5-ch7-card-head">
            <span className="b5-hand b5-ch7-card-title">Sampler card</span>
            <MintStamp label="kept" size={56} className="b5-ch7-cardstamp" />
          </div>
          <ol className="b5-ch7-cardrules">
            {SAMPLER_RULES.map((rule, i) => (
              <li key={rule.label}>
                <span className="b5-ch7-mini" aria-hidden="true">
                  <RuleDoodle index={i} />
                </span>
                <p>
                  <span className="b5-hand b5-ch7-rulelabel">{rule.label}:</span> {rule.body}
                </p>
              </li>
            ))}
          </ol>
        </div>

        <aside className="b5-ch7-check" aria-label="Recipe slip spot the bug">
          <p className="b5-ch7-checkhead">{SPOT_BUG.prompt}</p>
          <div className="b5-ch7-lines">
            {SPOT_BUG_LINES.map((line) => (
              <button
                key={line.n}
                type="button"
                className={`b5-ch7-line${choice === line.n ? " b5-is-tapped" : ""}${
                  solved && line.n === SPOT_BUG.answer ? " b5-is-right" : ""
                }`}
                aria-pressed={choice === line.n}
                onClick={() => selectLine(line.n)}
              >
                <span className="b5-ch7-linenum b5-hand">{line.n}</span>
                <span className="b5-ch7-linetext">{line.text}</span>
                {choice === line.n && line.n !== SPOT_BUG.answer ? (
                  <span className="b5-ch7-reddot" aria-hidden="true" />
                ) : null}
                {solved && line.n === SPOT_BUG.answer ? (
                  <span className="b5-ch7-greentick" aria-hidden="true">
                    ✓
                  </span>
                ) : null}
              </button>
            ))}
          </div>
          <div className="b5-ch7-checkresult" aria-live="polite">
            {choice === 3 ? (
              <>
                <p className="b5-ch7-righttext">{SPOT_BUG.right}</p>
                <p className="b5-pencil-note">{SPOT_BUG.reveal}</p>
                <div className="b5-ch7-fixedrow">
                  <MintStamp label="fixed" size={54} className="b5-ch7-fixed" />
                  <p className="b5-ch7-correction b5-hand">{SPOT_BUG.correction}</p>
                </div>
              </>
            ) : choice === 1 ? (
              <>
                <p className="b5-ch7-gentle">
                  {SPOT_BUG.wrong1.before}
                  <span className="b5-code">{SPOT_BUG.wrong1.code}</span>
                  {SPOT_BUG.wrong1.after}
                </p>
                <p className="b5-pencil-note">{SPOT_BUG.wrong1.nudge}</p>
              </>
            ) : choice === 2 ? (
              <>
                <p className="b5-ch7-gentle">{SPOT_BUG.wrong2.text}</p>
                <p className="b5-pencil-note">{SPOT_BUG.wrong2.nudge}</p>
              </>
            ) : null}
          </div>
          <button type="button" className="b5-textbtn b5-ch7-clear" onClick={clearCheck}>
            Clear
          </button>
        </aside>
      </div>

      <div className="b5-sr" aria-live="polite">
        {live}
      </div>

      <p className="b5-bodytext b5-prose">
        Here is the whole book on one bench. The prompt <span className="b5-code">{PROMPT}</span> feeds a small
        hand-built table of next-word logits. Each turn the bench softens the logits with your temperature, trims to
        top-k, rolls a seeded ticket, prints the picked word, and feeds the longer tape back. Turn the dial cold and
        narrow and the story loops; warm it and trim less, and the tail wakes up. Keep the sampler card when you are
        done.
      </p>

      <p className="b5-bridge">Next in Book 06: how a raw completion learns to become a helpful reply.</p>
    </div>
  );
}
