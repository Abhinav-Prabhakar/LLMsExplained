import { Fragment, useEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  END_STEP,
  LAYERS,
  SENTENCE,
  kibi,
  passesCached,
  passesNoCache,
  trayCards,
  trayNumbers,
} from "./kvcache";
import "./lesson.css";

const KV_CACHE_PY = `# kv_cache.py — one new token per step; past K/V stay on the tray
import numpy as np

def cached_step(x, layers, cache):
    """x: (1, 1, C) the new token's row; cache: per layer (K, V) of shape (1, t, C)."""
    for l, (wk, wv) in enumerate(layers):
        k, v = x @ wk, x @ wv                      # (1, 1, C) only the new token
        K, V = cache[l]
        cache[l] = (np.concatenate([K, k], axis=1), np.concatenate([V, v], axis=1))  # (1, t+1, C)
        K, V = cache[l]
        scores = x @ K.transpose(0, 2, 1) / np.sqrt(x.shape[-1])  # (1, 1, t)
        w = np.exp(scores - scores.max()); w /= w.sum(-1, keepdims=True)
        x = x + w @ V                              # (1, 1, C) + residual
    return x, cache

rng = np.random.default_rng(0)
T, C, L = 10, 8, 2                              # 10 tokens, width 8, 2 toy layers
layers = [(rng.normal(0, .3, (C, C)), rng.normal(0, .3, (C, C))) for _ in range(L)]
cache = [(np.zeros((1, 0, C)), np.zeros((1, 0, C))) for _ in range(L)]  # empty tray
x = rng.normal(size=(1, 1, C))                  # first token
for step in range(T):                           # passes = 10 (no cache would be 55)
    x, cache = cached_step(x, layers, cache)
print("stored per layer:", cache[0][0].shape, cache[0][1].shape, "| total cards:", 2 * L * T)`;

const KV_CACHE_OUT = `stored per layer: (1, 10, 8) (1, 10, 8) | total cards: 40`;

interface OdometerProps {
  value: number;
  label: string;
  tone: "red" | "blue";
  flip: string;
}

function Odometer({ value, label, tone, flip }: OdometerProps) {
  const digits = String(value).split("");
  return (
    <div className={`l6-odo l6-odo-${tone}`}>
      <span className="l6-odo-tag l6-wide-only" aria-hidden="true">
        {flip}
      </span>
      <div className="l6-odo-housing">
        <span className="l6-odo-digits" aria-hidden="true">
          {digits.map((d, i) => (
            <span key={`${value}-${i}`} className="l6-odo-digit">
              {d}
            </span>
          ))}
        </span>
      </div>
      <span className="l6-odo-label">{label}</span>
    </div>
  );
}

interface TallyResult {
  msg: string;
  tone: "good" | "nudge" | "plain";
  good: boolean;
}

function evalTally(noRaw: string, cacheRaw: string): TallyResult {
  if (noRaw.trim() === "" || cacheRaw.trim() === "") {
    return { msg: "Fill both windows first.", tone: "nudge", good: false };
  }
  const a = Number(noRaw);
  const b = Number(cacheRaw);
  if (!Number.isFinite(a) || !Number.isFinite(b)) {
    return { msg: "Fill both windows first.", tone: "nudge", good: false };
  }
  if (a === 55 && b === 10) {
    return {
      msg: "55 and 10. Saved: 45 passes. Now try 16 tokens: 136 and 16.",
      tone: "good",
      good: true,
    };
  }
  if (a === 45 && b === 10) return { msg: "45 counts only the re-reads. Add the 10 first reads: 55.", tone: "nudge", good: false };
  if (a === 55 && b === 55) return { msg: "The cache is the small number: one pass per token, so 10.", tone: "nudge", good: false };
  if (a === 55 && (b === 9 || b === 11)) {
    return { msg: "With a cache each token is read once — including the first: 10.", tone: "nudge", good: false };
  }
  if (a === 10 && b === 55) return { msg: "Swap them: the cache is the small number.", tone: "nudge", good: false };
  if (b === 10) {
    return { msg: "Add the reads step by step: 1 + 2 + 3 + … + 10. Pair the ends: five 11s → 55.", tone: "nudge", good: false };
  }
  if (a === 55) return { msg: "One token enters the blocks per step: 10 steps, 10 passes.", tone: "nudge", good: false };
  return {
    msg: "Check each window on its own: the cache counts one pass per token; the old way counts the whole page every time.",
    tone: "nudge",
    good: false,
  };
}

function TallyWindow({
  id,
  label,
  value,
  onChange,
  good,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (v: string) => void;
  good: boolean;
}) {
  const setNum = (n: number) => onChange(String(Math.max(0, Math.min(999, Math.round(n)))));
  const step = (delta: number) => {
    const cur = value.trim() === "" ? 0 : Number(value);
    setNum((Number.isFinite(cur) ? cur : 0) + delta);
  };
  return (
    <div className={`l6-tally-window${good ? " is-good" : ""}`}>
      <label htmlFor={id} className="l6-tally-label">
        {label}
      </label>
      <span className="l6-odo-input">
        <button type="button" className="l6-step" aria-label={`Decrease ${label}`} onClick={() => step(-1)}>
          −
        </button>
        <input
          id={id}
          className="l6-tally-input"
          type="text"
          inputMode="numeric"
          pattern="[0-9]*"
          autoComplete="off"
          maxLength={3}
          value={value}
          onChange={(e) => onChange(e.target.value.replace(/[^\d]/g, "").slice(0, 3))}
          onKeyDown={(e) => {
            if (e.key === "ArrowUp") {
              e.preventDefault();
              step(1);
            } else if (e.key === "ArrowDown") {
              e.preventDefault();
              step(-1);
            }
          }}
        />
        <button type="button" className="l6-step" aria-label={`Increase ${label}`} onClick={() => step(1)}>
          +
        </button>
        {good && (
          <span className="l6-tally-tick" aria-hidden="true">
            <svg viewBox="0 0 20 20" focusable="false">
              <circle cx="10" cy="10" r="8.6" fill="#bfe3c6" stroke="#275a3a" strokeWidth="1.5" />
              <path d="M5.6 10.4 8.8 13.4 14.6 6.8" fill="none" stroke="#275a3a" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
        )}
      </span>
    </div>
  );
}

export default function Ch6_1KvCache() {
  const reducedMotion = usePrefersReducedMotion();
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [inNo, setInNo] = useState("");
  const [inCache, setInCache] = useState("");
  const [checked, setChecked] = useState(false);
  const [showArith, setShowArith] = useState(false);
  const tickRefs = useRef<(HTMLButtonElement | null)[]>([]);

  // Auto-play: 900ms cadence, never under reduced motion.
  useEffect(() => {
    if (!playing || reducedMotion || step >= END_STEP) return;
    const id = window.setInterval(() => setStep((s) => Math.min(END_STEP, s + 1)), 900);
    return () => window.clearInterval(id);
  }, [playing, reducedMotion, step]);

  useEffect(() => {
    if (step >= END_STEP && playing) setPlaying(false);
  }, [step, playing]);

  const jumpTo = (j: number) => {
    setPlaying(false);
    setStep(Math.max(0, Math.min(END_STEP, j)));
  };

  const onStep = () => {
    setPlaying(false);
    setStep((s) => Math.min(END_STEP, s + 1));
  };

  const onPlay = () => {
    if (reducedMotion) {
      setPlaying(false);
      setStep((s) => (s >= END_STEP ? 0 : END_STEP));
      return;
    }
    if (step >= END_STEP) {
      setStep(0);
      setPlaying(true);
    } else {
      setPlaying((v) => !v);
    }
  };

  const reset = () => {
    setPlaying(false);
    setStep(0);
  };

  const tabbableTick = step === 0 ? 1 : step;
  const onTickKey = (e: KeyboardEvent<HTMLButtonElement>, j: number) => {
    let next = j;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (j % END_STEP) + 1;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = ((j - 2 + END_STEP) % END_STEP) + 1;
    else if (e.key === "Home") next = 1;
    else if (e.key === "End") next = END_STEP;
    else return;
    e.preventDefault();
    jumpTo(next);
    tickRefs.current[next]?.focus();
  };

  const noTotal = passesNoCache(step);
  const cacheTotal = passesCached(step);
  const cards = trayCards(step);
  const numbers = trayNumbers(step);

  const caption =
    step === 0
      ? "Press Step. Each step reads one more token and predicts the next."
      : step === 1
        ? "Step 1 costs the same both ways: one token."
        : step === END_STEP
          ? "Ten tokens: 55 reads the old way, 10 with the tray. You saved 45."
          : `Step ${step}: no cache reads ${step} tokens again; the cache reads 1 and files +4 cards (256 numbers).${
              step === 4 ? " Without a cache, step 4 re-reads four tokens to add one." : ""
            }`;

  const liveMsg =
    step === 0
      ? "Step 0: no cache total 0. Cached total 0. Tray empty."
      : step === END_STEP
        ? "Step 10: no cache +10, total 55. Cached +1, total 10. Tray: 40 cards, 2,560 numbers. Saved: 45 passes."
        : `Step ${step}: no cache +${step}, total ${passesNoCache(step)}. Cached +1, total ${step}. Tray: ${cards} cards, ${kibi(numbers)} numbers.`;

  const traySummary = `stored: ${kibi(numbers)} numbers (${step} KiB) · +256 numbers (1 KiB)`;
  const rulerSummary =
    "context window: 1,024 tokens. Tiny GPT-2, full window: 1.0 MiB · GPT-2 small, full window: 72 MiB. 10 of 1,024 — room for 102× more.";

  const verdict = checked ? evalTally(inNo, inCache) : null;
  const bothGood = verdict?.good ?? false;
  const editNo = (v: string) => {
    setInNo(v);
    setChecked(false);
    setShowArith(false);
  };
  const editCache = (v: string) => {
    setInCache(v);
    setChecked(false);
    setShowArith(false);
  };

  return (
    <div className="l6 l6-s1">
      <p className="l6-lede">
        To read token 10, the model needs tokens 1 through 9. Without help it re-reads the whole line — every token,
        every layer — at every step.
      </p>

      <div className="l6-shelf">
        <div className="l6-shelf-head">Step t: read token t → predict token t+1</div>
        <ol className="l6-shelf-slots">
          {SENTENCE.map((tok, i) => {
            const visible = i <= step;
            const k = i + 1;
            return (
              <li key={i}>
                {visible ? (
                  <button
                    type="button"
                    tabIndex={-1}
                    className={`l6-slot is-filled${step === k ? " is-current" : ""}`}
                    aria-label={`Jump to step ${k}: ${tok}`}
                    onClick={() => jumpTo(k)}
                  >
                    <span className="l6-slot-num">{k}</span>
                    <span className="l6-slot-tok">{tok}</span>
                  </button>
                ) : (
                  <span className="l6-slot is-blank">
                    <span className="l6-slot-num">{k}</span>
                    <span className="l6-slot-blank" aria-hidden="true">
                      ·
                    </span>
                  </span>
                )}
              </li>
            );
          })}
        </ol>
      </div>

      <div className="l6-hatch">
        <div className="l6-lanes">
          <div className="l6-block" aria-hidden="true">
            <svg viewBox="0 0 100 190" preserveAspectRatio="none" focusable="false">
              <path
                d="M9 8 C 36 4, 68 6, 91 9 C 94 60, 95 130, 92 182 C 64 186, 34 185, 8 181 C 5 130, 6 58, 9 8 Z"
                fill="#fbf7ee"
                stroke="#6e675e"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <path d="M4 52 h8 M88 52 h8 M4 140 h8 M88 140 h8" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
              <path d="M22 24 C 36 22, 48 26, 60 23 M26 172 C 40 175, 52 170, 64 173" stroke="#6e675e" strokeWidth="1" opacity="0.45" fill="none" />
            </svg>
            <span className="l6-block-label">blocks ×2</span>
          </div>

          <div className="l6-lane-cell l6-lane-a">
            <div className="l6-lane-label l6-lane-a-label">Whole page again — no cache</div>
            <div className="l6-lane-note">
              <span className="l6-wide-only">read 1, 2, 3 … t tokens</span>
              <span className="l6-compact-only">read 1..t tokens</span>
              <span className="l6-lane-flip l6-compact-only">+{step} this step</span>
            </div>
            <div className="l6-ghosts" aria-hidden="true">
              {step === 0 ? (
                <span className="l6-ghost-empty">no slips yet</span>
              ) : (
                <>
                  <span className="l6-ghost-stack">
                    {Array.from({ length: step }, (_, i) => (
                      <span key={`${step}-${i}`} className="l6-ghost" style={{ "--i": i } as CSSProperties}>
                        <span className="l6-ghost-word">again</span>
                      </span>
                    ))}
                  </span>
                  {step >= 2 && <span className="l6-ghost-count">×{step}</span>}
                  <svg className="l6-mini-arrow" viewBox="0 0 22 12" aria-hidden="true" focusable="false">
                    <path d="M2 6 H18 M13 2 L19 6 L13 10" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </>
              )}
            </div>
          </div>

          <div className="l6-counter-cell l6-counter-a">
            <Odometer value={noTotal} label="token-passes · no cache" tone="red" flip={`+${step} this step`} />
          </div>

          <div className="l6-bridge-cell" aria-hidden={step < END_STEP}>
            {step >= END_STEP && (
              <span className="l6-bridge-note">
                <svg viewBox="0 0 26 16" focusable="false">
                  <path d="M3 3 C 8 12, 16 12, 22 4 M16 3 L22 4 L21 10" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                5.5× fewer reads at 10 tokens
              </span>
            )}
          </div>

          <div className="l6-lane-cell l6-lane-b">
            <div className="l6-lane-label l6-lane-b-label">Cached — read each token once</div>
            <div className="l6-lane-note">
              <span>one K + one V per layer, kept</span>
              <span className="l6-lane-flip l6-compact-only">+{step > 0 ? 1 : 0} this step</span>
            </div>
            <div className="l6-ghosts l6-single-wrap" aria-hidden="true">
              {step === 0 ? (
                <span className="l6-ghost-empty">no slips yet</span>
              ) : (
                <>
                  <span key={step} className="l6-ghost l6-ghost-single">
                    {SENTENCE[step - 1]}
                  </span>
                  <svg className="l6-mini-arrow" viewBox="0 0 22 12" aria-hidden="true" focusable="false">
                    <path d="M2 6 H18 M13 2 L19 6 L13 10" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </>
              )}
            </div>
          </div>

          <div className="l6-counter-cell l6-counter-b">
            <Odometer value={cacheTotal} label="token-passes · cached" tone="blue" flip={`+${step > 0 ? 1 : 0} this step`} />
          </div>
        </div>

        <aside className="l6-traycol" aria-label="K/V tray and context ruler">
          <div className="l6-tray" title={traySummary}>
            <div className="l6-tray-head">
              <span className="l6-tray-title">K/V tray</span>
              <span className="l6-hold-tag" aria-hidden="true">
                hold
              </span>
            </div>
            <div className="l6-tray-shelves">
              {Array.from({ length: LAYERS }, (_, layer) => (
                <div key={layer} className="l6-shelf-row">
                  <div className="l6-shelf-cards">
                    <div className="l6-stamps l6-wide-only" aria-hidden="true">
                      {step > 0 && (
                        <>
                          <span>{step}·K·L{layer}</span>
                          <span>{step}·V·L{layer}</span>
                        </>
                      )}
                    </div>
                    <div className="l6-cards">
                      {Array.from({ length: step }, (_, ti) => (
                        <Fragment key={ti}>
                          <span
                            className={`l6-card l6-card-k${ti === step - 1 ? " is-new" : ""}`}
                            style={{ "--ci": layer * 2 } as CSSProperties}
                            title={`${ti + 1}·K·layer ${layer}`}
                          />
                          <span
                            className={`l6-card l6-card-v${ti === step - 1 ? " is-new" : ""}`}
                            style={{ "--ci": layer * 2 + 1 } as CSSProperties}
                            title={`${ti + 1}·V·layer ${layer}`}
                          />
                        </Fragment>
                      ))}
                      {step === 0 && <span className="l6-cards-empty">empty shelf</span>}
                    </div>
                  </div>
                  <div className="l6-shelf-label">
                    layer {layer}
                    <span className="l6-shelf-count l6-compact-only"> · {2 * step} cards</span>
                  </div>
                </div>
              ))}
            </div>
            <div className="l6-tray-count l6-compact-only">
              {2 * step} + {2 * step} cards
            </div>
            <div className="l6-tray-rim" aria-hidden="true" />
            <span className="sr-only">
              Tray: layer 0 has {2 * step} cards, layer 1 has {2 * step} cards.
              {step > 0
                ? ` Newest edges ${step}·K·L0, ${step}·V·L0, ${step}·K·L1, ${step}·V·L1.`
                : " Empty."}
            </span>
          </div>

          <div className="l6-tray-stats">
            <p className="l6-tray-stored">stored: {kibi(numbers)} numbers ({step} KiB)</p>
            <p className="l6-tray-inc">+256 numbers (1 KiB)</p>
            <p className="l6-tray-motto">K and V never change once written</p>
          </div>

          <div className="l6-ruler-v l6-wide-only" title={rulerSummary} aria-hidden="true">
            <div className="l6-ruler-track">
              <span className="l6-ruler-here" />
              {[1024, 768, 512, 256, 0].map((tick, idx) => (
                <span key={tick} className="l6-ruler-tick" style={{ bottom: `${(1 - idx / 4) * 100}%` }}>
                  <span className="l6-ruler-tick-label">{tick === 1024 ? "1,024" : tick === 768 ? "768" : tick === 512 ? "512" : tick === 256 ? "256" : "0"}</span>
                </span>
              ))}
            </div>
          </div>

          <div className="l6-ruler-notes">
            <p className="l6-ruler-callout">10 tokens here — room for 1,024</p>
            <p className="l6-ruler-margin">10 of 1,024 — room for 102× more</p>
            <p className="l6-ruler-foot">context window: 1,024 tokens</p>
            <p className="l6-ruler-foot">Tiny GPT-2, full window: 1.0 MiB · GPT-2 small, full window: 72 MiB</p>
          </div>

          <div className="l6-ruler-h l6-compact-only" title={rulerSummary} aria-hidden="true">
            <div className="l6-ruler-h-track">
              <span className="l6-ruler-h-here" />
              {[0, 256, 512, 768, 1024].map((tick) => (
                <span key={tick} className="l6-ruler-h-tick" style={{ left: `${(tick / 1024) * 100}%` }}>
                  <span>{tick === 1024 ? "1,024" : tick}</span>
                </span>
              ))}
            </div>
          </div>
        </aside>
      </div>

      <p className="l6-caption" aria-hidden="true">
        {caption}
      </p>
      <div className="sr-only" aria-live="polite">
        {liveMsg}
      </div>

      <p className="l6-lede l6-lede-before-controls l6-under-shelf">
        Keys and values don't change once computed. Keep them on a tray and each new token costs one pass through the
        blocks: its own.
      </p>

      <div className="l6-lane-controls">
        <div className="l6-controls-row">
          <button type="button" className="doodle-btn l6-step-btn l6-primary" onClick={onStep} disabled={step >= END_STEP}>
            {step >= END_STEP ? "Done" : "Step"}
          </button>
          <button type="button" className="doodle-btn l6-play-btn" onClick={onPlay}>
            {playing ? "Pause" : step >= END_STEP ? "Replay" : "Play"}
          </button>
          <button type="button" className="l6-reset l6-reset-inline" onClick={reset}>
            Reset
          </button>
        </div>

        <div className="l6-ticks-row">
          <div className="l6-step-ticks l6-wide-only" role="group" aria-label="Jump to step">
            {Array.from({ length: END_STEP }, (_, i) => i + 1).map((j) => (
              <button
                key={j}
                ref={(el) => {
                  tickRefs.current[j] = el;
                }}
                type="button"
                className={`l6-tick-btn${j <= step ? " is-done" : ""}${j === step ? " is-current" : ""}`}
                tabIndex={j === tabbableTick ? 0 : -1}
                aria-label={`Step ${j} of 10`}
                aria-current={j === step ? "step" : undefined}
                onClick={() => jumpTo(j)}
                onKeyDown={(e) => onTickKey(e, j)}
              >
                {j}
              </button>
            ))}
          </div>

          <div className="l6-ticks-compact l6-compact-only">
            <button type="button" className="l6-tick-nav" aria-label="Previous step" onClick={() => jumpTo(step - 1)} disabled={step <= 0}>
              ‹
            </button>
            <span className="l6-step-label">
              <span className="l6-step-of">step {step} of 10</span>
              <span className="l6-step-slash">step {step} / 10</span>
            </span>
            <button type="button" className="l6-tick-nav" aria-label="Next step" onClick={() => jumpTo(step + 1)} disabled={step >= END_STEP}>
              ›
            </button>
          </div>

          <span className="l6-saved-slot">
            {step >= END_STEP && <span className="l6-saved-stamp">10 tokens · 55 reads vs 10 reads · 45 saved</span>}
          </span>
        </div>
      </div>

      <section className="l6-tally" aria-label="Fill the tally">
        <p className="l6-tally-prompt">Cover the counters. Ten tokens, one at a time: how many token-passes?</p>
        <div className="l6-tally-row">
          <TallyWindow id="l6-tally-no" label="no cache" value={inNo} onChange={editNo} good={bothGood} />
          <TallyWindow id="l6-tally-cache" label="with cache" value={inCache} onChange={editCache} good={bothGood} />
          <button
            type="button"
            className="l6-check-btn"
            onClick={() => {
              setChecked(true);
              if (!evalTally(inNo, inCache).good) setShowArith(false);
            }}
          >
            Check
          </button>
        </div>
        <div className="l6-tally-feedback" aria-live="polite">
          {verdict && <p className={`l6-tally-msg${verdict.good ? " is-good" : ""}`}>{verdict.msg}</p>}
          {bothGood && (
            <button type="button" className="l6-tally-reveal-btn" aria-expanded={showArith} onClick={() => setShowArith((v) => !v)}>
              {showArith ? "Hide the arithmetic" : "Show the arithmetic"}
            </button>
          )}
          {bothGood && showArith && (
            <p className="l6-tally-arith">no cache: 1 + 2 + … + 10 = 55 · cached: 1 per token = 10 · saved 45</p>
          )}
        </div>
      </section>

      <div className="l6-code">
        <CodeBlock code={KV_CACHE_PY} label="kv_cache.py" output={KV_CACHE_OUT} highlightLines={[9, 11]} />
        <p className="l6-point">
          <code>{"cache[l] = (np.concatenate([K, k], axis=1), np.concatenate([V, v], axis=1))"}</code> — the tray grows
          by one column per layer and nothing already on it is touched; and{" "}
          <code>{"scores = x @ K.transpose(0, 2, 1) / np.sqrt(x.shape[-1])"}</code> — only the new token's single query
          row attends over the whole cached history. Toy sizes (10 tokens, width 8, 2 layers, single head per layer)
          keep the print small; in the real model <code>k</code> and <code>v</code> are the two thirds of{" "}
          <code>c_attn</code>'s output and each layer stores per-head slices of shape{" "}
          <code>(B, nh, T, head_dim)</code>.
        </p>
      </div>

      <p className="l6-bridge">One pass per new token. Now the spare knobs: how big should the machine be?</p>
    </div>
  );
}
