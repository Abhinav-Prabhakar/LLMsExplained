import { useEffect, useState } from "react";
import { PROMPT_TOKENS, oneDecimal } from "./sampler";
import { FanGlyph, MintStamp } from "./parts";
import "./book.css";

function rereadPerTurn(n: number): number {
  return 3 + n;
}
function rereadTotal(n: number): number {
  return (n * (n + 7)) / 2;
}
function cacheReads(n: number): number {
  return n === 1 ? 4 : 1;
}
function cacheTotal(n: number): number {
  return n + 3;
}
function rowsStored(n: number): number {
  return n + 3;
}
function ratio(n: number): number {
  return rereadTotal(n) / cacheTotal(n);
}
function ratioTag(n: number): string {
  const rt = rereadTotal(n);
  const ct = cacheTotal(n);
  if (n === 1) return `${rt} ÷ ${ct} = 1.0× — same first pass`;
  return `${rt} ÷ ${ct} = ${oneDecimal(ratio(n))}× fewer token-visits`;
}
function singular(n: number): string {
  return n === 1 ? "token" : "tokens";
}

const LEDGER_LABELS = [...PROMPT_TOKENS, "word 1", "word 2", "word 3", "word 4", "word 5"];

function Odometer({ label, value, unit }: { label: string; value: number; unit: string }) {
  return (
    <div className="b5-ch5-odo">
      <span className="b5-ch5-odo-label b5-hand">{label}</span>
      <span className="b5-ch5-odo-window">
        <b>{value}</b>
        <small>{unit}</small>
      </span>
    </div>
  );
}

export default function Ch5() {
  const [step, setStep] = useState(6);
  const [live, setLive] = useState("");
  const [answer, setAnswer] = useState(0);
  const [stamped, setStamped] = useState(false);

  const rRead = rereadPerTurn(step);
  const rTotal = rereadTotal(step);
  const cRead = cacheReads(step);
  const cTotal = cacheTotal(step);
  const rows = rowsStored(step);
  const entries = rows * 2;

  const announce = (n: number) => {
    const r = rereadPerTurn(n);
    const rt = rereadTotal(n);
    const c = cacheReads(n);
    const ct = cacheTotal(n);
    setLive(
      `Step ${n}. Reread: ${r} tokens this turn, ${rt} total. Remember: ${c} this turn, ${ct} total, ${n + 3} ledger rows stored.`
    );
  };

  useEffect(() => {
    const id = window.setTimeout(() => announce(step), 150);
    return () => window.clearTimeout(id);
  }, [step]);

  const setStepTo = (next: number, immediate = false) => {
    const n = Math.max(1, Math.min(6, next));
    setStep(n);
    if (immediate) announce(n);
  };

  const clampAnswer = (v: number) => Math.max(0, Math.min(200, Math.round(v)));

  const stamp = () => {
    setStamped(true);
  };

  return (
    <div className="b5-root b5-ch5">
      <p className="b5-handline b5-hand">
        Reread everything? Or keep notes?
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch5-desks">
        <section className="b5-ch5-desk" aria-label="Reread desk">
          <div className="b5-ch5-desk-head">
            <span className="b5-ch5-tag b5-hand">REREAD</span>
            <span className="b5-pencil-note b5-ch5-again">read again… again… again…</span>
          </div>
          <div className="b5-ch5-accordion" aria-label="Turns and tokens reread">
            {[1, 2, 3, 4, 5, 6].map((n) => (
              <div key={n} className={`b5-ch5-curl${n === step ? " b5-is-active" : ""}`}>
                <span className="b5-hand b5-ch5-curl-turn">turn {n}</span>
                <span className="b5-ch5-curl-read">
                  <b>{rereadPerTurn(n)}</b>
                  <span className="b5-ch5-curl-unit"> tokens</span>
                </span>
                <span className="b5-ch5-ticks" aria-hidden="true" />
                {n === step ? <span className="b5-hand b5-ch5-curl-now">here</span> : null}
              </div>
            ))}
          </div>
          <div className="b5-ch5-odos">
            <Odometer label="this turn" value={rRead} unit={`${singular(rRead)}`} />
            <Odometer label="total" value={rTotal} unit="token-visits" />
          </div>
          <p className="b5-ch5-desk-note">
            {step === 1
              ? "First pass is the same for both: four tokens read."
              : `reads ${3 + step} tokens this turn (the whole tape)`}
          </p>
        </section>

        <div className="b5-ch5-crease" aria-hidden="true" />

        <section className="b5-ch5-desk" aria-label="Remember desk with key-value ledger">
          <div className="b5-ch5-desk-head">
            <span className="b5-ch5-tag b5-hand">REMEMBER · KV CACHE</span>
            <span className="b5-pencil-note b5-ch5-samefan">same fan, new tape</span>
          </div>
          <div className="b5-ch5-ledger">
            <div className="b5-ch5-ledger-spine" aria-hidden="true" />
            <div className="b5-ch5-ledger-cover" aria-hidden="true">
              <FanGlyph />
              <span className="b5-hand">Maybe Fan</span>
            </div>
            <div className="b5-ch5-ledger-head" aria-hidden="true">
              <span>token</span>
              <span>K</span>
              <span>V</span>
            </div>
            <ol className="b5-ch5-ledger-rows">
              {Array.from({ length: 9 }, (_, i) => {
                const n = i + 1;
                const filled = n <= rows;
                const isNew = n === rows;
                return (
                  <li
                    key={n}
                    className={`b5-ch5-lrow${filled ? " b5-is-filled" : " b5-is-empty"}${isNew ? " b5-is-new" : ""}`}
                    aria-label={`Row ${n}: ${filled ? LEDGER_LABELS[i] : "empty"}, K and V ${
                      filled ? "kept" : "waiting"
                    }`}
                  >
                    <span className="b5-ch5-ltoken">
                      <em>{n}</em> {filled ? LEDGER_LABELS[i] : "—"}
                    </span>
                    <span className="b5-ch5-kcell">{filled ? <i aria-hidden="true" /> : null}</span>
                    <span className="b5-ch5-vcell">{filled ? <i aria-hidden="true" /> : null}</span>
                    <span className={`b5-hand b5-ch5-lmark${isNew ? " b5-is-new" : ""}`}>
                      {filled ? (isNew ? "new" : "kept ✓") : ""}
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>
          <div className="b5-ch5-odos">
            <Odometer label="this turn" value={cRead} unit={singular(cRead)} />
            <Odometer label="total" value={cTotal} unit="token-visits" />
          </div>
          <p className="b5-ch5-desk-note">rows stored: {rows} tokens ({entries} entries)</p>
          {step >= 2 ? (
            <p className="b5-ch5-ledger-note">writes row {rows} once; earlier rows stay kept.</p>
          ) : null}
        </section>
      </div>

      <p className="b5-pencil-note b5-ch5-under">same six new words; the sixth word waits on the tape for its turn.</p>

      <div className="b5-ch5-scrub">
        <div className="b5-ch5-scrub-head">
          <label htmlFor="b5-ch5-step" className="b5-hand b5-ch5-scrub-label">Words generated so far</label>
          <div className="b5-ch5-stepbtns">
            <button
              type="button"
              aria-label="Fewer steps"
              className="b5-step-btn"
              disabled={step <= 1}
              onClick={() => setStepTo(step - 1, true)}
            >
              −
            </button>
            <span className="b5-ch5-stepnum b5-hand">{step}</span>
            <button
              type="button"
              aria-label="More steps"
              className="b5-step-btn"
              disabled={step >= 6}
              onClick={() => setStepTo(step + 1, true)}
            >
              +
            </button>
          </div>
        </div>
        <input
          id="b5-ch5-step"
          type="range"
          min={1}
          max={6}
          step={1}
          value={step}
          aria-valuetext={`${step} word${step === 1 ? "" : "s"}`}
          onChange={(e) => setStepTo(Number(e.target.value))}
        />
        <div className="b5-ch5-scrub-ticks" aria-hidden="true">
          {[1, 2, 3, 4, 5, 6].map((n) => (
            <span key={n}>{n === 1 ? "1 word" : n === 6 ? "6 words" : n}</span>
          ))}
        </div>
        <div className="b5-ch5-ratio b5-hand" aria-live="off">
          <span>{ratioTag(step)}</span>
          <svg viewBox="0 0 70 24" aria-hidden="true" focusable="false">
            <path d="M2 16C20 4 42 4 62 10" fill="none" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" />
            <path d="m56 5 7 5-8 3" fill="none" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <em className="b5-pencil-note">same words, fewer visits</em>
        </div>
      </div>

      <div className="b5-ch5-bottom">
        <p className="b5-pencil-note b5-ch5-caption">token-visit = one token passed through the model once</p>
        <aside className="b5-ch5-check" aria-label="Ten words without a cache">
          <p className="b5-ch5-check-prompt">
            Ten new words, same four-token prompt, no cache. How many token-visits?
          </p>
          <div className="b5-ch5-answer">
            <button
              type="button"
              className="b5-step-btn"
              aria-label="Decrease answer"
              onClick={() => {
                setAnswer((v) => clampAnswer(v - 1));
                setStamped(false);
              }}
            >
              −
            </button>
            <div className="b5-ch5-odometer">
              <label htmlFor="b5-ch5-answer" className="b5-hand">token-visits</label>
              <input
                id="b5-ch5-answer"
                type="number"
                min={0}
                max={200}
                step={1}
                inputMode="numeric"
                value={answer}
                onChange={(e) => {
                  const n = Number(e.target.value);
                  setAnswer(clampAnswer(Number.isFinite(n) ? n : 0));
                  setStamped(false);
                }}
                onKeyDown={(e) => {
                  if (e.key === "PageUp" || e.key === "PageDown") {
                    e.preventDefault();
                    setAnswer((v) => clampAnswer(v + (e.key === "PageUp" ? 10 : -10)));
                    setStamped(false);
                  }
                }}
              />
            </div>
            <button
              type="button"
              className="b5-step-btn"
              aria-label="Increase answer"
              onClick={() => {
                setAnswer((v) => clampAnswer(v + 1));
                setStamped(false);
              }}
            >
              +
            </button>
          </div>
          <button type="button" className="b5-btn b5-ch5-stamp" onClick={stamp}>
            Stamp answer
          </button>
          <div className="b5-ch5-check-result" aria-live="polite">
            {stamped ? (
              <>
                {answer === 85 ? <MintStamp label="85" size={54} className="b5-ch5-mint" /> : null}
                <p className={answer === 85 ? "b5-ch5-checkyes" : "b5-ch5-checkgentle"}>
                  {answer === 85
                    ? "85. The passes read 4, 5, 6, …, 13 tokens; their sum is 85. With the cache it would be 4 + 9 = 13 — about 6.5× fewer."
                    : answer === 13
                      ? "That is the cached count: 4 + 9 = 13. Without a cache, each of the ten passes rereads the whole tape: 4 + 5 + … + 13."
                      : answer >= 40 && answer <= 100
                        ? "You are in the range: add the ten pass sizes, 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13."
                        : "Count the ten passes: turn 1 reads 4 tokens, turn 2 reads 5; keep going to turn 10 reading 13."}
                </p>
                <p className="b5-pencil-note b5-ch5-reveal">
                  85 token-visits (4 + 5 + … + 13). With the cache: 4 + 9 = 13.
                </p>
                <button type="button" className="b5-textbtn" onClick={() => setStamped(false)}>
                  Change the number and stamp again
                </button>
              </>
            ) : null}
          </div>
        </aside>
      </div>

      <div className="b5-sr" aria-live="polite">{live}</div>

      <p className="b5-bodytext b5-prose">
        Without help, each turn feeds the whole tape through the model again: four tokens, then five, then six,
        recomputing what earlier turns already worked out. A key-value cache keeps those earlier notes. Every layer
        writes one key entry and one value entry for each token it reads; on the next turn, only the new token needs a
        pass. The odds come out the same — you just stop redoing old work. Token-visits drop from 39 to 9 for six new
        words.
      </p>

      <p className="b5-bridge">The loop is quick now. Give the dice a memory of their own.</p>
    </div>
  );
}
