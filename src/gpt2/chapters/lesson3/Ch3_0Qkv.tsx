import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py, ShapeTag } from "../../kit/ui";
import { roughArrow } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { RoughPaths } from "./parts";
import {
  K,
  Q,
  QKV_CODE,
  QKV_OUTPUT,
  RAW,
  RAW2,
  TOKENS,
  U,
  V,
  fmtFixed,
  fmtSigned,
  rawNum,
  tokenAria,
} from "./data";
import "./lesson.css";

const CARD_DEFS = [
  { id: "q", tone: "blue", w: "wq", title: "q · search slip", job: "what I'm looking for", rows: Q },
  { id: "k", tone: "red", w: "wk", title: "k · spine label", job: "what I advertise", rows: K },
  { id: "v", tone: "mint", w: "wv", title: "v · page contents", job: "what I'll hand over", rows: V },
] as const;

/** Smooth 200ms count-up of a raw score; instant when motion is reduced. */
function useCountUp(target: number, reduced: boolean): number {
  const [shown, setShown] = useState(target);
  const shownRef = useRef(target);

  useEffect(() => {
    if (reduced) {
      shownRef.current = target;
      setShown(target);
      return;
    }
    const from = shownRef.current;
    if (from === target) return;
    const start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / 200);
      const eased = 1 - (1 - t) * (1 - t);
      const next = t >= 1 ? target : from + (target - from) * eased;
      shownRef.current = next;
      setShown(next);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, reduced]);

  return shown;
}

export default function Ch3_0Qkv() {
  const [tok, setTok] = useState(2);
  const [keyTok, setKeyTok] = useState(1);
  const [answer, setAnswer] = useState<"true" | "false" | null>(null);
  const [status, setStatus] = useState("");
  const reduced = usePrefersReducedMotion();

  const raw = RAW[tok][keyTok];
  const counted = useCountUp(rawNum(tok, keyTok), reduced);
  const rawText = fmtFixed(counted, 2);
  const signNote = raw >= 0 ? "positive: they point the same way" : "negative: they pull apart";

  const fan = useMemo(
    () => ({
      q: roughArrow(286, 2, 101, 45, { seed: "fan-q", stroke: "#2F5D8C", strokeWidth: 2.3, roughness: 1.8 }),
      k: roughArrow(304, 2, 304, 45, { seed: "fan-k", stroke: "#C8462F", strokeWidth: 2.3, roughness: 1.8 }),
      v: roughArrow(322, 2, 507, 45, { seed: "fan-v", stroke: "#3F7A55", strokeWidth: 2.3, roughness: 1.8 }),
    }),
    []
  );

  const pickTok = (i: number) => {
    setTok(i);
    setStatus(
      `${TOKENS[i]} projected. q, k and v are each (6, 64). q of ${TOKENS[i]} dotted with k of ${TOKENS[keyTok]} is ${RAW2[i][keyTok]}.`
    );
  };

  const pickKey = (i: number) => {
    setKeyTok(i);
    setStatus(`q of ${TOKENS[tok]} dotted with k of ${TOKENS[i]} is ${RAW2[tok][i]}.`);
  };

  const u8 = U[tok].slice(0, 8);
  const q8 = Q[tok].slice(0, 8);
  const k8 = K[keyTok].slice(0, 8);
  const prod8 = q8.map((v, i) => fmtSigned(v * k8[i], 2));
  const tokName = TOKENS[tok];
  const keyName = TOKENS[keyTok];

  return (
    <div className="l3-root l3-qkv">
      <p className="l3-sr" role="status" aria-live="polite">
        {status}
      </p>

      <h2 className="l3-scene-head">Pick a token. Watch it go three ways.</h2>

      {/* Row A — sentence strip */}
      <div className="l3-sentence" role="group" aria-label="Choose a token to project">
        {TOKENS.map((word, i) => (
          <button
            key={i}
            type="button"
            className={`l3-word${tok === i ? " is-on" : ""}`}
            aria-pressed={tok === i}
            aria-label={tokenAria(i)}
            onClick={() => pickTok(i)}
          >
            <span className="l3-word-idx" aria-hidden="true">
              {i}
            </span>
            <span className="l3-word-txt" aria-hidden="true">
              {word}
            </span>
            <svg className="l3-word-swash" viewBox="0 0 64 8" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <path d="M2 5 C 16 2.2, 44 1.6, 62 4.4" fill="none" stroke="#2F5D8C" strokeWidth="2.4" strokeLinecap="round" />
            </svg>
          </button>
        ))}
      </div>

      {/* Row B — lifted 64-number row */}
      <div className="l3-slip-wrap">
        <span className="l3-slip-label">ln_1(row) · 64 numbers</span>
        <div
          key={`slip-${tok}`}
          className="l3-slip l3-wipe"
          role="img"
          aria-label={`Layer-normed row for ${tokName}, 64 numbers in four taped sections of 16. First eight values: ${u8
            .map((v) => fmtFixed(v, 2))
            .join(", ")}.`}
        >
          {[0, 1, 2, 3].map((sec) => (
            <div key={sec} className={`l3-slip-sec${sec === 0 ? " is-first" : ""}`}>
              <span className="l3-slip-secnum" aria-hidden="true">
                {sec + 1}
              </span>
              {Array.from({ length: 16 }, (_, c) => {
                const idx = sec * 16 + c;
                const isVal = idx < 8;
                const isFifth = idx >= 8 && (idx + 1) % 5 === 0;
                return (
                  <span
                    key={idx}
                    className={`l3-slip-cell${isVal ? " is-val" : ""}${isFifth ? " is-fifth" : ""}`}
                  >
                    {isVal && <span className="l3-cell-val">{fmtFixed(U[tok][idx], 2)}</span>}
                    <span className="l3-tickmark" aria-hidden="true" />
                    {isFifth && <span className="l3-fifth-val">{fmtFixed(U[tok][idx], 1)}</span>}
                  </span>
                );
              })}
            </div>
          ))}
        </div>
        <span className="l3-tape-note">
          <svg className="l3-scissors" viewBox="0 0 22 16" aria-hidden="true" focusable="false">
            <circle cx="4.5" cy="12" r="2.6" fill="none" stroke="#6E675E" strokeWidth="1.4" />
            <circle cx="4.5" cy="4" r="2.6" fill="none" stroke="#6E675E" strokeWidth="1.4" />
            <path d="M6.8 5.6 19 12.5M6.8 10.4 19 3.5" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
          </svg>
          <span>
            <Py>c_attn</Py> (64 × 192), cut into three
          </span>
        </span>
        <span className="l3-slip-mobile-vals" aria-hidden="true">
          first 8: {u8.map((v) => fmtFixed(v, 2)).join(" ")}
        </span>
      </div>

      <p className="l3-body">
        Your row has 64 numbers from <Py>ln_1</Py>. <Py>c_attn</Py> outputs 192: three 64-number parts for{" "}
        <Py>q</Py>, <Py>k</Py>, <Py>v</Py>.
      </p>

      {/* Row C — fan, matrices, cards */}
      <div className="l3-fan" aria-hidden="true">
        <svg viewBox="0 0 608 48" preserveAspectRatio="none" focusable="false">
          <RoughPaths paths={fan.q} />
          <RoughPaths paths={fan.k} />
          <RoughPaths paths={fan.v} />
        </svg>
      </div>

      <div className="l3-cols">
        {CARD_DEFS.map((card, cardIdx) => {
          const vals8 = card.rows[tok].slice(0, 8).map((v) => fmtFixed(v, 2));
          const rowTone = card.tone;
          return (
            <div key={card.id} className={`l3-col l3-col-${card.id}`}>
              <span className={`l3-arrow-label l3-ink-${card.id}`} aria-hidden="true">
                × {card.w}
              </span>
              <div className="l3-matrix" role="img" aria-label={`${card.w} weight matrix, 64 by 64`}>
                <span className="l3-matrix-name">{card.w}</span>
                <span className="l3-matrix-dim">64 × 64</span>
              </div>
              <span className={`l3-stub l3-ink-${card.id}`} aria-hidden="true">
                →
                <span className="l3-stub-label">× {card.w}</span>
              </span>
              <div
                key={`${card.id}-${tok}`}
                className={`l3-card l3-card-${rowTone} l3-stamp-in`}
                style={{ "--l3-delay": `${cardIdx * 80}ms` } as CSSProperties}
              >
                <div
                  className="l3-card-paper"
                  role="img"
                  aria-label={`${card.title}: ${card.job}. First eight of 64 numbers: ${vals8.join(
                    ", "
                  )}. Shape (6, 64): this sequence's (T, 64); with a batch, (B, T, 64).${
                    card.id === "v" ? " A paper flag reads: waits for the weights." : ""
                  }`}
                >
                  {card.id === "v" && <span className="l3-flag">waits for the weights</span>}
                  <div className="l3-card-head">
                    <span className="l3-card-title">{card.title}</span>
                    <ShapeTag tone={rowTone} className="l3-card-tag">
                      (6, 64)
                    </ShapeTag>
                  </div>
                  <p className="l3-card-job">{card.job}</p>
                  <div className="l3-mini-strip l3-wipe" aria-hidden="true">
                    {[0, 1, 2, 3].map((band) => (
                      <span key={band} className="l3-mini-band">
                        {Array.from({ length: 16 }, (_, c) => (
                          <span
                            key={c}
                            className={`l3-mini-cell${
                              band === 0 && c < 8 ? " is-head" : ""
                            }`}
                          />
                        ))}
                      </span>
                    ))}
                  </div>
                  <div className="l3-card-vals" aria-hidden="true">
                    {vals8.map((v, i) => (
                      <span key={i}>{v}</span>
                    ))}
                  </div>
                </div>
                {card.id === "v" && (
                  <p className="l3-v-under">
                    v({tokName}) stands ready; it never enters this score.
                  </p>
                )}
              </div>
            </div>
          );
        })}
      </div>

      <div className="l3-stack-note">
        <span>one card per token; six in the stack</span>
        <span>(T, 64); with a batch, (B, T, 64)</span>
      </div>

      {/* Row D — match preview */}
      <p className="l3-body">
        Dot a search slip with another token's spine label. One raw number: how well the question fits the label.
      </p>

      <div className="l3-match">
        <div className="l3-chip-block">
          <p className="l3-chip-label" id="l3-q-side-label">
            search slip from
          </p>
          <div className="l3-chips" role="group" aria-labelledby="l3-q-side-label">
            {TOKENS.map((word, i) => (
              <span
                key={i}
                className={`l3-chip l3-chip-q${tok === i ? " is-on" : ""}`}
                aria-current={tok === i ? "true" : undefined}
              >
                {word}
                <sub className="l3-sub">{i}</sub>
              </span>
            ))}
          </div>
        </div>

        <div className="l3-chip-block">
          <p className="l3-chip-label" id="l3-k-side-label">
            checked against the spine label of
          </p>
          <div className="l3-chips" role="group" aria-label="Choose a key token to compare against">
            {TOKENS.map((word, i) => (
              <button
                key={i}
                type="button"
                className={`l3-chip l3-chip-k l3-chip-btn${keyTok === i ? " is-on" : ""}`}
                aria-pressed={keyTok === i}
                aria-label={`key token: ${tokenAria(i)}`}
                onClick={() => pickKey(i)}
              >
                {word}
                <sub className="l3-sub">{i}</sub>
              </button>
            ))}
          </div>
        </div>

        <div className="l3-formula-row">
          <p className="l3-formula">
            <span className="l3-formula-group">
              q({tokName}) ·
            </span>{" "}
            <span className="l3-formula-group">
              k({keyName}) ={" "}
              <span key={`${tok}-${keyTok}`} className="l3-formula-num">
                {rawText}
              </span>
            </span>
          </p>
          <span className="l3-sign-note">{signNote}</span>
        </div>

        <div className="l3-prod-block">
          <div className="l3-prod-row l3-prod-q">
            <span className="l3-prod-tag">q({tokName})</span>
            <div className="l3-prod-cells">
              {q8.map((v, i) => (
                <span key={i} className="l3-prod-cell">
                  {fmtFixed(v, 2)}
                </span>
              ))}
            </div>
            <span className="l3-more l3-more-wide">+56 more</span>
            <span className="l3-more l3-more-tight">+60 more</span>
          </div>
          <div className="l3-prod-row l3-prod-k">
            <span className="l3-prod-tag">k({keyName})</span>
            <div className="l3-prod-cells">
              {k8.map((v, i) => (
                <span key={i} className="l3-prod-cell">
                  {fmtFixed(v, 2)}
                </span>
              ))}
            </div>
            <span className="l3-more l3-more-wide">+56 more</span>
            <span className="l3-more l3-more-tight">+60 more</span>
          </div>
          <div className="l3-prod-row l3-prod-times" aria-hidden="true">
            <span className="l3-prod-tag" />
            <div className="l3-prod-cells">
              {q8.map((_, i) => (
                <span key={i} className="l3-prod-cell l3-times">
                  ×
                </span>
              ))}
            </div>
            <span className="l3-more l3-more-wide" />
            <span className="l3-more l3-more-tight" />
          </div>
          <div className="l3-prod-row l3-prod-p">
            <span className="l3-prod-tag" />
            <div className="l3-prod-cells">
              {prod8.map((v, i) => (
                <span key={i} className="l3-prod-cell l3-prod-val">
                  {v}
                </span>
              ))}
            </div>
            <span className="l3-more l3-more-wide">+56 more</span>
            <span className="l3-more l3-more-tight">+60 more</span>
          </div>
          <div className="l3-prod-bracket">
            <span>64 products, added = raw score</span>
          </div>
        </div>

        <div className="l3-v-stop">
          <svg className="l3-v-stop-line" viewBox="0 0 160 22" aria-hidden="true" focusable="false">
            <path
              d="M2 11 C 40 10, 78 12, 128 11"
              fill="none"
              stroke="#6E675E"
              strokeWidth="1.5"
              strokeDasharray="1.5 5"
              strokeLinecap="round"
            />
            <path d="M138 5 L154 17 M154 5 L138 17" fill="none" stroke="#6E675E" strokeWidth="2" strokeLinecap="round" />
          </svg>
          <p className="l3-v-stop-text">
            Page contents don't enter the score. They're handed over once the weights are set.
          </p>
        </div>
      </div>

      {/* Check yourself — ink-stamp true / false */}
      <section className="l3-stamp-check" aria-label="Check yourself">
        <p className="l3-check-prompt">
          True or false: <Py>v</Py> helps decide how much attention a token gets.
        </p>
        <div className="l3-stamps">
          <button
            type="button"
            className={`l3-stamp l3-stamp-true${answer === "true" ? " is-picked" : ""}`}
            aria-pressed={answer === "true"}
            onClick={() => setAnswer("true")}
          >
            True
          </button>
          <button
            type="button"
            className={`l3-stamp l3-stamp-false${answer === "false" ? " is-picked is-correct" : ""}`}
            aria-pressed={answer === "false"}
            onClick={() => setAnswer("false")}
          >
            False
          </button>
          {answer === "false" && (
            <svg className="l3-stamp-tick" viewBox="0 0 26 22" aria-hidden="true" focusable="false">
              <path d="M3 11 C 6 13, 8.5 16.5, 10 19 C 13.5 12, 18 5.5, 24 2.5" fill="none" stroke="#3F7A55" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
        </div>
        <p
          className={`l3-stamp-fb g-feedback ${
            answer === "false" ? "g-feedback-good" : answer === "true" ? "g-feedback-nudge" : ""
          }`}
          aria-live="polite"
        >
          {answer === "false" && (
            <>
              False. <Py>v</Py> sits this one out. The score dots <Py>q</Py> with <Py>k</Py> only.{" "}
              <Py>v</Py> is handed over after the weights are set.
            </>
          )}
          {answer === "true" && (
            <>
              Look at the preview: only <Py>q</Py> and <Py>k</Py> are dotted. <Py>v</Py> is used later, after the
              weights.
            </>
          )}
        </p>
      </section>

      <div className="l3-code">
        <CodeBlock code={QKV_CODE} label="qkv.py" output={QKV_OUTPUT} />
        <p className="l3-code-note">
          <Py>wq</Py>, <Py>wk</Py>, <Py>wv</Py> are the three 64-column slices of one <Py>c_attn_w</Py> (64 × 192 +
          192 = 12,480 parameters); <Py>q[2] @ k[1]</Py> is the preview's raw score.
        </p>
      </div>

      <p className="l3-body l3-bridge">
        Every pair has a raw score. Next: 36 of them in a grid, scaled, screened, shared.
      </p>
    </div>
  );
}
