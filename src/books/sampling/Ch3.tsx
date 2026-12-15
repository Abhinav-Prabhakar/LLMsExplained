import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import {
  CANDIDATES,
  LOGITS,
  SHARES,
  WORDS,
  cumulativeShares,
  oneDecimal,
  roundTenths,
  softmaxAt,
  trimTopK,
  trimTopP,
} from "./sampler";
import { MintStamp } from "./parts";
import "./book.css";

const RAW = softmaxAt(LOGITS, 1);
const CUMS = cumulativeShares(1);
const T2_SHARES = roundTenths(softmaxAt(LOGITS, 2));
const T2_CORRECT = [0, 1, 2, 3, 4];

type Mode = "k" | "p";
type CardState = "none" | "kept" | "trimmed";

const P_MAJORS = [0.5, 0.75, 0.85, 0.9, 1.0];

function pAngle(p: number): number {
  return -90 + ((p - 0.1) / 0.9) * 180;
}

export default function Ch3() {
  const [mode, setMode] = useState<Mode>("k");
  const [k, setK] = useState(3);
  const [p, setP] = useState(0.85);
  const [modeFocus, setModeFocus] = useState(0);
  const [live, setLive] = useState("");
  const [states, setStates] = useState<Record<number, CardState>>({});
  const [checked, setChecked] = useState(false);
  const [checkMsg, setCheckMsg] = useState("");
  const [checkKind, setCheckKind] = useState<"none" | "correct" | "nudge">("none");
  const modeRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const skipLive = useRef(false);

  const trim = mode === "k" ? trimTopK(RAW, k) : trimTopP(RAW, p);
  const kept = trim.kept;
  const keptSet = new Set(kept);
  const rescaled = roundTenths(trim.rescaled);
  const mass = oneDecimal(kept.reduce((sum, i) => sum + SHARES[i], 0));
  const keptLabel = kept.length === 6 ? "Keeps all 6 cards" : `Keeps ${kept.length} of 6 cards`;
  const readout = `${keptLabel} · ${mass}% of the fan → rescaled ${rescaled
    .map((v) => v.toFixed(1))
    .join(" / ")}`;
  const crossing = mode === "p" && p < 1 ? kept[kept.length - 1] : null;

  useEffect(() => {
    if (skipLive.current) {
      skipLive.current = false;
      return;
    }
    const id = window.setTimeout(() => {
      const held = kept.map((i) => `${WORDS[i]} ${rescaled[kept.indexOf(i)].toFixed(1)} percent`).join(", ");
      setLive(`${mode === "k" ? `Top-k ${k}` : `Top-p ${p.toFixed(2)}`}. Keeps ${kept.length} of 6 cards: ${held}.`);
    }, 150);
    return () => window.clearTimeout(id);
    // The announcement follows the derived trim, which is fully determined by mode/k/p.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, k, p]);

  const announceMode = (next: Mode) => {
    const t = next === "k" ? trimTopK(RAW, k) : trimTopP(RAW, p);
    const rs = roundTenths(t.rescaled);
    const held = t.kept.map((i, n) => `${WORDS[i]} ${rs[n].toFixed(1)} percent`).join(", ");
    setLive(`${next === "k" ? `Top-k ${k}` : `Top-p ${p.toFixed(2)}`}. Keeps ${t.kept.length} of 6 cards: ${held}.`);
  };

  const switchMode = (next: Mode, index: number) => {
    setModeFocus(index);
    if (next === mode) return;
    skipLive.current = true;
    setMode(next);
    announceMode(next);
  };

  const onModeKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const dir = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
      const next = (i + dir + 2) % 2;
      switchMode(next === 0 ? "k" : "p", next);
      modeRefs.current[next]?.focus();
    }
  };

  const setPValue = (value: number) => {
    setP(Math.max(0.1, Math.min(1, Math.round(value * 100) / 100)));
  };

  const cycleCard = (i: number) => {
    setChecked(false);
    setCheckMsg("");
    setCheckKind("none");
    setStates((prev) => {
      const current = prev[i] ?? "none";
      const next: CardState = current === "none" ? "kept" : current === "kept" ? "trimmed" : "none";
      return { ...prev, [i]: next };
    });
  };

  const keptSelection = Object.entries(states)
    .filter(([, v]) => v === "kept")
    .map(([key]) => Number(key))
    .sort((a, b) => a - b);

  const check = () => {
    const set = keptSelection;
    const isPrefix = set.every((v, i) => v === i);
    let kind: "correct" | "nudge" = "nudge";
    let msg = "";
    if (set.length === 5 && set.every((v, i) => v === T2_CORRECT[i])) {
      kind = "correct";
      msg =
        "Five cards. 81.3% was short; sped carries the total to 92.5%, so it stays whole. Rescaled: 28.3 / 23.2 / 20.0 / 16.4 / 12.1.";
    } else if (!isPrefix) {
      msg = "Top-p keeps a prefix of the ranked fan — no skipping ahead.";
    } else if (set.length === 4) {
      msg = "At T = 2.0 the first four total 81.3%, still under 0.85. One more whole card crosses the line.";
    } else if (set.length === 6) {
      msg = "The whole fan is 100%. Top-p = 0.85 stops earlier; sang goes.";
    } else {
      msg = "Count the running total: 26.2 + 21.5 + 18.5 + 15.1 + 11.2 = 92.5%.";
    }
    setChecked(true);
    setCheckKind(kind);
    setCheckMsg(msg);
  };

  const gaugeNote =
    mode === "p"
      ? p === 1
        ? "p = 1.00 keeps the whole fan."
        : `Kept ${mass}% (closest whole cards at or over p = ${p.toFixed(2)}).${
            p === 0.8 ? " 78.4% is short of 0.80, so the next whole card joins: 90.4%." : ""
          }`
      : "A headcount: keep the k highest cards.";

  return (
    <div className="b5-root b5-ch3">
      <p className="b5-handline b5-hand">
        Top-k counts. Top-p buys.
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch3-stage">
        <div className="b5-ch3-main">
          <div className="b5-ch3-bench-wrap">
            <span className="b5-hand b5-ch3-bench-label">the trim bench</span>
            <span className="b5-pencil-note b5-ch3-cum-label">cumulative total →</span>
            <div className="b5-ch3-bench">
              <div className="b5-ch3-cards" style={{ "--b5-cut": kept.length } as CSSProperties}>
                {CANDIDATES.map((card, i) => {
                  const isKept = keptSet.has(i);
                  const display = isKept ? rescaled[kept.indexOf(i)] : SHARES[i];
                  return (
                    <div
                      key={card.word}
                      className={`b5-ch3-card ${isKept ? "b5-is-kept" : "b5-is-trimmed"}${
                        crossing === i ? " b5-is-crossing" : ""
                      }`}
                      data-state={isKept ? "kept" : "trimmed"}
                      aria-label={`${card.word}, originally ${card.share.toFixed(1)} percent, cumulative ${CUMS[
                        i
                      ].toFixed(1)} percent, ${
                        isKept ? `kept at ${display.toFixed(1)} percent` : "trimmed"
                      }`}
                    >
                      <span className="b5-ch3-flag" aria-hidden="true">{CUMS[i].toFixed(1)}%</span>
                      <span className="b5-hand b5-ch3-word">{card.word}</span>
                      <span className="b5-ch3-vtrack" aria-hidden="true">
                        <span
                          className="b5-ch3-vfill"
                          style={{ height: isKept ? `${Math.min(100, display)}%` : "0%" }}
                        />
                      </span>
                      <b className="b5-ch3-percent">{display.toFixed(1)}%</b>
                      {!isKept ? <span className="b5-hand b5-ch3-trimtag">trimmed</span> : null}
                      {crossing === i ? <span className="b5-hand b5-ch3-cross-tag">crossed p</span> : null}
                      {!isKept ? <span className="b5-ch3-hatch" aria-hidden="true" /> : null}
                    </div>
                  );
                })}
                <span className="b5-ch3-gate" aria-hidden="true">
                  <span className="b5-ch3-gate-notch" />
                  <span className="b5-ch3-gate-line" />
                </span>
                <span className="b5-hand b5-ch3-gate-note" aria-hidden="true">stop here</span>
              </div>
            </div>
            <div className="b5-ch3-baseline" aria-hidden="true" />
            <p className="b5-pencil-note b5-ch3-oldshare">trimmed cards keep their old share on the tag</p>
          </div>

          <div className="b5-ch3-side">
            <div className="b5-ch3-mode" role="radiogroup" aria-label="Trimming rule">
              <button
                ref={(el) => {
                  modeRefs.current[0] = el;
                }}
                type="button"
                role="radio"
                aria-checked={mode === "k"}
                tabIndex={modeFocus === 0 ? 0 : -1}
                className="b5-ch3-mode-btn"
                onClick={() => switchMode("k", 0)}
                onKeyDown={(e) => onModeKey(e, 0)}
              >
                <span className="b5-ch3-lever" aria-hidden="true" />
                Top-k
                <small className="b5-hand">count</small>
              </button>
              <button
                ref={(el) => {
                  modeRefs.current[1] = el;
                }}
                type="button"
                role="radio"
                aria-checked={mode === "p"}
                tabIndex={modeFocus === 1 ? 0 : -1}
                className="b5-ch3-mode-btn"
                onClick={() => switchMode("p", 1)}
                onKeyDown={(e) => onModeKey(e, 1)}
              >
                <span className="b5-ch3-lever" aria-hidden="true" />
                Top-p
                <small className="b5-hand">budget</small>
              </button>
            </div>

            <div className={`b5-ch3-gauge${mode === "k" ? " b5-is-active" : " b5-is-off"}`}>
              <div className="b5-ch3-gauge-head">
                <span className="b5-hand">TOP-K · count</span>
                {mode !== "k" ? <span className="b5-hand b5-ch3-off">off</span> : null}
              </div>
              <div className="b5-ch3-odometer">
                <button
                  type="button"
                  className="b5-step-btn b5-ch3-kbtn"
                  aria-label="Decrease k"
                  disabled={mode !== "k" || k <= 1}
                  onClick={() => setK((v) => Math.max(1, v - 1))}
                >
                  −
                </button>
                <span className="b5-ch3-odowindow">k = {k}</span>
                <button
                  type="button"
                  className="b5-step-btn b5-ch3-kbtn"
                  aria-label="Increase k"
                  disabled={mode !== "k" || k >= 6}
                  onClick={() => setK((v) => Math.min(6, v + 1))}
                >
                  +
                </button>
              </div>
              <input
                type="range"
                min={1}
                max={6}
                step={1}
                value={k}
                disabled={mode !== "k"}
                aria-label="Top-k cards kept"
                aria-valuetext={`${k} cards kept`}
                onChange={(e) => setK(Number(e.target.value))}
              />
              <div className="b5-ch3-ticks" aria-hidden="true">
                {[1, 2, 3, 4, 5, 6].map((v) => <span key={v}>{v}</span>)}
              </div>
            </div>

            <div className={`b5-ch3-gauge${mode === "p" ? " b5-is-active" : " b5-is-off"}`}>
              <div className="b5-ch3-gauge-head">
                <span className="b5-hand">TOP-P · budget</span>
                {mode !== "p" ? <span className="b5-hand b5-ch3-off">off</span> : null}
              </div>
              <div className="b5-ch3-parc">
                <svg viewBox="0 0 180 112" aria-hidden="true" focusable="false">
                  <path d="M16 98A74 74 0 0 1 164 98" fill="none" stroke="#23201C" strokeWidth="2" />
                  {P_MAJORS.map((v) => {
                    const a = (pAngle(v) * Math.PI) / 180;
                    return (
                      <line
                        key={v}
                        x1={90 + 68 * Math.sin(a)}
                        y1={98 - 68 * Math.cos(a)}
                        x2={90 + 76 * Math.sin(a)}
                        y2={98 - 76 * Math.cos(a)}
                        stroke="#6E675E"
                        strokeWidth="1.4"
                      />
                    );
                  })}
                  <g className="b5-ch3-pptr" style={{ "--b5-pangle": `${pAngle(p)}deg` } as CSSProperties}>
                    <line x1="90" y1="98" x2="90" y2="30" stroke="#C8462F" strokeWidth="2.4" strokeLinecap="round" />
                    <circle cx="90" cy="30" r="3" fill="#C8462F" />
                  </g>
                  <circle cx="90" cy="98" r="5" fill="#B4842C" stroke="#23201C" strokeWidth="1.5" />
                  <text x="90" y="88" textAnchor="middle" fontSize="12" fontFamily="Atkinson Hyperlegible, sans-serif" fontWeight="700" fill="#23201C">
                    p = {p.toFixed(2)}
                  </text>
                </svg>
                <input
                  type="range"
                  min={0.1}
                  max={1}
                  step={0.01}
                  value={p}
                  disabled={mode !== "p"}
                  aria-label="Top-p budget"
                  aria-valuetext={`p = ${p.toFixed(2)}`}
                  onChange={(e) => setPValue(Number(e.target.value))}
                  onKeyDown={(e) => {
                    if (e.key === "PageUp" || e.key === "PageDown") {
                      e.preventDefault();
                      setPValue(p + (e.key === "PageUp" ? 0.05 : -0.05));
                    }
                  }}
                />
              </div>
              <p className="b5-ch3-gauge-note">{gaugeNote}</p>
            </div>
          </div>
        </div>

        <div className="b5-ch3-readout-wrap">
          <span className="b5-hand b5-ch3-readout-label">readout</span>
          <p className="b5-ch3-readout">
            {readout.split("rescaled")[0]}
            <span className="b5-ch3-rescaled">
              rescaled
              <span className="b5-ch3-wavy" aria-hidden="true" />
            </span>
            {readout.split("rescaled")[1]}
          </p>
          <span className="b5-pencil-note b5-ch3-readout-note">kept shares rescaled → 100%</span>
        </div>

        <aside className="b5-ch3-check" aria-label="Trim the T = 2.0 fan">
          <p className="b5-hand b5-ch3-check-head">New day · T = 2.0 · top-p = 0.85</p>
          <p className="b5-ch3-check-prompt">
            Tap the cards that stay; tap again to trim. Then check your trim.
          </p>
          <div className="b5-ch3-check-cards">
            {WORDS.map((word, i) => {
              const state = states[i] ?? "none";
              return (
                <button
                  key={word}
                  type="button"
                  className={`b5-ch3-checkcard b5-is-${state}`}
                  aria-pressed={state !== "none"}
                  aria-label={`${word}, ${T2_SHARES[i].toFixed(1)} percent, ${state === "none" ? "unmarked" : state}`}
                  onClick={() => cycleCard(i)}
                >
                  <span className="b5-hand b5-ch3-checkword">{word}</span>
                  <b>{T2_SHARES[i].toFixed(1)}%</b>
                  {state === "kept" ? <span className="b5-ch3-check-tick" aria-hidden="true">✓</span> : null}
                  {state === "trimmed" ? <span className="b5-hand b5-ch3-check-trimtag">trimmed</span> : null}
                  {state === "trimmed" ? <span className="b5-ch3-check-hatch" aria-hidden="true" /> : null}
                </button>
              );
            })}
          </div>
          <div className="b5-ch3-check-foot">
            <span className="b5-pencil-note">
              {keptSelection.length > 0 ? `selected: ${keptSelection.length} cards` : ""}
            </span>
            <button type="button" className="b5-btn b5-ch3-checkbtn" onClick={check} disabled={checked}>
              Check trim
            </button>
          </div>
          <div className="b5-ch3-check-result" aria-live="polite">
            {checked ? (
              <>
                {checkKind === "correct" ? (
                  <MintStamp label="five kept" size={62} className="b5-ch3-checkstamp" />
                ) : null}
                <p className={checkKind === "correct" ? "b5-ch3-checkyes" : "b5-ch3-checknudge"}>
                  {checkMsg.split(/(\bsped\b|\bsang\b)/g).map((chunk, i) =>
                    chunk === "sped" || chunk === "sang" ? (
                      <span key={i} className="b5-code">{chunk}</span>
                    ) : (
                      chunk
                    ),
                  )}
                </p>
                <p className="b5-pencil-note b5-ch3-reveal">
                  Keep: drifted, rocked, turned, sank, sped. Trim: sang. 92.5% kept mass → rescaled 28.3 / 23.2 / 20.0 /
                  16.4 / 12.1.
                </p>
              </>
            ) : null}
          </div>
        </aside>

        <div className="b5-sr" aria-live="polite">{live}</div>
      </div>

      <p className="b5-bodytext b5-prose">
        Top-k is a headcount: keep the k highest cards and drop the rest. Top-p is a budget: walk down the cards adding
        shares until the running total reaches p, then stop. The card that crosses the line stays whole, even if it
        overshoots. Kept cards are rescaled so their shares add to 100% again. At T = 1, top-k = 3 keeps three cards.
        Top-p = 0.85 keeps four: the first three reach 78.4%, still short of 85%.
      </p>

      <p className="b5-bridge">The tail is trimmed and a card is picked. Now put that pick back into the machine.</p>
    </div>
  );
}
