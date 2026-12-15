import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { LOGITS, WORDS, sharesAt } from "./sampler";
import { MintStamp, TempDial } from "./parts";
import "./book.css";

const PRESETS = [
  { value: 0.5, label: "0.5 cold" },
  { value: 1.0, label: "1.0 room" },
  { value: 2.0, label: "2.0 warm" },
];
const TABS = [
  { value: "0.4", label: "0.4%" },
  { value: "3.0", label: "3.0%" },
  { value: "7.5", label: "7.5%" },
] as const;
type TabValue = (typeof TABS)[number]["value"];

export default function Ch2() {
  const [T, setT] = useState(1.0);
  const [live, setLive] = useState("");
  const [checkChoice, setCheckChoice] = useState<TabValue | null>(null);
  const [checkFocus, setCheckFocus] = useState(0);
  const [flapOpen, setFlapOpen] = useState(false);
  const tabsRef = useRef<Array<HTMLButtonElement | null>>([]);

  const probs = sharesAt(T);
  const drifted = probs[0].toFixed(1);
  const sang = probs[5].toFixed(1);
  const tag = `fan at T = ${T.toFixed(1)}`;
  const note =
    Math.abs(T - 1) < 0.001
      ? "Room temperature: the shares as scored."
      : T < 1
        ? `Colder: drifted ${drifted}%, sang ${sang}% — the tail shrinks.${
            T <= 0.301 ? ` Nearly greedy: drifted takes ${drifted}%.` : ""
          }`
        : `Warmer: drifted ${drifted}%, sang ${sang}% — the tail grows.`;

  useEffect(() => {
    const id = window.setTimeout(() => {
      const p = sharesAt(T);
      setLive(`Temperature ${T.toFixed(1)}. Drifted ${p[0].toFixed(1)} percent, sang ${p[5].toFixed(1)} percent.`);
    }, 150);
    return () => window.clearTimeout(id);
  }, [T]);

  const pressPreset = (value: number) => {
    setT(value);
    const p = sharesAt(value);
    setLive(`Temperature ${value.toFixed(1)}. Drifted ${p[0].toFixed(1)} percent, sang ${p[5].toFixed(1)} percent.`);
  };

  const feedback =
    checkChoice === null ? null : checkChoice === "0.4" ? (
      "0.4% — colder stretches the gaps; the tail shrinks."
    ) : checkChoice === "3.0" ? (
      <>
        That is <span className="b5-code">sang</span>'s share at T = 1.0. Colder makes the tail smaller.
      </>
    ) : (
      <>
        That is <span className="b5-code">sang</span> at T = 2.0. Colder pulls it the other way.
      </>
    );

  const chooseTab = (value: TabValue, index: number) => {
    setCheckChoice(value);
    setCheckFocus(index);
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const dir = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
      const next = (i + dir + TABS.length) % TABS.length;
      chooseTab(TABS[next].value, next);
      tabsRef.current[next]?.focus();
    }
  };

  const flip = () => {
    setFlapOpen((open) => !open);
  };

  return (
    <div className="b5-root b5-ch2">
      <p className="b5-handline b5-hand">
        Colder = peaky. Warmer = flat.
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch2-grid">
        <div className="b5-ch2-dialpanel">
          <span className="b5-hand b5-ch2-dial-label">temperature</span>
          <TempDial id="b5-ch2-temp" value={T} onChange={setT} />
          <div className="b5-ch2-presets" role="group" aria-label="Temperature presets">
            {PRESETS.map((p) => {
              const pressed = Math.abs(T - p.value) < 0.001;
              return (
                <button
                  key={p.value}
                  type="button"
                  className="b5-ch2-preset b5-hand"
                  aria-pressed={pressed}
                  onClick={() => pressPreset(p.value)}
                >
                  {p.label}
                  {pressed ? <span className="b5-ch2-preset-tick" aria-hidden="true">✓</span> : null}
                </button>
              );
            })}
          </div>
          <p className="b5-hand b5-ch2-score-note">same scores, new confidence</p>
        </div>

        <div className="b5-ch2-panel">
          <aside className="b5-ch2-check" aria-label="Sang share at T = 0.5">
            <div className="b5-ch2-check-head">
              <span className="b5-ch2-check-tag b5-hand">T = 0.5</span>
              <p className="b5-ch2-check-prompt">
                Cold day: at T = 0.5, what is <span className="b5-code">sang</span>'s share? Pick a number, then lift the
                smudge.
              </p>
            </div>
            <div className="b5-ch2-check-body">
              <div className="b5-ch2-check-row">
                <span className="b5-hand">sang</span>
                <span className={`b5-ch2-flap-value${flapOpen ? " b5-is-open" : ""}`} aria-hidden={!flapOpen}>
                  0.4%
                </span>
                <span className={`b5-ch2-smudge${flapOpen ? " b5-is-up" : ""}`} aria-hidden="true" />
                <span className="b5-ch2-check-curve" aria-hidden="true" />
              </div>
              <div className="b5-ch2-tabs" role="radiogroup" aria-label="sang share at T = 0.5">
                {TABS.map((t, i) => (
                  <button
                    key={t.value}
                    ref={(el) => {
                      tabsRef.current[i] = el;
                    }}
                    type="button"
                    role="radio"
                    aria-checked={checkChoice === t.value}
                    tabIndex={checkFocus === i ? 0 : -1}
                    className="b5-ch2-tab"
                    onClick={() => chooseTab(t.value, i)}
                    onKeyDown={(e) => onTabKey(e, i)}
                  >
                    {checkChoice === t.value ? <span className="b5-ch2-tab-tick" aria-hidden="true">✓</span> : null}
                    {t.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="b5-textbtn b5-ch2-flap-btn"
                aria-expanded={flapOpen}
                aria-controls="b5-ch2-flap-answer"
                onClick={flip}
              >
                {flapOpen ? "Fold it back" : "Lift the flap"}
              </button>
              <div id="b5-ch2-flap-answer" className="b5-ch2-flap-answer" aria-live="polite">
                {flapOpen ? (
                  <>
                    {checkChoice ? (
                      <p className={checkChoice === "0.4" ? "b5-ch2-correct" : "b5-ch2-gentle"}>
                        {checkChoice === "0.4" ? <MintStamp justCheck size={24} className="b5-ch2-tab-stamp" /> : null}
                        {feedback}
                      </p>
                    ) : (
                      <p className="b5-pencil-note">The printed value waits under the graphite.</p>
                    )}
                    <p className="b5-ch2-reveal">
                      0.4%. <span className="b5-code">drifted</span> climbs to 54.1% while <span className="b5-code">sang</span>{" "}
                      drops from 3.0% to 0.4%.
                    </p>
                  </>
                ) : null}
              </div>
            </div>
          </aside>

          <div className="b5-ch2-fixed" aria-hidden="true">
            <span className="b5-hand b5-ch2-fixed-label">fixed logits</span>
            <div className="b5-ch2-fixed-tags">
              {WORDS.map((w, i) => (
                <span key={w} className="b5-ch2-fixed-tag">
                  <span className="b5-hand">{w}</span>
                  <b>{LOGITS[i].toFixed(1)}</b>
                </span>
              ))}
            </div>
          </div>

          <div className="b5-ch2-rows">
            {WORDS.map((w, i) => (
              <div key={w} className={`b5-ch2-row${i === 0 ? " b5-is-top" : ""}${i === 5 ? " b5-is-tail" : ""}`}>
                <span className="b5-ch2-word b5-hand">{w}</span>
                <span className="b5-ch2-logit-inline" aria-hidden="true">{LOGITS[i].toFixed(1)}</span>
                <span className="b5-ch2-track" aria-hidden="true">
                  <span className="b5-ch2-fill" style={{ width: `${probs[i]}%` }} />
                </span>
                <span className="b5-ch2-pct">{probs[i].toFixed(1)}%</span>
              </div>
            ))}
          </div>

          <div className="b5-ch2-under">
            <span className="b5-ch2-fantag b5-hand">{tag}</span>
            <p className="b5-ch2-note">{note}</p>
          </div>

          <div className="b5-ch2-formula b5-hand" aria-label="share equals e to the logit divided by T, divided by the sum of e to the logit divided by T">
            <span>
              share = e<sup>(logit <span className="b5-ch2-circled" aria-hidden="true">÷ T</span>)</sup> ÷ Σ e<sup>(logit ÷ T)</sup>
            </span>
          </div>

          <p className="b5-pencil-note b5-ch2-arrownote" aria-hidden="true">scores stay put; bars move</p>

          <div className="b5-sr" aria-live="polite">{live}</div>
        </div>
      </div>

      <p className="b5-bodytext b5-prose">
        Temperature does not touch the scores. It divides them before they soften into shares. Divide by less than 1
        and the gaps stretch: the top card tightens its grip and the tail shrinks. Divide by more than 1 and the gaps
        squeeze together: every card moves toward a six-way tie. At 1 the fan sits as scored. Turn the dial and the
        same six logits change temperament.
      </p>

      <p className="b5-bridge">Flat or peaky, every card keeps some chance. Sometimes that tail is too much.</p>
    </div>
  );
}
