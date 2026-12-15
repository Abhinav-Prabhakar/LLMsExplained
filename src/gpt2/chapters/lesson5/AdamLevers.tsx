import { useRef, useState, type KeyboardEvent } from "react";
import { lossOf, steadyRun } from "./math";

type TagIdx = 0 | 1 | 2;

const TAGS = ["stays at 0.0000", "leaps past the valley and bounces", "glides to 3.0000 and stops"] as const;

const RUN_0 = steadyRun(0, 0.01, 8);
const RUN_2 = steadyRun(2, 0.01, 8);

function MiniBowl({ values, lever, showTrail }: { values: number[]; lever: "lr0" | "lr2"; showTrail: boolean }) {
  const W = 264;
  const H = 86;
  const pl = 16;
  const pr = 12;
  const pt = 10;
  const pb = 17;
  const plotW = W - pl - pr;
  const plotH = H - pt - pb;
  const wMin = -0.45;
  const wMax = 5.15;
  const lMax = 1.0;
  const X = (w: number) => pl + ((w - wMin) / (wMax - wMin)) * plotW;
  const Y = (loss: number) => pt + plotH - (loss / lMax) * plotH;
  let curve = "";
  for (let i = 0; i <= 44; i++) {
    const w = wMin + ((wMax - wMin) * i) / 44;
    curve += `${i === 0 ? "M" : "L"} ${X(w).toFixed(1)} ${Y(lossOf(w)).toFixed(1)} `;
  }
  const dots = values.slice(1);
  return (
    <svg className="l5-adam-bowl" viewBox={`0 0 ${W} ${H}`} aria-hidden="true" focusable="false">
      <line className="l5-adam-bowlaxis" x1={pl} y1={Y(0)} x2={W - pr} y2={Y(0)} />
      <path className="l5-adam-bowlcurve" d={curve.trim()} pathLength={1} />
      <line className="l5-adam-bowlpost" x1={X(0)} y1={Y(0)} x2={X(0)} y2={Y(0) - 12} />
      <text className="l5-adam-bowlnum" x={X(0)} y={Y(0) + 12} textAnchor="middle">
        0
      </text>
      <text className="l5-adam-bowlnum" x={X(3)} y={Y(0) + 12} textAnchor="middle">
        3
      </text>
      <line className="l5-adam-bowlflag" x1={X(3)} y1={Y(0)} x2={X(3)} y2={Y(0) - 15} />
      <path className="l5-adam-bowlflag" d={`M ${X(3)} ${Y(0) - 15} l 11 3.5 l -11 3.5 z`} />

      {showTrail && lever === "lr0" && (
        <g className="l5-adam-bowldots is-in">
          <circle className="l5-adam-dot0" cx={X(0)} cy={Y(0.9)} r="4.4" />
          <circle className="l5-adam-dot0" cx={X(0) - 3} cy={Y(0.9) + 2} r="2.6" />
          <circle className="l5-adam-dot0" cx={X(0) + 3} cy={Y(0.9) - 1.5} r="2.4" />
        </g>
      )}

      {showTrail && lever === "lr2" && (
        <g className="l5-adam-bowldots is-in">
          {dots.map((w, i) => {
            const x = X(w);
            const y = Y(lossOf(w));
            const stagger = i >= 2 ? Math.min(1, (i - 1) * 0.035) : 0;
            return (
              <g key={i} style={{ animationDelay: `${stagger}s` }}>
                <circle className="l5-adam-dot2" cx={x} cy={y} r="3.7" />
                <text className="l5-adam-bowlnum l5-adam-dotnum" x={x} y={y - 8} textAnchor="middle">
                  {i + 1}
                </text>
              </g>
            );
          })}
        </g>
      )}
    </svg>
  );
}

function LeverSwitch({
  label,
  pressed,
  onToggle,
  on,
}: {
  label: string;
  pressed: boolean;
  onToggle: () => void;
  on: boolean;
}) {
  return (
    <button
      type="button"
      className={`l5-adam-leverbtn${pressed ? " is-pulled" : ""}`}
      aria-pressed={pressed}
      onClick={onToggle}
    >
      <span className="l5-adam-levertrack" aria-hidden="true">
        <svg viewBox="0 0 74 46" focusable="false">
          <rect className="l5-adam-leverbase" x="8" y="34" width="58" height="8" rx="3" />
          <line className="l5-adam-levergate" x1="19" y1="29" x2="19" y2="35" />
          <line className="l5-adam-levergate" x1="55" y1="29" x2="55" y2="35" />
          <g
            className="l5-adam-leverstick"
            style={{
              transform: `rotate(${on ? 34 : -30}deg)`,
              transformOrigin: "37px 32px",
              transformBox: "view-box",
            }}
          >
            <line x1="37" y1="32" x2="37" y2="8" />
            <circle cx="37" cy="7" r="4.4" />
          </g>
          <circle className="l5-adam-leverpivot" cx="37" cy="32" r="3.2" />
        </svg>
      </span>
      <span className="l5-adam-leverlabel">{label}</span>
      <span className="l5-adam-leverstate">{pressed ? "pulled" : "ready"}</span>
    </button>
  );
}

interface LeverGroupProps {
  id: string;
  label: string;
  pressed: boolean;
  onToggle: () => void;
  pick: TagIdx | null;
  onPick: (idx: TagIdx) => void;
  focusIdx: number;
  onFocusIdx: (idx: number) => void;
  lever: "lr0" | "lr2";
  values: number[];
  tested: boolean;
  result: string;
  feedback: { tone: "good" | "nudge"; text: string } | null;
}

function LeverGroup({
  id,
  label,
  pressed,
  onToggle,
  pick,
  onPick,
  focusIdx,
  onFocusIdx,
  lever,
  values,
  tested,
  result,
  feedback,
}: LeverGroupProps) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  const onKey = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % 3;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx + 2) % 3;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 2;
    else return;
    e.preventDefault();
    onFocusIdx(next);
    refs.current[next]?.focus();
  };

  return (
    <div className="l5-adam-levergroup">
      <div className="l5-adam-levertop">
        <LeverSwitch label={label} pressed={pressed} onToggle={onToggle} on={pressed} />
        <div className="l5-adam-bowlwrap">
          <MiniBowl values={values} lever={lever} showTrail={tested} />
        </div>
      </div>

      <div className="l5-adam-tags" role="radiogroup" aria-labelledby={`${id}-label`}>
        <span id={`${id}-label`} className="l5-sr">
          What does AdamW do with {label}?
        </span>
        {TAGS.map((tag, i) => {
          const idx = i as TagIdx;
          const checked = pick === idx;
          return (
            <button
              key={tag}
              ref={(el) => {
                refs.current[i] = el;
              }}
              type="button"
              role="radio"
              aria-checked={checked}
              tabIndex={focusIdx === i ? 0 : -1}
              className={`l5-adam-tag${checked ? " is-picked" : ""}`}
              onClick={() => onPick(idx)}
              onKeyDown={(e) => onKey(e, i)}
            >
              <span className="l5-adam-tagmark" aria-hidden="true">
                {checked ? "●" : "○"}
              </span>
              <span>{tag}</span>
            </button>
          );
        })}
      </div>

      {tested && (
        <div className="l5-adam-leverout">
          <p className="l5-adam-result">{result}</p>
          {feedback && (
            <p className={`l5-feedback l5-adam-leverfb ${feedback.tone === "good" ? "g-feedback-good" : "g-feedback-nudge"}`}>
              <span aria-hidden="true">{feedback.tone === "good" ? "✓ " : "✎ "}</span>
              {feedback.text}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

export function AdamLevers() {
  const [lever0On, setLever0On] = useState(false);
  const [lever2On, setLever2On] = useState(false);
  const [pick0, setPick0] = useState<TagIdx | null>(null);
  const [pick2, setPick2] = useState<TagIdx | null>(null);
  const [focus0, setFocus0] = useState(0);
  const [focus2, setFocus2] = useState(0);
  const [tested, setTested] = useState(false);
  const [earlyNote, setEarlyNote] = useState(false);

  const run2Text = RUN_2.map((w) => w.toFixed(3)).join(" → ");

  const fb0 =
    tested && pick0 !== null
      ? pick0 === 0
        ? { tone: "good" as const, text: "Right: every update multiplies by lr. At 0, nothing moves." }
        : {
            tone: "nudge" as const,
            text: "Look at the update: w - lr × (...). With lr = 0 the step is zero forever.",
          }
      : null;

  const fb2 =
    tested && pick2 !== null
      ? pick2 === 1
        ? {
            tone: "good" as const,
            text: "Right: step 2 lands at 3.702, past the bottom, and it keeps bouncing (4.665, 4.796…).",
          }
        : pick2 === 2
          ? {
              tone: "nudge" as const,
              text: "A stride of 2.0 can't stop at 3.0: momentum carries it to 3.702 on step 2, then 4.665.",
            }
          : {
              tone: "nudge" as const,
              text: "lr = 2.0 is the opposite extreme: nothing damps the first leap of 2.0.",
            }
      : null;

  const test = () => {
    if (pick0 === null || pick2 === null) {
      setEarlyNote(true);
      return;
    }
    setEarlyNote(false);
    setTested(true);
  };

  return (
    <section className="l5-adam-levers" aria-label="Check yourself: predict the levers">
      <div className="l5-adam-leverhead">
        <p className="l5-adam-leverprompt">Predict both before you pull: what does AdamW do?</p>
        <span className="l5-adam-levernote">wd = 0.01, steady lr</span>
      </div>

      <div className="l5-adam-levergrid">
        <LeverGroup
          id="lever-lr0"
          label="lr = 0"
          pressed={lever0On}
          onToggle={() => setLever0On((v) => !v)}
          pick={pick0}
          onPick={(idx) => {
            setPick0(idx);
            setFocus0(idx);
          }}
          focusIdx={focus0}
          onFocusIdx={setFocus0}
          lever="lr0"
          values={RUN_0}
          tested={tested}
          result="w = 0.0000 · loss 0.9000 every step"
          feedback={fb0}
        />
        <LeverGroup
          id="lever-lr2"
          label="lr = 2.0"
          pressed={lever2On}
          onToggle={() => setLever2On((v) => !v)}
          pick={pick2}
          onPick={(idx) => {
            setPick2(idx);
            setFocus2(idx);
          }}
          focusIdx={focus2}
          onFocusIdx={setFocus2}
          lever="lr2"
          values={RUN_2}
          tested={tested}
          result={run2Text}
          feedback={fb2}
        />
      </div>

      <div className="l5-adam-leverfoot">
        <button type="button" className="doodle-btn l5-adam-testbtn" onClick={test}>
          Test the levers
        </button>
        <div className="l5-adam-leverlive" aria-live="polite">
          {earlyNote && <p className="l5-adam-earlynote">Pick an outcome for each lever first.</p>}
          {tested && (
            <p className="l5-adam-revealnote">
              Huge lr overshoots; zero lr never starts. The clock&apos;s job is to keep the stride in between.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
