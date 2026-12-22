import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { MintTick, PencilRing, RoughPaths, cssVars } from "./parts";
import "./lesson.css";

const SEED7_TOP2: ReadonlyArray<readonly [number, number]> = [
  [7, 1],
  [7, 2],
  [7, 5],
  [0, 5],
  [2, 5],
  [4, 6],
  [1, 2],
  [2, 1],
  [3, 2],
  [7, 2],
  [2, 6],
  [0, 5],
  [7, 1],
  [6, 7],
  [6, 4],
  [7, 5],
];

const BATCH8 = countsFor(8);

const CHECK_PROMPT = "At batch size 8, which expert gets the longest queue?";
const SUCCESS = "Right — expert 2 leads batch 8.";
const NUDGE_E1 = "Expert 1 has 3 loads; check expert 2.";
const NUDGE_E3 = "Expert 3 has 0 loads at batch 8 — look at the bar heights.";
const REVEAL_BEFORE = "Expert 2 leads with 4 loads at batch size 8 (";
const REVEAL_BRACKET = "[1, 3, 4, 0, 1, 3, 1, 3]";
const REVEAL_AFTER = "). At 16 tokens experts 2 and 7 tie at 7 loads each.";
const REVEAL_PLAIN = `${REVEAL_BEFORE}${REVEAL_BRACKET}${REVEAL_AFTER}`;

const BATCHING_PY = `import numpy as np

rng = np.random.default_rng(7)
logits = rng.normal(size=(16, 8))                  # 16 tokens × 8 experts, seeded
top2 = np.argsort(-logits, axis=1)[:, :2]          # (16, 2) top-2 per token
counts = np.bincount(top2.ravel(), minlength=8)    # rows queued per expert
print(counts.tolist(), "sum", int(counts.sum()))
print("busiest:", np.flatnonzero(counts == counts.max()).tolist(), "count", int(counts.max()), "| quietest:", int(counts.min()))
half = np.bincount(top2[:8].ravel(), minlength=8)  # batch of 8: first 8 tokens
print("batch 8:", half.tolist(), "busiest expert", int(half.argmax()), "count", int(half.max()))`;

const BATCHING_OUT = `[2, 4, 7, 1, 2, 5, 4, 7] sum 32
busiest: [2, 7] count 7 | quietest: 1
batch 8: [1, 3, 4, 0, 1, 3, 1, 3] busiest expert 2 count 4`;

function countsFor(batch: number): number[] {
  const counts = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let t = 0; t < batch; t++) {
    const pair = SEED7_TOP2[t];
    counts[pair[0]] += 1;
    counts[pair[1]] += 1;
  }
  return counts;
}

function leadersOf(counts: number[]): number[] {
  const max = Math.max(...counts);
  return counts.flatMap((n, i) => (n === max ? [i] : []));
}

function quietestOf(counts: number[]): number[] {
  const min = Math.min(...counts);
  return counts.flatMap((n, i) => (n === min ? [i] : []));
}

function loadWord(n: number): string {
  return n === 1 ? "load" : "loads";
}

function paceText(counts: number[]): string {
  const max = Math.max(...counts);
  const leaders = leadersOf(counts);
  if (leaders.length === 1) return `expert ${leaders[0]} — ${max} ${loadWord(max)}`;
  const names =
    leaders.length === 2
      ? `${leaders[0]} & ${leaders[1]}`
      : `${leaders.slice(0, -1).join(", ")} & ${leaders[leaders.length - 1]}`;
  return `experts ${names} — ${max} ${loadWord(max)} each`;
}

function liveSummary(batch: number, counts: number[]): string {
  const max = Math.max(...counts);
  const leaders = leadersOf(counts);
  const andForm =
    leaders.length === 1
      ? `expert ${leaders[0]}`
      : leaders.length === 2
        ? `experts ${leaders[0]} and ${leaders[1]}`
        : `experts ${leaders.slice(0, -1).join(", ")} and ${leaders[leaders.length - 1]}`;
  const each = leaders.length > 1 ? " each" : "";
  return `Batch ${batch}: loads [${counts.join(", ")}]. Busiest ${andForm}, ${max} ${loadWord(
    max
  )}${each}. ${2 * batch} loads total.`;
}

function tokensForExpert(batch: number, expert: number): number[] {
  const tokens: number[] = [];
  for (let t = 0; t < batch; t++) {
    if (SEED7_TOP2[t][0] === expert || SEED7_TOP2[t][1] === expert) tokens.push(t);
  }
  return tokens;
}

const LANE_OVAL = roughEllipse(50, 50, 96, 96, {
  seed: "mx6-bt-lane-oval",
  stroke: "#6e675e",
  strokeWidth: 1.5,
  roughness: 1.9,
});
const CLOCK_RING = roughEllipse(30, 35, 44, 44, {
  seed: "mx6-bt-clock-ring",
  stroke: "#23201c",
  strokeWidth: 1.8,
  roughness: 1.5,
});
const CLOCK_CROWN = roughRect(25.5, 6, 9, 7, {
  seed: "mx6-bt-clock-crown",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.2,
});
const CLOCK_NAIL = roughLine(30, 0, 30, 6, {
  seed: "mx6-bt-clock-nail",
  stroke: "#6e675e",
  strokeWidth: 1.4,
  roughness: 1,
});
function Basket({ token }: { token: number }) {
  return (
    <span className="mx6-bt-basket" aria-hidden="true">
      <svg viewBox="0 0 30 24" focusable="false">
        <path
          d="M4 9h22l-2.4 11.5H6.4L4 9Z"
          fill="#f0d9ad"
          stroke="#23201c"
          strokeWidth="1.4"
          strokeLinejoin="round"
        />
        <path
          d="M9 9c0-5.2 12-5.2 12 0"
          fill="none"
          stroke="#23201c"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
        <path d="M8 13.5h14M8.8 17h12.4" stroke="#6e675e" strokeWidth="1" opacity="0.7" />
      </svg>
      <span className="mx6-bt-basket-token">{token}</span>
    </span>
  );
}

function Till() {
  return (
    <svg className="mx6-bt-till" viewBox="0 0 44 34" aria-hidden="true" focusable="false">
      <path d="M2 31.5h40" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
      <path
        d="M5 31V17.5h20.5V31M5 17.5 8 9h15.5l2.5 8.5M9 21.5h12.5v6H9z"
        fill="#fbf7ee"
        stroke="#23201c"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />
      <rect x="27.5" y="13" width="12" height="18" rx="1.8" fill="#e8dcc6" stroke="#23201c" strokeWidth="1.4" />
      <path d="M30 17.5h7M30 21h7M30 24.5h7" stroke="#6e675e" strokeWidth="1" />
      <circle cx="15" cy="13" r="1.6" fill="#f6d64a" stroke="#23201c" strokeWidth="0.9" />
    </svg>
  );
}

export default function Ch6_1Batching() {
  const [batch, setBatch] = useState(16);
  const [checkPick, setCheckPick] = useState<"e2" | "e1" | "e3" | null>(null);
  const [showAnswer, setShowAnswer] = useState(false);
  const [liveMsg, setLiveMsg] = useState(liveSummary(16, countsFor(16)));

  const counts = countsFor(batch);
  const leaders = leadersOf(counts);
  const quietIndices = quietestOf(counts);
  const uniqueQuiet = quietIndices.length === 1 ? quietIndices[0] : null;
  const maxCount = Math.max(...counts);
  const minCount = Math.min(...counts);
  const b8Max = Math.max(...BATCH8);

  const changeBatch = (next: number) => {
    const clamped = Math.max(1, Math.min(16, next));
    setBatch(clamped);
    setLiveMsg(liveSummary(clamped, countsFor(clamped)));
  };
  const pickCard = (id: "e2" | "e1" | "e3") => {
    setCheckPick(id);
    if (id === "e2") setLiveMsg(`${SUCCESS} ${REVEAL_PLAIN}`);
    else if (id === "e1") setLiveMsg(NUDGE_E1);
    else setLiveMsg(NUDGE_E3);
  };
  const revealAnswer = () => {
    setShowAnswer(true);
    setLiveMsg(REVEAL_PLAIN);
  };

  const handDeg = -130 + (maxCount / 7) * 260;
  const handRad = (handDeg * Math.PI) / 180;
  const handX = 30 + 16 * Math.sin(handRad);
  const handY = 35 - 16 * Math.cos(handRad);

  const bracketLeft = leaders.length > 1 ? (Math.min(...leaders) / 8) * 100 : 0;
  const bracketWidth =
    leaders.length > 1 ? ((Math.max(...leaders) - Math.min(...leaders) + 1) / 8) * 100 : 0;
  const clockLeft = ((leaders[0] + 0.5) / 8) * 100;
  const clockVars = cssVars({
    "--mx6-clock-x": `${clockLeft}%`,
    "--mx6-br-left": `${bracketLeft}%`,
    "--mx6-br-width": `${bracketWidth}%`,
  });

  const revealOn = checkPick === "e2" || showAnswer;

  return (
    <div className="mx6-bt">
      <p className="mx6-prose mx6-bt-prose">
        Every token still wakes only two experts. But a lane with seven baskets takes longer than a
        lane with none, so the whole batch waits for its busiest lane.
      </p>

      <section className="mx6-bt-scene" aria-label="Eight expert checkout lanes and stopwatch">
        <div className="mx6-bt-head">
          <span className="mx6-bt-seed">seeded sample · NumPy seed 7</span>
          <div className="mx6-bt-pace-block">
            <p className="mx6-bt-pace">pace: {paceText(counts)}</p>
            <p className="mx6-bt-pace-note">busiest queue sets the step time</p>
          </div>
        </div>

        <div className="mx6-bt-lanes-wrap" style={clockVars}>
          <div className="mx6-bt-clock">
            <svg viewBox="0 0 60 64" aria-hidden="true" focusable="false">
              <RoughPaths paths={[...CLOCK_NAIL, ...CLOCK_CROWN, ...CLOCK_RING]} />
              <line
                x1="30"
                y1="35"
                x2={handX}
                y2={handY}
                stroke="#c8462f"
                strokeWidth="2"
                strokeLinecap="round"
              />
              <circle cx="30" cy="35" r="2.1" fill="#23201c" />
            </svg>
            <span className="mx6-bt-clock-face">{maxCount}</span>
            <span className="mx6-bt-clock-unit">loads</span>
          </div>

          {leaders.length > 1 && (
            <div className="mx6-bt-bracket" aria-hidden="true">
              <span className="mx6-bt-tie">tie</span>
            </div>
          )}

          <div className="mx6-bt-lanes">
            {counts.map((count, i) => {
              const isLeader = leaders.includes(i);
              const tokens = tokensForExpert(batch, i);
              return (
                <div
                  key={i}
                  className={`mx6-bt-lane${isLeader ? " is-busiest" : ""}${
                    uniqueQuiet === i ? " is-quietest" : ""
                  }`}
                >
                  {isLeader && (
                    <svg
                      className="mx6-bt-lane-oval"
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      <RoughPaths paths={LANE_OVAL} />
                    </svg>
                  )}
                  <div className="mx6-bt-lane-sign">
                    <span className="mx6-bt-sign-word">expert</span>
                    <span className="mx6-bt-sign-num">{i}</span>
                  </div>
                  <div className="mx6-bt-row-label" aria-hidden="true">
                    Expert {i}
                  </div>
                  <div className="mx6-bt-stack" aria-hidden="true">
                    {count === 0 ? (
                      <span className="mx6-bt-empty" />
                    ) : (
                      tokens.map((t) => <Basket key={t} token={t} />)
                    )}
                  </div>
                  <Till />
                  <div className="mx6-bt-lanebar" aria-hidden="true">
                    <span
                      className="mx6-bt-lanebar-fill"
                      style={cssVars({ "--mx6-bw": `${(count / 7) * 100}%` })}
                    />
                  </div>
                  <div className="mx6-bt-lanecount">
                    <span className="mx6-bt-count">{count}</span>
                    <span className="mx6-bt-lanecount-word">loads</span>
                  </div>
                  {uniqueQuiet === i && (
                    <p className="mx6-bt-quiet">
                      quietest: expert {i} — {minCount} {loadWord(minCount)}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="mx6-bt-under">
          <p className="mx6-bt-readout">
            batch {batch} · {2 * batch} loads{" "}
            <span className="mx6-bt-readout-list">
              <Py>[{counts.join(", ")}]</Py>
            </span>
          </p>
          <span className="mx6-bt-margin-note">all 46.7B weights still in memory</span>
          <span className="mx6-bt-margin-note">12.9B awake = compute, not memory</span>
        </div>
      </section>

      <section className="mx6-bt-controls" aria-label="Batch size controls">
        <div className="mx6-bt-slider">
          <Slider
            id="mx6-bt-batch"
            label="Batch size"
            min={1}
            max={16}
            step={1}
            value={batch}
            onChange={changeBatch}
            minLabel="1"
            maxLabel="16"
            valueText={`${batch} tokens`}
          />
        </div>
        <div className="mx6-bt-steps">
          <button
            type="button"
            className="mx6-step-btn mx6-bt-stepbtn"
            aria-label="Decrease batch size"
            disabled={batch <= 1}
            onClick={() => changeBatch(batch - 1)}
          >
            −
          </button>
          <button
            type="button"
            className="mx6-step-btn mx6-bt-stepbtn"
            aria-label="Increase batch size"
            disabled={batch >= 16}
            onClick={() => changeBatch(batch + 1)}
          >
            +
          </button>
        </div>
      </section>

      <p className="mx6-prose mx6-bt-underprose">
        Eight tokens leave the longest queue at 4. Sixteen leave it at 7. More tokens per step, same
        loaded experts.
      </p>

      <section className="mx6-bt-board" aria-label="Checkout leader board">
        <p className="mx6-bt-board-head">Checkout leader board · batch 8</p>
        <div className="mx6-bt-bars" role="group" aria-label="Batch 8 loads by expert">
          {BATCH8.map((n, i) => (
            <div key={i} className="mx6-bt-barcol">
              <span className="mx6-bt-bartrack" aria-hidden="true">
                <span
                  className={`mx6-bt-barfill${n === 0 ? " is-empty" : ""}`}
                  style={cssVars({
                    "--mx6-bh": `${b8Max === 0 ? 0 : (n / b8Max) * 100}%`,
                  })}
                />
              </span>
              <span className="mx6-bt-barnum">{n}</span>
              <span className="mx6-bt-barexp">{i}</span>
            </div>
          ))}
        </div>
        <p className="mx6-bt-board-prompt">{CHECK_PROMPT}</p>
        <div className="mx6-bt-cards">
          <button
            type="button"
            className={`mx6-bt-card${checkPick === "e2" ? " is-correct" : ""}`}
            aria-pressed={checkPick === "e2"}
            onClick={() => pickCard("e2")}
          >
            <span>Expert 2 — 4 loads</span>
            {checkPick === "e2" && <MintTick className="mx6-bt-card-tick" />}
          </button>
          <button
            type="button"
            className={`mx6-bt-card${checkPick === "e1" ? " is-miss" : ""}`}
            aria-pressed={checkPick === "e1"}
            onClick={() => pickCard("e1")}
          >
            <span>Expert 1 — 3 loads</span>
            {checkPick === "e1" && (
              <PencilRing className="mx6-bt-card-ring" seed="mx6-bt-card-ring-1" />
            )}
          </button>
          <button
            type="button"
            className={`mx6-bt-card${checkPick === "e3" ? " is-miss" : ""}`}
            aria-pressed={checkPick === "e3"}
            onClick={() => pickCard("e3")}
          >
            <span>Expert 3 — 0 loads</span>
            {checkPick === "e3" && (
              <PencilRing className="mx6-bt-card-ring" seed="mx6-bt-card-ring-3" />
            )}
          </button>
        </div>
        <div className="mx6-bt-status">
          {checkPick === "e2" && <p className="mx6-bt-success">{SUCCESS}</p>}
          {checkPick === "e1" && <p className="mx6-bt-nudge">{NUDGE_E1}</p>}
          {checkPick === "e3" && <p className="mx6-bt-nudge">{NUDGE_E3}</p>}
          {revealOn && (
            <p className="mx6-bt-reveal">
              {REVEAL_BEFORE}
              <Py>{REVEAL_BRACKET}</Py>
              {REVEAL_AFTER}
            </p>
          )}
        </div>
        <button type="button" className="mx6-linkbtn mx6-bt-linkbtn" onClick={revealAnswer}>
          Show answer
        </button>
        <p className="mx6-sr" role="status" aria-live="polite">
          {liveMsg}
        </p>
      </section>

      <div className="mx6-bt-code">
        <CodeBlock code={BATCHING_PY} label="batching.py" output={BATCHING_OUT} />
      </div>

      <p className="mx6-bridge">
        Every weight stays in memory; only the pace changes. Next: scale Tiny Mixtral up to the real
        8x7B numbers.
      </p>
    </div>
  );
}
