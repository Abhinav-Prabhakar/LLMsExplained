import { useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Toggle } from "../../../components/Toggle";
import { BP_SIGNED, BP_TOKEN_LABELS } from "./math";
import { BACKPROP_OUT, BACKPROP_PY } from "./snippets";
import "./lesson.css";

type Stage = 1 | 2 | 3 | 4;
type RugPick = "up" | "down" | null;

const STATIONS: { n: Stage; name: string }[] = [
  { n: 1, name: "Loss" },
  { n: 2, name: "Softmax" },
  { n: 3, name: "Dot product" },
  { n: 4, name: "Into the block" },
];

const CALC_LINES: Record<Stage, string[]> = {
  1: ['Loss = 0.848 — one number for one guess. Press "Next step" to hand out the first blame.'],
  2: [
    'target " mat": 0.428 - 1 = -0.572  (raise it)',
    "the rest: +0.235  +0.157  +0.096  +0.058  +0.026  (lower them)",
  ],
  3: [
    "dh = dlogits @ W = [-0.040, -0.570]  (goes further back)",
    "dW_mat = -0.572 × h = [-0.858, -0.572]  → raise",
    "dW_rug = +0.235 × h = [+0.352, +0.235]  → lower",
  ],
  4: [
    "Real head: logits = h @ wte.T",
    "dh = dlogits @ wte → (T, 64)",
    "dwte = dlogits.T @ h → (256, 64)",
    "np.add.at(dwte, ids, dh) → scatter-add into rows (Lesson 2.0)",
    "then repeat the same rule: ln_f, both blocks, ln_1, wpe",
  ],
};

const FD_LINES = [
  "nudge W[0,0] by +1e-6: loss 0.84842490",
  "nudge W[0,0] by -1e-6: loss 0.84842662",
  "(0.84842490 - 0.84842662) / 2e-6 = -0.857868",
  "analytic dW[0,0] = -0.571912 × 1.5 = -0.857868  — match",
  "largest miss over 12 W and 2 h entries: 9.3e-11 (W), 1.3e-10 (h)",
];

const TROLLEY_LEFT: Record<Stage, string> = { 1: "88%", 2: "64%", 3: "40%", 4: "13%" };

function TrolleySvg() {
  return (
    <svg viewBox="0 0 46 58" aria-hidden="true" focusable="false">
      <path className="l5-bp-trolley-frame" d="M12 5 C 13 14, 14 30, 15 46 L 40 46" />
      <path className="l5-bp-trolley-frame" d="M9 5 L 15 7" />
      <path className="l5-bp-trolley-slip" d="M21 12 L 40 10 L 42 33 L 23 35 Z" />
      <path className="l5-bp-trolley-line" d="M25 18 L 36 17 M25 23 L 37 22 M26 28 L 34 27" />
      <circle className="l5-bp-trolley-wheel" cx="17" cy="50" r="5.5" />
      <circle className="l5-bp-trolley-wheel" cx="35" cy="50" r="5.5" />
    </svg>
  );
}

function BeltSvg() {
  return (
    <svg className="l5-bp-beltsvg" viewBox="0 0 608 96" aria-hidden="true" focusable="false">
      {/* bold pen-blue backward arrow */}
      <path className="l5-bp-bluearrow" d="M 540 20 L 190 20" />
      <path className="l5-bp-bluearrow" d="M 206 12 L 188 20 L 206 28" />
      <text className="l5-bp-svgtext l5-bp-svgblue" x="304" y="14" textAnchor="middle">
        blame travels backward ←
      </text>
      {/* faint pencil forward arrows */}
      <path className="l5-bp-fwdarrow" d="M 210 90 L 396 90" />
      <path className="l5-bp-fwdarrow" d="M 384 85 L 397 90 L 384 95" />
      <path className="l5-bp-fwdarrow" d="M 420 90 L 470 90" />
      <path className="l5-bp-fwdarrow" d="M 461 86 L 471 90 L 461 94" />
      <text className="l5-bp-svgtext l5-bp-svgpencil" x="204" y="94" textAnchor="end">
        forward →
      </text>
      {/* belt */}
      <path className="l5-bp-belt" d="M 38 46 C 190 44, 420 47, 570 45" />
      <path className="l5-bp-belt" d="M 38 74 C 200 76, 410 73, 570 75" />
      <path className="l5-bp-belt" d="M 36 46 A 14 14 0 0 0 36 74" />
      <path className="l5-bp-belt" d="M 572 46 A 14 14 0 0 1 572 74" />
      {[92, 132, 172, 212, 252, 292, 332, 372, 412, 452, 492, 532].map((x) => (
        <line key={x} className="l5-bp-belttick" x1={x} y1={60} x2={x + 12} y2={60} />
      ))}
      {/* rollers */}
      {[36, 572].map((cx) => (
        <g key={cx}>
          <circle className="l5-bp-roller" cx={cx} cy={60} r={13} />
          <circle className="l5-bp-rollerhub" cx={cx} cy={60} r={3.5} />
          <path className="l5-bp-spoke" d={`M ${cx - 11} 60 H ${cx + 11} M ${cx} 49 V 71 M ${cx - 8} 52 L ${cx + 8} 68 M ${cx + 8} 52 L ${cx - 8} 68`} />
        </g>
      ))}
    </svg>
  );
}

function BlockStack() {
  return (
    <div className="l5-bp-blockstack" aria-hidden="true">
      <svg viewBox="0 0 104 62" focusable="false">
        <path className="l5-bp-block-arrow" d="M 98 32 L 66 32" />
        <path className="l5-bp-block-arrow" d="M 74 25 L 65 32 L 74 39" />
        <rect className="l5-bp-block" x="6" y="34" width="54" height="15" rx="3" />
        <rect className="l5-bp-block" x="8" y="19" width="50" height="15" rx="3" />
        <rect className="l5-bp-block" x="10" y="4" width="46" height="15" rx="3" />
        <path className="l5-bp-block-scr" d="M 15 12 H 48 M 13 27 H 49 M 12 42 H 51" />
      </svg>
      <span className="l5-bp-exitnote">into the block</span>
    </div>
  );
}

export default function Ch5_1Backprop() {
  const [stage, setStage] = useState<Stage>(1);
  const [fdOn, setFdOn] = useState(false);
  const [rugPick, setRugPick] = useState<RugPick>(null);
  const railRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const reset = () => {
    setStage(1);
    setFdOn(false);
    setRugPick(null);
  };

  const onRailKey = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let next = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % STATIONS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx + STATIONS.length - 1) % STATIONS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = STATIONS.length - 1;
    else return;
    e.preventDefault();
    setStage((next + 1) as Stage);
    railRefs.current[next]?.focus();
  };

  const active = STATIONS[stage - 1];
  const showReset = stage > 1 || fdOn || rugPick !== null;
  const revealed = rugPick !== null;

  return (
    <div className="l5-scene l5-bp">
      <div className="l5-bp-railwrap">
        <div className="l5-bp-rail" role="group" aria-label="Blame journey stations">
          {STATIONS.map((st, idx) => (
            <button
              key={st.n}
              ref={(el) => {
                railRefs.current[idx] = el;
              }}
              type="button"
              className={`l5-bp-stop${stage === st.n ? " is-active" : ""}`}
              aria-current={stage === st.n ? "step" : undefined}
              tabIndex={stage === st.n ? 0 : -1}
              onClick={() => setStage(st.n)}
              onKeyDown={(e) => onRailKey(e, idx)}
            >
              <span className="l5-bp-stopnum">{st.n}</span>
              <span className="l5-bp-stoplabel">{st.name}</span>
            </button>
          ))}
        </div>
        <div className="l5-bp-minitrolley" aria-hidden="true" style={{ left: `${(stage - 0.5) * 25}%` }}>
          <TrolleySvg />
        </div>
        <p className="l5-bp-activename" aria-hidden="true">
          {active.name}
        </p>
      </div>

      <div className="l5-bp-belt">
        <div className="l5-bp-beltart">
          <BeltSvg />
          <div className="l5-bp-trolley" aria-hidden="true" style={{ left: TROLLEY_LEFT[stage] }}>
            <TrolleySvg />
          </div>
        </div>
      </div>

      <div className="l5-bp-content" key={stage}>
        {stage === 1 && (
          <div className="l5-bp-stage1">
            <div className="l5-bp-receipt">
              <span className="l5-bp-receipt-clip" aria-hidden="true" />
              <span>Loss 0.848</span>
            </div>
          </div>
        )}

        {stage === 2 && (
          <div className="l5-bp-stage2">
            <p className="l5-bp-header">dlogits = probs; dlogits[target] -= 1</p>
            <p className="l5-bp-justp">not target: just +p</p>
            <div className="l5-bp-slips">
              {BP_TOKEN_LABELS.map((tok, i) => {
                const isTarget = i === 0;
                return (
                  <div
                    key={tok}
                    className={`l5-bp-slip${isTarget ? " is-target" : ""}`}
                    style={{ "--i": i } as CSSProperties}
                  >
                    {isTarget && <span className="l5-bp-clip" aria-hidden="true" />}
                    <span className="l5-bp-slip-tok">{tok}</span>
                    <span className="l5-bp-slip-num">{BP_SIGNED[i]}</span>
                    <span className={`l5-bp-slip-dir${isTarget ? " is-up" : " is-down"}`}>
                      {isTarget ? "↑ raise" : "↓ lower"}
                    </span>
                    {isTarget && <span className="l5-bp-slip-stamp">target: p − 1</span>}
                  </div>
                );
              })}
            </div>

            <div className="l5-bp-checkwrap">
              <div className="l5-bp-check">
                <svg className="l5-bp-check-arrow" viewBox="0 0 44 26" aria-hidden="true" focusable="false">
                  <path d="M 34 24 C 34 13, 24 8, 10 6" />
                  <path d="M 18 2 L 8 5 L 15 13" />
                </svg>
                <p className="l5-bp-check-q" id="bp-check-q">
                  " rug" got 23.5%. Is ∂loss/∂logit(" rug") positive (↑) or negative (↓)?
                </p>
                <span className="l5-bp-blank" aria-hidden="true" />
                <div className="l5-bp-stamps" role="group" aria-labelledby="bp-check-q">
                  <button
                    type="button"
                    className={`l5-bp-stampbtn${rugPick === "up" ? " is-picked" : ""}${revealed ? " is-ticked" : ""}`}
                    aria-pressed={rugPick === "up"}
                    onClick={() => setRugPick("up")}
                  >
                    ↑ +0.235
                    {revealed && (
                      <span className="l5-bp-tick" aria-hidden="true">
                        ✓
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    className={`l5-bp-stampbtn${rugPick === "down" ? " is-picked is-downpick" : ""}`}
                    aria-pressed={rugPick === "down"}
                    onClick={() => setRugPick("down")}
                  >
                    ↓ −0.235
                  </button>
                </div>
                <div className="l5-bp-check-fb" aria-live="polite">
                  {rugPick === "up" && (
                    <p className="l5-feedback g-feedback-good">
                      Yes: dlogit = +0.235. Positive slope means step the other way — lower the logit.
                    </p>
                  )}
                  {rugPick === "down" && (
                    <p className="l5-feedback g-feedback-nudge">
                      Only the target gets the −1. Every other token keeps +p, so " rug" is +0.235.
                    </p>
                  )}
                  {revealed && (
                    <p className="l5-bp-reveal">
                      dlogits(" rug") = +0.235&nbsp; → &nbsp;nudge the logit down ↓
                      <span className="l5-bp-mult">+0.235 = +p(" rug")</span>
                    </p>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {stage === 3 && (
          <div className="l5-bp-stage3">
            <p className="l5-bp-header">z_j = w_j · h</p>
            <div className="l5-bp-toys">
              <div className="l5-bp-hcard">h = [1.5, 1.0]</div>
              <div className="l5-bp-strips">
                <div className="l5-bp-wstrip">
                  <span className="l5-bp-wlabel">W_mat = [1.0, 1.5]</span>
                  <span className={`l5-bp-wcircle${fdOn ? " is-on" : ""}`}>W[0,0] = 1.0</span>
                </div>
                <div className="l5-bp-wstrip">
                  <span className="l5-bp-wlabel">W_rug = [1.2, 0.6]</span>
                </div>
              </div>
            </div>
            <p className="l5-bp-whnote">W @ h reproduces the logits 3.0, 2.4, 2.0, 1.5, 1.0, 0.2</p>
          </div>
        )}

        {stage === 4 && (
          <div className="l5-bp-stage4">
            <BlockStack />
          </div>
        )}

        <div className="l5-bp-calc">
          <span className="l5-bp-calc-tape" aria-hidden="true" />
          {CALC_LINES[stage].map((line, i) => (
            <p key={line} className="l5-bp-calc-line">
              {line}
              {stage === 3 && i === 1 && (
                <span className="l5-bp-diag" aria-hidden="true">
                  ↗
                </span>
              )}
              {stage === 3 && i === 2 && (
                <span className="l5-bp-diag" aria-hidden="true">
                  ↘
                </span>
              )}
            </p>
          ))}
          {stage === 3 && (
            <p className="l5-bp-handnote">a weight's blame = blame arriving × the input it multiplied</p>
          )}
        </div>

        {fdOn && (
          <div className="l5-bp-fd">
            {FD_LINES.map((line, i) => (
              <p key={line} className={`l5-bp-fd-line${i < 2 ? " is-underlined" : ""}`}>
                {line}
              </p>
            ))}
            <span className="l5-bp-fdstamp">checked numerically</span>
          </div>
        )}
      </div>

      <div className="l5-bp-controls">
        <button
          type="button"
          className="doodle-btn l5-bp-next"
          onClick={() => setStage((s) => (s < 4 ? ((s + 1) as Stage) : s))}
          disabled={stage === 4}
        >
          Next step →
        </button>
        {showReset && (
          <button type="button" className="l5-bp-reset" onClick={reset}>
            Reset
          </button>
        )}
        <div className="l5-bp-togglewrap">
          <span className="l5-bp-toggle-label">Check with finite differences</span>
          <Toggle
            id="bp-fd"
            label="Check with finite differences"
            checked={fdOn}
            onChange={setFdOn}
            offText="off"
            onText="on"
          />
        </div>
      </div>

      <div className="l5-sr" aria-live="polite" aria-atomic="true">
        {`${active.n} ${active.name}. ${CALC_LINES[stage].join(" ")}`}
      </div>

      <div className="l5-prose">
        <p>At the softmax, the slip is one line. The right token's blame is its probability minus one; every other token's is just its probability.</p>
        <p>Back at a dot product, blame splits by local slope: each weight gets the blame arriving times the input it multiplied. Negative pushes it up; positive pushes it down.</p>
        <p>Walk back through attention, LayerNorm, and the embedding lookup applying the same rule, and every weight in the model has a direction.</p>
      </div>

      <CodeBlock code={BACKPROP_PY} label="backprop.py" output={BACKPROP_OUT} className="l5-code" />
      <p className="l5-bridge">Every weight has a direction. How far should AdamW step?</p>
    </div>
  );
}
