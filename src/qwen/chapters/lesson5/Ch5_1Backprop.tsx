import { useState, type CSSProperties } from "react";
import { Sketch } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { CANONICAL, QWEN25_7B, fmt } from "../../data";
import { DQ, LIDS, LID_CORRECT, LID_REVEAL, RightStamp, f3, traysAt, type LidId } from "./parts";
import "./lesson.css";

const LANTERN_COUNT = CANONICAL.grad.length;
const LANTERN_POS = [
  [94.7, 17.9],
  [84.2, 33.8],
  [72.7, 50.9],
  [63.0, 65.4],
  [43.7, 71.6],
  [21.3, 63.6],
]
  .slice(0, LANTERN_COUNT)
  .map(([x, y]) => ({ x, y }));

const STRING_PATHS = [
  ...roughLine(100, 10, 56, 76, {
    seed: "qw5-bp-string",
    stroke: "#23201c",
    strokeWidth: 1.6,
    roughness: 1.2,
  }),
  ...roughLine(56, 76, 0, 56, {
    seed: "qw5-bp-string-b",
    stroke: "#23201c",
    strokeWidth: 1.6,
    roughness: 1.2,
  }),
];

const TRAVEL_PATHS = [
  ...roughArrow(98, 14, 56, 80, {
    seed: "qw5-bp-travel",
    stroke: "#c8462f",
    strokeWidth: 1.5,
    roughness: 1.3,
  }),
  ...roughArrow(56, 80, 3, 60, {
    seed: "qw5-bp-travel-b",
    stroke: "#c8462f",
    strokeWidth: 1.5,
    roughness: 1.3,
  }),
];

const LANTERN_PATHS = LANTERN_POS.map((_, i) =>
  roughEllipse(12, 13, 17, 20, {
    seed: `qw5-bp-lantern-${i}`,
    stroke: "#23201c",
    strokeWidth: 1.3,
    roughness: 1.1,
  })
);

const LID_PATHS = LIDS.map((lid) =>
  roughRect(3, 3, 134, 52, {
    seed: `qw5-bp-lid-${lid.id}`,
    stroke: "#23201c",
    strokeWidth: 1.7,
    roughness: 1.3,
  })
);

const COUNTER_PATHS = [
  ...roughLine(4, 34, 104, 32, { seed: "qw5-bp-counter", stroke: "#23201c", strokeWidth: 1.8, roughness: 1.4 }),
  ...roughEllipse(54, 16, 30, 26, { seed: "qw5-bp-counterlight", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
];

const CODE = `import numpy as np

x = np.array([[1.0, 2.0], [0.5, -1.0], [2.0, 0.5]])  # 3 tokens, 2 numbers
dq = np.array([[0.5, -0.25], [0.5, -0.25], [0.5, -0.25]])  # blame arriving at q
dW = x.T @ dq                                        # weight gradient needs x
db = dq.sum(axis=0)                                  # bias sums blame over tokens
print("dL/dbq:", np.round(db, 3).tolist(), "| dL/dWq shape:", dW.shape)
print("bias grad ignores x:", bool(np.allclose(db, dq.sum(axis=0))))
print("7B bias params per layer:", 3584 + 512 + 512)`;

const OUTPUT = `dL/dbq: [1.5, -0.75] | dL/dWq shape: (2, 2)
bias grad ignores x: True
7B bias params per layer: 4608`;

export default function Ch5_1Backprop() {
  const [tokens, setTokens] = useState(1);
  const [pick, setPick] = useState<LidId | null>(null);
  const [status, setStatus] = useState("");
  const [seq, setSeq] = useState(0);
  const [pulse, setPulse] = useState(0);

  const trays = traysAt(tokens);
  const [b0, b1] = trays.bias;
  const [[w00, w01], [w10, w11]] = trays.weight;

  const changeTokens = (next: number) => {
    const n = Math.min(4, Math.max(1, next));
    setTokens(n);
    const b = traysAt(n).bias;
    setStatus(`tokens ${n}, dL/dbq [${f3(b[0])}, ${f3(b[1])}]`);
    setSeq((s) => s + 1);
    setPulse((p) => p + 1);
  };

  const chooseLid = (id: LidId) => {
    setPick(id);
    const lid = LIDS.find((l) => l.id === id) ?? LIDS[0];
    setStatus(`${lid.nudge} ${LID_REVEAL}`);
    setSeq((s) => s + 1);
  };

  const pickedIdx = pick === null ? -1 : LIDS.findIndex((l) => l.id === pick);
  const picked = pickedIdx >= 0;
  const hit = pick === LID_CORRECT;

  return (
    <div className="qw5-bp">
      <div className="qw5-51-alley">
        <div className="qw5-51-top">
          <div className="qw5-51-wall">
            <span className="qw5-51-wallmain">{`7B bias numbers per layer ${fmt(QWEN25_7B.biasLayer)}`}</span>
            <span className="qw5-51-wallsub">{`${fmt(QWEN25_7B.biasQ)} Q · ${fmt(QWEN25_7B.biasK)} K · ${fmt(QWEN25_7B.biasV)} V`}</span>
          </div>

          <div className="qw5-51-stringzone" aria-hidden="true">
            <svg className="qw5-51-stringsvg" viewBox="0 0 100 100" preserveAspectRatio="none">
              <Sketch paths={STRING_PATHS} />
            </svg>
            <svg className="qw5-51-travelsvg" viewBox="0 0 100 100" preserveAspectRatio="none">
              <Sketch paths={TRAVEL_PATHS} />
            </svg>
            <span className="qw5-51-blame">blame ←</span>
            {LANTERN_POS.map((pos, i) => (
              <span
                key={i}
                className="qw5-51-lantern"
                style={
                  {
                    "--qw5-lx": `${pos.x}%`,
                    "--qw5-ly": `${pos.y}%`,
                    "--qw5-i": i,
                    "--qw5-n": i,
                  } as CSSProperties
                }
              >
                <em className="qw5-51-lanternbody" />
                <svg className="qw5-51-lanternline" viewBox="0 0 24 26">
                  <Sketch paths={LANTERN_PATHS[i]} />
                </svg>
              </span>
            ))}
            {pulse > 0 && <span key={pulse} className="qw5-51-pass" />}
          </div>

          <div className="qw5-51-counter">
            <svg className="qw5-51-countersvg" viewBox="0 0 108 40" aria-hidden="true">
              <ellipse cx="54" cy="16" rx="17" ry="15" className="qw5-51-halo" />
              <Sketch paths={COUNTER_PATHS} />
            </svg>
            <span className="qw5-51-counterlantern" aria-hidden="true" />
            <span className="qw5-51-counterlabel">counter · loss</span>
            <span className="qw5-51-slip">dlogits = p − one-hot</span>
          </div>
        </div>

        <div className="qw5-51-stalls">
          <div className="qw5-51-board qw5-51-board-q">
            <span className="qw5-51-stallname">Q</span>
            <div className="qw5-51-trays">
              <div className="qw5-51-tray qw5-51-tray-live">
                <span className="qw5-51-trayname">bias tray</span>
                <span className="qw5-51-formula">Σ dq rows</span>
                <span className="qw5-51-val">{`dL/dbq = [${f3(b0)}, ${f3(b1)}]`}</span>
              </div>
              <div className="qw5-51-tray qw5-51-tray-live">
                <span className="qw5-51-trayname">weight tray</span>
                <span className="qw5-51-formula">xᵀdq</span>
                <span className="qw5-51-val">{`dL/dWq = [[${f3(w00)}, ${f3(w01)}], [${f3(w10)}, ${f3(w11)}]]`}</span>
                <ShapeTag tone="blue" className="qw5-51-shape">
                  (2, 2)
                </ShapeTag>
              </div>
            </div>
          </div>

          <div className="qw5-51-board qw5-51-board-k">
            <span className="qw5-51-stallname">K</span>
            <div className="qw5-51-trays">
              <div className="qw5-51-tray qw5-51-tray-lid">
                <span className="qw5-51-trayname">bias tray</span>
                <span className="qw5-51-formula">Σ dk rows</span>
              </div>
              <div className="qw5-51-tray qw5-51-tray-lid">
                <span className="qw5-51-trayname">weight tray</span>
                <span className="qw5-51-formula">xᵀdk</span>
              </div>
            </div>
          </div>

          <div className="qw5-51-board qw5-51-board-v">
            <span className="qw5-51-stallname">V</span>
            <div className="qw5-51-trays">
              <div className="qw5-51-tray qw5-51-tray-lid">
                <span className="qw5-51-trayname">bias tray</span>
                <span className="qw5-51-formula">Σ dv rows</span>
              </div>
              <div className="qw5-51-tray qw5-51-tray-lid">
                <span className="qw5-51-trayname">weight tray</span>
                <span className="qw5-51-formula">xᵀdv</span>
              </div>
            </div>
          </div>
        </div>
        <p className="qw5-51-same">same sum at Q, K, V</p>
      </div>

      <div className="qw5-51-stepper">
        <div className="qw5-51-steprow">
          <button
            type="button"
            className="qw5-51-stepbtn"
            aria-label="one fewer token"
            disabled={tokens <= 1}
            onClick={() => changeTokens(tokens - 1)}
          >
            −
          </button>
          <span className="qw5-51-tokread">{`tokens ${tokens}`}</span>
          <button
            type="button"
            className="qw5-51-stepbtn"
            aria-label="one more token"
            disabled={tokens >= 4}
            onClick={() => changeTokens(tokens + 1)}
          >
            +
          </button>
          <span className="qw5-51-pips" aria-hidden="true">
            {[1, 2, 3, 4].map((n) => (
              <i key={n} className={n <= tokens ? "qw5-is-on" : ""} />
            ))}
          </span>
          <button type="button" className="doodle-btn qw5-51-reset" onClick={() => changeTokens(1)}>
            Reset to one token
          </button>
        </div>
        <div className="qw5-51-notes">
          <p className="qw5-51-note">
            x rows: [1, 2] · [0.5, −1] · [2, 0.5] · <span className="qw5-51-rep">[1, 2]</span>
          </p>
          <p className="qw5-51-note">{`dq: [${DQ[0].toFixed(1)}, −${Math.abs(DQ[1]).toFixed(2)}] each`}</p>
        </div>
      </div>

      <div className="qw5-51-check">
        <p className="qw5-51-prompt">Lift the tray lid that shows bq's gradient after three identical dq rows [0.5, −0.25].</p>
        <div className="qw5-51-lids" role="group" aria-label="Tray lids">
          {LIDS.map((lid, idx) => {
            const isHit = pick === lid.id && lid.id === LID_CORRECT;
            return (
              <button
                key={lid.id}
                type="button"
                className={`qw5-51-lid${pick === lid.id ? " qw5-is-picked" : ""}${isHit ? " qw5-is-lifted" : ""}`}
                aria-label={`Tray lid with ${lid.label}: lift if this is bq's gradient`}
                aria-pressed={pick === lid.id}
                onClick={() => chooseLid(lid.id)}
              >
                <span className="qw5-51-lidtop">
                  <svg className="qw5-51-lidart" viewBox="0 0 140 58" preserveAspectRatio="none" aria-hidden="true">
                    <Sketch paths={LID_PATHS[idx]} />
                  </svg>
                  <span className="qw5-51-lidhandle" aria-hidden="true" />
                  <span className="qw5-51-lidval">{lid.label}</span>
                  {isHit && <RightStamp className="qw5-51-lidstamp" />}
                </span>
              </button>
            );
          })}
        </div>
        {picked && (
          <div className="qw5-51-feedback">
            <p className={hit ? "qw5-fb qw5-fb-hit" : "qw5-fb qw5-fb-miss"}>{LIDS[pickedIdx].nudge}</p>
            <p className="qw5-reveal">{LID_REVEAL}</p>
          </div>
        )}
      </div>

      <p role="status" aria-live="polite" aria-atomic="true" className="qw5-sr">
        <span key={seq}>{status}</span>
      </p>

      <div className="qw5-prose">
        <p>
          Blame leaves the logits as <Py>p minus one-hot</Py> and travels back down the output head. At a bias there is no
          input to multiply: every token's arriving blame piles into one tray, so the bias gradient is the sum of the dq
          rows. The weight tray needs the input too: <Py>dW = xᵀdq</Py>. One token gives one row; a fourth token stacks a
          fourth row into both trays. Blame collects at Q, K and V alike. Next: how far does a step move each weight?
        </p>
      </div>

      <CodeBlock code={CODE} label="5.1_bias_grad.py" output={OUTPUT} className="qw5-code" />
    </div>
  );
}
