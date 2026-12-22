import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughArrow, roughLine } from "../../../lib/rough";
import { RingDoodle, RoughPaths, TickDoodle } from "./parts";
import "./lesson.css";

type K = 1 | 2 | 4;
type Step = 0 | 1 | 2 | 3 | 4 | 5 | 6;

const CODE = `import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

def moe_layer(x, Wr, Wgu, Wd, k=2):
    logits = x @ Wr                                      # (T, E)
    top2 = np.argsort(-logits, axis=-1)[:, :k]           # (T, k)
    z = np.take_along_axis(logits, top2, axis=-1)        # selected logits only
    gates = np.exp(z - z.max(-1, keepdims=True))
    gates = gates / gates.sum(-1, keepdims=True)         # (T, k), rows sum to 1
    y = np.zeros_like(x)                                 # (T, d)
    for e in range(Wr.shape[1]):                         # each expert gets its rows
        rows, slot = np.where(top2 == e)
        if len(rows) == 0:
            continue
        h = silu(x[rows] @ Wgu[e, 0]) * (x[rows] @ Wgu[e, 1])   # (m, hidden)
        y[rows] += gates[rows, slot, None] * (h @ Wd[e])        # weight & scatter
    return y, logits, top2, gates

T, d, h, E = 4, 8, 16, 8
x = 1.2 * np.sin(np.arange(T * d)).reshape(T, d)             # deterministic
Wr = 0.5 * np.cos(np.arange(d * E)).reshape(d, E)
Wgu = 0.4 * np.sin(np.arange(E * 2 * d * h)).reshape(E, 2, d, h)
Wd = 0.4 * np.cos(np.arange(E * h * d)).reshape(E, h, d)
y, logits, top2, gates = moe_layer(x, Wr, Wgu, Wd)
w_full = np.zeros((T, E))                                    # unchosen experts keep weight 0
np.put_along_axis(w_full, top2, gates, axis=1)
print(y.shape, logits.shape, top2.shape, gates.shape)
print("gate sums:", np.round(gates.sum(1), 3).tolist())
print("top2:", top2.tolist())
print("y[0]:", np.round(y[0], 3).tolist())
print("weights token 0 (8 slots):", np.round(w_full[0], 3).tolist())`;

const OUT_BY_K: Record<K, string> = {
  1: `(4, 8) (4, 8) (4, 1) (4, 1)
gate sums: [1.0, 1.0, 1.0, 1.0]
top2: [[2], [5], [5], [2]]
y[0]: [0.013, 0.001, -0.013, -0.014, -0.003, 0.011, 0.015, 0.005]
weights token 0 (8 slots): [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]`,
  2: `(4, 8) (4, 8) (4, 2) (4, 2)
gate sums: [1.0, 1.0, 1.0, 1.0]
top2: [[2, 1], [5, 6], [5, 4], [2, 1]]
y[0]: [0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]
weights token 0 (8 slots): [0.0, 0.465, 0.535, 0.0, 0.0, 0.0, 0.0, 0.0]`,
  4: `(4, 8) (4, 8) (4, 4) (4, 4)
gate sums: [1.0, 1.0, 1.0, 1.0]
top2: [[2, 1, 7, 3], [5, 6, 0, 4], [5, 4, 6, 0], [2, 1, 3, 7]]
y[0]: [0.007, -0.0, -0.007, -0.007, -0.001, 0.007, 0.008, 0.002]
weights token 0 (8 slots): [0.0, 0.257, 0.296, 0.217, 0.0, 0.0, 0.0, 0.23]`,
};

const LOGITS_ROWS: readonly (readonly string[])[] = [
  ["-0.111", "0.352", "0.492", "0.18", "-0.298", "-0.502", "-0.244", "0.238"],
  ["0.131", "-0.124", "-0.266", "-0.163", "0.09", "0.26", "0.191", "-0.053"],
  ["0.073", "-0.316", "-0.415", "-0.132", "0.272", "0.426", "0.188", "-0.222"],
  ["-0.153", "0.216", "0.386", "0.201", "-0.169", "-0.384", "-0.246", "0.118"],
];

const TOP2: Record<K, number[][]> = {
  1: [[2], [5], [5], [2]],
  2: [[2, 1], [5, 6], [5, 4], [2, 1]],
  4: [
    [2, 1, 7, 3],
    [5, 6, 0, 4],
    [5, 4, 6, 0],
    [2, 1, 3, 7],
  ],
};

const GATE_STRS: Record<K, string[][]> = {
  1: [["1.0"], ["1.0"], ["1.0"], ["1.0"]],
  2: [
    ["0.535", "0.465"],
    ["0.517", "0.483"],
    ["0.538", "0.462"],
    ["0.542", "0.458"],
  ],
  4: [
    ["0.296", "0.257", "0.230", "0.217"],
    ["0.273", "0.255", "0.241", "0.231"],
    ["0.299", "0.256", "0.235", "0.210"],
    ["0.291", "0.245", "0.242", "0.222"],
  ],
};

const W_FULL_SLOTS: Record<K, string[]> = {
  1: ["0.0", "0.0", "1.0", "0.0", "0.0", "0.0", "0.0", "0.0"],
  2: ["0.0", "0.465", "0.535", "0.0", "0.0", "0.0", "0.0", "0.0"],
  4: ["0.0", "0.257", "0.296", "0.217", "0.0", "0.0", "0.0", "0.23"],
};

const Y0_BY_K: Record<K, string> = {
  1: "[0.013, 0.001, -0.013, -0.014, -0.003, 0.011, 0.015, 0.005]",
  2: "[0.013, -0.001, -0.014, -0.014, -0.001, 0.013, 0.015, 0.003]",
  4: "[0.007, -0.0, -0.007, -0.007, -0.001, 0.007, 0.008, 0.002]",
};

const ZERO_Y0 = "[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]";

const SHAPES_BY_K: Record<K, { line: string; announce: string }> = {
  1: { line: "(4, 8) (4, 8) (4, 1) (4, 1)", announce: "(4, 8), (4, 8), (4, 1), (4, 1)" },
  2: { line: "(4, 8) (4, 8) (4, 2) (4, 2)", announce: "(4, 8), (4, 8), (4, 2), (4, 2)" },
  4: { line: "(4, 8) (4, 8) (4, 4) (4, 4)", announce: "(4, 8), (4, 8), (4, 4), (4, 4)" },
};

interface KData {
  top2: number[][];
  top2Str: string;
  top2Row0Ann: string;
  gateStrs: string[][];
  gateRow0Ann: string;
  bins: { t: number; w: string }[][];
  wFull0Slots: string[];
  wFull0Str: string;
  y0Str: string;
  shapes: { line: string; announce: string };
}

function top2String(rows: number[][]): string {
  return `[${rows.map((r) => `[${r.join(", ")}]`).join(", ")}]`;
}

function makeKData(k: K): KData {
  const top2 = TOP2[k];
  const gateStrs = GATE_STRS[k];
  const bins: { t: number; w: string }[][] = Array.from({ length: 8 }, () => []);
  top2.forEach((row, t) =>
    row.forEach((e, slot) => {
      bins[e].push({ t, w: gateStrs[t][slot] });
    })
  );
  const wFull0Slots = W_FULL_SLOTS[k];
  return {
    top2,
    top2Str: top2String(top2),
    top2Row0Ann: `[${top2[0].join(", ")}]`,
    gateStrs,
    gateRow0Ann: `[${gateStrs[0].join(", ")}]`,
    bins,
    wFull0Slots,
    wFull0Str: `[${wFull0Slots.join(", ")}]`,
    y0Str: Y0_BY_K[k],
    shapes: SHAPES_BY_K[k],
  };
}

const BY_K: Record<K, KData> = { 1: makeKData(1), 2: makeKData(2), 4: makeKData(4) };

const STAGE_NAMES = [
  "ready",
  "score",
  "pick top-k",
  "softmax chosen",
  "zero y",
  "expert loop",
  "return",
] as const;

const ACTIVE_BY_STEP: number[] = [6, 7, 8, 11, 12, 18, 19];
const HIGHLIGHT_BY_STEP: number[][] = [
  [],
  [7],
  [8],
  [9, 10, 11],
  [12],
  [13, 14, 15, 16, 17, 18],
  [],
];

function stepAnnouncement(step: Step, k: K): string {
  const d = BY_K[k];
  switch (step) {
    case 0:
      return "Step 0 of 6: ready. x has shape (4, 8). Press Step.";
    case 1:
      return "Step 1 of 6: logits = x @ Wr, shape (4, 8). One score per expert per token.";
    case 2:
      return `Step 2 of 6: picked top k experts per token. top2 row 0: ${d.top2Row0Ann}.`;
    case 3:
      return `Step 3 of 6: softmax over chosen logits only. Gates token 0: ${d.gateRow0Ann}; every row sums to 1.0. Unchosen slots keep 0.`;
    case 4:
      return "Step 4 of 6: y starts as zeros, shape (4, 8).";
    case 5:
      return `Step 5 of 6: each expert runs its rows, weights them by gates, and scatter-adds into y. y[0]: ${d.y0Str}.`;
    default:
      return `Step 6 of 6: returns y, logits, top2, gates: shapes ${d.shapes.announce}.`;
  }
}

function kAnnouncement(k: K): string {
  const d = BY_K[k];
  return `k = ${k}. Top-k row 0: ${d.top2Row0Ann}; gates row 0: ${d.gateRow0Ann}; every row sums to 1.0.`;
}

const STRIPS = [
  { id: "blend", label: "blend & scatter" },
  { id: "score", label: "score all 8" },
  { id: "softmax", label: "softmax the chosen 2" },
  { id: "pick", label: "pick top-2" },
] as const;

const EXPECTED = ["score", "pick", "softmax", "blend"] as const;

function stripLabel(id: string): string {
  return STRIPS.find((s) => s.id === id)?.label ?? id;
}

function CheckFeedback({ order }: { order: string[] }) {
  if (order.length === 0) return null;
  const mismatch = order.findIndex((id, idx) => id !== EXPECTED[idx]);
  if (mismatch === -1) {
    if (order.length === 4) {
      return (
        <>
          score → pick top-2 → softmax chosen 2 → blend & scatter: <Py>x @ Wr</Py>,{" "}
          <Py>argsort(...)[:, :k]</Py>, softmax on <Py>take_along_axis</Py>, then expert rows
          weighted and added into <Py>y</Py>.
        </>
      );
    }
    return (
      <>
        Placed {order.length} of 4: {stripLabel(order[order.length - 1])}.
      </>
    );
  }
  if (mismatch === 0) {
    return (
      <>
        Start where a token meets the router matrix <Py>Wr</Py>.
      </>
    );
  }
  if (mismatch === 1) return <>Scores come first; then choose the two largest.</>;
  return <>Now turn only those two scores into weights that sum to 1.</>;
}

export default function Ch3_3InNumpy() {
  const [step, setStep] = useState<Step>(0);
  const [k, setK] = useState<K>(2);
  const [order, setOrder] = useState<string[]>([]);
  const [lastAction, setLastAction] = useState<"bench" | "check">("bench");
  const [benchMsg, setBenchMsg] = useState(stepAnnouncement(0, 2));

  const paths = useMemo(
    () => ({
      benchRule: roughLine(4, 2, 4, 358, {
        seed: "mx3-bench-rule",
        stroke: "#8a8072",
        strokeWidth: 1.5,
        roughness: 1.6,
      }),
      binsShelf: roughLine(2, 4, 338, 4, {
        seed: "mx3-bench-bins",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.6,
      }),
      binArrow: roughArrow(4, 27, 56, 7, {
        seed: "mx3-bin-arrow",
        stroke: "#23201c",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      weightRule: roughLine(2, 5, 298, 5, {
        seed: "mx3-weight-strip",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.5,
      }),
    }),
    []
  );

  const d = BY_K[k];
  const showGrid = step >= 1;
  const showPicked = step >= 2;
  const showGates = step >= 3;
  const showY = step >= 4;
  const showShapes = step >= 6;
  const mismatch = order.findIndex((id, idx) => id !== EXPECTED[idx]);
  const solved = order.length === 4 && mismatch === -1;

  const goStep = (next: Step) => {
    setStep(next);
    setBenchMsg(stepAnnouncement(next, k));
    setLastAction("bench");
  };

  const stepForward = () => {
    if (step < 6) goStep((step + 1) as Step);
  };

  const stepBack = () => {
    if (step > 0) goStep((step - 1) as Step);
  };

  const pickK = (next: K) => {
    setK(next);
    setBenchMsg(kAnnouncement(next));
    setLastAction("bench");
  };

  const toggleStrip = (id: string) => {
    setOrder((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
    setLastAction("check");
  };

  return (
    <div className="mx3-in-numpy">
      <h2 className="mx3-subhead">Eight bins, four tokens, one loop.</h2>

      <section className="mx3-scene mx3-sortbench" aria-label="moe_layer sorting bench">
        <div className="mx3-bench3">
          <svg
            className="mx3-benchrule"
            viewBox="0 0 8 360"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <RoughPaths paths={paths.benchRule} />
          </svg>

          <div className="mx3-bench3-code">
            <div className="mx3-stepbar">
              <div className="mx3-stepbtns">
                <button
                  type="button"
                  className="mx3-btn mx3-stepbtn"
                  onClick={stepForward}
                  disabled={step === 6}
                >
                  Step
                </button>
                <button
                  type="button"
                  className="mx3-btn mx3-stepbtn"
                  onClick={stepBack}
                  disabled={step === 0}
                >
                  Back
                </button>
                <button type="button" className="mx3-btn mx3-stepbtn" onClick={() => goStep(0)}>
                  Reset
                </button>
              </div>
              <div className="mx3-kchips" role="group" aria-label="Choose top-k">
                {([1, 2, 4] as const).map((kv) => (
                  <button
                    key={kv}
                    type="button"
                    className="mx3-kchip"
                    aria-pressed={k === kv}
                    onClick={() => pickK(kv)}
                  >
                    k = {kv}
                  </button>
                ))}
              </div>
            </div>
            <p className="mx3-stagestrip">
              Step {step} of 6 · {STAGE_NAMES[step]}
              {step === 6 && (
                <span className="mx3-done">
                  <TickDoodle className="mx3-tick mx3-done-tick" /> done
                </span>
              )}
            </p>
            <CodeBlock
              label="moe_layer.py"
              code={CODE}
              activeLine={ACTIVE_BY_STEP[step]}
              highlightLines={HIGHLIGHT_BY_STEP[step]}
              output={OUT_BY_K[k]}
            />
          </div>

          <div className="mx3-bench3-side">
            <div className="mx3-tray">
              <div className="mx3-tray-tokens">
                {[0, 1, 2, 3].map((t) => (
                  <span key={t} className="mx3-token">
                    <span className="mx3-token-id">t{t}</span>
                    {showPicked && (
                      <span className="mx3-token-eids">
                        {d.top2[t].map((e) => `E${e}`).join(" ")}
                      </span>
                    )}
                  </span>
                ))}
              </div>
            </div>

            <div className="mx3-shapetags">
              <ShapeTag tone="blue">x (4, 8)</ShapeTag>
              {showGrid && <ShapeTag>logits (4, 8)</ShapeTag>}
              {showPicked && <ShapeTag tone="blue">chosen (4, k)</ShapeTag>}
              {showGates && <ShapeTag tone="mint">gates (4, k)</ShapeTag>}
              {showY && <ShapeTag tone="mint">y (4, 8)</ShapeTag>}
            </div>

            {showGrid && (
              <div className="mx3-score">
                <div className="mx3-panel-head">
                  <span className="mx3-panel-label">
                    <Py>logits (4, 8)</Py>
                  </span>
                  <MarginNote tone="pencil" className="mx3-note-inline">
                    only chosen logits
                  </MarginNote>
                </div>
                <div className="mx3-score-grid" aria-label="Router logits, four tokens by eight experts">
                  {LOGITS_ROWS.map((row, t) => (
                    <div key={t} className="mx3-score-row">
                      <span className="mx3-score-t">t{t}</span>
                      {row.map((v, e) => (
                        <span key={e} className="mx3-score-val">
                          {v}
                        </span>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="mx3-binnotes">
              {step >= 5 && (
                <svg className="mx3-loop-arrow" viewBox="0 0 64 34" aria-hidden="true">
                  <RoughPaths paths={paths.binArrow} />
                </svg>
              )}
              <MarginNote tone="ink">each expert takes its rows</MarginNote>
              <MarginNote tone="pencil" className="mx3-onepass">
                one pass per expert
              </MarginNote>
            </div>

            <div className="mx3-bins" aria-label="Expert bins">
              {d.bins.map((chips, e) => (
                <div
                  key={e}
                  className={`mx3-bin${chips.length === 0 ? " mx3-is-empty" : ""}${
                    showPicked && chips.length > 0 ? " mx3-is-filled" : ""
                  }`}
                >
                  <span className="mx3-bin-head">
                    <span className="mx3-bin-id">E{e}</span>
                    <span className="mx3-bin-count">{showPicked ? chips.length : 0}</span>
                  </span>
                  <span className="mx3-bin-chips">
                    {showPicked &&
                      chips.map((c) => (
                        <span key={c.t} className="mx3-chip">
                          t{c.t} {showGates ? c.w : "?"}
                        </span>
                      ))}
                  </span>
                </div>
              ))}
            </div>
            <svg
              className="mx3-binshelf"
              viewBox="0 0 340 10"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <RoughPaths paths={paths.binsShelf} />
            </svg>

            <div className="mx3-readout3">
              <p className="mx3-ro-row mx3-ro-shapes">{showShapes ? d.shapes.line : "—"}</p>
              <p className="mx3-ro-row">
                {showGates ? "gate sums: [1.0, 1.0, 1.0, 1.0]" : "gate sums: —"}
              </p>
              <p className="mx3-ro-row">
                {showPicked ? `top2: ${d.top2Str}` : "top2: —"}
                {showPicked && (
                  <MarginNote tone="pencil" className="mx3-note-keeps">
                    keeps k ids
                  </MarginNote>
                )}
              </p>
              <p className="mx3-ro-row">
                {showY ? `y[0]: ${step === 4 ? ZERO_Y0 : d.y0Str}` : "y[0]: —"}
                {step === 4 && (
                  <span className="mx3-yzeros">
                    <Py>y = zeros</Py> · (4, 8)
                  </span>
                )}
              </p>
              <p className="mx3-ro-row">
                {showGates
                  ? `weights token 0 (8 slots): ${d.wFull0Str}`
                  : "weights token 0 (8 slots): —"}
              </p>
            </div>

            <div className="mx3-wstrip-wrap">
              <div className="mx3-wstrip-head">
                <span className="mx3-panel-label">
                  <Py>weights token 0 (8 slots)</Py>
                </span>
                <MarginNote tone="red" className="mx3-rowstamp">
                  rows sum to 1
                </MarginNote>
              </div>
              <div className="mx3-wstrip">
                {d.wFull0Slots.map((val, slot) => {
                  const chosen = showGates && d.top2[0].includes(slot);
                  return (
                    <span
                      key={slot}
                      className={`mx3-wslot${chosen ? " mx3-is-chosen" : ""}${
                        !showGates ? " mx3-is-blank" : ""
                      }`}
                    >
                      <span className="mx3-wslot-idx">{slot}</span>
                      <span className="mx3-wslot-val">{showGates ? val : "—"}</span>
                    </span>
                  );
                })}
              </div>
              <svg
                className="mx3-wstrip-rule"
                viewBox="0 0 300 10"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <RoughPaths paths={paths.weightRule} />
              </svg>
              <MarginNote tone="pencil" className="mx3-zero-note">
                unchosen slots stay 0
              </MarginNote>
            </div>

            <p className="mx3-realcaption">
              Tiny here: <Py>Wr (8, 8)</Py>, <Py>Wgu (8, 2, 8, 16)</Py>, <Py>Wd (8, 16, 8)</Py> ·
              real 8x7B: <Py>Wr (4096, 8)</Py>, <Py>Wgu (8, 2, 4096, 14336)</Py>,{" "}
              <Py>Wd (8, 14336, 4096)</Py>
            </p>
          </div>
        </div>

        <ul className="mx3-points mx3-points3">
          <li>
            <Py>top2 = np.argsort(-logits, axis=-1)[:, :k]</Py> — <Py>argsort</Py> returns expert
            ids, not probabilities (<Py>[:, :k]</Py> keeps the first k columns).
          </li>
          <li>
            <Py>z = np.take_along_axis(logits, top2, axis=-1)</Py> gathers only the selected logits
            so softmax runs over just those k.
          </li>
          <li>
            <Py>gates = gates / gates.sum(-1, keepdims=True)</Py> — each token's chosen gates sum to
            1 (<Py>gate sums: [1.0, 1.0, 1.0, 1.0]</Py>).
          </li>
          <li>
            <Py>rows, slot = np.where(top2 == e)</Py> with{" "}
            <Py>y[rows] += gates[rows, slot, None] * (h @ Wd[e])</Py> — each expert runs SwiGLU
            only on its rows, multiplies by that token's gate, and adds into <Py>y</Py>;{" "}
            <Py>return y, logits, top2, gates</Py> hands all four to the next lessons.
          </li>
        </ul>
      </section>

      <div className="mx3-prose">
        <p>
          Watch moe_layer run: score all 8 experts, keep the top k, softmax only the chosen logits so
          each token's gates sum to 1.
        </p>
        <p>
          Then each expert takes its rows, runs its SwiGLU edit, and scatters the gate-weighted
          result into y. Unchosen slots stay 0.
        </p>
        <p className="mx3-bridge">That is the whole routed layer. Next: many tokens, eight queues.</p>
      </div>

      <section className="mx3-check mx3-stripcheck" aria-label="Check yourself: order moe_layer steps">
        <p className="mx3-check-prompt">
          Tap the four strips in the order <Py>moe_layer</Py> runs.
        </p>
        <p className="mx3-helper mx3-strip-helper">Tap a strip to place; tap again to remove.</p>
        <div className="mx3-stripbank" role="group" aria-label="Order the moe_layer steps">
          {STRIPS.map((strip) => {
            const pos = order.indexOf(strip.id);
            const placed = pos !== -1;
            const wrongHere =
              lastAction === "check" && mismatch !== -1 && placed && order[mismatch] === strip.id;
            const rightHere = lastAction === "check" && placed && (mismatch === -1 || pos < mismatch);
            return (
              <button
                key={strip.id}
                type="button"
                className={`mx3-strip${placed ? " mx3-is-placed" : ""}${
                  wrongHere ? " mx3-is-mismatch" : ""
                }${rightHere ? " mx3-is-right" : ""}`}
                aria-pressed={placed}
                aria-describedby="mx3-3-live"
                onClick={() => toggleStrip(strip.id)}
              >
                <span className="mx3-strip-label">{strip.label}</span>
                {placed && (
                  <span className="mx3-strip-numwrap">
                    {wrongHere && (
                      <RingDoodle seed={`mx3-strip-ring-${strip.id}`} className="mx3-strip-ring" />
                    )}
                    <span className="mx3-strip-num" aria-hidden="true">
                      {pos + 1}
                    </span>
                  </span>
                )}
                {rightHere && <TickDoodle className="mx3-tick mx3-strip-tick" />}
              </button>
            );
          })}
        </div>
        <div className="mx3-runorder">
          <span className="mx3-runorder-title">Run order</span>
          <ol className="mx3-runorder-slots">
            {[0, 1, 2, 3].map((idx) => (
              <li key={idx} className={order[idx] ? "mx3-is-filled" : ""}>
                <span className="mx3-ro-num">{idx + 1}</span>
                <span className="mx3-ro-strip">{order[idx] ? stripLabel(order[idx]) : "—"}</span>
              </li>
            ))}
          </ol>
        </div>
        <p
          id="mx3-3-live"
          role="status"
          aria-live="polite"
          className={`mx3-live${lastAction === "check" && solved ? " mx3-live-good" : ""}`}
        >
          {lastAction === "check" ? <CheckFeedback order={order} /> : benchMsg}
        </p>
      </section>
    </div>
  );
}
