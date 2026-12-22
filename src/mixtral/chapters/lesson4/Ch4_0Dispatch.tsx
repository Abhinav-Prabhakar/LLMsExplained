import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import {
  roughArrow,
  roughEllipse,
  roughLine,
  roughRect,
} from "../../../lib/rough";
import { RoughPaths, Tick } from "./parts";
import "./lesson.css";

type Stage = "tokens" | "grouped" | "scattered";

const LOGITS: readonly (readonly number[])[] = [
  [2.0, 0.1, 1.5, -0.4, 0.3, 1.0, -0.2, 0.0],
  [1.8, 0.2, 0.5, 1.2, -0.1, 0.4, 0.3, -0.5],
  [0.9, 0.0, 2.1, 0.4, 0.2, 1.7, -0.3, 0.1],
  [1.4, 0.6, 1.1, 0.2, -0.2, 0.5, 0.0, 0.3],
];

const TOP2: readonly (readonly [number, number])[] = [
  [0, 2],
  [0, 3],
  [2, 5],
  [0, 2],
];
const COUNTS: readonly number[] = [3, 0, 3, 1, 0, 1, 0, 0];
const CHECK_PAIRS: readonly (readonly [number, number])[] = [
  [0, 2],
  [0, 3],
  [2, 5],
  [0, 2],
  [5, 7],
  [0, 5],
  [2, 3],
  [0, 7],
];
const CHECK_COUNTS: readonly number[] = [5, 0, 4, 2, 0, 3, 0, 2];

const REVEAL =
  "Expert 0 is busiest with 5 assignments (tokens 0, 1, 3, 5, 7). Full counts: [5, 0, 4, 2, 0, 3, 0, 2], sum 16.";
const STAGE_NOTES: Record<Stage, string> = {
  tokens: "Tokens route one by one.",
  grouped: "Grouped: each basket is one short stack.",
  scattered: "Scattered: edits land back on the tokens.",
};
const NEXT_LABEL: Record<Stage, string> = {
  tokens: "Group",
  grouped: "Scatter back",
  scattered: "Reset",
};
const READOUT_GROUPED = "counts [3, 0, 3, 1, 0, 1, 0, 0] · sum 8";

const TABLE_LINE = roughLine(2, 3, 606, 3, {
  seed: "mx4-0-table",
  stroke: "#8A7D6B",
  strokeWidth: 1.5,
  roughness: 1.5,
});
const TRAY_OUTLINE = roughRect(4, 4, 212, 232, {
  seed: "mx4-0-tray",
  stroke: "#8A7D6B",
  strokeWidth: 1.6,
  roughness: 1.5,
});
const BASKET_PATHS = [0, 1, 2, 3, 4, 5, 6, 7].map((e) =>
  roughRect(4, 4, 72, 54, {
    seed: `mx4-0-basket-${e}`,
    stroke: "#8A6F4D",
    strokeWidth: 1.7,
    roughness: 1.6,
  })
);
const FLOW_ARROW = roughArrow(2, 8, 42, 8, {
  seed: "mx4-0-arrow",
  stroke: "#2F5D8C",
  strokeWidth: 2,
});
const SLIP_RING = roughEllipse(50, 50, 94, 86, {
  seed: "mx4-0-ring",
  stroke: "#6E675E",
  strokeWidth: 2,
  roughness: 1.7,
});
const CHECK_LINE = roughLine(2, 3, 600, 3, {
  seed: "mx4-0-check",
  stroke: "#8A7D6B",
  strokeWidth: 1.4,
  roughness: 1.7,
});

function logitsText(row: readonly number[]): string {
  return `[${row
    .map((v) => (v < 0 ? `−${Math.abs(v).toFixed(1)}` : v.toFixed(1)))
    .join(", ")}]`;
}

function basketNote(e: number, stage: Stage): string {
  const noPass = "0 tokens · no pass";
  if (stage === "tokens") return noPass;
  const count = COUNTS[e];
  if (count === 0) return noPass;
  return count === 1 ? "1 token · 1 pass on 1 row" : `${count} tokens · 1 pass on 3 rows`;
}

function nudgeFor(e: number): string {
  if (e === 2) return "Close: expert 2 has 4 assignments. Trace expert 0 across all eight tokens.";
  if (e === 5) return "Expert 5 has 3 assignments; keep counting expert 0.";
  return "Count each pair for that basket again — the leader gets 5 of the 16 assignments.";
}

const DISPATCH_PY = `import numpy as np

logits = np.array([[2.0, 0.1, 1.5, -0.4, 0.3, 1.0, -0.2, 0.0],
                   [1.8, 0.2, 0.5, 1.2, -0.1, 0.4, 0.3, -0.5],
                   [0.9, 0.0, 2.1, 0.4, 0.2, 1.7, -0.3, 0.1],
                   [1.4, 0.6, 1.1, 0.2, -0.2, 0.5, 0.0, 0.3]])   # 4 tokens × 8 experts
top2 = np.argsort(-logits, axis=1)[:, :2]                       # (4, 2)
counts = np.bincount(top2.ravel(), minlength=8)                 # tokens per expert
print(top2.tolist())
print(counts.tolist(), "sum", int(counts.sum()))`;

const DISPATCH_OUT = `[[0, 2], [0, 3], [2, 5], [0, 2]]
[3, 0, 3, 1, 0, 1, 0, 0] sum 8`;

export default function Ch4_0Dispatch() {
  const [stage, setStage] = useState<Stage>("tokens");
  const [selectedBasket, setSelectedBasket] = useState<number | null>(null);
  const [checkPick, setCheckPick] = useState<number | null>(null);
  const [checkSolved, setCheckSolved] = useState(false);
  const [liveMsg, setLiveMsg] = useState("");

  const selectedNote =
    selectedBasket === null ? "" : basketNote(selectedBasket, stage);
  const readout =
    stage === "tokens" ? "top2 (4, 2) · 8 assignments" : READOUT_GROUPED;

  const advance = () => {
    if (stage === "tokens") {
      setStage("grouped");
      setLiveMsg(
        "Grouped: counts [3, 0, 3, 1, 0, 1, 0, 0], sum 8. Four baskets hold work; four are empty."
      );
    } else if (stage === "grouped") {
      setStage("scattered");
      setLiveMsg("Scattered back: each of the 4 tokens gets its weighted expert edit added into y.");
    } else {
      setStage("tokens");
      setSelectedBasket(null);
      setLiveMsg("Back to 4 token slips.");
    }
  };

  const tapBasket = (e: number) => {
    if (selectedBasket === e) {
      setSelectedBasket(null);
      setLiveMsg("");
      return;
    }
    setSelectedBasket(e);
    const count = stage === "tokens" ? 0 : COUNTS[e];
    if (count === 0) {
      setLiveMsg(`Basket ${e}: 0 tokens, no pass.`);
    } else {
      setLiveMsg(
        `Basket ${e}: ${count} ${count === 1 ? "token" : "tokens"}, 1 pass on ${count} ${
          count === 1 ? "row" : "rows"
        }.`
      );
    }
  };

  const tapCheck = (e: number) => {
    setCheckPick(e);
    if (e === 0) {
      setCheckSolved(true);
      setLiveMsg(REVEAL);
      return;
    }
    if (checkSolved) {
      setLiveMsg(REVEAL);
      return;
    }
    setLiveMsg(nudgeFor(e));
  };

  return (
    <div className="mx4-scene mx4-0">
      <p className="mx4-prose mx4-0-p1">
        Every token still picks its own two experts. The system reads the pairs, drops each token
        into the basket for each chosen expert, and runs one expert pass over that basket&apos;s rows.
      </p>

      <div className="mx4-0-table">
        <div className="mx4-0-tray">
          <RoughPaths
            className="mx4-0-tray-bg"
            paths={TRAY_OUTLINE}
            viewBox="0 0 220 240"
            preserveAspectRatio="none"
          />
          <div className="mx4-0-tray-head">
            <span className="mx4-0-hand">token tray</span>
            <span className="mx4-0-monotag">logits (4, 8)</span>
          </div>
          <p className="mx4-0-crossout">
            <span>run all 8 every time</span>
          </p>
          <p className="mx4-0-picknote">pick 2 → 1 pass per basket</p>

          <div className="mx4-0-slips">
            {LOGITS.map((row, t) => {
              const pair = TOP2[t];
              const grouped = stage !== "tokens";
              const scattered = stage === "scattered";
              const ringed =
                selectedBasket !== null &&
                grouped &&
                pair.includes(selectedBasket);
              return (
                <div
                  key={t}
                  className={`mx4-0-slip${grouped ? " mx4-grouped" : ""}${
                    ringed ? " mx4-ringed" : ""
                  }`}
                >
                  {ringed && (
                    <svg
                      className="mx4-0-ring"
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      {SLIP_RING.map((p, i) => (
                        <path
                          key={i}
                          d={p.d}
                          fill="none"
                          stroke={p.stroke}
                          strokeWidth={p.strokeWidth}
                          vectorEffect="non-scaling-stroke"
                        />
                      ))}
                    </svg>
                  )}
                  <div className="mx4-0-slip-top">
                    <span className="mx4-0-slipseat">
                      token <strong>{t}</strong>
                    </span>
                    {grouped && (
                      <span className="mx4-0-pairrow">
                        <span className="mx4-0-pairtag">[{pair[0]}, {pair[1]}]</span>
                        <span className="mx4-0-chip">{pair[0]}</span>
                        <span className="mx4-0-chip">{pair[1]}</span>
                      </span>
                    )}
                  </div>
                  <div className="mx4-0-logits">{logitsText(row)}</div>
                  {scattered && (
                    <div className="mx4-0-weightrow">
                      <span className="mx4-0-weight" role="img" aria-label={`weight strip: slots ${pair[0]} and ${pair[1]} filled`}>
                        {[0, 1, 2, 3, 4, 5, 6, 7].map((slot) => (
                          <span
                            key={slot}
                            className={`mx4-0-slot${
                              slot === pair[0] || slot === pair[1] ? " mx4-filled" : ""
                            }`}
                            aria-hidden="true"
                          >
                            {slot}
                          </span>
                        ))}
                      </span>
                      <span className="mx4-0-weightcap">
                        <svg
                          className="mx4-0-backarrow"
                          viewBox="0 0 22 14"
                          aria-hidden="true"
                          focusable="false"
                        >
                          <path
                            d="M20 4 C13 1, 9 8, 3 7 M7 2 L2 7 L8 11"
                            fill="none"
                            stroke="#2F5D8C"
                            strokeWidth="1.7"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          />
                        </svg>
                        weight &amp; add into y
                      </span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className={`mx4-0-flow${stage === "scattered" ? " mx4-back" : ""}`}>
          <RoughPaths
            className="mx4-0-flow-arrow"
            paths={FLOW_ARROW}
            viewBox="0 0 44 16"
          />
          <span className="mx4-0-flow-label">
            {stage === "scattered" ? "scatter back: weight & add into y" : "group by expert"}
          </span>
        </div>

        <div className="mx4-0-basketcol">
          <div className="mx4-0-baskets" role="group" aria-label="Expert baskets">
            {COUNTS.map((_, e) => {
              const count = stage === "tokens" ? 0 : COUNTS[e];
              const picked = selectedBasket === e;
              return (
                <button
                  key={e}
                  type="button"
                  className={`mx4-0-basket${picked ? " mx4-picked" : ""}${
                    stage !== "tokens" && COUNTS[e] > 0 ? " mx4-loaded" : ""
                  }`}
                  aria-pressed={picked}
                  aria-label={`Basket ${e}, ${count} tokens`}
                  onClick={() => tapBasket(e)}
                >
                  <RoughPaths
                    className="mx4-0-basket-bg"
                    paths={BASKET_PATHS[e]}
                    viewBox="0 0 80 64"
                    preserveAspectRatio="none"
                  />
                  <span className="mx4-0-basket-top">
                    <span className="mx4-0-basket-num">{e}</span>
                    <span className="mx4-0-basket-count">{count}</span>
                  </span>
                  <span className="mx4-0-wicker" aria-hidden="true" />
                  {stage !== "tokens" && COUNTS[e] > 0 && (
                    <span className="mx4-0-tally" aria-hidden="true">
                      {Array.from({ length: COUNTS[e] }, (_, i) => (
                        <i key={i} />
                      ))}
                    </span>
                  )}
                  {COUNTS[e] === 0 && <span className="mx4-0-empty">empty</span>}
                </button>
              );
            })}
          </div>
          <p className="mx4-0-selected-note" aria-label={selectedNote || undefined}>
            {selectedNote || "\u00A0"}
          </p>
        </div>

        <svg
          className="mx4-0-tableline"
          viewBox="0 0 608 6"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          {TABLE_LINE.map((p, i) => (
            <path
              key={i}
              d={p.d}
              fill="none"
              stroke={p.stroke}
              strokeWidth={p.strokeWidth}
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </svg>
      </div>

      <div className="mx4-0-controls">
        <button type="button" className="mx4-0-stepbtn" onClick={advance}>
          {NEXT_LABEL[stage]}
        </button>
        <span className="mx4-0-readout">{readout}</span>
        <span className="mx4-0-stagenote">{STAGE_NOTES[stage]}</span>
      </div>

      <p className="mx4-prose mx4-0-p2">
        Then each edit is weighted and added back into its token. Eight baskets, four tokens, eight
        assignments: per-token routing, grouped for speed.
      </p>

      <section className="mx4-0-check" aria-label="Check yourself: busiest basket">
        <p className="mx4-0-check-prompt">
          Eight tokens route in two batches of 4. Tap the busiest basket.
        </p>
        <div className="mx4-0-check-strip">
          <svg
            className="mx4-0-checkline"
            viewBox="0 0 604 6"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            {CHECK_LINE.map((p, i) => (
              <path
                key={i}
                d={p.d}
                fill="none"
                stroke={p.stroke}
                strokeWidth={p.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </svg>
          <div className="mx4-0-batches">
            {[0, 1].map((batch) => (
              <div className="mx4-0-batch" key={batch}>
                <span className="mx4-0-batch-label">batch {batch + 1}</span>
                <div className="mx4-0-pairs">
                  {CHECK_PAIRS.slice(batch * 4, batch * 4 + 4).map((pair, idx) => {
                    const token = batch * 4 + idx;
                    return (
                      <span className="mx4-0-pairslip" key={token}>
                        <span className="mx4-0-pairidx">{token}</span>
                        <span>({pair[0]}, {pair[1]})</span>
                      </span>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          <div className="mx4-0-check-baskets" role="group" aria-label="Choose the busiest basket">
            {CHECK_COUNTS.map((count, e) => (
              <div className="mx4-0-check-bwrap" key={e}>
                <button
                  type="button"
                  className={`mx4-0-check-basket${
                    checkPick === e ? " mx4-picked" : ""
                  }${checkSolved && e === 0 ? " mx4-correct" : ""}`}
                  aria-pressed={checkPick === e}
                  aria-label={`Basket ${e}`}
                  onClick={() => tapCheck(e)}
                >
                  <span>{e}</span>
                  {checkSolved && e === 0 && <Tick className="mx4-0-checktick" />}
                </button>
                {checkSolved && <span className="mx4-0-checkcount">{count}</span>}
              </div>
            ))}
          </div>

          <div className="mx4-live" aria-live="polite" aria-atomic="true">
            {liveMsg}
          </div>
        </div>
      </section>

      <CodeBlock
        code={DISPATCH_PY}
        label="dispatch.py"
        output={DISPATCH_OUT}
        className="mx4-code"
      />
      <p className="mx4-code-note">
        <Py>top2 = np.argsort(-logits, axis=1)[:, :2]</Py> sorts each token&apos;s 8 scores
        descending and keeps the first 2 → (4, 2).{" "}
        <Py>counts = np.bincount(top2.ravel(), minlength=8)</Py> flattens both columns to 8
        assignments and counts how many land in each basket; <Py>minlength=8</Py> keeps empty
        baskets as zeros.
      </p>
      <p className="mx4-bridge">Next: what happens when one basket hogs the tokens?</p>
    </div>
  );
}
