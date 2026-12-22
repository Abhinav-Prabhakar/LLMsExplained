import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, MarginNote } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { softmax } from "../../data";
import { Sketch } from "../../../components/Doodle";
import { roughRect, roughEllipse } from "../../../lib/rough";
import { Tick, Squiggle } from "./parts";
import "./lesson.css";

type RowKey = "A" | "B";

const SCORES = [1.2, 1.6, 2.4, 1.5, 1.0, 0.9, 0.8, 0.7];
const RAW = softmax(SCORES);

const ROWS: Record<RowKey, { label: string; tokens: string[]; pads: number[] }> = {
  A: {
    label: "Row A · 5 real + 3 pad",
    tokens: ["[CLS]", "the", "cat", "sat", "[SEP]", "[PAD]", "[PAD]", "[PAD]"],
    pads: [5, 6, 7],
  },
  B: {
    label: "Row B · 4 real + 4 pad",
    tokens: ["[CLS]", "it", "slept", "[SEP]", "[PAD]", "[PAD]", "[PAD]", "[PAD]"],
    pads: [4, 5, 6, 7],
  },
};

const DEFAULT_BITS: Record<RowKey, number[]> = {
  A: [1, 1, 1, 1, 1, 0, 0, 0],
  B: [1, 1, 1, 1, 0, 0, 0, 0],
};

const OPTIONS = [
  "[1, 1, 1, 1, 0, 0]",
  "[1, 1, 0, 0, 0, 0]",
  "[0, 0, 1, 1, 1, 1]",
  "[1, 1, 1, 1, 1, 1]",
] as const;

const ANSWER = "[1, 1, 1, 1, 0, 0]";
const NUDGES: Record<string, string> = {
  "[1, 1, 0, 0, 0, 0]": "That's 2 real + 4 pads. We need 4 real + 2 pads.",
  "[0, 0, 1, 1, 1, 1]": "You put the pads at the front; padding sits at the end on the right.",
  "[1, 1, 1, 1, 1, 1]": "All ones says every slot is a real token. Two of these slots are pads.",
};
const CORRECT_MSG = "Yes — one for each real token, zero for each pad: [1, 1, 1, 1, 0, 0].";
const REVEAL_LINE =
  "Mask [1, 1, 1, 1, 0, 0]. Inside attention, a 0 becomes -1e9 added to that key's score, so pad weights come out 0.000.";

const WINDOW_PATHS = roughRect(3, 3, 294, 202, {
  seed: "b2-pad-window",
  stroke: "#23201c",
  strokeWidth: 2.2,
  roughness: 1.2,
});

const BITSTRIP_OUTLINE = roughRect(2, 2, 296, 84, {
  seed: "b2-pad-bitstrip",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.1,
});

const RING_PATHS = roughEllipse(75, 17, 142, 27, {
  seed: "b2-pad-ring",
  stroke: "#2f5d8c",
  strokeWidth: 1.6,
  roughness: 1.1,
});

const PAD_CODE = `import numpy as np

scores = np.array([[1.2, 1.6, 2.4, 1.5, 1.0, 0.9, 0.8, 0.7]])   # (1, 8): 5 real + 3 pads
mask   = np.array([1, 1, 1, 1, 1, 0, 0, 0])                      # 1 real, 0 pad

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

raw   = softmax(scores)
clean = softmax(scores + (1 - mask) * -1e9)
print("raw   ", np.round(raw[0], 3))
print("masked", np.round(clean[0], 3))
print("pad weight max", round(float(clean[0, 5:].max()), 3), "| row sum", round(float(clean.sum()), 3))`;

const PAD_OUT = `raw    [0.1   0.149 0.332 0.135 0.082 0.074 0.067 0.061]
masked [0.125 0.187 0.416 0.169 0.103 0.    0.    0.   ]
pad weight max 0.0 | row sum 1.0`;

function fmt3(v: number): string {
  return Math.abs(v) < 0.0005 ? "0.000" : v.toFixed(3);
}

function optionBits(opt: string): number[] {
  return opt
    .replace(/[^01]/g, "")
    .split("")
    .map(Number);
}

export default function Ch2_3Padding() {
  const [row, setRow] = useState<RowKey>("A");
  const [bits, setBits] = useState<Record<RowKey, number[]>>({
    A: [...DEFAULT_BITS.A],
    B: [...DEFAULT_BITS.B],
  });
  const [applied, setApplied] = useState(true);
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missCount, setMissCount] = useState(0);
  const [liveMsg, setLiveMsg] = useState("");

  const activeBits = bits[row];
  const weights = applied
    ? softmax(SCORES.map((s, i) => s + (1 - activeBits[i]) * -1e9))
    : RAW;
  const maxW = Math.max(...weights, 1e-9);
  const padMax = fmt3(Math.max(...ROWS[row].pads.map((i) => weights[i])));
  const rowSum = fmt3(weights.reduce((a, b) => a + b, 0));

  const toggleBit = (i: number) => {
    setBits((prev) => ({
      ...prev,
      [row]: prev[row].map((b, j) => (j === i ? (b === 1 ? 0 : 1) : b)),
    }));
  };

  const pickOption = (opt: string) => {
    if (check === "solved") return;
    if (opt === ANSWER) {
      setCheck("solved");
      setLiveMsg(CORRECT_MSG);
      return;
    }
    setCheck("miss");
    setMissCount((n) => n + 1);
    setLiveMsg(NUDGES[opt]);
  };

  const showMe = () => {
    setCheck("solved");
    setLiveMsg(CORRECT_MSG);
  };

  const weightsLabel = `${applied ? "masked softmax" : "raw softmax"} weights for ${ROWS[row].label}: ${weights
    .map((w) => fmt3(w))
    .join(", ")}`;

  return (
    <div className="b2-pad">
      <div className="b2-pad-top">
        <div className="b2-pad-left">
          <div className="b2-pad-rowtabs" role="group" aria-label="Pick a batch row">
            {(["A", "B"] as const).map((key) => (
              <button
                key={key}
                type="button"
                className={`b2-pad-rowtab${row === key ? " is-active" : ""}`}
                aria-pressed={row === key}
                onClick={() => setRow(key)}
              >
                {ROWS[key].label}
              </button>
            ))}
          </div>

          <div className="b2-pad-window">
            <svg
              className="b2-pad-window-frame"
              viewBox="0 0 300 208"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <Sketch paths={WINDOW_PATHS} />
            </svg>
            {(["A", "B"] as const).map((key) => (
              <div
                key={key}
                className={`b2-pad-strip${row === key ? " is-active" : ""}`}
                role="group"
                aria-label={ROWS[key].label}
              >
                <span className="b2-pad-strip-tag">Row {key}</span>
                <div className="b2-pad-slots">
                  {ROWS[key].tokens.map((tok, i) => {
                    const bit = bits[key][i];
                    return (
                      <div key={i} className="b2-pad-slot" data-down={bit === 0}>
                        <span className="b2-pad-slotnum">{i}</span>
                        <span className="b2-pad-token">{tok}</span>
                        <span className="b2-pad-tag">{bit}</span>
                        <span className="b2-pad-blind" aria-hidden="true">
                          <span className="b2-pad-tube" />
                          <span className="b2-pad-cloth" />
                          <span className="b2-pad-bar" />
                          <span className="b2-pad-cord" />
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          <div className="b2-pad-bitstrip">
            <svg
              className="b2-pad-bit-outline"
              viewBox="0 0 300 88"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <Sketch paths={BITSTRIP_OUTLINE} />
            </svg>
            <span className="b2-pad-bitlabel">mask</span>
            <div className="b2-pad-bits" role="group" aria-label={`Mask bits for ${ROWS[row].label}`}>
              {activeBits.map((bit, i) => {
                const isPad = ROWS[row].tokens[i] === "[PAD]";
                return (
                  <button
                    key={i}
                    type="button"
                    className={`b2-pad-bit${bit === 1 ? " is-on" : ""}`}
                    aria-pressed={bit === 1}
                    aria-label={`mask bit for slot ${i}: ${isPad ? "pad" : "real token"}, currently ${bit}`}
                    onClick={() => toggleBit(i)}
                  >
                    <span className="b2-pad-bit-slot">{i}</span>
                    <span className="b2-pad-bit-token">{ROWS[row].tokens[i]}</span>
                    <span className="b2-pad-bit-val">
                      <svg viewBox="0 0 14 14" className="b2-pad-bitdot" aria-hidden="true" focusable="false">
                        {bit === 1 ? (
                          <circle cx="7" cy="7" r="4.6" fill="#23201c" />
                        ) : (
                          <circle cx="7" cy="7" r="4" fill="none" stroke="#23201c" strokeWidth="1.6" />
                        )}
                      </svg>
                      {bit}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="b2-pad-zeronote">
            <svg viewBox="0 0 48 26" className="b2-pad-zeronote-arrow" aria-hidden="true" focusable="false">
              <path
                d="M42 4 C 30 4, 18 8, 8 20"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
              <path
                d="M15 19.5 8 20 9.5 12.5"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <MarginNote tone="pencil">0 turns into −1e9 in the score</MarginNote>
          </div>

          <div className="b2-pad-toggle">
            <span className="b2-pad-toggle-label">Mask applied</span>
            <Toggle
              id="b2-pad-applied"
              label="Mask applied"
              checked={applied}
              onChange={setApplied}
              offText="off"
              onText="on"
            />
          </div>
        </div>

        <div className="b2-pad-right">
          <h2 className="b2-pad-whead">{applied ? "masked softmax" : "raw softmax"}</h2>
          <div className="b2-pad-weights-wrap">
            <div className="b2-pad-weights" role="group" aria-label={weightsLabel}>
              {weights.map((w, i) => {
                const hidden = applied && activeBits[i] === 0;
                const pct = maxW > 0 ? (w / maxW) * 100 : 0;
                return (
                  <div key={i} className={`b2-pad-wrow${hidden ? " is-hidden" : ""}`}>
                    <div className="b2-pad-wmeta">
                      <span className="b2-pad-wlabel">
                        {i} {ROWS[row].tokens[i]}
                      </span>
                      {hidden && <span className="b2-pad-hidtag">hidden key</span>}
                      <span className="b2-pad-wval">{fmt3(w)}</span>
                    </div>
                    <div className="b2-pad-wtrack" aria-hidden="true">
                      <span
                        className={`b2-pad-wbar${hidden ? " is-hidden" : ""}`}
                        style={{ width: `${pct.toFixed(2)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            <svg
              className="b2-pad-brace"
              viewBox="0 0 12 100"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <path
                d="M2 2 C 8 2, 5 16, 5 50 C 5 84, 8 98, 2 98"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
            </svg>
            <span className="b2-pad-bracenote">
              <MarginNote tone="pencil">row sum 1.000</MarginNote>
            </span>
          </div>

          <div className="b2-pad-readouts">
            <span className="b2-pad-padmax">
              pad weight max {padMax}
              <svg
                className="b2-pad-ring"
                viewBox="0 0 150 34"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <Sketch paths={RING_PATHS} />
              </svg>
            </span>
            <span className="b2-pad-dot" aria-hidden="true">
              {" · "}
            </span>
            <span className="b2-pad-rowsum">row sum {rowSum}</span>
          </div>
        </div>
      </div>

      <section className="b2-check b2-pad-check" aria-label="Check yourself: write the mask">
        <p className="b2-check-prompt">Write the mask for 4 real tokens followed by 2 pads.</p>
        <div className="b2-pad-chips">
          {OPTIONS.map((opt) => {
            const pressed =
              check === "solved"
                ? opt === ANSWER
                : check === "miss" && liveMsg === NUDGES[opt];
            return (
              <button
                key={opt}
                type="button"
                className={`b2-pad-chip${pressed ? " is-pressed" : ""}`}
                aria-pressed={pressed}
                aria-describedby="b2-pad-status"
                onClick={() => pickOption(opt)}
              >
                <span className="b2-pad-chipdots" aria-hidden="true">
                  {optionBits(opt).map((b, i) => (
                    <svg key={i} viewBox="0 0 12 12" className="b2-pad-chipdot" focusable="false">
                      {b === 1 ? (
                        <circle cx="6" cy="6" r="4.2" fill="#23201c" />
                      ) : (
                        <circle cx="6" cy="6" r="3.6" fill="none" stroke="#23201c" strokeWidth="1.5" />
                      )}
                    </svg>
                  ))}
                </span>
                <span className="b2-pad-chiptext">{opt}</span>
                {check === "miss" && pressed && <Squiggle className="b2-pad-chip-squig" />}
                {check === "solved" && opt === ANSWER && (
                  <span className="b2-stamped">
                    <Tick />
                    stamped
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <div id="b2-pad-status" className="b2-check-status" role="status" aria-live="polite">
          {liveMsg && (
            <p className={`b2-feedback ${check === "solved" ? "b2-feedback-good" : "b2-feedback-nudge"}`}>
              {liveMsg}
            </p>
          )}
          {check === "solved" && <p className="b2-reveal-line">{REVEAL_LINE}</p>}
        </div>
        {missCount > 0 && check !== "solved" && (
          <button type="button" className="b2-linkbtn" onClick={showMe}>
            Show me
          </button>
        )}
      </section>

      <div className="b2-prose">
        <p>
          A batch is a rectangle, so shorter sentences get [PAD] slots until every row is the same length. But
          a pad is not a word. Before softmax, BERT adds a huge negative number to every pad key, which pushes
          its weight to 0.000 and lets the real weights renormalise.
        </p>
      </div>

      <section className="b2-code" aria-label="Python: additive padding mask">
        <CodeBlock label="padding.py" code={PAD_CODE} output={PAD_OUT} highlightLines={[4, 11]} />
        <ul className="b2-points">
          <li>
            <Py>(1 - mask) * -1e9</Py> — zeros for real keys, a huge negative added to pad keys before softmax.
          </li>
          <li>
            <Py>clean.sum()</Py> — the real weights renormalise to 1. For a batch, <Py>mask (B, T)</Py> broadcasts
            as <Py>scores + (1 - mask)[:, None, None, :] * -1e9</Py> before the softmax over the last axis (batch
            code appears in 3.3/4.1). This snippet is the single-row 2-D version.
          </li>
        </ul>
      </section>
    </div>
  );
}
