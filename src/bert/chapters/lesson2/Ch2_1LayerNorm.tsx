import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, MarginNote } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughLine, roughRect, roughArrow } from "../../../lib/rough";
import { PRE_STD, POST_STD, Tick, Squiggle } from "./parts";
import "./lesson.css";

type Clamp = "before" | "after";
type Plate = "one" | "two";

const PLOT_X0 = 26;
const PLOT_X1 = 252;
const XS = Array.from({ length: 12 }, (_, i) => PLOT_X0 + ((PLOT_X1 - PLOT_X0) / 12) * (i + 0.5));
const yOf = (v: number) => 150 - (v / 6) * 140;

const PRESS_PATHS = [
  ...roughRect(16, 14, 34, 162, { seed: "b2-ln-press-col", stroke: "#23201c", strokeWidth: 2.4, roughness: 1.2 }),
  ...roughRect(16, 14, 192, 28, { seed: "b2-ln-press-top", stroke: "#23201c", strokeWidth: 2.4, roughness: 1.2 }),
  ...roughRect(16, 148, 198, 28, { seed: "b2-ln-press-base", stroke: "#23201c", strokeWidth: 2.4, roughness: 1.2 }),
  ...roughRect(104, 130, 108, 18, { seed: "b2-ln-press-platen", stroke: "#23201c", strokeWidth: 2, roughness: 1.2 }),
  ...roughRect(88, 102, 150, 20, { seed: "b2-ln-press-slip", stroke: "#6e675e", strokeWidth: 1.5, roughness: 1 }),
  ...roughRect(112, 84, 92, 16, { seed: "b2-ln-press-clamp", stroke: "#6e5a22", strokeWidth: 2, roughness: 1.1 }),
  ...roughRect(150, 42, 12, 42, { seed: "b2-ln-press-screw", stroke: "#6e675e", strokeWidth: 1.5, roughness: 1 }),
  ...Array.from({ length: 8 }, (_, i) =>
    roughLine(102 + i * 17, 107, 102 + i * 17, 117, {
      seed: `b2-ln-press-tick-${i}`,
      stroke: "#6e675e",
      strokeWidth: 1.4,
    })
  ).flat(),
];

const PRE_ARROW = roughArrow(228, 24, 68, 13, {
  seed: "b2-ln-pre-arrow",
  stroke: "#6e675e",
  strokeWidth: 1.6,
});

const BOOKPLATES = {
  one: roughRect(3, 3, 234, 66, { seed: "b2-ln-bookplate-1", stroke: "#23201c", strokeWidth: 1.8 }),
  two: roughRect(3, 3, 234, 66, { seed: "b2-ln-bookplate-2", stroke: "#23201c", strokeWidth: 1.8 }),
};

const LN_CODE = `import numpy as np

def layernorm(x, g, b, eps=1e-12):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

rng = np.random.default_rng(0)
x = rng.normal(0, 1, (2, 4, 8))         # (B, T, C)
W = rng.normal(0, 0.1, (8, 8))
g, b = np.ones(8), np.zeros(8)
y = layernorm(x + x @ W, g, b)          # post-LN: add, then normalise
print(y.shape)
print("row means", np.round(y.mean(-1), 3).tolist())
print("row stds ", np.round(y.std(-1), 3).tolist())`;

const LN_OUT = `(2, 4, 8)
row means [[0.0, -0.0, 0.0, -0.0], [0.0, 0.0, -0.0, -0.0]]
row stds  [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]`;

const PRE_MSG = "That's pre-LN (GPT-2 and Llama 3). BERT clamps after the add: LN(x + sublayer(x)).";
const CORRECT_MSG =
  "Yes — add first so the residual joins the stream, then LayerNorm clamps the sum. That is post-LN.";
const REVEAL_LINE = "y = LayerNorm(x + sublayer(x)). The sum is normalised: row mean 0, std 1.";

const CHART_POST_LABEL =
  "Chart of row std across 12 sublayer adds with post-LN: flat at 1.0 at every point.";
const CHART_PRE_LABEL =
  "Chart of row std across 12 sublayer adds without clamping after the add: climbs from 1.077 at point 1 to 5.625 at point 12.";

/** One 12-spine series inside the chart. */
function Series({
  values,
  on,
  mode,
}: {
  values: number[];
  on: boolean;
  mode: "post" | "pre";
}) {
  return (
    <g
      aria-hidden="true"
      className={`b2-ln-series b2-ln-series-${mode}${on ? " is-on" : ""}`}
    >
      {mode === "pre" && (
        <g className="b2-ln-pre-arrow">
          <Sketch paths={PRE_ARROW} />
        </g>
      )}
      {values.map((v, i) => {
        const y = yOf(v);
        return (
          <rect
            key={`spine-${i}`}
            x={XS[i] - 6}
            y={y}
            width={12}
            height={150 - y}
            rx={3.5}
            fill="#fffdf8"
            stroke="#6e675e"
            strokeWidth={1.1}
          />
        );
      })}
      <polyline
        points={values.map((v, i) => `${XS[i].toFixed(2)},${yOf(v).toFixed(2)}`).join(" ")}
        fill="none"
        stroke="#2f5d8c"
        strokeWidth={1.8}
        strokeLinejoin="round"
      />
      {values.map((v, i) => (
        <circle
          key={`dot-${i}`}
          cx={XS[i]}
          cy={yOf(v)}
          r={3.1}
          fill="#fbf7ee"
          stroke="#2f5d8c"
          strokeWidth={1.6}
        />
      ))}
      {mode === "post" &&
        values.map((v, i) => (
          <text
            key={`lbl-all-${i}`}
            x={XS[i]}
            y={yOf(v) - 6}
            textAnchor="middle"
            className="b2-ln-lbl b2-ln-lbl-all"
          >
            {v.toFixed(1)}
          </text>
        ))}
      {mode === "post" &&
        [0, 5, 11].map((i) => (
          <text
            key={`lbl-key-${i}`}
            x={XS[i]}
            y={yOf(values[i]) - 6}
            textAnchor="middle"
            className="b2-ln-lbl b2-ln-lbl-key"
          >
            {values[i].toFixed(1)}
          </text>
        ))}
      {mode === "post" && (
        <text
          x={XS[11]}
          y={yOf(values[11]) - 6}
          textAnchor="middle"
          className="b2-ln-lbl b2-ln-lbl-end"
        >
          1.0
        </text>
      )}
      {mode === "pre" &&
        [
          [0, "1.077"],
          [5, "2.999"],
          [11, "5.625"],
        ].map(([idx, label]) => {
          const i = Number(idx);
          return (
            <text
              key={`pre-key-${i}`}
              x={XS[i]}
              y={yOf(values[i]) - 6}
              textAnchor="middle"
              className="b2-ln-lbl b2-ln-lbl-prekey"
            >
              {label}
            </text>
          );
        })}
      {mode === "pre" && (
        <text
          x={XS[11]}
          y={yOf(values[11]) - 6}
          textAnchor="middle"
          className="b2-ln-lbl b2-ln-lbl-end"
        >
          5.63
        </text>
      )}
    </g>
  );
}

export default function Ch2_1LayerNorm() {
  const [clamp, setClamp] = useState<Clamp>("after");
  const [check, setCheck] = useState<"idle" | "miss" | "solved">("idle");
  const [missCount, setMissCount] = useState(0);
  const [liveMsg, setLiveMsg] = useState("");

  const isAfter = clamp === "after";

  const pickPlate = (plate: Plate) => {
    if (check === "solved") return;
    if (plate === "two") {
      setCheck("solved");
      setLiveMsg(CORRECT_MSG);
      return;
    }
    setCheck("miss");
    setMissCount((n) => n + 1);
    setLiveMsg(PRE_MSG);
  };

  const showMe = () => {
    setCheck("solved");
    setLiveMsg(CORRECT_MSG);
  };

  const pressedOne = check === "miss" && liveMsg === PRE_MSG;
  const pressedTwo = check === "solved";

  return (
    <div className="b2-ln" data-clamp={clamp}>
      <div className="b2-ln-scene">
        <div className="b2-ln-press-col">
          <div className="b2-ln-rail" role="group" aria-label="Clamp stop">
            <span className="b2-ln-rail-line" aria-hidden="true" />
            <span className="b2-ln-pretag" aria-hidden="true">
              pre-LN
            </span>
            <span className="b2-ln-bar" aria-hidden="true" />
            <button
              type="button"
              className="b2-ln-stop"
              aria-pressed={clamp === "before"}
              onClick={() => setClamp("before")}
            >
              Before add
            </button>
            <button
              type="button"
              className="b2-ln-stop"
              aria-pressed={clamp === "after"}
              onClick={() => setClamp("after")}
            >
              After add
            </button>
          </div>

          <div className="b2-ln-press-wrap">
            <svg
              viewBox="0 0 280 190"
              className="b2-ln-press-svg"
              aria-hidden="true"
              focusable="false"
            >
              <rect x="16" y="14" width="34" height="162" fill="#d9d2c3" />
              <rect x="16" y="14" width="192" height="28" fill="#d9d2c3" />
              <rect x="16" y="148" width="198" height="28" fill="#d9d2c3" />
              <rect x="104" y="130" width="108" height="18" fill="#b9b1a1" />
              <rect x="88" y="102" width="150" height="20" fill="#fffdf8" />
              <rect x="112" y="84" width="92" height="16" fill="#e6c368" />
              <rect x="150" y="42" width="12" height="42" fill="#cfc7b7" />
              <ellipse cx="156" cy="36" rx="24" ry="8" fill="none" stroke="#6e675e" strokeWidth="2" />
              <Sketch paths={PRESS_PATHS} />
            </svg>
            <span className="b2-ln-note-frame">
              <MarginNote tone="ink">add first, clamp second</MarginNote>
            </span>
          </div>

          <div className="b2-ln-formula">
            <svg viewBox="0 0 34 24" className="b2-ln-clamp-icon" aria-hidden="true" focusable="false">
              <rect x="9" y="4" width="16" height="6" rx="1" fill="#e6c368" stroke="#6e5a22" strokeWidth="1.4" />
              <path d="M17 3 V1 M9 7 H4 M25 7 H30" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" />
              <rect x="5" y="15" width="24" height="4" rx="1" fill="#d9d2c3" stroke="#23201c" strokeWidth="1.3" />
            </svg>
            <span className="b2-ln-formula-main">
              {isAfter ? "x + sub(x) → LayerNorm" : "LayerNorm(x) → + x"}
            </span>
            <span className="b2-ln-formula-tag">{isAfter ? "(post)" : "(pre)"}</span>
          </div>
          <p className="b2-ln-readout">{isAfter ? "mean 0.0 · std 1.0" : "std climbs to 5.625"}</p>

          <div className="b2-ln-cardwrap">
            <svg viewBox="0 0 40 22" className="b2-ln-card-arrow" aria-hidden="true" focusable="false">
              <Sketch
                paths={roughArrow(6, 18, 32, 5, {
                  seed: "b2-ln-card-arrow",
                  stroke: "#6e675e",
                  strokeWidth: 1.6,
                })}
              />
            </svg>
            <div className="b2-ln-card">
              embedding LN: right after the three-stamp sum, before layer 1
            </div>
          </div>
        </div>

        <div className="b2-ln-chart-col">
          <div className="b2-ln-chart-sheet">
            <svg
              viewBox="0 0 260 170"
              role="img"
              aria-label={isAfter ? CHART_POST_LABEL : CHART_PRE_LABEL}
              className="b2-ln-chart"
            >
              <g aria-hidden="true">
                <line x1="24" y1="10" x2="24" y2="150" stroke="#6e675e" strokeWidth="1.2" />
                <line x1="24" y1="150" x2="254" y2="150" stroke="#6e675e" strokeWidth="1.2" />
                {[0, 1, 2, 3, 4, 5, 6].map((t) => (
                  <g key={t}>
                    <line
                      x1="20"
                      y1={yOf(t)}
                      x2="24"
                      y2={yOf(t)}
                      stroke="#6e675e"
                      strokeWidth="1"
                    />
                    <text x="16" y={yOf(t) + 2.5} textAnchor="end" className="b2-ln-axis-text">
                      {t}
                    </text>
                  </g>
                ))}
                <text
                  x="8"
                  y="80"
                  textAnchor="middle"
                  transform="rotate(-90 8 80)"
                  className="b2-ln-axis-text"
                >
                  row std
                </text>
                <text x="139" y="166" textAnchor="middle" className="b2-ln-axis-text">
                  sub-layer add (1–12)
                </text>
                {XS.map((x, i) => (
                  <line
                    key={`xtick-${i}`}
                    x1={x}
                    y1="150"
                    x2={x}
                    y2="153"
                    stroke="#6e675e"
                    strokeWidth="0.9"
                  />
                ))}
              </g>
              <Series values={POST_STD} on={isAfter} mode="post" />
              <Series values={PRE_STD} on={!isAfter} mode="pre" />
            </svg>
          </div>
          <span className="b2-ln-eps">
            <MarginNote tone="pencil">ε = 1e-12 in real BERT</MarginNote>
          </span>
        </div>
      </div>

      <section className="b2-check b2-ln-check" aria-label="Check yourself: which bookplate matches BERT?">
        <p className="b2-check-prompt">Tap the bookplate that matches BERT.</p>
        <div className="b2-ln-bookplates">
          <button
            type="button"
            className={`b2-ln-bp b2-ln-bp-one${pressedOne ? " is-pressed" : ""}`}
            aria-pressed={pressedOne}
            aria-describedby="b2-ln-status"
            onClick={() => pickPlate("one")}
          >
            <svg
              className="b2-ln-bp-frame"
              viewBox="0 0 240 72"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <Sketch paths={BOOKPLATES.one} />
              <rect x="10" y="10" width="220" height="52" fill="none" stroke="#6e675e" strokeWidth="0.9" />
            </svg>
            <svg className="b2-ln-bp-punch" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
              <circle cx="8" cy="8" r="5.4" fill="#ece3d0" stroke="#23201c" strokeWidth="1.4" />
            </svg>
            <span className="b2-ln-bp-text">Normalise, then add</span>
            {pressedOne && <Squiggle className="b2-ln-bp-squig" />}
          </button>
          <button
            type="button"
            className={`b2-ln-bp b2-ln-bp-two${pressedTwo ? " is-pressed" : ""}`}
            aria-pressed={pressedTwo}
            aria-describedby="b2-ln-status"
            onClick={() => pickPlate("two")}
          >
            <svg
              className="b2-ln-bp-frame"
              viewBox="0 0 240 72"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <Sketch paths={BOOKPLATES.two} />
              <rect x="10" y="10" width="220" height="52" fill="none" stroke="#6e675e" strokeWidth="0.9" />
            </svg>
            <svg className="b2-ln-bp-punch" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
              <rect x="3" y="3" width="10" height="10" fill="#ece3d0" stroke="#23201c" strokeWidth="1.4" />
            </svg>
            <span className="b2-ln-bp-text">Add, then normalise</span>
            {check === "solved" && (
              <span className="b2-stamped">
                <Tick />
                stamped
              </span>
            )}
          </button>
        </div>
        <div id="b2-ln-status" className="b2-check-status" role="status" aria-live="polite">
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
          Adding a sublayer keeps piling numbers onto the same row. Left alone, the row's spread grows from
          sublayer to sublayer. LayerNorm clamps each row back to mean 0 and std 1. BERT clamps after the add,
          not before it.
        </p>
      </div>

      <section className="b2-code" aria-label="Python: post-LayerNorm">
        <CodeBlock label="layernorm.py" code={LN_CODE} output={LN_OUT} highlightLines={[3, 12]} />
        <ul className="b2-points">
          <li>
            <Py>x + x @ W</Py> inside <Py>layernorm(...)</Py> — add then normalise (post-LN);{" "}
            <Py>eps=1e-12</Py> — real BERT's ε (the Tiny lab uses 1e-5; the difference is invisible here).
          </li>
          <li>
            <Py>x.mean(-1)</Py> and <Py>x.var(-1)</Py> operate over the last axis, with biased variance
            (divide by 8), and <Py>g</Py>, <Py>b</Py> scale/shift each dimension after normalising.
          </li>
        </ul>
      </section>
    </div>
  );
}
