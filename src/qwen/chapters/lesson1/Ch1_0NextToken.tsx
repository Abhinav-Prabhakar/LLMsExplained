import { useState, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { Live, Mono, RoughG, TapeNote, Tick, useSay } from "./parts";
import "./lesson.css";

const PY_NEXT = `import numpy as np

x = np.array([[1.0, 0.5], [2.0, -1.0]])          # two tokens, two numbers each
Wq = np.array([[0.5, -0.5], [0.25, 1.0]])       # a toy query projection
bq = np.array([0.1, -0.2])                      # one learned bias, 2 numbers
q = x @ Wq + bq                                 # bias adds to every token
print("x @ Wq:", np.round(x @ Wq, 3).tolist())
print("plus bias:", np.round(q, 3).tolist())
print("shift is same:", np.round(q - x @ Wq, 3).tolist())`;

const OUT_NEXT = `x @ Wq: [[0.625, 0.0], [0.75, -2.0]]
plus bias: [[0.725, -0.2], [0.85, -2.2]]
shift is same: [[0.1, -0.2], [0.1, -0.2]]`;

const X = [
  [1.0, 0.5],
  [2.0, -1.0],
] as const;
const WQ = [
  [0.5, -0.5],
  [0.25, 1.0],
] as const;
const BQ = [0.1, -0.2] as const;
const X_LABELS = ["[1.0, 0.5]", "[2.0, −1.0]"] as const;
const LID_VECTORS = ["[0.625, 0.000]", "[0.725, −0.200]", "[0.850, −2.200]"] as const;

function matmul2(row: readonly number[], m: readonly (readonly number[])[]): [number, number] {
  return [row[0] * m[0][0] + row[1] * m[1][0], row[0] * m[0][1] + row[1] * m[1][1]];
}

const RAW = X.map((r) => matmul2(r, WQ));
const BIASED = RAW.map((r) => [r[0] + BQ[0], r[1] + BQ[1]] as [number, number]);

function fmtVec(v: readonly number[]): string {
  return `[${v
    .map((n) => (Math.abs(n) < 0.0005 ? 0 : n).toFixed(3).replace("-", "−"))
    .join(", ")}]`;
}

const NUDGE: Record<number, { plain: string; node: ReactNode }> = {
  0: {
    plain:
      "That is row 0 before the bias: [1.0, 0.5] @ Wq = [0.625, 0.000]. Add the hung weight [0.100, −0.200].",
    node: (
      <>
        That is row 0 before the bias: <Mono>[1.0, 0.5] @ Wq = [0.625, 0.000]</Mono>. Add the hung weight{" "}
        <Mono>[0.100, −0.200]</Mono>.
      </>
    ),
  },
  2: {
    plain:
      "That is row 1 with bq: [0.750, −2.000] + [0.100, −0.200]. Row 0 gets the same shift.",
    node: (
      <>
        That is row 1 with <Mono>bq</Mono>: <Mono>[0.750, −2.000] + [0.100, −0.200]</Mono>. Row 0 gets the same
        shift.
      </>
    ),
  },
};

const REVEAL_PLAIN =
  "Row 0: [1.0, 0.5] @ Wq = [0.625, 0.000], plus bq = [0.100, −0.200], gives [0.725, −0.200].";

const REVEAL_NODE = (
  <>
    Row 0: <Mono>[1.0, 0.5] @ Wq = [0.625, 0.000]</Mono>, plus <Mono>bq = [0.100, −0.200]</Mono>, gives{" "}
    <Mono>[0.725, −0.200]</Mono>.
  </>
);

/* Seeded rough art */
const LANTERN_BRACKET = roughLine(4, 26, 74, 12, {
  seed: "qw1-10-lantern",
  stroke: "#6b5326",
  strokeWidth: 3.4,
  roughness: 1.7,
});
const LANTERN_HOOK = roughLine(74, 12, 76, 28, {
  seed: "qw1-10-lantern-hook",
  stroke: "#6e675e",
  strokeWidth: 1.6,
  roughness: 1.2,
});
const LANTERN_BODY = roughEllipse(52, 72, 64, 66, {
  seed: "qw1-10-lantern-body",
  stroke: "#23201c",
  strokeWidth: 1.9,
  roughness: 1.35,
  fill: "transparent",
});
const LANTERN_RIB_1 = roughEllipse(52, 72, 30, 66, {
  seed: "qw1-10-lantern-rib1",
  stroke: "#8a733f",
  strokeWidth: 1.2,
  roughness: 1.2,
});
const LANTERN_RIB_2 = roughLine(52, 40, 52, 105, {
  seed: "qw1-10-lantern-rib2",
  stroke: "#8a733f",
  strokeWidth: 1.1,
  roughness: 1.3,
});
const WHEEL_OUTER = roughEllipse(32, 32, 54, 54, {
  seed: "qw1-10-cart-wheel",
  stroke: "#23201c",
  strokeWidth: 2.2,
  roughness: 1.3,
});
const WHEEL_INNER = roughEllipse(32, 32, 16, 16, {
  seed: "qw1-10-cart-hub",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.2,
  fill: "#c9a24b",
});
const WHEEL_SPOKES = [0, 1, 2, 3, 4, 5].flatMap((i) => {
  const a = (Math.PI * i) / 6;
  return roughLine(32 - 25 * Math.cos(a), 32 - 25 * Math.sin(a), 32 + 25 * Math.cos(a), 32 + 25 * Math.sin(a), {
    seed: `qw1-10-spoke-${i}`,
    stroke: "#23201c",
    strokeWidth: 1.1,
    roughness: 1.2,
  });
});

function LanternArt() {
  return (
    <svg className="qw1-10-lantern-svg" viewBox="0 0 110 132" aria-hidden="true" focusable="false">
      <RoughG paths={LANTERN_BRACKET} />
      <RoughG paths={LANTERN_HOOK} />
      <line x1="76" y1="28" x2="52" y2="40" stroke="#23201c" strokeWidth="1.4" />
      <ellipse cx="52" cy="72" rx="30" ry="33" fill="#f8dd8a" opacity="0.85" />
      <RoughG paths={LANTERN_BODY} />
      <RoughG paths={LANTERN_RIB_1} />
      <RoughG paths={LANTERN_RIB_2} />
      <rect x="41" y="35" width="22" height="8" rx="2" fill="#3a2e22" />
      <rect x="44" y="103" width="16" height="6" rx="2" fill="#3a2e22" />
      <path
        d="M52 84 C 45 76, 53 68, 48 59 C 59 64, 60 77, 52 84 Z"
        fill="#e8912e"
        stroke="#23201c"
        strokeWidth="1.3"
        strokeLinejoin="round"
      />
      <circle cx="52" cy="72" r="55" fill="#f6d64a" opacity="0.1" />
    </svg>
  );
}

function WeightHungArt() {
  return (
    <svg viewBox="0 0 64 64" aria-hidden="true" focusable="false">
      <circle cx="32" cy="12" r="8" fill="none" stroke="#8a6a2a" strokeWidth="3" />
      <path
        d="M32 20 L32 24 M 18 46 C 19 36, 24 27, 32 23 C 40 27, 45 36, 46 46 L 50 49 L 14 49 Z"
        fill="#c9a24b"
        stroke="#23201c"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <path d="M23 40 L 23 46 M 41 40 L 41 46" stroke="#8a6a2a" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}

function WeightOffArt() {
  return (
    <svg viewBox="0 0 64 64" aria-hidden="true" focusable="false">
      <ellipse cx="39" cy="26" rx="17" ry="17" fill="none" stroke="#6e675e" strokeWidth="1.5" strokeDasharray="4 4" />
      <path d="M9 14 L 9 34 C 9 39, 14 40, 17 38" fill="none" stroke="#23201c" strokeWidth="2.2" strokeLinecap="round" />
      <path
        d="M8 52 C 9 46, 13 42, 19 42 C 25 42, 29 46, 30 52 L 33 54 L 5 54 Z"
        fill="#c9a24b"
        stroke="#23201c"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path d="M44 12 C 50 16, 53 22, 53 30 M 47 26 L 53 32 L 58 25" fill="none" stroke="#6e675e" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function Wheel() {
  return (
    <svg viewBox="0 0 64 64" aria-hidden="true" focusable="false">
      <RoughG paths={WHEEL_OUTER} />
      <RoughG paths={WHEEL_SPOKES} />
      <RoughG paths={WHEEL_INNER} />
    </svg>
  );
}

const THREAD_A = "M 16 34 C 20 45, 22 50, 27 55";
const THREAD_B = "M 16 34 C 20 55, 22 72, 27 82";

export default function Ch1_0NextToken() {
  const [biasOn, setBiasOn] = useState(true);
  const [selected, setSelected] = useState<0 | 1>(0);
  const [opened, setOpened] = useState<Set<number>>(() => new Set());
  const [solved, setSolved] = useState(false);
  const [msg, say] = useSay();

  const raw = RAW[selected];
  const q = biasOn ? BIASED[selected] : RAW[selected];

  const toggleWeight = () => {
    const next = !biasOn;
    setBiasOn(next);
    if (next) {
      say(
        `Weight on. Row ${selected}: x @ Wq = ${fmtVec(raw)}, bias = ${fmtVec(BQ)}, q = ${fmtVec(BIASED[selected])}.`
      );
    } else {
      say(`Weight off. Row ${selected}: x @ Wq = ${fmtVec(raw)}, bias off, q = ${fmtVec(raw)}.`);
    }
  };

  const pickRow = (i: 0 | 1) => {
    setSelected(i);
    const r = RAW[i];
    const qi = biasOn ? BIASED[i] : RAW[i];
    say(
      `Row ${i}. x @ Wq = ${fmtVec(r)}, bias = ${biasOn ? fmtVec(BQ) : "off"}, q = ${fmtVec(qi)}.`
    );
  };

  const tapLid = (i: number) => {
    const opening = !opened.has(i);
    setOpened((prev) => {
      const next = new Set(prev);
      if (opening) next.add(i);
      else next.delete(i);
      return next;
    });
    if (!opening) return;
    if (i === 1) {
      setSolved(true);
      say(`Mint tick. ${REVEAL_PLAIN}`);
    } else if (solved) {
      say(`Mint tick. ${REVEAL_PLAIN}`);
    } else {
      say(NUDGE[i].plain);
    }
  };

  const resetCart = () => {
    setBiasOn(true);
    setSelected(0);
    setOpened(new Set());
    say("Cart reset: weight hung, row 0 selected, lids closed.");
  };

  const atDefault = biasOn && selected === 0 && opened.size === 0;

  return (
    <div className="qw1-ch qw1-10">
      <p className="qw1-handline">Hang the bias weight; every row shifts.</p>

      <div className="qw1-10-scene">
        <div className="qw1-10-lantern" aria-hidden="true">
          <LanternArt />
        </div>

        <div className="qw1-10-rig">
          <button
            type="button"
            className={`qw1-10-weight${biasOn ? " qw1-is-on" : ""}`}
            aria-pressed={biasOn}
            aria-label={`bq, ${biasOn ? "hung" : "off hook"}`}
            onClick={toggleWeight}
          >
            <span className="qw1-10-weight-art">{biasOn ? <WeightHungArt /> : <WeightOffArt />}</span>
            <span className="qw1-10-weight-text">
              <span className="qw1-10-weight-name">bq</span>
              <span className="qw1-10-weight-tag">{biasOn ? "hung" : "off hook"}</span>
            </span>
          </button>

          <div className="qw1-10-rows">
            {X.map((_, i) => {
              const qi = biasOn ? BIASED[i] : RAW[i];
              const sel = selected === i;
              return (
                <button
                  key={i}
                  type="button"
                  className={`qw1-10-row${sel ? " qw1-is-sel" : ""}`}
                  aria-pressed={sel}
                  onClick={() => pickRow(i as 0 | 1)}
                >
                  <span className="qw1-10-rowhead">
                    <span className="qw1-10-rowtag">row {i}</span>
                    <span className="qw1-10-rowx">x = {X_LABELS[i]}</span>
                  </span>
                  <span className="qw1-10-rowq">q = {fmtVec(qi)}</span>
                </button>
              );
            })}
          </div>

          {biasOn && (
            <svg
              className="qw1-10-threads"
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <path d={THREAD_A} fill="none" stroke="#2f5d8c" strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
              <path d={THREAD_B} fill="none" stroke="#2f5d8c" strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
              <path d="M 25.4 53 L 28.6 57 M 25.4 80 L 28.6 84" fill="none" stroke="#2f5d8c" strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
            </svg>
          )}

          <span className="qw1-10-handlabel" aria-hidden="true">
            <svg viewBox="0 0 34 16" focusable="false">
              <path d="M2 8 C 10 4, 20 9, 31 7 M 25 2 L 32 7 L 25 12" fill="none" stroke="#2f5d8c" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <MarginNote tone="pencil">one bias, same shift</MarginNote>
          </span>

          <div className="qw1-10-wq">
            <span className="qw1-10-wq-tape" aria-hidden="true" />
            <span>Wq = [[0.5, −0.5], [0.25, 1.0]]</span>
          </div>
        </div>

        <div className="qw1-10-bed" aria-hidden="true">
          <span className="qw1-10-plank" />
          <span className="qw1-10-wheel qw1-10-wheel-l">
            <Wheel />
          </span>
          <span className="qw1-10-wheel qw1-10-wheel-r">
            <Wheel />
          </span>
          <span className="qw1-10-handles" />
          <span className="qw1-10-toytape">toy projection</span>
        </div>

        <div className="qw1-10-plaque">
          <span className="qw1-10-plaque-formula">q = x @ Wq + bq</span>
          <span className="qw1-10-plaque-lines">
            <span className="qw1-10-pline">
              <span className="qw1-10-plabel">x @ Wq</span> = <span className="qw1-10-pval">{fmtVec(raw)}</span>
            </span>
            <span className="qw1-10-pline">
              <span className="qw1-10-plabel">bias</span> ={" "}
              <span className="qw1-10-pval">{biasOn ? fmtVec(BQ) : "off"}</span>
            </span>
            <span className="qw1-10-pline qw1-10-pline-q">
              <span className="qw1-10-plabel">q</span> = <span className="qw1-10-pval">{fmtVec(q)}</span>
            </span>
          </span>
          <svg className="qw1-10-brace" viewBox="0 0 140 10" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <path d="M 2 4 C 2 8, 8 8, 16 8 L 124 8 C 132 8, 138 8, 138 4" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
          </svg>
        </div>
        <p className="qw1-10-pencil-line">
          {biasOn
            ? "shift [0.100, −0.200] · same on both rows"
            : "no shift · weight on the hook"}
        </p>
        <p className="qw1-10-tapnote" aria-hidden="true">
          tap a row to read it
        </p>

        <div className="qw1-10-check">
          <p className="qw1-10-prompt">
            With x <Mono>[[1.0, 0.5], [2.0, −1.0]]</Mono>, Wq <Mono>[[0.5, −0.5], [0.25, 1.0]]</Mono> and bq{" "}
            <Mono>[0.1, −0.2]</Mono>, lift the lid showing row 0&rsquo;s biased query.
          </p>

          <div className="qw1-10-crates">
            {LID_VECTORS.map((vec, i) => {
              const open = opened.has(i);
              return (
                <button
                  key={i}
                  type="button"
                  className={`qw1-10-crate${open ? " qw1-is-open" : ""}${i === 1 && solved ? " qw1-is-solved" : ""}`}
                  aria-expanded={open}
                  onClick={() => tapLid(i)}
                >
                  <span className="qw1-10-lid">
                    <span className="qw1-10-knob" aria-hidden="true" />
                    <span className="qw1-10-vec">{vec}</span>
                    {i === 1 && solved && <Tick className="qw1-10-crate-tick" />}
                  </span>
                  {open && (
                    <span className="qw1-10-slip">
                      {i === 1 ? (
                        <>
                          <Tick className="qw1-10-slip-tick" />
                          <span>{REVEAL_NODE}</span>
                        </>
                      ) : (
                        <span>{NUDGE[i].node}</span>
                      )}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          <div className="qw1-10-resetrow">
            <button type="button" className="qw1-btn" onClick={resetCart} disabled={atDefault}>
              Reset cart
            </button>
          </div>
        </div>
      </div>

      <Live id="qw1-10-status" msg={msg} />

      <div className="qw1-prose">
        <p className="qw1-para">
          A model reads a prompt and bids on the next token. Qwen 2.5 runs a dense decoder stack at the night
          market; every stall serves that bid.
        </p>
        <p className="qw1-para">
          This cart shows one trick: a learned bias vector added to a projection. Two token rows ride{" "}
          <Py>x @ Wq</Py>. Hang the brass <Py>bq</Py> weight and both rows shift by <Py>[0.1, −0.2]</Py>.
        </p>
      </div>

      <TapeNote>Toy projection: fixed numbers, not a trained run.</TapeNote>

      <div className="qw1-code-wrap">
        <CodeBlock label="1.0_bias.py" code={PY_NEXT} output={OUT_NEXT} highlightLines={[6]} />
      </div>

      <p className="qw1-bridge">Before a row reaches any cart, text must be cut into tokens.</p>
    </div>
  );
}
