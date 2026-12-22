import { useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { QWEN25_7B, fmt } from "../../data";
import {
  BQ,
  CHECK_31,
  MintTick,
  NUDGES_31,
  Q1_ROWS,
  REVEAL_31,
  RoughPaths,
  SCALE_INFO,
  X_ROWS,
  type CheckOption31,
  type ScaleId,
} from "./parts";
import "./lesson.css";

const S31_CODE = `import numpy as np

x = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]])   # 3 tokens, 2 numbers
bq = np.array([0.4, -0.1])                             # Q's learned bias
q0 = x @ np.eye(2)                                     # no bias: just x
q1 = q0 + bq                                           # bias on every row
print("q0:", q0.tolist()); print("q1:", q1.tolist())
print("row shift equal:", np.allclose(q1 - q0, bq))
print("7B bias numbers per layer:", 3584 + 512 + 512)`;

const S31_OUTPUT = `q0: [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]]
q1: [[1.4, 1.9], [3.4, -1.1], [0.9, 0.4]]
row shift equal: True
7B bias numbers per layer: 4608`;

function ScaleArt({ id, on }: { id: "Q" | "K" | "V"; on: boolean }) {
  const seed = id === "Q" ? "qw3-31-scale-q" : id === "K" ? "qw3-31-scale-k" : "qw3-31-scale-v";
  const base = useMemo(
    () =>
      roughLine(40, 94, 92, 94, {
        seed,
        stroke: "#7a5a2a",
        strokeWidth: 2,
        roughness: 1.6,
      }),
    [seed]
  );
  return (
    <svg viewBox="0 0 132 104" className="qw3-31-art" aria-hidden="true" focusable="false">
      <rect x="38" y="86" width="56" height="11" rx="3" fill="#c9973f" stroke="#5a3f12" strokeWidth="1.8" />
      <line x1="66" y1="86" x2="66" y2="28" stroke="#5a3f12" strokeWidth="2.6" strokeLinecap="round" />
      <g className={`qw3-31-beam${on ? " is-tipped" : ""}`} style={{ transformOrigin: "66px 28px" }}>
        <line x1="14" y1="28" x2="118" y2="28" stroke="#b8862f" strokeWidth="3.4" strokeLinecap="round" />
        <line x1="20" y1="28" x2="20" y2="45" stroke="#6e675e" strokeWidth="1.2" />
        <line x1="112" y1="28" x2="112" y2="45" stroke="#6e675e" strokeWidth="1.2" />
        <path d="M6 45 H34 L29.5 54 H10.5 Z" fill="#e0b45a" stroke="#5a3f12" strokeWidth="1.5" strokeLinejoin="round" />
        <path d="M98 45 H126 L121.5 54 H102.5 Z" fill="#e0b45a" stroke="#5a3f12" strokeWidth="1.5" strokeLinejoin="round" />
      </g>
      <circle cx="66" cy="28" r="4.6" fill="#fbf7ee" stroke="#5a3f12" strokeWidth="1.8" />
      <RoughPaths paths={base} />
    </svg>
  );
}

function HookArt() {
  const paths = useMemo(
    () => ({
      bracket: roughLine(36, 16, 96, 16, {
        seed: "qw3-31-hook-o",
        stroke: "#5a554f",
        strokeWidth: 3,
        roughness: 1.2,
      }),
      ring: roughEllipse(74, 54, 60, 52, {
        seed: "qw3-31-hook-o-ring",
        stroke: "#c8462f",
        strokeWidth: 1.7,
        roughness: 1.8,
      }),
    }),
    []
  );
  return (
    <svg viewBox="0 0 132 104" className="qw3-31-art" aria-hidden="true" focusable="false">
      <RoughPaths paths={paths.ring} />
      <RoughPaths paths={paths.bracket} />
      <line x1="66" y1="16" x2="66" y2="50" stroke="#5a554f" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M66 50 C 66 70, 88 70, 88 52" fill="none" stroke="#5a554f" strokeWidth="3" strokeLinecap="round" />
      <path d="M84 70 C 90 80, 100 87, 110 91" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M102 91.5 L110.5 91.6 L107 84.5" fill="none" stroke="#c8462f" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function Ch3_1Biases() {
  const [selected, setSelected] = useState<ScaleId>("Q");
  const [qOn, setQOn] = useState(true);
  const [kOn, setKOn] = useState(true);
  const [vOn, setVOn] = useState(true);
  const [picked, setPicked] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(SCALE_INFO.Q.announce);
  const revealRef = useRef<HTMLDivElement>(null);

  const paths = useMemo(
    () => ({
      board: roughRect(2, 2, 236, 196, {
        seed: "qw3-31-board",
        stroke: "#d9d2c2",
        strokeWidth: 1.6,
        roughness: 1.5,
      }),
      counter: roughLine(2, 6, 606, 6, {
        seed: "qw3-31-counter",
        stroke: "#6e675e",
        strokeWidth: 2,
        roughness: 1.4,
      }),
    }),
    []
  );

  const selectScale = (id: ScaleId) => {
    setSelected(id);
    setLive(SCALE_INFO[id].announce);
  };

  const toggleWeight = (id: "Q" | "K" | "V") => {
    if (id === "Q") {
      const next = !qOn;
      setQOn(next);
      setLive(
        next
          ? "Q weight on: every row shifts by [0.4, −0.1]. Row 2 is [3.4, −1.1]."
          : "Q weight off: rows stay [1.0, 2.0], [3.0, −1.0], [0.5, 0.5]."
      );
    } else if (id === "K") {
      const next = !kOn;
      setKOn(next);
      setLive(next ? "K weight on: every key row shifts by bk." : "K weight off: no bk shift.");
    } else {
      const next = !vOn;
      setVOn(next);
      setLive(next ? "V weight on: every value row shifts by bv." : "V weight off: no bv shift.");
    }
  };

  const onReset = () => {
    setSelected("Q");
    setQOn(true);
    setKOn(true);
    setVOn(true);
    setLive(SCALE_INFO.Q.announce);
  };

  const onTag = (tag: CheckOption31) => {
    setPicked(tag.key);
    if (tag.correct) {
      setSolved(true);
      setFeedback(REVEAL_31);
      setLive(REVEAL_31);
      window.requestAnimationFrame(() => revealRef.current?.focus());
    } else {
      setSolved(false);
      const msg = !qOn
        ? NUDGES_31.qOff
        : tag.key === "r0"
          ? NUDGES_31.before
          : NUDGES_31.row1;
      setFeedback(msg);
      setLive(msg);
    }
  };

  const info = SCALE_INFO[selected];

  const afterEntry = (i: number, row: string) => {
    if (selected === "Q") {
      return <span className="qw3-31-bval qw3-31-bafterval">{qOn ? Q1_ROWS[i] : row}</span>;
    }
    if (selected === "K" || selected === "V") {
      const on = selected === "K" ? kOn : vOn;
      const name = selected === "K" ? "bk" : "bv";
      return (
        <span className={`qw3-31-bshift${on ? "" : " is-off"}`}>
          <span className="qw3-31-bbar" aria-hidden="true" />
          <span className="qw3-31-bshifttext">
            {on ? `every row + ${name}` : "weight off: no shift"}
          </span>
        </span>
      );
    }
    return (
      <span className="qw3-31-oafter">
        <span className="qw3-31-bzero">+ 0</span>
        <span className="qw3-31-bnotag">no bias vector</span>
      </span>
    );
  };

  return (
    <div className="qw3-31-wrap">
      <div className="qw3-31">
        <p className="qw3-hand qw3-31-handline">Three scales tip; the fourth hook stays bare.</p>

        <div className="qw3-31-row">
          <button
            type="button"
            className={`qw3-31-scale qw3-31-sq${selected === "Q" ? " is-selected" : ""}`}
            aria-pressed={selected === "Q"}
            onClick={() => selectScale("Q")}
          >
            <ScaleArt id="Q" on={qOn} />
            <span className="qw3-31-slabel"><span className="qw3-31-sletter">Q</span> · bq</span>
            <span className="qw3-31-stripe" aria-hidden="true" />
          </button>
          <button
            type="button"
            className={`qw3-31-scale qw3-31-sk${selected === "K" ? " is-selected" : ""}`}
            aria-pressed={selected === "K"}
            onClick={() => selectScale("K")}
          >
            <ScaleArt id="K" on={kOn} />
            <span className="qw3-31-slabel"><span className="qw3-31-sletter">K</span> · bk</span>
            <span className="qw3-31-stripe" aria-hidden="true" />
          </button>
          <button
            type="button"
            className={`qw3-31-scale qw3-31-sv${selected === "V" ? " is-selected" : ""}`}
            aria-pressed={selected === "V"}
            onClick={() => selectScale("V")}
          >
            <ScaleArt id="V" on={vOn} />
            <span className="qw3-31-slabel"><span className="qw3-31-sletter">V</span> · bv</span>
            <span className="qw3-31-stripe" aria-hidden="true" />
          </button>
          <button
            type="button"
            className={`qw3-31-scale qw3-31-so${selected === "O" ? " is-selected" : ""}`}
            aria-pressed={selected === "O"}
            onClick={() => selectScale("O")}
          >
            <HookArt />
            <span className="qw3-31-slabel"><span className="qw3-31-sletter">O</span> · bare hook</span>
            <span className="qw3-31-notag">no bias</span>
            <span className="qw3-31-stripe" aria-hidden="true" />
          </button>

          <button
            type="button"
            className="qw3-31-weight qw3-31-wq"
            aria-pressed={qOn}
            aria-label="Q bias weight"
            onClick={() => toggleWeight("Q")}
          >
            <span className="qw3-31-wknob" aria-hidden="true">bq</span>
            <span className="qw3-31-wstate">{qOn ? "weight on" : "weight off"}</span>
          </button>
          <button
            type="button"
            className="qw3-31-weight qw3-31-wk"
            aria-pressed={kOn}
            aria-label="K bias weight"
            onClick={() => toggleWeight("K")}
          >
            <span className="qw3-31-wknob" aria-hidden="true">bk</span>
            <span className="qw3-31-wstate">{kOn ? "weight on" : "weight off"}</span>
          </button>
          <button
            type="button"
            className="qw3-31-weight qw3-31-wv"
            aria-pressed={vOn}
            aria-label="V bias weight"
            onClick={() => toggleWeight("V")}
          >
            <span className="qw3-31-wknob" aria-hidden="true">bv</span>
            <span className="qw3-31-wstate">{vOn ? "weight on" : "weight off"}</span>
          </button>
          <button type="button" className="doodle-btn qw3-31-reset" onClick={onReset}>
            Reset
          </button>
        </div>

        <div className="qw3-31-counterline" aria-hidden="true">
          <svg viewBox="0 0 608 14" preserveAspectRatio="none" focusable="false">
            <RoughPaths paths={paths.counter} />
          </svg>
        </div>

        <p className="qw3-body qw3-31-body">
          Each bias is one brass weight. With Q on, every row shifts by the same <Py>{BQ}</Py>: row 2
          moves from [3, −1] to [3.4, −1.1].
        </p>

        <div className="qw3-31-under">
          <p className="qw3-31-prompt">
            Tap the brass tag for row 2 after Q&apos;s bias [0.4, −0.1] is added.
          </p>

          <div className="qw3-31-board">
            <svg className="qw3-31-boardsvg" viewBox="0 0 240 200" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughPaths paths={paths.board} />
            </svg>
            {selected === "K" || selected === "V" ? (
              <div className="qw3-31-btop">
                <span className="qw3-31-bchip">{info.chip}</span>
              </div>
            ) : null}
            <div className="qw3-31-blines">
              <div className="qw3-31-bline qw3-31-bbefore">
                <span className="qw3-31-bcolhead">before: x</span>
                {X_ROWS.map((row, i) => (
                  <div key={i} className={`qw3-31-bentry qw3-31-bi-${i}${i === 1 ? " is-row2" : ""}`}>
                    <span className="qw3-31-rnum">row {i + 1}</span>
                    <span className="qw3-31-bval">{row}</span>
                  </div>
                ))}
              </div>
              <div className="qw3-31-bline qw3-31-bafter">
                <span className="qw3-31-bcolhead">{info.afterLabel}</span>
                {X_ROWS.map((row, i) => (
                  <div key={i} className={`qw3-31-bentry qw3-31-bi-${i}${i === 1 ? " is-row2" : ""}`}>
                    <span className="qw3-31-rnum">row {i + 1}</span>
                    {afterEntry(i, row)}
                  </div>
                ))}
              </div>
            </div>
            <div className="qw3-31-bfoot">
              {selected === "Q" && qOn ? (
                <span className="qw3-31-samenote">
                  <span className="qw3-31-plus" aria-hidden="true">+</span>
                  <svg className="qw3-31-samearrow" viewBox="0 0 34 18" aria-hidden="true" focusable="false">
                    <path d="M2 14 C 9 3, 21 3, 30 11" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
                    <path d="M23 11 L30.5 11.6 L27.4 5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                  same shift, every row
                </span>
              ) : null}
              {selected === "Q" && !qOn ? (
                <span className="qw3-31-offnote">weight off: no shift</span>
              ) : null}
              <span className="qw3-31-boardnote">
                {`${fmt(QWEN25_7B.biasQ)} + ${fmt(QWEN25_7B.biasK)} + ${fmt(QWEN25_7B.biasV)} = ${fmt(QWEN25_7B.biasLayer)}`}
              </span>
            </div>
          </div>

          <div className="qw3-31-tags" role="group" aria-label="Brass tags">
            {CHECK_31.map((tag) => {
              const isHit = solved && tag.correct;
              return (
                <button
                  key={tag.key}
                  type="button"
                  className={`qw3-31-tag${picked === tag.key ? " is-picked" : ""}${isHit ? " is-hit" : ""}`}
                  onClick={() => onTag(tag)}
                >
                  <span className="qw3-31-tagwire" aria-hidden="true" />
                  <span className="qw3-31-taglabel">{tag.label}</span>
                  {isHit ? <MintTick className="qw3-31-tagtick" /> : null}
                </button>
              );
            })}
          </div>

          <div
            className={`qw3-31-feedback${solved ? " is-hit" : picked ? " is-miss" : ""}`}
            ref={revealRef}
            tabIndex={-1}
          >
            {feedback ? (
              <>
                {solved ? <MintTick className="qw3-feedback-tick" /> : null}
                <span>{feedback}</span>
              </>
            ) : null}
          </div>

          <div className="qw3-31-slip">
            <span className="qw3-31-sliptape" aria-hidden="true" />
            <span className="qw3-31-slipname">{info.slip}</span>
          </div>
        </div>

        <p className="qw3-body qw3-31-body">
          K and V carry their own. O and the rest have none: the fourth hook is bare. On 7B the three
          add {fmt(QWEN25_7B.biasQ)} + {fmt(QWEN25_7B.biasK)} + {fmt(QWEN25_7B.biasV)} ={" "}
          {fmt(QWEN25_7B.biasLayer)} per layer.
        </p>

        <div className="qw3-31-code">
          <CodeBlock code={S31_CODE} label="3.1_qkv_bias.py" output={S31_OUTPUT} />
        </div>

        <p className="qw3-bridge">Next: count these across all 28 layers.</p>

        <p className="qw3-sr" aria-live="polite">{live}</p>
      </div>
    </div>
  );
}
