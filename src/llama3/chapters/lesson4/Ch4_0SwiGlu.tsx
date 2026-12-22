import { useState, type CSSProperties, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow } from "../../../lib/rough";
import { TINY, LLAMA3_8B, fmt } from "../../data";
import { ArrowDown, MintTick, Rough, Tape } from "./parts";
import "./lesson.css";

const SWIGLU_CODE = `# swiglu.py — gated feed-forward in Tiny Llama: 64 -> 176 -> 64, x (5, 64)
import numpy as np
rng = np.random.default_rng(0)
T, C, F = 5, 64, 176

def silu(z):
    s = 1 / (1 + np.exp(-z))        # sigmoid kept in its own variable
    return z * s

w_gate = rng.standard_normal((C, F)) * 0.02
w_up   = rng.standard_normal((C, F)) * 0.02
w_down = rng.standard_normal((F, C)) * 0.02
x = rng.standard_normal((T, C))
gate = silu(x @ w_gate)             # (5, 176)
up   = x @ w_up                     # (5, 176)
h    = (gate * up) @ w_down         # (5, 64)
print(h.shape, round(float(h[0, 0]), 3))`;

const SWIGLU_OUT = `(5, 64) -0.003`;

type ChipKey = "w_up" | "w_gate" | "w_down";

const TINY_EACH = TINY.layerFfn / 3;
const EACH_8B = LLAMA3_8B.layerFfn / 3;

function Fader({
  id,
  label,
  value,
  onChange,
  gain,
}: {
  id: string;
  label: string;
  value: number;
  onChange: (v: number) => void;
  gain: number;
}) {
  const p = Math.max(0, Math.min(1, value / 1.5));
  return (
    <div className="ll4-0-fader" style={{ "--ll4-0-p": p } as CSSProperties}>
      <div className="ll4-0-fader-head">
        <label htmlFor={id} className="ll4-0-fader-label">
          {label}
        </label>
        <output htmlFor={id} className="ll4-0-fader-val">
          {value.toFixed(1)}
        </output>
      </div>
      <div className="ll4-0-railwrap">
        <span className="ll4-0-rail" aria-hidden="true">
          <span className="ll4-0-knob" />
        </span>
        <span className="ll4-0-ticks" aria-hidden="true">
          {Array.from({ length: 16 }, (_, i) => (
            <span
              key={i}
              className={`ll4-0-tick${i % 5 === 0 ? " is-major" : ""}`}
              style={{ bottom: `${(i / 15) * 100}%` }}
            />
          ))}
        </span>
        <input
          id={id}
          type="range"
          min={0}
          max={1.5}
          step={0.1}
          value={value}
          className="ll4-0-range"
          aria-valuetext={`${label} ${value.toFixed(1)}, edit gain ${gain.toFixed(2)}`}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </div>
    </div>
  );
}

function Sluice({ open }: { open: boolean }) {
  return (
    <svg
      className={`ll4-0-sluice${open ? "" : " is-closed"}`}
      viewBox="0 -16 64 108"
      aria-hidden="true"
      focusable="false"
    >
      {/* chamber */}
      <rect x="15" y="34" width="34" height="50" fill="#dfe9f2" stroke="#6b5218" strokeWidth="1.2" />
      <g className="ll4-0-flowmarks">
        <line x1="20" y1="46" x2="44" y2="46" />
        <line x1="20" y1="56" x2="44" y2="56" />
        <line x1="20" y1="66" x2="44" y2="66" />
      </g>
      {/* brass frame */}
      <rect x="8" y="32" width="7" height="54" rx="1.5" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.3" />
      <rect x="49" y="32" width="7" height="54" rx="1.5" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.3" />
      <rect x="6" y="28" width="52" height="8" rx="2" fill="#e8cf8c" stroke="#6b5218" strokeWidth="1.3" />
      <rect x="6" y="82" width="52" height="7" rx="2" fill="#e8cf8c" stroke="#6b5218" strokeWidth="1.3" />
      {/* waterline pencil mark */}
      <line x1="4" y1="58" x2="13" y2="58" stroke="#6e675e" strokeWidth="1.6" strokeDasharray="3 2" />
      {/* sliding shutter */}
      <g className="ll4-0-shutter">
        <rect x="24" y="-15" width="16" height="7" rx="2" fill="#e8cf8c" stroke="#23201c" strokeWidth="1.2" />
        <line x1="28" y1="-14" x2="28" y2="-9" stroke="#23201c" strokeWidth="0.9" />
        <line x1="32" y1="-14" x2="32" y2="-9" stroke="#23201c" strokeWidth="0.9" />
        <line x1="36" y1="-14" x2="36" y2="-9" stroke="#23201c" strokeWidth="0.9" />
        <rect x="16" y="-14" width="32" height="48" rx="2" fill="#d9b45a" stroke="#23201c" strokeWidth="1.5" />
        <line x1="20" y1="-7" x2="44" y2="-7" stroke="rgba(35,32,28,0.32)" strokeWidth="1" />
        <line x1="20" y1="1" x2="44" y2="1" stroke="rgba(35,32,28,0.32)" strokeWidth="1" />
        <line x1="20" y1="9" x2="44" y2="9" stroke="rgba(35,32,28,0.32)" strokeWidth="1" />
        <line x1="20" y1="17" x2="44" y2="17" stroke="rgba(35,32,28,0.32)" strokeWidth="1" />
        <line x1="20" y1="25" x2="44" y2="25" stroke="rgba(35,32,28,0.32)" strokeWidth="1" />
      </g>
    </svg>
  );
}

export default function Ch4_0SwiGlu() {
  const [view, setView] = useState<"desk" | "matrices">("desk");
  const [gateOn, setGateOn] = useState(true);
  const [gateLevel, setGateLevel] = useState(1.0);
  const [upLevel, setUpLevel] = useState(1.0);
  const [downLevel, setDownLevel] = useState(1.0);
  const [picked, setPicked] = useState<ChipKey | null>(null);
  const [solved, setSolved] = useState(false);

  const gain = (gateOn ? gateLevel : 0) * upLevel * downLevel;
  const lit = Math.min(5, Math.round(gain * 5));
  const blankText = solved ? "w_up" : picked ?? "___";

  const pick = (chip: ChipKey) => {
    if (chip === "w_up") {
      setPicked("w_up");
      setSolved(true);
      return;
    }
    if (solved) return;
    setPicked(chip);
  };

  let feedback: ReactNode = null;
  let feedbackTone = "nudge";
  if (solved) {
    feedbackTone = "reveal";
    feedback = (
      <>
        <Py>w_up</Py> widens x from (5, 64) to (5, 176) so it can meet the gate&apos;s output.
      </>
    );
  } else if (picked === "w_gate") {
    feedback = (
      <>
        The gate line already uses <Py>w_gate</Py>. Up widens x.
      </>
    );
  } else if (picked === "w_down") {
    feedback = (
      <>
        <Py>w_down</Py> narrows 176 back to 64. The blank widens x.
      </>
    );
  }

  return (
    <div className="ll4-0">
      <p className="ll4-body ll4-0-p1">
        Each token fans from 64 numbers to 176 on two paths. The up path carries the value; the gate path
        decides how much of each value gets through. Multiply the two paths, then narrow back to 64.
      </p>

      <div className="ll4-0-head">
        <p className="ll4-0-plate-title">Gate, up, down.</p>
        <div className="ll4-0-viewswitch" role="group" aria-label="Console view">
          <button
            type="button"
            className={`ll4-0-viewbtn${view === "desk" ? " is-active" : ""}`}
            aria-pressed={view === "desk"}
            onClick={() => setView("desk")}
          >
            Desk
          </button>
          <button
            type="button"
            className={`ll4-0-viewbtn${view === "matrices" ? " is-active" : ""}`}
            aria-pressed={view === "matrices"}
            onClick={() => setView("matrices")}
          >
            Matrices
          </button>
        </div>
      </div>

      {view === "desk" ? (
        <div className="ll4-0-desk ll4-0-fade">
          <div className={`ll4-0-console${gateOn ? "" : " is-off"}`}>
            <div className="ll4-0-cabletop">
              <ShapeTag tone="blue" className="ll4-0-tagin">
                x (5, 64)
              </ShapeTag>
              <svg
                className="ll4-0-cablesvg"
                viewBox="0 0 420 26"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <path className="ll4-0-flowpath" pathLength={1} d="M 0 14 H 38" />
                <path className="ll4-0-flowpath" pathLength={1} d="M 38 14 C 74 14 86 22 128 22" />
                <path className="ll4-0-flowpath" pathLength={1} d="M 38 14 C 160 14 188 22 260 22" />
                <circle className="ll4-0-jdot" cx="38" cy="14" r="3.4" />
                <circle className="ll4-0-dot" cx="86" cy="19" r="2.2" />
                <circle className="ll4-0-dot" cx="190" cy="18" r="2.2" />
              </svg>
            </div>

            <div className="ll4-0-strips">
              <section className="ll4-0-strip ll4-0-gate" aria-label="Gate channel">
                <div className="ll4-0-mbox">GATE · x @ w_gate → silu</div>
                <div className="ll4-0-gate-mid">
                  <div className="ll4-0-sluicecol">
                    <Sluice open={gateOn} />
                    <ShapeTag tone="plain" className="ll4-0-tag">
                      gate (5, 176)
                    </ShapeTag>
                  </div>
                  <Fader
                    id="ll4-0-gate-fader"
                    label="Gate fader"
                    value={gateLevel}
                    onChange={setGateLevel}
                    gain={gain}
                  />
                </div>
                <p className="ll4-0-formula">SiLU: z × sigmoid(z)</p>
                <div className="ll4-0-gateflow">
                  <span className="ll4-0-gflabel">Gate flow</span>
                  <Toggle
                    id="ll4-0-gateflow"
                    label="Gate flow"
                    checked={gateOn}
                    onChange={setGateOn}
                    offText="off"
                    onText="on"
                  />
                </div>
              </section>

              <ArrowDown className="ll4-0-arr ll4-0-arr-3" />

              <section className="ll4-0-strip ll4-0-up" aria-label="Up channel">
                <div className="ll4-0-mbox">UP · x @ w_up</div>
                <ShapeTag tone="plain" className="ll4-0-tag">
                  up (5, 176)
                </ShapeTag>
                <Fader
                  id="ll4-0-up-fader"
                  label="Up fader"
                  value={upLevel}
                  onChange={setUpLevel}
                  gain={gain}
                />
              </section>

              <ArrowDown className="ll4-0-arr ll4-0-arr-1" />

              <div className="ll4-0-junction">
                <span className="ll4-0-xring" aria-hidden="true">
                  ×
                </span>
                {!gateOn && (
                  <span className="ll4-0-zero" aria-hidden="true">
                    0
                  </span>
                )}
                <ShapeTag tone="blue" className="ll4-0-prodtag">
                  product (5, 176)
                </ShapeTag>
              </div>

              <ArrowDown className="ll4-0-arr ll4-0-arr-2" />

              <section className="ll4-0-strip ll4-0-down" aria-label="Down channel">
                <div className="ll4-0-mbox">DOWN · product @ w_down</div>
                <span className="ll4-0-nobias">no biases</span>
                <div className="ll4-0-down-mid">
                  <Fader
                    id="ll4-0-down-fader"
                    label="Down fader"
                    value={downLevel}
                    onChange={setDownLevel}
                    gain={gain}
                  />
                  <div className="ll4-0-down-info">
                    <span className="ll4-0-meter" aria-hidden="true">
                      {Array.from({ length: 5 }, (_, i) => (
                        <span key={i} className={`ll4-0-lv${i < lit ? " is-lit" : ""}`} />
                      ))}
                    </span>
                    <ShapeTag tone="blue" className="ll4-0-tag">
                      h (5, 64)
                    </ShapeTag>
                    <p className="ll4-0-hplate">at ×1.00: h[0,0] = −0.003</p>
                  </div>
                </div>
                <p className="ll4-0-editnote">edit → add to stream</p>
              </section>

            </div>

            {!gateOn && <p className="ll4-0-gateoff">Gate off · product zero · edit silent</p>}

            <div className="ll4-0-consolefoot">
              <span className="ll4-0-unity">unity 1.0 = real SwiGLU</span>
            </div>
          </div>
          <p className="ll4-0-gain">Gain ×{gain.toFixed(2)}</p>
        </div>
      ) : (
        <div className="ll4-0-mats ll4-0-fade">
          <div className="ll4-0-matgrid">
            {[
              { key: "gate", name: "w_gate", shape: `(${TINY.dModel}, ${TINY.hidden})`, each: TINY_EACH },
              { key: "up", name: "w_up", shape: `(${TINY.dModel}, ${TINY.hidden})`, each: TINY_EACH },
              { key: "down", name: "w_down", shape: `(${TINY.hidden}, ${TINY.dModel})`, each: TINY_EACH },
            ].map((m) => (
              <div key={m.key} className="ll4-0-mat">
                <div className="ll4-0-grate" aria-hidden="true" />
                <svg className="ll4-0-matarrow" viewBox="0 0 48 12" aria-hidden="true" focusable="false">
                  <Rough
                    paths={roughArrow(2, 6, 44, 6, {
                      seed: `ll4-0-mat-arrow-${m.key}`,
                      stroke: "#2f5d8c",
                      strokeWidth: 2.1,
                    })}
                  />
                </svg>
                <p className="ll4-0-matlabel">
                  {m.name} {m.shape} · {fmt(m.each)}
                </p>
              </div>
            ))}
          </div>
          <div className="ll4-0-ledger">
            <p>
              per layer: 3 × {fmt(TINY_EACH)} = {fmt(TINY.layerFfn)}
            </p>
            <p>no biases in any of the three</p>
            <p>
              Tiny: {TINY.dModel} → {TINY.hidden} → {TINY.dModel}
            </p>
            <p>
              8B each: {fmt(LLAMA3_8B.dModel)} × {fmt(LLAMA3_8B.hidden)} = {fmt(EACH_8B)}
            </p>
            <p>8B trio per layer: {fmt(LLAMA3_8B.layerFfn)}</p>
          </div>
        </div>
      )}

      <p className="ll4-body ll4-0-p2">
        The gate is SiLU: each number multiplied by its own sigmoid. Positive values pass; negative ones
        shrink. No matrix here carries a bias.
      </p>

      <div className="ll4-0-check">
        <p className="ll4-0-patchprompt">Fill the blank: which matrix is up?</p>
        <div className="ll4-0-patch">
          <Tape className="ll4-0-tape-l" />
          <Tape className="ll4-0-tape-r" />
          <div className="ll4-0-slipcode">
            <div className="ll4-0-codeline">gate = silu(x @ w_gate)</div>
            <div className="ll4-0-codeline">
              <span>{"up   = x @ "}</span>
              <span
                className={`ll4-0-blank${solved ? " is-solved" : ""}${
                  picked && !solved ? " is-miss" : ""
                }`}
              >
                {blankText}
              </span>
              {solved && <MintTick className="ll4-0-blanktick" />}
            </div>
            <div className="ll4-0-codeline">h    = (gate * up) @ w_down</div>
          </div>
        </div>
        <div className="ll4-0-chips" role="group" aria-label="Choose the up-path matrix">
          {(["w_up", "w_gate", "w_down"] as ChipKey[]).map((chip) => (
            <button
              key={chip}
              type="button"
              className={`ll4-0-chip${picked === chip ? " is-picked" : ""}${
                solved && chip === "w_up" ? " is-right" : ""
              }`}
              aria-pressed={picked === chip}
              onClick={() => pick(chip)}
            >
              {chip}
            </button>
          ))}
        </div>
        <p
          className={`ll4-0-feedback ll4-live is-${feedbackTone}${feedback ? "" : " is-empty"}`}
          role="status"
          aria-live="polite"
        >
          {feedback}
        </p>
      </div>

      <p className="ll4-point">
        Point at <Py>gate = silu(x @ w_gate)</Py> (the gated path: SiLU multiplies each gate value by its
        own sigmoid, <Py>s</Py> kept separate so it is never confused with a matrix) and{" "}
        <Py>h = (gate * up) @ w_down</Py> (the elementwise product of the two 176-wide paths, then the
        down matrix narrowing back to 64; no biases on any of the three).
      </p>
      <CodeBlock
        code={SWIGLU_CODE}
        label="lesson4/swiglu.py"
        highlightLines={[14, 16]}
        output={SWIGLU_OUT}
      />
      <p className="ll4-bridge">Next: wrap this feed and attention in one pre-norm block.</p>
    </div>
  );
}
