import { useEffect, useRef, useState } from "react";
import { Slider } from "../../../components/Slider";
import { Sketch } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughLine, roughRect } from "../../../lib/rough";
import {
  ADAMW_CHECK,
  ADAMW_CORRECT,
  ADAMW_NUDGES,
  ADAMW_REVEAL,
  LAB_RECIPE,
  RightStamp,
  adamwStep,
} from "./parts";
import "./lesson.css";

const PEAK = LAB_RECIPE.peak.toExponential(0); // 3e-3
const EPS = LAB_RECIPE.eps.toExponential(0); // 1e-8
const RECIPE_LINES = [
  `${LAB_RECIPE.steps} steps · warmup ${LAB_RECIPE.warmup} · peak ${PEAK}`,
  `cosine to ${LAB_RECIPE.floorPct}% · wd ${LAB_RECIPE.wd.toFixed(2)} · β ${LAB_RECIPE.b1}/${LAB_RECIPE.b2}`,
  `eps ${EPS}`,
];
const RESET_LINE = `reset: w 0.5000 to ${adamwStep(0.5, 0.8, 0.1, 0.01).nextW.toFixed(4)}`;

const DEFAULTS = { w: 0.5, grad: 0.8, lr: 0.1, wd: 0.01 };

const BEAM_PATHS = [
  ...roughLine(2, 13, 606, 11, { seed: "qw5-adamw-beam", stroke: "#23201c", strokeWidth: 2, roughness: 1.5 }),
  ...roughLine(4, 27, 604, 25, { seed: "qw5-adamw-beam-bot", stroke: "#23201c", strokeWidth: 1.4, roughness: 1.4 }),
  ...roughLine(150, 17, 260, 17, { seed: "qw5-adamw-beam-grain", stroke: "#6e675e", strokeWidth: 1, roughness: 1.5 }),
];

const SLATE_M_PATHS = roughRect(3, 3, 118, 122, {
  seed: "qw5-adamw-slate-m",
  stroke: "#fbf7ee",
  strokeWidth: 1.6,
  roughness: 1.5,
});
const SLATE_V_PATHS = roughRect(3, 3, 118, 122, {
  seed: "qw5-adamw-slate-v",
  stroke: "#fbf7ee",
  strokeWidth: 1.6,
  roughness: 1.5,
});

const CARD_PATHS = roughRect(3, 3, 230, 142, {
  seed: "qw5-adamw-card",
  stroke: "#23201c",
  strokeWidth: 1.7,
  roughness: 1.4,
});

const CLIP_PATHS = [
  ...roughRect(4, 4, 40, 20, { seed: "qw5-adamw-clip", stroke: "#23201c", strokeWidth: 1.6, roughness: 1.1 }),
  ...roughLine(12, 12, 36, 12, { seed: "qw5-adamw-clip-line", stroke: "#6e675e", strokeWidth: 1.2, roughness: 1 }),
];

const RAIL_PATHS = roughLine(3, 6, 280, 5, {
  seed: "qw5-adamw-rail",
  stroke: "#23201c",
  strokeWidth: 1.5,
  roughness: 1.4,
});

const CHALK_ARROW = roughArrow(4, 3, 19, 22, {
  seed: "qw5-adamw-chalkarrow",
  stroke: "#fbf7ee",
  strokeWidth: 1.5,
  roughness: 1.2,
});

const CODE = `import numpy as np

def adamw(w, grad, lr=0.1, wd=0.01, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = (1 - b1) * grad                         # step 1: moments start at zero
    v = (1 - b2) * grad**2
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
    return w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)

w = np.array([0.50, 0.50]); g = np.array([0.80, 0.20])
after = adamw(w, g)
print("before:", w.tolist(), "-> after:", after.round(4).tolist())
print("two different grads, same step:", bool(np.allclose(after[0], after[1])))`;

const OUTPUT = `before: [0.5, 0.5] -> after: [0.3995, 0.3995]
two different grads, same step: True`;

export default function Ch5_2AdamW() {
  const [w, setW] = useState(DEFAULTS.w);
  const [grad, setGrad] = useState(DEFAULTS.grad);
  const [lr, setLr] = useState(DEFAULTS.lr);
  const [wd, setWd] = useState(DEFAULTS.wd);
  const [stepped, setStepped] = useState(true);
  const [pulse, setPulse] = useState(0);
  const [pick, setPick] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [seq, setSeq] = useState(0);
  const slidersRef = useRef<HTMLDivElement>(null);

  const out = adamwStep(w, grad, lr, wd);
  const latest = useRef({ w, grad, lr, wd });
  latest.current = { w, grad, lr, wd };

  const say = (text: string) => {
    setStatus(text);
    setSeq((s) => s + 1);
  };

  useEffect(() => {
    const el = slidersRef.current;
    if (!el) return;
    const onRelease = () => {
      const cur = latest.current;
      say(
        `fresh ledgers: w ${cur.w.toFixed(2)}, grad ${cur.grad.toFixed(2)}, lr ${cur.lr.toFixed(2)}, wd ${cur.wd.toFixed(2)}`
      );
    };
    el.addEventListener("change", onRelease);
    return () => el.removeEventListener("change", onRelease);
  }, []);

  const onSlider = (setter: (v: number) => void) => (v: number) => {
    setter(v);
    setStepped(false);
  };

  const stepOnce = () => {
    setStepped(true);
    setPulse((p) => p + 1);
    const next = adamwStep(w, grad, lr, wd);
    say(
      `one step: w ${w.toFixed(4)} to ${next.nextW.toFixed(4)}, m-hat ${next.mHat.toFixed(4)}, v-hat ${next.vHat.toFixed(4)}`
    );
  };

  const reset = () => {
    setW(DEFAULTS.w);
    setGrad(DEFAULTS.grad);
    setLr(DEFAULTS.lr);
    setWd(DEFAULTS.wd);
    setStepped(true);
    setPulse((p) => p + 1);
    say(RESET_LINE);
  };

  const chooseTablet = (value: string) => {
    const idx = ADAMW_CHECK.indexOf(value as (typeof ADAMW_CHECK)[number]);
    setPick(value);
    say(`${ADAMW_NUDGES[idx]} ${ADAMW_REVEAL}`);
  };

  const pickedIdx = pick === null ? -1 : ADAMW_CHECK.indexOf(pick as (typeof ADAMW_CHECK)[number]);
  const picked = pickedIdx >= 0;
  const hit = pick === ADAMW_CHECK[ADAMW_CORRECT];

  return (
    <div className="qw5-adamw">
      <div className="qw5-52-beam" aria-hidden="true">
        <svg viewBox="0 0 608 34" preserveAspectRatio="none">
          <Sketch paths={BEAM_PATHS} />
        </svg>
      </div>

      <div className="qw5-52-top">
        <div className="qw5-52-slates">
          <div className="qw5-52-slatewrap">
            <span className="qw5-52-chain" aria-hidden="true" />
            <div className="qw5-52-slate qw5-52-slate-m">
              <svg className="qw5-52-slateart" viewBox="0 0 124 128" preserveAspectRatio="none" aria-hidden="true">
                <Sketch paths={SLATE_M_PATHS} />
              </svg>
              <span className="qw5-52-slatehead">m</span>
              <span key={`m-${stepped}-${pulse}`} className={`qw5-52-chalk${stepped ? " qw5-52-fresh" : ""}`}>
                {stepped ? `m ${out.m.toFixed(4)}` : "m —"}
              </span>
              <span key={`mh-${stepped}-${pulse}`} className={`qw5-52-chalk${stepped ? " qw5-52-fresh" : ""}`}>
                {stepped ? `m̂ ${out.mHat.toFixed(4)}` : "m̂ —"}
              </span>
              <svg className="qw5-52-chalkarrow" viewBox="0 0 24 28" aria-hidden="true">
                <Sketch paths={CHALK_ARROW} />
              </svg>
              <span className="qw5-52-trayrail" aria-hidden="true" />
            </div>
          </div>
          <div className="qw5-52-slatewrap">
            <span className="qw5-52-chain" aria-hidden="true" />
            <div className="qw5-52-slate qw5-52-slate-v">
              <svg className="qw5-52-slateart" viewBox="0 0 124 128" preserveAspectRatio="none" aria-hidden="true">
                <Sketch paths={SLATE_V_PATHS} />
              </svg>
              <span className="qw5-52-slatehead">v</span>
              <span key={`v-${stepped}-${pulse}`} className={`qw5-52-chalk${stepped ? " qw5-52-fresh" : ""}`}>
                {stepped ? `v ${out.v.toFixed(6)}` : "v —"}
              </span>
              <span key={`vh-${stepped}-${pulse}`} className={`qw5-52-chalk${stepped ? " qw5-52-fresh" : ""}`}>
                {stepped ? `v̂ ${out.vHat.toFixed(4)}` : "v̂ —"}
              </span>
              <span className="qw5-52-trayrail" aria-hidden="true" />
            </div>
          </div>
        </div>

        <div className="qw5-52-recipe">
          <svg className="qw5-52-cardart" viewBox="0 0 236 148" preserveAspectRatio="none" aria-hidden="true">
            <Sketch paths={CARD_PATHS} />
          </svg>
          <svg className="qw5-52-clipart" viewBox="0 0 48 28" aria-hidden="true">
            <Sketch paths={CLIP_PATHS} />
          </svg>
          <p className="qw5-52-recipehead">the lab's own recipe</p>
          {RECIPE_LINES.map((line) => (
            <p key={line} className="qw5-52-recipline">
              {line}
            </p>
          ))}
        </div>
      </div>

      <div className="qw5-52-work">
        <div className="qw5-52-counter">
          <p className="qw5-52-formula">w ← w − lr·(m̂/(√v̂ + eps) + wd·w)</p>
          <p className="qw5-52-result">
            {stepped ? `w ${w.toFixed(4)} → ${out.nextW.toFixed(4)}` : "fresh ledgers · press Step once"}
          </p>
        </div>

        <div className="qw5-52-sliders" ref={slidersRef}>
          <Slider
            id="qw5-adamw-w"
            label="w"
            min={0}
            max={1}
            step={0.01}
            value={w}
            onChange={onSlider(setW)}
            minLabel="0.00"
            maxLabel="1.00"
            valueText={`w ${w.toFixed(2)}`}
          />
          <Slider
            id="qw5-adamw-grad"
            label="grad"
            min={0}
            max={1}
            step={0.01}
            value={grad}
            onChange={onSlider(setGrad)}
            minLabel="0.00"
            maxLabel="1.00"
            valueText={`grad ${grad.toFixed(2)}`}
          />
          <Slider
            id="qw5-adamw-lr"
            label="lr"
            min={0.01}
            max={0.2}
            step={0.01}
            value={lr}
            onChange={onSlider(setLr)}
            minLabel="0.01"
            maxLabel="0.20"
            valueText={`lr ${lr.toFixed(2)}`}
          />
          <Slider
            id="qw5-adamw-wd"
            label="wd"
            min={0}
            max={0.1}
            step={0.01}
            value={wd}
            onChange={onSlider(setWd)}
            minLabel="0.00"
            maxLabel="0.10"
            valueText={`wd ${wd.toFixed(2)}`}
          />
        </div>

        <div className="qw5-52-btns">
          <button type="button" className="doodle-btn qw5-52-step" onClick={stepOnce}>
            Step once
          </button>
          <button
            type="button"
            className="doodle-btn qw5-52-reset"
            aria-label="Reset sliders and ledgers"
            onClick={reset}
          >
            Reset
          </button>
        </div>
      </div>

      <div className="qw5-52-check">
        <p className="qw5-52-prompt">
          Tap the chalk value of w after one step with w = 0.50, grad = 0.80, lr = 0.10, wd = 0.01, fresh ledgers.
        </p>
        <div className="qw5-52-rail" aria-hidden="true">
          <svg viewBox="0 0 286 12" preserveAspectRatio="none">
            <Sketch paths={RAIL_PATHS} />
          </svg>
        </div>
        <div className="qw5-52-tablets" role="group" aria-label="Chalk value tablets">
          {ADAMW_CHECK.map((value) => {
            const isHit = pick === value && value === ADAMW_CHECK[ADAMW_CORRECT];
            return (
              <button
                key={value}
                type="button"
                className={`qw5-52-tablet${pick === value ? " qw5-is-picked" : ""}${isHit ? " qw5-is-hit" : ""}`}
                aria-label={`Chalk value ${value}: tap if this is w after one step`}
                aria-pressed={pick === value}
                onClick={() => chooseTablet(value)}
              >
                <span className="qw5-52-tabletval">{value}</span>
                {isHit && <RightStamp className="qw5-52-tabletstamp" />}
              </button>
            );
          })}
        </div>
        {picked && (
          <div className="qw5-52-feedback">
            <p className={hit ? "qw5-fb qw5-fb-hit" : "qw5-fb qw5-fb-miss"}>{ADAMW_NUDGES[pickedIdx]}</p>
            <p className="qw5-reveal">{ADAMW_REVEAL}</p>
          </div>
        )}
      </div>

      <p role="status" aria-live="polite" aria-atomic="true" className="qw5-sr">
        <span key={seq}>{status}</span>
      </p>

      <div className="qw5-prose">
        <p>
          AdamW keeps two running ledgers per weight: m tracks the slope's momentum, v tracks its squared size. Fresh
          ledgers start empty, so at the first step bias correction turns m and v into plain grad and grad squared. The
          step subtracts <Py>lr</Py> times the ledgers' ratio, plus the decay term <Py>wd·w</Py>. With fresh ledgers the
          ratio is one for any positive gradient, so 0.80 and 0.20 land on the same weight. The clipped card is the
          lab's own recipe for the full run: 700 steps, warmup 40, peak 3e-3, cosine to 10%, wd 0.01, β 0.9/0.999. Next:
          press play on the real run.
        </p>
      </div>

      <CodeBlock code={CODE} label="5.2_adamw.py" output={OUTPUT} className="qw5-code" />
    </div>
  );
}
