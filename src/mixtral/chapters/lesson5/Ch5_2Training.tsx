import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { RoughPaths, Tick } from "./parts";
import "./lesson.css";

type AuxKey = "0" | "0.5" | "1.0";
type StepKey = "0" | "5" | "10";

interface RunRow {
  total: number;
  ce: number;
  auxLoss: number;
  counts: number[];
}

/** Exact toy-run trajectory. Totals are full precision and never rebuilt from rounded parts. */
const RUN_TABLE: Record<AuxKey, Record<StepKey, RunRow>> = {
  "0": {
    "0": { total: 0.815, ce: 0.815, auxLoss: 2.258, counts: [23, 14, 3, 3, 2, 1, 0, 2] },
    "5": { total: 0.792, ce: 0.792, auxLoss: 3.044, counts: [24, 21, 0, 1, 0, 1, 0, 1] },
    "10": { total: 0.789, ce: 0.789, auxLoss: 2.988, counts: [24, 21, 0, 1, 0, 1, 0, 1] },
  },
  "0.5": {
    "0": { total: 1.944, ce: 0.815, auxLoss: 2.258, counts: [23, 14, 3, 3, 2, 1, 0, 2] },
    "5": { total: 1.67, ce: 0.959, auxLoss: 1.423, counts: [16, 11, 6, 5, 4, 3, 1, 2] },
    "10": { total: 1.645, ce: 0.994, auxLoss: 1.303, counts: [15, 9, 5, 5, 4, 5, 3, 2] },
  },
  "1.0": {
    "0": { total: 3.073, ce: 0.815, auxLoss: 2.258, counts: [23, 14, 3, 3, 2, 1, 0, 2] },
    "5": { total: 2.343, ce: 0.985, auxLoss: 1.358, counts: [16, 9, 6, 5, 4, 3, 3, 2] },
    "10": { total: 2.247, ce: 1.157, auxLoss: 1.089, counts: [12, 7, 6, 5, 4, 5, 4, 5] },
  },
};

const AUX_STOPS: { key: AuxKey; label: string; value: 0 | 0.5 | 1.0; angle: number }[] = [
  { key: "0", label: "off (0)", value: 0, angle: -52 },
  { key: "0.5", label: "0.5", value: 0.5, angle: 0 },
  { key: "1.0", label: "1.0", value: 1.0, angle: 52 },
];

const KNOBS = [
  { id: "aux", label: "Aux-loss weight" },
  { id: "lr", label: "Learning rate" },
  { id: "topk", label: "Top-k" },
] as const;

type KnobId = (typeof KNOBS)[number]["id"];

const KNOB_MARKS = [50, 0, -50].map((deg, i) => {
  const a = (deg * Math.PI) / 180;
  return {
    i,
    x1: 32 + Math.sin(a) * 20,
    y1: 32 - Math.cos(a) * 20,
    x2: 32 + Math.sin(a) * 26.5,
    y2: 32 - Math.cos(a) * 26.5,
    a,
  };
});

const KNOB_ART: Record<KnobId, { ring: ReturnType<typeof roughEllipse>; ticks: ReturnType<typeof roughLine> }> = {
  aux: {
    ring: roughEllipse(32, 32, 46, 46, {
      seed: "mx5-2-knob-aux",
      stroke: "#23201C",
      strokeWidth: 1.8,
      roughness: 1.15,
    }),
    ticks: KNOB_MARKS.flatMap((m) =>
      roughLine(m.x1, m.y1, m.x2, m.y2, {
        seed: `mx5-2-knob-aux-t${m.i}`,
        stroke: "#6E675E",
        strokeWidth: 1.4,
      })
    ),
  },
  lr: {
    ring: roughEllipse(32, 32, 46, 46, {
      seed: "mx5-2-knob-lr",
      stroke: "#23201C",
      strokeWidth: 1.8,
      roughness: 1.15,
    }),
    ticks: KNOB_MARKS.flatMap((m) =>
      roughLine(m.x1, m.y1, m.x2, m.y2, {
        seed: `mx5-2-knob-lr-t${m.i}`,
        stroke: "#6E675E",
        strokeWidth: 1.4,
      })
    ),
  },
  topk: {
    ring: roughEllipse(32, 32, 46, 46, {
      seed: "mx5-2-knob-topk",
      stroke: "#23201C",
      strokeWidth: 1.8,
      roughness: 1.15,
    }),
    ticks: KNOB_MARKS.flatMap((m) =>
      roughLine(m.x1, m.y1, m.x2, m.y2, {
        seed: `mx5-2-knob-topk-t${m.i}`,
        stroke: "#6E675E",
        strokeWidth: 1.4,
      })
    ),
  },
};

const GAUGE_BORDERS = Array.from({ length: 8 }, (_, i) =>
  roughRect(1, 1, 38, 130, {
    seed: `mx5-2-gauge-${i}`,
    stroke: "#6E675E",
    strokeWidth: 1.2,
    roughness: 1.1,
  })
);

const DIAL_FACE = roughEllipse(66, 58, 92, 92, {
  seed: "mx5-2-dial",
  stroke: "#23201C",
  strokeWidth: 1.8,
  roughness: 1.15,
});

const DIAL_TICKS = AUX_STOPS.flatMap((s, i) => {
  const a = (s.angle * Math.PI) / 180;
  return roughLine(
    66 + Math.sin(a) * 37,
    58 - Math.cos(a) * 37,
    66 + Math.sin(a) * 45,
    58 - Math.cos(a) * 45,
    { seed: `mx5-2-dial-t${i}`, stroke: "#6E675E", strokeWidth: 1.6 }
  );
});

const SPREAD_ARROW = roughArrow(4, 18, 40, 6, {
  seed: "mx5-2-note",
  stroke: "#6E675E",
  strokeWidth: 1.6,
  roughness: 1.4,
});

const TICKER_FRAME = roughRect(2, 2, 204, 104, {
  seed: "mx5-2-ticker",
  stroke: "#23201C",
  strokeWidth: 1.5,
  roughness: 1.25,
});

const STAMP_FRAME = roughRect(1, 1, 106, 22, {
  seed: "mx5-2-stamp",
  stroke: "#6E675E",
  strokeWidth: 1.3,
  roughness: 1.4,
});

const CHECK_PROMPT = "Which knob sets how hard the balancing loss pulls against cross-entropy?";
const NUDGE_LR = "Learning rate scales the size of every step, not the trade-off between the two losses.";
const NUDGE_TOPK = "Top-k changes how many experts a token visits, not the weight of the aux term.";
const REVEAL_AUX =
  "The aux-loss weight (in HF Transformers: router_aux_loss_coef). The released Mixtral config lists 0.02 and the HF default is 0.001 — the paper doesn't say whether Mixtral used it.";

const TRAIN_PY = `import numpy as np

def adamw_step(w, grad, lr=0.1, wd=0.01, b1=0.9, b2=0.999, eps=1e-8, t=1):
    m = (1 - b1) * grad                          # step 1, moments start at zero
    v = (1 - b2) * grad**2
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
    return w - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * w)

def aux(top2, probs, E=8):
    f = np.bincount(top2.ravel(), minlength=E) / top2.size
    P = probs.mean(axis=0)
    return E * float((f * P).sum())

w = np.array([0.50]); grad = np.array([0.80])
print("w before:", w[0], "-> after:", round(float(adamw_step(w, grad)[0]), 4))
flat = np.full((4, 8), 1 / 8)
lopsided = np.tile([0.45, 0.45, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01], (4, 1))
print("aux balanced:", round(aux(np.array([[0, 1], [2, 3], [4, 5], [6, 7]]), flat), 3))
print("aux lopsided:", round(aux(np.tile([0, 1], (4, 1)), lopsided), 3))`;

const TRAIN_OUT = `w before: 0.5 -> after: 0.3995
aux balanced: 1.0
aux lopsided: 3.6`;

const auxKeyOf = (v: 0 | 0.5 | 1.0): AuxKey => (v === 0 ? "0" : v === 0.5 ? "0.5" : "1.0");
const stepKeyOf = (s: 0 | 5 | 10): StepKey => (s === 0 ? "0" : s === 5 ? "5" : "10");

function starvedText(counts: number[]): string {
  const zero = counts.flatMap((c, i) => (c === 0 ? [`E${i}`] : []));
  return zero.length ? `starved: ${zero.join(", ")}` : "no expert starved";
}

function liveString(ak: AuxKey, sk: StepKey, row: RunRow): string {
  return `Aux weight ${ak}, step ${sk}: total ${row.total.toFixed(3)}, CE ${row.ce.toFixed(3)}, aux ${row.auxLoss.toFixed(
    3
  )}; counts ${row.counts.join(", ")}; ${starvedText(row.counts)}`;
}

export default function Ch5_2Training() {
  const reduced = usePrefersReducedMotion();
  const [aux, setAux] = useState<0 | 0.5 | 1.0>(0.5);
  const [step, setStep] = useState<0 | 5 | 10>(0);
  const [playing, setPlaying] = useState(false);
  const [knobPick, setKnobPick] = useState<KnobId | null>(null);
  const [liveMsg, setLiveMsg] = useState(() => liveString("0.5", "0", RUN_TABLE["0.5"]["0"]));
  const [announceSeq, setAnnounceSeq] = useState(0);
  const [checkSeq, setCheckSeq] = useState(0);
  const timers = useRef<number[]>([]);

  const clearTimers = useCallback(() => {
    timers.current.forEach((id) => window.clearTimeout(id));
    timers.current = [];
  }, []);

  useEffect(() => () => clearTimers(), [clearTimers]);

  useEffect(() => {
    if (reduced) {
      clearTimers();
      setPlaying(false);
    }
  }, [reduced, clearTimers]);

  const auxKey = auxKeyOf(aux);
  const stepKey = stepKeyOf(step);
  const row = RUN_TABLE[auxKey][stepKey];
  const counts = row.counts;
  const solved = knobPick === "aux";
  const feedback =
    knobPick === "aux" ? REVEAL_AUX : knobPick === "lr" ? NUDGE_LR : knobPick === "topk" ? NUDGE_TOPK : null;

  const announce = (ak: AuxKey, sk: StepKey) => {
    setLiveMsg(liveString(ak, sk, RUN_TABLE[ak][sk]));
    setAnnounceSeq((s) => s + 1);
  };

  const pickAux = (v: 0 | 0.5 | 1.0) => {
    clearTimers();
    setPlaying(false);
    setAux(v);
    setStep(0);
    announce(auxKeyOf(v), "0");
  };

  const pickStep = (s: 0 | 5 | 10) => {
    clearTimers();
    setPlaying(false);
    setStep(s);
    announce(auxKey, stepKeyOf(s));
  };

  const runTen = () => {
    if (reduced) {
      clearTimers();
      setPlaying(false);
      setStep(10);
      announce(auxKey, "10");
      return;
    }
    if (playing) return;
    clearTimers();
    setPlaying(true);
    setStep(0);
    announce(auxKey, "0");
    timers.current.push(
      window.setTimeout(() => {
        setStep(5);
        announce(auxKey, "5");
      }, 500)
    );
    timers.current.push(
      window.setTimeout(() => {
        setStep(10);
        setPlaying(false);
        announce(auxKey, "10");
        timers.current = [];
      }, 1000)
    );
  };

  const pickKnob = (id: KnobId) => {
    setKnobPick(id);
    setCheckSeq((s) => s + 1);
  };

  const activeStop = AUX_STOPS.find((s) => s.key === auxKey) ?? AUX_STOPS[1];

  return (
    <div className="mx5-scene mx5-2">
      <div className="mx5-prose">
        <p>
          Every weight moves each step, not only chosen experts. AdamW turns gradients into steady steps and shrinks
          weights a hair: 0.50 with gradient 0.80 lands at 0.3995.
        </p>
      </div>

      <section className="mx5-2-panel" aria-label="Rain-gauge training panel">
        <div className="mx5-2-left">
        <div className="mx5-2-gauges-area">
          <p className="mx5-2-racknote">24 tokens × top-2 = 48 assignments</p>
          <div className="mx5-2-rack">
            <div className="mx5-2-scale" aria-hidden="true">
              <span>24</span>
              <span>12</span>
              <span>0</span>
            </div>
            <div className="mx5-2-gauges">
              {counts.map((count, i) => (
                <div key={i} className={`mx5-2-gauge${count === 0 ? " mx5-is-starved" : ""}`}>
                  <div className="mx5-2-funnel" aria-hidden="true">
                    <svg viewBox="0 0 40 14" preserveAspectRatio="none" focusable="false">
                      <path
                        d="M4 1 H36 L26 13 H14 Z"
                        fill="none"
                        stroke="#6E675E"
                        strokeWidth="1.2"
                        vectorEffect="non-scaling-stroke"
                      />
                    </svg>
                  </div>
                  {count === 0 && <span className="mx5-2-starved">starved</span>}
                  <div className="mx5-2-tube" role="img" aria-label={`Expert ${i}: ${count} of 24 assignments`}>
                    <RoughPaths paths={GAUGE_BORDERS[i]} className="mx5-2-tubeborder" viewBox="0 0 40 132" />
                    <span
                      className="mx5-2-ink"
                      style={{ "--mx5-fill": `${(count / 24) * 100}%` } as CSSProperties}
                    />
                  </div>
                  <span className="mx5-2-elab">E{i}</span>
                  <span className="mx5-2-count">{count}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="mx5-2-margin">
          <MarginNote tone="ink" className="mx5-2-marginnote">
            weights all step; only chosen experts get blame
          </MarginNote>
        </div>

        <div className="mx5-prose mx5-2-p2">
          <p>
            Routing can still collapse. An auxiliary loss <Py>E·Σ f·P</Py>, weighted by a dial, joins cross-entropy:{" "}
            <Py>total = CE + weight × aux</Py>. More dial spreads load; cross-entropy rises.
          </p>
        </div>
        </div>

        <div className="mx5-2-side">
          <div className="mx5-2-dialbox">
            <p className="mx5-2-diallabel">AUX dial</p>
            <div className="mx5-2-dialrow">
              <div className="mx5-2-dialface">
                <RoughPaths paths={DIAL_FACE} className="mx5-2-dielface-art" viewBox="0 0 132 110" preserveAspectRatio="xMidYMid meet" />
                <RoughPaths paths={DIAL_TICKS} className="mx5-2-dielface-art" viewBox="0 0 132 110" preserveAspectRatio="xMidYMid meet" />
                <span
                  className="mx5-2-pointer"
                  aria-hidden="true"
                  style={{ transform: `rotate(${activeStop.angle}deg)` }}
                />
                <span className="mx5-2-hub" aria-hidden="true" />
              </div>
              <div className="mx5-2-spreads">
                <RoughPaths paths={SPREAD_ARROW} className="mx5-2-spreadarrow" viewBox="0 0 48 24" preserveAspectRatio="xMidYMid meet" />
                <span>spreads load</span>
              </div>
            </div>
            <div className="mx5-2-stops" role="group" aria-label="AUX weight stops">
              {AUX_STOPS.map((s) => (
                <button
                  key={s.key}
                  type="button"
                  className={`mx5-2-stop${auxKey === s.key ? " mx5-is-active" : ""}`}
                  aria-pressed={auxKey === s.key}
                  onClick={() => pickAux(s.value)}
                >
                  {s.label}
                  <span className="mx5-2-stoptick" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>

          <div className="mx5-2-ticker">
            <RoughPaths paths={TICKER_FRAME} className="mx5-2-tickerframe" viewBox="0 0 208 108" />
            <div className="mx5-2-tickerhead">
              <span className="mx5-2-tickerlabel">loss ticker</span>
              <span className="mx5-2-steptag">step {step}</span>
            </div>
            <div className="mx5-2-flap">
              <span className="mx5-2-flapword">TOTAL</span>{" "}
              <strong key={`${auxKey}-${step}`} className="mx5-2-flapnum">
                {row.total.toFixed(3)}
              </strong>
            </div>
            <p className="mx5-2-formula">
              TOTAL = CE {row.ce.toFixed(3)} + {auxKey} × aux {row.auxLoss.toFixed(3)}
            </p>
            <div className="mx5-2-stampwrap">
              <span className="mx5-2-stamp">
                <RoughPaths paths={STAMP_FRAME} className="mx5-2-stampframe" viewBox="0 0 108 24" />
                <span>trade-off: CE vs aux</span>
              </span>
            </div>
          </div>

          <div className="mx5-prose mx5-2-p3">
            <p>
              HF Transformers exposes this loss as <Py>router_aux_loss_coef</Py> (0.02 released config, 0.001 default);
              the paper doesn't say whether Mixtral used it.
            </p>
          </div>

          <div className="mx5-2-check">
            <p className="mx5-2-q">{CHECK_PROMPT}</p>
            <div className="mx5-2-knobs" role="group" aria-label="Gauge panel knobs">
              {KNOBS.map((k) => {
                const picked = knobPick === k.id;
                const right = picked && k.id === "aux";
                const miss = picked && k.id !== "aux";
                return (
                  <button
                    key={k.id}
                    type="button"
                    className={`mx5-2-knob${picked ? " mx5-is-picked" : ""}${right ? " mx5-is-right" : ""}`}
                    aria-pressed={picked}
                    onClick={() => pickKnob(k.id)}
                  >
                    <span className="mx5-2-knobface">
                      <svg viewBox="0 0 64 64" aria-hidden="true" focusable="false">
                        {right && (
                          <line
                            className="mx5-2-knobyellow"
                            x1={32 + Math.sin((52 * Math.PI) / 180) * 18}
                            y1={32 - Math.cos((52 * Math.PI) / 180) * 18}
                            x2={32 + Math.sin((52 * Math.PI) / 180) * 28}
                            y2={32 - Math.cos((52 * Math.PI) / 180) * 28}
                          />
                        )}
                        {KNOB_ART[k.id].ring.map((p, idx) => (
                          <path
                            key={`r${idx}`}
                            d={p.d}
                            fill="none"
                            stroke={p.stroke}
                            strokeWidth={p.strokeWidth}
                            vectorEffect="non-scaling-stroke"
                          />
                        ))}
                        {KNOB_ART[k.id].ticks.map((p, idx) => (
                          <path
                            key={`t${idx}`}
                            d={p.d}
                            fill="none"
                            stroke={p.stroke}
                            strokeWidth={p.strokeWidth}
                            vectorEffect="non-scaling-stroke"
                          />
                        ))}
                      </svg>
                      <span className={`mx5-2-knobpointer${picked ? " mx5-is-turned" : ""}`} aria-hidden="true" />
                    </span>
                    <span className={`mx5-2-knoblabel${miss ? " mx5-is-miss" : ""}`}>{k.label}</span>
                    {right && <Tick className="mx5-2-knobtick" />}
                  </button>
                );
              })}
            </div>
            <div className="mx5-2-live" aria-live="polite" aria-atomic="false">
              <span className="mx5-sr" key={`run-${announceSeq}`}>
                {liveMsg}
              </span>
              {feedback && (
                <p
                  key={`fb-${checkSeq}`}
                  className={`g-feedback mx5-2-fb ${solved ? "g-feedback-good" : "g-feedback-nudge"}`}
                >
                  {feedback}
                </p>
              )}
            </div>
          </div>

          <div className="mx5-2-actions">
            <button
              type="button"
              className="doodle-btn mx5-2-run"
              onClick={runTen}
              disabled={!reduced && playing}
            >
              Run 10 steps
            </button>
            <div className="mx5-2-stages" role="group" aria-label="Stage steps">
              {([0, 5, 10] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`mx5-2-stage${step === s ? " mx5-is-active" : ""}`}
                  aria-pressed={step === s}
                  aria-current={step === s ? "step" : undefined}
                  onClick={() => pickStep(s)}
                >
                  Step {s}
                </button>
              ))}
            </div>
          </div>

          <aside className="mx5-2-sticky" aria-label="AdamW one step">
            <p className="mx5-2-stickymain">AdamW one step: 0.50 → 0.3995</p>
            <p className="mx5-2-stickysub">grad 0.80 · lr 0.1 · wd 0.01</p>
          </aside>
        </div>
      </section>

      <CodeBlock code={TRAIN_PY} label="train_step.py" output={TRAIN_OUT} className="mx5-code" />
      <p className="mx5-bridge">Next: press play on the real Tiny Mixtral run.</p>
    </div>
  );
}
