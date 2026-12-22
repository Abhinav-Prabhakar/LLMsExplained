import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import {
  roughArrow,
  roughEllipse,
  roughLine,
} from "../../../lib/rough";
import { RoughPaths, Tick, auxText } from "./parts";
import "./lesson.css";

const BIAS_VALUES = [0, 0.25, 0.5, 0.75, 1] as const;
type Bias = (typeof BIAS_VALUES)[number];
type CheckPick = "1.0" | "0.125" | "8.0";

interface BiasState {
  bias: Bias;
  counts: readonly number[];
  fLabel: string;
  p0?: number;
  aux: number;
}

/* aux = E * Σ f·P, E = 8; f = counts / 48 routed slots. Frozen from BRIEF. */
const BIAS_STATES: Record<Bias, BiasState> = {
  0: {
    bias: 0,
    counts: [6, 6, 6, 6, 6, 6, 6, 6],
    fLabel: "f = [0.125 × 8]",
    p0: 0.125,
    aux: 1.0,
  },
  0.25: {
    bias: 0.25,
    counts: [6, 6, 6, 6, 6, 6, 6, 6],
    fLabel: "f = [0.125 × 8]",
    p0: 0.326,
    aux: 1.0,
  },
  0.5: {
    bias: 0.5,
    counts: [24, 6, 3, 3, 3, 3, 3, 3],
    fLabel: "f = [0.5, 0.125, 0.0625 × 6]",
    aux: 2.725,
  },
  0.75: {
    bias: 0.75,
    counts: [24, 6, 3, 3, 3, 3, 3, 3],
    fLabel: "f = [0.5, 0.125, 0.0625 × 6]",
    aux: 3.564,
  },
  1: {
    bias: 1,
    counts: [24, 6, 3, 3, 3, 3, 3, 3],
    fLabel: "f = [0.5, 0.125, 0.0625 × 6]",
    aux: 3.889,
  },
};

const CHECK_TICKS: readonly CheckPick[] = ["1.0", "0.125", "8.0"];
const REVEAL =
  "1.0: f = 1/8 and P = 1/8 for every expert, so E·Σ f·P = 8 × 8 × (1/64) = 1.0. Uneven routing pushes it above 1.";

function biasLabel(b: Bias): string {
  return b === 0 ? "0" : b === 1 ? "1.0" : String(b);
}

function biasAnnouncement(s: BiasState): string {
  if (s.bias === 0) return "Aux loss 1.0 at bias 0.";
  if (s.bias === 0.25) {
    return "Aux loss 1.0 at bias 0.25. Expert 0's mean router probability is 0.326, but routed counts are still even.";
  }
  return `Aux loss ${auxText(s.aux)} at bias ${biasLabel(s.bias)}. Counts [${s.counts.join(", ")}].`;
}

function toBias(v: number): Bias {
  if (v <= 0.125) return 0;
  if (v <= 0.375) return 0.25;
  if (v <= 0.625) return 0.5;
  if (v <= 0.875) return 0.75;
  return 1;
}

function nudgeFor(label: CheckPick): string {
  if (label === "0.125") {
    return "0.125 = 1/8 is each expert's share f. Now sum f·P across all 8 experts and multiply by E.";
  }
  return "8 is E, the number of experts. Multiply by Σ f·P, which is 1/8 here.";
}

/* ---------- Gauge geometry ---------- */

const GCX = 140;
const GCY = 108;
const GR = 86;
const G_MIN = 0.8;
const G_MAX = 4.0;

function gaugeAngle(v: number): number {
  return -90 + ((v - G_MIN) / (G_MAX - G_MIN)) * 180;
}

function gaugePoint(v: number, r: number): { x: number; y: number } {
  const a = (gaugeAngle(v) * Math.PI) / 180;
  return { x: GCX + Math.sin(a) * r, y: GCY - Math.cos(a) * r };
}

const G_MARKS = [1.0, 2.725, 3.703, 3.889].map((v, i) => {
  const a = gaugePoint(v, GR - 6);
  const b = gaugePoint(v, GR + 4);
  return {
    v,
    path: roughLine(a.x, a.y, b.x, b.y, {
      seed: `mx4-1-gauge-tick-${i}`,
      stroke: "#6E675E",
      strokeWidth: 1.7,
      roughness: 1.1,
    }),
  };
});
const G_HUB = roughEllipse(GCX, GCY, 20, 20, {
  seed: "mx4-1-gauge",
  stroke: "#23201C",
  strokeWidth: 1.7,
  roughness: 1.2,
});
const TICK_RING = roughEllipse(36, 24, 66, 40, {
  seed: "mx4-1-gauge-ring",
  stroke: "#2F6B45",
  strokeWidth: 2.4,
  roughness: 1.2,
});
const PULL_ARROW = roughArrow(2, 8, 42, 8, {
  seed: "mx4-1-arrow",
  stroke: "#2F5D8C",
  strokeWidth: 1.9,
});
const SUPERVISOR_ARROW = roughArrow(2, 17, 38, 5, {
  seed: "mx4-1-supervisor",
  stroke: "#2F5D8C",
  strokeWidth: 1.8,
});
const BENCH_RULE = roughLine(2, 4, 598, 5, {
  seed: "mx4-1-benches",
  stroke: "#8A7D6B",
  strokeWidth: 1.5,
  roughness: 1.5,
});
const SHEET_RULE = roughLine(4, 4, 560, 5, {
  seed: "mx4-1-sheet",
  stroke: "#B8AD9B",
  strokeWidth: 1.2,
  roughness: 1.6,
});

function StickFigure() {
  return (
    <svg className="mx4-1-figure" viewBox="0 0 10 16" aria-hidden="true" focusable="false">
      <circle cx="5" cy="3" r="2" fill="none" stroke="currentColor" strokeWidth="1.15" />
      <path
        d="M5 5.1 V10.4 M5 7 L2 8.8 M5 7 L8 8.8 M5 10.4 L2.5 14.5 M5 10.4 L7.5 14.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.1"
        strokeLinecap="round"
      />
    </svg>
  );
}

function TallySpill({ count }: { count: number }) {
  const groups = Math.floor(count / 5);
  const rest = count % 5;
  const width = groups * 26 + rest * 5 + 4;
  const strokes: React.ReactNode[] = [];
  for (let g = 0; g < groups; g += 1) {
    const x = 3 + g * 26;
    [0, 1, 2, 3].forEach((k) => {
      strokes.push(
        <line key={`g${g}v${k}`} x1={x + k * 5} y1="4" x2={x + k * 5} y2="20" />
      );
    });
    strokes.push(
      <line key={`g${g}d`} x1={x - 2} y1="17" x2={x + 20} y2="5" />
    );
  }
  for (let k = 0; k < rest; k += 1) {
    const x = 3 + groups * 26 + k * 5;
    strokes.push(<line key={`r${k}`} x1={x} y1="4" x2={x} y2="20" />);
  }
  return (
    <svg
      className="mx4-1-tallyspill"
      viewBox={`0 0 ${width} 24`}
      aria-hidden="true"
      focusable="false"
    >
      <g stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round">
        {strokes}
      </g>
    </svg>
  );
}

const BALANCE_PY = `import numpy as np

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def aux(logits, k=2):
    E = logits.shape[1]
    top2 = np.argsort(-logits, axis=1)[:, :k]                 # (T, k)
    f = np.bincount(top2.ravel(), minlength=E) / top2.size    # fraction routed
    P = softmax(logits).mean(axis=0)                          # mean router prob
    return E * float((f * P).sum())

base = np.array([4.0, 3.0, 0, 0, 0, 0, 0, 0])
balanced = np.stack([np.roll(base, t) for t in range(8)])     # each expert top-2 twice
stuck = np.tile(base, (8, 1))                                 # all 8 pick experts 0,1
mixed = balanced.copy(); mixed[4:] = stuck[:4]                # half balanced, half stuck
print("balanced:", round(aux(balanced), 3))
print("stuck:   ", round(aux(stuck), 3))
print("mixed:   ", round(aux(mixed), 3))`;

const BALANCE_OUT = `balanced: 1.0
stuck:    3.703
mixed:    2.07`;

export default function Ch4_1Balance() {
  const [bias, setBias] = useState<Bias>(0);
  const [showArrows, setShowArrows] = useState(false);
  const [checkPick, setCheckPick] = useState<CheckPick | null>(null);
  const [checkSolved, setCheckSolved] = useState(false);
  const [liveMsg, setLiveMsg] = useState("");

  const state = BIAS_STATES[bias];
  const counts = state.counts;
  const allEven = counts.every((c) => c === counts[0]);
  const displayBias = biasLabel(bias);
  const pText =
    state.p0 !== undefined
      ? `P0 = ${state.p0.toFixed(3)}`
      : "P = mean full 8-way softmax";

  const changeBias = (next: Bias) => {
    setBias(next);
    setLiveMsg(biasAnnouncement(BIAS_STATES[next]));
  };

  const changeArrows = (next: boolean) => {
    setShowArrows(next);
    setLiveMsg(
      next
        ? "Pull arrows on: bias pulls every bench toward expert 0."
        : "Pull arrows hidden."
    );
  };

  const tapTick = (label: CheckPick) => {
    setCheckPick(label);
    if (label === "1.0") {
      setCheckSolved(true);
      setLiveMsg(REVEAL);
      return;
    }
    if (checkSolved) {
      setLiveMsg(REVEAL);
      return;
    }
    setLiveMsg(nudgeFor(label));
  };

  const needleDeg = gaugeAngle(state.aux);
  const auxLabel = auxText(state.aux);
  const gaugeAria = `Aux loss gauge, current value ${auxLabel} at bias ${displayBias}.`;

  return (
    <div className="mx4-scene mx4-1">
      <p className="mx4-prose mx4-1-p1">
        Each token picks its two experts alone, so nothing stops a popular bench from filling up.
        Starved benches get few tokens, few gradient steps, and stay weak.
      </p>

      <div className="mx4-1-layout">
        <div className="mx4-1-left">
          <div className="mx4-1-benches-wrap">
            <div className="mx4-1-benches-head">
              <span>24 tokens · 48 seats (2 experts each)</span>
              <span className="mx4-1-benchreadout">
                {allEven ? "every bench: 6" : "bench 0: 24 · benches 2–7: 3"}
              </span>
            </div>

            <div className="mx4-1-benches">
              <svg
                className="mx4-1-benchrule"
                viewBox="0 0 600 10"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                {BENCH_RULE.map((p, i) => (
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

              {counts.map((count, e) => {
                const crowded = bias >= 0.5 && e === 0;
                const starving = bias >= 0.5 && e >= 2;
                const fShare = count / 48;
                const fVal = fShare.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
                return (
                  <div
                    key={e}
                    className={`mx4-1-bench${crowded ? " mx4-crowded" : ""}${
                      starving ? " mx4-starving" : ""
                    }`}
                    style={{ "--mx4-share": count / 24 } as CSSProperties}
                  >
                    <div className="mx4-1-bench-head">
                      <span className="mx4-1-bench-label">
                        <span className="mx4-1-expert-word">expert </span>
                        {e}
                      </span>
                      <span className="mx4-1-bench-count">{count}</span>
                    </div>
                    <div className="mx4-1-bench-figs" aria-hidden="true">
                      {Array.from({ length: count }, (_, i) => (
                        <StickFigure key={i} />
                      ))}
                    </div>
                    {crowded && <TallySpill count={24} />}
                    {starving && <span className="mx4-1-starving">starving</span>}
                    {showArrows && (
                      <span
                        className="mx4-1-pullarrow"
                        style={{ width: `${10 + bias * 28}px` }}
                        aria-hidden="true"
                      >
                        <RoughPaths
                          paths={PULL_ARROW}
                          viewBox="0 0 44 16"
                          preserveAspectRatio="none"
                          className="mx4-1-pullarrow-svg"
                        />
                      </span>
                    )}
                    <div className="mx4-1-bench-meta">
                      <span>f {fVal}</span>
                      {e === 0 && state.p0 !== undefined && (
                        <span>P0 {state.p0.toFixed(3)}</span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {showArrows && (
              <div className="mx4-1-supervisor">
                <RoughPaths
                  paths={SUPERVISOR_ARROW}
                  viewBox="0 0 44 22"
                  className="mx4-1-supervisor-arrow"
                />
                <MarginNote tone="blue" className="mx4-1-supervisor-note">
                  spread the load
                </MarginNote>
              </div>
            )}
          </div>

          <div className="mx4-1-controls">
            <div className="mx4-1-sliderbox">
              <Slider
                id="mx4-bias"
                label="bias toward expert 0"
                min={0}
                max={1}
                step={0.25}
                value={bias}
                onChange={(v) => changeBias(toBias(v))}
                minLabel="0"
                maxLabel="1.0"
                valueText={`bias ${bias} toward expert 0`}
              />
            </div>
            <div className="mx4-1-stops" role="group" aria-label="Bias toward expert 0 stops">
              <span className="mx4-1-stopskey">BIAS</span>
              {BIAS_VALUES.map((stop) => (
                <button
                  key={stop}
                  type="button"
                  className="mx4-1-stop"
                  aria-pressed={bias === stop}
                  onClick={() => changeBias(stop)}
                >
                  {biasLabel(stop)}
                </button>
              ))}
            </div>
            <div className="mx4-1-togglewrap">
              <span className="mx4-1-togglelabel">Show pull arrows</span>
              <Toggle
                id="mx4-arrows"
                label="Show pull arrows"
                checked={showArrows}
                onChange={changeArrows}
                offText="off"
                onText="on"
              />
            </div>
          </div>
        </div>

        <div className="mx4-1-right">
          <p className="mx4-prose mx4-1-p2">
            The aux loss multiplies two averages: each expert&apos;s share of routed slots (f) and
            its mean router probability (P). Multiply by E: even routing gives 1.0, lopsided
            routing climbs above it.
          </p>

          <div className="mx4-1-sheet">
            <svg
              className="mx4-1-sheetrule"
              viewBox="0 0 564 10"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {SHEET_RULE.map((p, i) => (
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

            <div className="mx4-1-countsrow">counts [{counts.join(", ")}]</div>

            <div
              className="mx4-1-hist"
              role="img"
              aria-label={`Histogram of routed counts: ${counts
                .map((c, i) => `expert ${i}: ${c}`)
                .join(", ")}`}
            >
              {counts.map((count, e) => (
                <div className="mx4-1-hcol" key={e} aria-hidden="true">
                  <span className="mx4-1-hcount">{count}</span>
                  <span className="mx4-1-htrack">
                    <span
                      className="mx4-1-hbar"
                      style={{ height: `${Math.max(5, (count / 24) * 38)}px` }}
                    />
                  </span>
                  <span className="mx4-1-hlab">{e}</span>
                </div>
              ))}
            </div>

            <div className="mx4-1-row mx4-1-row-f">
              <span className="mx4-1-rowkey">f</span>
              <span className="mx4-1-rowval">{state.fLabel}</span>
            </div>
            <div className="mx4-1-row mx4-1-row-p">
              <span className="mx4-1-rowkey">P</span>
              <span className="mx4-1-rowval">{pText}</span>
            </div>
            <p className="mx4-1-pnote">
              P = mean full 8-way softmax, not the top-2 gates
            </p>

            <div className="mx4-1-formula">
              <Py>aux = E · Σ f · P</Py>
              <span className="mx4-1-eq">E = 8</span>
            </div>

            <p className="mx4-1-check-prompt">
              With 8 experts routing perfectly evenly, what does the aux loss equal?
            </p>

            <div className="mx4-1-gauge">
              <svg
                className="mx4-1-gauge-svg"
                viewBox="0 0 280 124"
                role="img"
                aria-label={gaugeAria}
              >
                <path
                  d={`M ${GCX - GR} ${GCY} A ${GR} ${GR} 0 0 1 ${GCX + GR} ${GCY}`}
                  fill="none"
                  stroke="#23201C"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <path
                  d={`M ${GCX - GR - 8} ${GCY} A ${GR + 8} ${GR + 8} 0 0 1 ${GCX + GR + 8} ${GCY}`}
                  fill="none"
                  stroke="#8A7D6B"
                  strokeWidth="1.1"
                  strokeDasharray="2 5"
                />
                {G_MARKS.map((m) => (
                  <g key={m.v}>
                    {m.path.map((p, i) => (
                      <path
                        key={i}
                        d={p.d}
                        fill="none"
                        stroke={p.stroke}
                        strokeWidth={p.strokeWidth}
                        strokeLinecap="round"
                      />
                    ))}
                  </g>
                ))}
                <text className="mx4-1-gscale" x={GCX - GR + 12} y={GCY - 5} textAnchor="middle">
                  0.8
                </text>
                <text className="mx4-1-gscale" x={GCX + GR - 12} y={GCY - 5} textAnchor="middle">
                  4.0
                </text>
                <g
                  className="mx4-1-needle"
                  style={{
                    transform: `rotate(${needleDeg}deg)`,
                    transformOrigin: `${GCX}px ${GCY}px`,
                  }}
                >
                  <line
                    x1={GCX}
                    y1={GCY}
                    x2={GCX}
                    y2={GCY - GR + 13}
                    stroke="#2F5D8C"
                    strokeWidth="2.8"
                    strokeLinecap="round"
                  />
                </g>
                {G_HUB.map((p, i) => (
                  <path
                    key={i}
                    d={p.d}
                    fill="#FBF7EE"
                    stroke={p.stroke}
                    strokeWidth={p.strokeWidth}
                  />
                ))}
              </svg>

              <span className="mx4-1-auxtag">aux {auxLabel}</span>

              <div className="mx4-1-ticks" role="group" aria-label="Aux loss gauge choices">
                {CHECK_TICKS.map((label) => {
                  const picked = checkPick === label;
                  const correct = checkSolved && label === "1.0";
                  return (
                    <div className="mx4-1-tickwrap" key={label}>
                      {picked && (
                        <span className="mx4-1-pickmark" aria-hidden="true">
                          <svg viewBox="0 0 26 18" className="mx4-1-pickneedle">
                            <path
                              d="M21 2 L5 13 M5 13 L9 7 M5 13 L12 14"
                              fill="none"
                              stroke="#6E675E"
                              strokeWidth="1.6"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          </svg>
                          <span>your pick</span>
                        </span>
                      )}
                      <button
                        type="button"
                        className={`mx4-1-tick${picked ? " mx4-picked" : ""}${
                          correct ? " mx4-correct" : ""
                        }`}
                        aria-pressed={picked}
                        onClick={() => tapTick(label)}
                      >
                        {correct && (
                          <svg
                            className="mx4-1-tickring"
                            viewBox="0 0 72 48"
                            preserveAspectRatio="none"
                            aria-hidden="true"
                            focusable="false"
                          >
                            {TICK_RING.map((p, i) => (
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
                        <span>{label}</span>
                        {correct && <Tick className="mx4-1-tickcheck" />}
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>

            <p className="mx4-1-refline">balanced 1.0 · mixed 2.07 · stuck 3.703</p>
            <div className="mx4-1-marginrow">
              <MarginNote tone="pencil" className="mx4-1-marginnote">
                paper doesn&apos;t say if Mixtral used this
              </MarginNote>
            </div>

            <div className="mx4-live" aria-live="polite" aria-atomic="true">
              {liveMsg}
            </div>
          </div>
        </div>
      </div>

      <p className="mx4-1-careful">
        HF Transformers exposes an optional aux loss; the paper doesn&apos;t say whether Mixtral
        used one.
      </p>

      <CodeBlock
        code={BALANCE_PY}
        label="balance.py"
        output={BALANCE_OUT}
        className="mx4-code"
      />
      <p className="mx4-code-note">
        <Py>f = np.bincount(top2.ravel(), minlength=E) / top2.size</Py> is the hard fraction of
        routed slots each expert wins; rows sum to 1.{" "}
        <Py>P = softmax(logits).mean(axis=0)</Py> averages the full 8-way router softmax across
        tokens — not the top-2 gates.{" "}
        <Py>return E * float((f * P).sum())</Py> dots the two 8-vectors and multiplies by E.
      </p>
      <p className="mx4-bridge">Next: stack one full layer.</p>
    </div>
  );
}
