import { useState } from "react";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughLine, roughEllipse } from "../../../lib/rough";
import { fmt } from "../../data";
import {
  TOTAL,
  lrAt,
  phaseAt,
  fmtLr,
  toyW,
  schedulePoints,
  kLabel,
  type Phase,
} from "./parts";
import "./lesson.css";

const OPT_CODE = `import math

def lr_at(step, peak=0.1, warmup=200, total=1000):
    if step < warmup:
        return peak * step / warmup
    return peak * max(0.0, (total - step) / (total - warmup))

print("lr:", [round(lr_at(s), 4) for s in (0, 100, 500, 1000)])
w, m, v, b1, b2, eps, t = 1.0, 0.0, 0.0, 0.9, 0.999, 1e-8, 1
g, lr, wd = 0.5, lr_at(100), 0.01
w -= lr * wd * w                                # decoupled weight decay
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
w -= lr * m_hat / (math.sqrt(v_hat) + eps)      # Adam update
print("w after one step:", round(w, 4))`;

const OPT_OUT = `lr: [0.0, 0.05, 0.0625, 0.0]
w after one step: 0.9495`;

const PROSE =
  "BERT's paper trains with Adam at learning rate 1e-4. The rate starts at zero, climbs in a straight line for 10,000 steps, then slides straight back to zero over the remaining 990,000. Weight decay 0.01 gently pulls every weight toward zero. The highest point is the junction at 10,000. This build uses decoupled AdamW.";

const PHASES: Phase[] = ["Warm-up", "Peak", "Decay", "End"];

const CHECK_FEEDBACK: Record<Phase, string> = {
  Peak: "Yes — at step 10,000 the warm-up ends and decay begins: lr = 1e-4, the highest point.",
  "Warm-up": "The warm-up climbs from 0 to 1e-4 — its top edge is the junction at step 10,000.",
  Decay: "After 10,000 the line only slides down: 5e-5 at 500,000, 0 at the end.",
  End: "At step 1,000,000 the rate has reached 0.",
};

const REVEAL =
  "The highest LR is 1e-4 at step 10,000 — the peak where warm-up ends and linear decay begins.";

const PAD_L = 34;
const PAD_R = 308;
const PAD_T = 12;
const PAD_B = 86;
const PLOT_W = PAD_R - PAD_L;
const PLOT_H = PAD_B - PAD_T;
const TOP_MAX = 10_000;
const Y_PEAK = PAD_T + (1 - 1 / 1.08) * PLOT_H;

type RoughPath = ReturnType<typeof roughLine>[number];

function RoughPaths({ paths }: { paths: RoughPath[] }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </>
  );
}

/* ---------- Percolator drawing ---------- */

const POT_PATHS: RoughPath[] = [
  ...roughLine(42, 62, 48, 160, { seed: "b5-opt-pot", stroke: "#23201C", strokeWidth: 2.2 }),
  ...roughLine(134, 62, 128, 160, { seed: "b5-opt-pot:r", stroke: "#23201C", strokeWidth: 2.2 }),
  ...roughLine(48, 160, 128, 160, { seed: "b5-opt-pot:b", stroke: "#23201C", strokeWidth: 2.2 }),
  ...roughLine(42, 62, 134, 62, { seed: "b5-opt-pot:top", stroke: "#23201C", strokeWidth: 2 }),
  ...roughEllipse(88, 58, 94, 16, {
    seed: "b5-opt-pot:lid",
    stroke: "#23201C",
    strokeWidth: 1.8,
    fill: "#E4D5B4",
  }),
  ...roughLine(88, 50, 88, 40, { seed: "b5-opt-pot:stem", stroke: "#23201C", strokeWidth: 1.8 }),
  ...roughEllipse(88, 31, 18, 16, {
    seed: "b5-opt-pot:glass",
    stroke: "#23201C",
    strokeWidth: 1.6,
    fill: "#FBF7EE",
  }),
  ...roughEllipse(88, 42, 10, 8, {
    seed: "b5-opt-pot:knob",
    stroke: "#23201C",
    strokeWidth: 1.5,
    fill: "#F6D64A",
  }),
  ...roughLine(134, 82, 154, 68, { seed: "b5-opt-pot:spout1", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(154, 68, 155, 84, { seed: "b5-opt-pot:spout2", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(155, 84, 133, 96, { seed: "b5-opt-pot:spout3", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(42, 74, 20, 80, { seed: "b5-opt-pot:h1", stroke: "#23201C", strokeWidth: 2.2 }),
  ...roughLine(20, 80, 17, 128, { seed: "b5-opt-pot:h2", stroke: "#23201C", strokeWidth: 2.2 }),
  ...roughLine(17, 128, 44, 138, { seed: "b5-opt-pot:h3", stroke: "#23201C", strokeWidth: 2.2 }),
  ...roughLine(112, 80, 112, 142, { seed: "b5-opt-pot:sg1", stroke: "#23201C", strokeWidth: 1.5 }),
  ...roughLine(121, 80, 121, 142, { seed: "b5-opt-pot:sg2", stroke: "#23201C", strokeWidth: 1.5 }),
  ...roughLine(112, 142, 121, 142, { seed: "b5-opt-pot:sg3", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(112, 80, 121, 80, { seed: "b5-opt-pot:sg4", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(58, 104, 76, 86, { seed: "b5-opt-pot:sh1", stroke: "#6E675E", strokeWidth: 1 }),
  ...roughLine(68, 118, 90, 92, { seed: "b5-opt-pot:sh2", stroke: "#6E675E", strokeWidth: 1 }),
  ...roughLine(88, 112, 100, 98, { seed: "b5-opt-pot:sh3", stroke: "#6E675E", strokeWidth: 1 }),
  ...roughLine(22, 166, 154, 165, { seed: "b5-opt-pot:gr1", stroke: "#23201C", strokeWidth: 2 }),
  ...roughLine(28, 172, 148, 171, { seed: "b5-opt-pot:gr2", stroke: "#23201C", strokeWidth: 1.6 }),
  ...roughLine(48, 164, 48, 178, { seed: "b5-opt-pot:pr1", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughLine(70, 164, 70, 178, { seed: "b5-opt-pot:pr2", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughLine(92, 164, 92, 178, { seed: "b5-opt-pot:pr3", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughLine(114, 164, 114, 178, { seed: "b5-opt-pot:pr4", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughLine(136, 164, 136, 178, { seed: "b5-opt-pot:pr5", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughEllipse(88, 224, 100, 18, { seed: "b5-opt-pot:ring", stroke: "#23201C", strokeWidth: 1.8 }),
  ...roughEllipse(88, 224, 58, 10, { seed: "b5-opt-pot:ring2", stroke: "#6E675E", strokeWidth: 1.1 }),
];

const FLAME_INNER: RoughPath[] = roughLine(88, 222, 88, 186, {
  seed: "b5-opt-flame",
  stroke: "#F6D64A",
  strokeWidth: 2,
  roughness: 1.8,
});

const PILOT_RING: RoughPath[] = roughEllipse(88, 228, 12, 7, {
  seed: "b5-opt-flame:pilot",
  stroke: "#C8462F",
  strokeWidth: 1.6,
});

const TITLE_LINE: RoughPath[] = roughLine(2, 6, 258, 4, {
  seed: "b5-opt-chart",
  stroke: "#2F5D8C",
  strokeWidth: 1.6,
});

function SchedulePanel({
  variant,
  aria,
  points,
  ticks,
  peakX,
  peakCompact,
  playX,
  playY,
  showPlay,
  yPeakLabel,
}: {
  variant: "top" | "full";
  aria: string;
  points: string;
  ticks: { x: number; label: string; short?: string; anchor?: "start" | "middle" | "end"; mid?: boolean }[];
  peakX: number | null;
  peakCompact: string;
  playX: number;
  playY: number;
  showPlay: boolean;
  yPeakLabel: string;
}) {
  const ring = roughEllipse(5.5, 5.5, 11, 11, {
    seed: `b5-opt-playhead-${variant}`,
    stroke: "#C8462F",
    strokeWidth: 1.4,
    roughness: 1.6,
  });
  const peakAnchor = peakX !== null && peakX > 250 ? "end" : "start";
  const peakTx = peakX === null ? 0 : peakAnchor === "end" ? peakX - 4 : peakX + 4;

  return (
    <svg className="b5-opt-chart" viewBox="0 0 320 110" role="img" aria-label={aria}>
      <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={PAD_B} stroke="#23201C" strokeWidth="1.2" />
      <line x1={PAD_L} y1={PAD_B} x2={PAD_R} y2={PAD_B} stroke="#23201C" strokeWidth="1.2" />

      <line x1="31" y1={PAD_B} x2={PAD_L} y2={PAD_B} stroke="#23201C" strokeWidth="1" />
      <text x="29.5" y={PAD_B + 3} textAnchor="end" className="b5-opt-svgtext b5-opt-ytick">
        0
      </text>
      <line x1="31" y1={Y_PEAK} x2={PAD_L} y2={Y_PEAK} stroke="#23201C" strokeWidth="1" />
      <text x="29.5" y={Y_PEAK + 3} textAnchor="end" className="b5-opt-svgtext b5-opt-ytick">
        {yPeakLabel}
      </text>
      <text x="5" y="70" textAnchor="start" className="b5-opt-svgtext b5-opt-ylabel">
        lr
      </text>

      {ticks.map((t) => (
        <g key={t.label}>
          <line x1={t.x} y1={PAD_B} x2={t.x} y2={PAD_B + 4} stroke="#23201C" strokeWidth="1" />
          <text
            x={t.x}
            y={PAD_B + 13}
            textAnchor={t.anchor ?? "middle"}
            className={`b5-opt-svgtext b5-opt-xtick${t.short ? " b5-opt-has-short" : ""}${t.mid ? " b5-opt-tickmid" : ""}`}
          >
            {t.label}
          </text>
          {t.short && (
            <text
              x={t.x}
              y={PAD_B + 13}
              textAnchor={t.anchor ?? "middle"}
              className={`b5-opt-svgtext b5-opt-xtick-short${t.mid ? " b5-opt-tickmid" : ""}`}
            >
              {t.short}
            </text>
          )}
        </g>
      ))}

      {peakX !== null && (
        <>
          <line
            className="b5-opt-peakline"
            x1={peakX}
            y1={PAD_T}
            x2={peakX}
            y2={PAD_B}
            stroke="#6E675E"
            strokeWidth="1.1"
            strokeDasharray="3 3"
          />
          <text x={peakTx} y="23" textAnchor={peakAnchor} className="b5-opt-svgtext b5-opt-peakf">
            Peak
          </text>
          <text x={peakTx} y="23" textAnchor={peakAnchor} className="b5-opt-svgtext b5-opt-peakc">
            Peak {peakCompact}
          </text>
        </>
      )}

      <polyline
        className="b5-opt-line"
        pathLength={1}
        points={points}
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {showPlay && (
        <>
          <line
            className="b5-opt-playline"
            x1={0}
            x2={0}
            y1={PAD_T}
            y2={PAD_B}
            style={{ transform: `translateX(${playX}px)` }}
            stroke="#C8462F"
            strokeWidth="1.2"
            strokeDasharray="3 3"
          />
          <g
            className="b5-opt-playgroup"
            style={{ transform: `translate(${playX - 5.5}px, ${playY - 5.5}px)` }}
          >
            <RoughPaths paths={ring} />
            <circle cx="5.5" cy="5.5" r="3.2" fill="#C8462F" />
          </g>
        </>
      )}
    </svg>
  );
}

function scalePoints(pts: { x: number; y: number }[], peak: number, xMax: number): string {
  const yMax = peak * 1.08;
  return pts
    .map(({ x, y }) => {
      const sx = PAD_L + (x / xMax) * PLOT_W;
      const sy = PAD_T + (1 - y / yMax) * PLOT_H;
      return `${sx.toFixed(2)},${sy.toFixed(2)}`;
    })
    .join(" ");
}

export default function Ch5_2Optimizer() {
  const [peakUnits, setPeakUnits] = useState(10);
  const [warmup, setWarmup] = useState(10000);
  const [wd, setWd] = useState(0.01);
  const [warmupOn, setWarmupOn] = useState(true);
  const [decayOn, setDecayOn] = useState(true);
  const [step, setStep] = useState(10000);
  const [checkPick, setCheckPick] = useState<Phase | null>(null);
  const [status, setStatus] = useState("");

  const peak = peakUnits * 1e-5;
  const lr = lrAt(step, peak, warmup, decayOn, warmupOn);
  const phase = phaseAt(step, warmup, decayOn, warmupOn);
  const wdText = String(Number(wd.toFixed(3)));
  const flameScale = Math.max(0, Math.min(1, lr / peak));
  const flameH = 10 + 50 * flameScale;

  const yMax = peak * 1.08;
  const topPoints = scalePoints(schedulePoints(peak, warmup, decayOn, warmupOn, TOTAL, TOP_MAX), peak, TOP_MAX);
  const fullPoints = scalePoints(schedulePoints(peak, warmup, decayOn, warmupOn, TOTAL, TOTAL), peak, TOTAL);

  const hasJunction = warmupOn && warmup > 0;
  const topPeakX = hasJunction && warmup <= TOP_MAX ? PAD_L + (warmup / TOP_MAX) * PLOT_W : null;
  const fullPeakX = hasJunction && warmup <= TOTAL ? PAD_L + (warmup / TOTAL) * PLOT_W : null;

  const playTopX = PAD_L + (step / TOP_MAX) * PLOT_W;
  const playFullX = PAD_L + (step / TOTAL) * PLOT_W;
  const playY = PAD_T + (1 - lr / yMax) * PLOT_H;
  const showTopPlay = step <= TOP_MAX;

  const warmDesc = hasJunction
    ? `peak ${fmtLr(peak)} at step ${fmt(warmup)} after linear warm-up`
    : `constant peak ${fmtLr(peak)} from step 0 (no warm-up)`;
  const decayDesc = decayOn
    ? `then linear decay to 0 at step ${fmt(TOTAL)}`
    : "held constant (no decay)";
  const topAria = `Learning rate schedule, zoomed 0 to ${fmt(TOP_MAX)}: ${warmDesc}, ${decayDesc}; current lr ${fmtLr(lr)} at step ${fmt(step)} (${phase}).`;
  const fullAria = `Learning rate schedule, full 0 to ${fmt(TOTAL)}: ${warmDesc}, ${decayDesc}; current lr ${fmtLr(lr)} at step ${fmt(step)} (${phase}).`;

  const peakCompact = kLabel(warmup);

  const onCheck = (opt: Phase) => {
    setCheckPick(opt);
    setStatus(`${CHECK_FEEDBACK[opt]} ${REVEAL}`);
  };

  const checkCorrect = checkPick === "Peak";

  const topTicks = [
    { x: PAD_L, label: "0" },
    { x: PAD_L + PLOT_W / 2, label: "5,000", mid: true },
    { x: PAD_R, label: "10,000", anchor: "end" as const },
  ];
  const fullTicks = [
    { x: PAD_L, label: "0" },
    { x: PAD_L + PLOT_W / 2, label: "500,000", short: "500k", mid: true },
    { x: PAD_R, label: "1,000,000", short: "1M", anchor: "end" as const },
  ];

  return (
    <div className="b5-opt">
      <p className="b5-sr" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </p>

      <p className="b5-opt-prose">{PROSE}</p>

      <div className="b5-opt-top">
        <div className="b5-opt-perc">
          <svg className="b5-opt-percart" viewBox="0 0 176 236" aria-hidden="true" focusable="false">
            <Sketch paths={POT_PATHS} />
            <g
              className="b5-opt-flame"
              style={{ transform: `scaleY(${(flameH / 60).toFixed(4)})` }}
            >
              <path
                className="b5-opt-flame-out"
                d="M88 170 C74 186 64 202 68 216 C72 227 82 231 88 231 C94 231 104 227 108 216 C112 202 102 186 88 170 Z"
                fill="rgba(47,93,140,0.16)"
                stroke="#2F5D8C"
                strokeWidth="2"
                strokeLinejoin="round"
              />
              <path
                className="b5-opt-flame-in"
                d="M88 194 C81 203 78 213 82 220 C85 225 91 225 94 220 C98 213 95 203 88 194 Z"
                fill="#F6D64A"
                opacity="0.85"
              />
              <RoughPaths paths={FLAME_INNER} />
            </g>
            {flameScale === 0 && (
              <g className="b5-opt-pilot">
                <RoughPaths paths={PILOT_RING} />
              </g>
            )}
          </svg>
          <span className="b5-opt-flametag">flame = lr</span>
        </div>

        <div className="b5-opt-chartpaper">
          <span className="b5-opt-tape b5-opt-tape-a" aria-hidden="true" />
          <span className="b5-opt-tape b5-opt-tape-b" aria-hidden="true" />
          <h3 className="b5-opt-charttitle">learning rate · paper schedule</h3>
          <svg
            className="b5-opt-titleline"
            viewBox="0 0 260 10"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <RoughPaths paths={TITLE_LINE} />
          </svg>
          <span className="b5-opt-sticky">paper: Adam + L2 · build: AdamW</span>

          <div className="b5-opt-panel">
            <p className="b5-opt-panelcap">0 → 10,000</p>
            <SchedulePanel
              variant="top"
              aria={topAria}
              points={topPoints}
              ticks={topTicks}
              peakX={topPeakX}
              peakCompact={peakCompact}
              playX={playTopX}
              playY={playY}
              showPlay={showTopPlay}
              yPeakLabel={fmtLr(peak)}
            />
          </div>

          <div className="b5-opt-panel">
            <p className="b5-opt-panelcap">0 → 1,000,000</p>
            <SchedulePanel
              variant="full"
              aria={fullAria}
              points={fullPoints}
              ticks={fullTicks}
              peakX={fullPeakX}
              peakCompact={peakCompact}
              playX={playFullX}
              playY={playY}
              showPlay
              yPeakLabel={fmtLr(peak)}
            />
          </div>

          <div className="b5-opt-phases">
            {warmupOn && warmup > 0 && <span className="b5-opt-phase">Warm-up</span>}
            <span className="b5-opt-phase">Peak</span>
            {decayOn && <span className="b5-opt-phase">Decay</span>}
            <span className="b5-opt-phase">End</span>
          </div>
        </div>
      </div>

      <div className="b5-opt-controls">
        <div className="b5-opt-sliders" role="group" aria-label="rate sliders">
          <div className="b5-opt-slider">
            <Slider
              id="b5-opt-peak"
              label="Peak lr"
              min={1}
              max={50}
              step={1}
              value={peakUnits}
              onChange={(v) => setPeakUnits(Number(v))}
              minLabel="1e-5"
              maxLabel="5e-4"
              valueText={fmtLr(peakUnits * 1e-5)}
            />
          </div>
          <div className="b5-opt-slider">
            <Slider
              id="b5-opt-warmup"
              label="Warmup"
              min={0}
              max={20000}
              step={1000}
              value={warmup}
              onChange={(v) => setWarmup(Number(v))}
              minLabel="0"
              maxLabel="20,000"
              valueText={`${fmt(warmup)} steps`}
            />
          </div>
          <div className="b5-opt-slider">
            <Slider
              id="b5-opt-wd"
              label="Weight decay"
              min={0}
              max={0.05}
              step={0.005}
              value={wd}
              onChange={(v) => setWd(Number(v))}
              minLabel="0"
              maxLabel="0.05"
              valueText={wdText}
            />
          </div>
        </div>

        <div className="b5-opt-toggles" role="group" aria-label="schedule switches">
          <div className="b5-opt-switch">
            <span className="b5-opt-caption">Warmup</span>
            <div className="b5-opt-switchrow">
              <Toggle
                id="b5-opt-warmup-toggle"
                label="Warmup ramp"
                checked={warmupOn}
                onChange={setWarmupOn}
                offText="Off"
                onText="On"
              />
            </div>
          </div>
          <div className="b5-opt-switch">
            <span className="b5-opt-caption">Decay</span>
            <div className="b5-opt-switchrow">
              <Toggle
                id="b5-opt-decay"
                label="Decay after peak"
                checked={decayOn}
                onChange={setDecayOn}
                offText="Off"
                onText="On"
              />
            </div>
          </div>
        </div>

        <div className="b5-opt-steprow">
          <Slider
            id="b5-opt-step"
            label="Step"
            min={0}
            max={TOTAL}
            step={10000}
            value={step}
            onChange={(v) => setStep(Number(v))}
            minLabel="0"
            maxLabel={fmt(TOTAL)}
            valueText={`step ${fmt(step)}, lr ${fmtLr(lr)}, ${phase}`}
          />
        </div>
      </div>

      <p className="b5-opt-readout">
        lr {fmtLr(lr)} · step {fmt(step)} · {phase}
      </p>

      <div className="b5-opt-bottom">
        <div className="b5-opt-toyside">
          <MarginNote tone="pencil">no gradient clipping in the paper</MarginNote>
          <div className="b5-opt-toy">
            <span className="b5-opt-toytape" aria-hidden="true" />
            <p className="b5-opt-toyline">
              one decoupled AdamW step (toy lr 0.05, g 0.5, w 1.0) → w {toyW(wd).toFixed(4)}
            </p>
            <p className="b5-opt-toylabel">toy lr 0.05, g 0.5</p>
          </div>
        </div>
      </div>

      <section className="b5-opt-check" aria-label="Check yourself">
        <p className="b5-opt-prompt">Tap the phase where the learning rate is highest.</p>
        <div className="b5-opt-checkstrip">
          {PHASES.map((opt) => (
            <button key={opt} type="button" className="b5-opt-checkbtn" onClick={() => onCheck(opt)}>
              <span className="b5-opt-checklabel">{opt}</span>
              {checkCorrect && opt === "Peak" && (
                <svg className="b5-opt-tickstamp" viewBox="0 0 56 56" aria-hidden="true" focusable="false">
                  <Sketch
                    paths={roughEllipse(28, 28, 46, 46, {
                      seed: "b5-opt-tick",
                      stroke: "#275A3A",
                      strokeWidth: 2.4,
                      fill: "#BFE3C6",
                    })}
                  />
                  <path
                    d="M16 29 L24.5 38 L41 17"
                    fill="none"
                    stroke="#275A3A"
                    strokeWidth="3.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              )}
            </button>
          ))}
        </div>
        {checkPick !== null && (
          <div className="b5-opt-feedbackwrap">
            <p className={`b5-opt-feedback ${checkCorrect ? "b5-is-good" : "b5-is-nudge"}`}>
              {CHECK_FEEDBACK[checkPick]}
            </p>
            <p className={`b5-opt-reveal ${checkCorrect ? "b5-is-ink" : "b5-is-pencil"}`}>{REVEAL}</p>
          </div>
        )}
      </section>

      <CodeBlock code={OPT_CODE} label="optimizer.py" output={OPT_OUT} className="b5-opt-code" />
    </div>
  );
}
