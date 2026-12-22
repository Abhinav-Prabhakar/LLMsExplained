import { useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Sketch } from "../../../components/Doodle";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  MintTick,
  PointNote,
  PRESETS,
  TOTAL,
  buildCurve,
  clamp,
  fmtLr,
  ledgerAt,
  lrAt,
  type PresetKey,
} from "./parts";
import "./lesson.css";

const OPTIM_CODE = `# optim.py — warmup + cosine clock, then one decoupled AdamW step
import math
import numpy as np
def lr_at(step, peak, warmup, total):
    if step < warmup:
        return peak * step / warmup                      # linear warmup from 0
    x = (step - warmup) / (total - warmup)               # 0 -> 1 down the cosine
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))

def adamw(w, m, v, g, t, lr, wd, b1=0.9, b2=0.95, eps=1e-8):
    m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g   # momentum, variance
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)              # bias correction
    w = w * (1 - lr * wd)                                      # decoupled weight decay
    return w - lr * mh / (np.sqrt(vh) + eps), m, v

w, m, v = adamw(1.0, 0.0, 0.0, 0.5, 1, lr_at(40, 3e-4, 40, 700), 0.1)
print("lr:", [round(lr_at(s, 3e-4, 40, 700), 6) for s in (0, 20, 40, 700)])
print(f"w={w:.4f} m={m:.4f} v={v:.4f}")`;

const OPTIM_OUT = `lr: [0.0, 0.00015, 0.0003, 3e-05]
w=0.9997 m=0.0500 v=0.0125`;

const TILE_OPTIONS = ["0", "3e-4", "3e-5"] as const;
type TileOption = (typeof TILE_OPTIONS)[number];

const TILE_CORRECT = "Right: peak × 0 / warmup = 0. A warmup always starts from zero.";
const TILE_NUDGE: Record<TileOption, string> = {
  "0": "",
  "3e-4": "3e-4 is the peak: warmup starts at zero.",
  "3e-5": "3e-5 is the cosine floor, not the starting point.",
};
const TILE_REVEAL = "lr(step) = peak × step / warmup while step < warmup, so lr(0) = 0.";

/* ---------- chart geometry (viewBox 0 0 416 230) ---------- */
const CW = 416;
const CH = 230;
const PADL = 64;
const PADR = 10;
const PADT = 14;
const PADB = 38;
const PLOTW = CW - PADL - PADR;
const PLOTH = CH - PADT - PADB;

function xScale(step: number) {
  return PADL + (step / TOTAL) * PLOTW;
}
function yScale(lr: number, yMax: number) {
  return PADT + (1 - lr / yMax) * PLOTH;
}

/* ---------- kiln art paths ---------- */
const KILN_MORTAR = [
  ...roughLine(22, 112, 70, 112, { seed: "ll5-kiln-brick-1", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(78, 112, 126, 112, { seed: "ll5-kiln-brick-2", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(22, 130, 50, 130, { seed: "ll5-kiln-brick-3", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(98, 130, 126, 130, { seed: "ll5-kiln-brick-4", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(22, 148, 46, 148, { seed: "ll5-kiln-brick-5", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(102, 148, 126, 148, { seed: "ll5-kiln-brick-6", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(22, 168, 48, 168, { seed: "ll5-kiln-brick-7", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(100, 168, 126, 168, { seed: "ll5-kiln-brick-8", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(22, 190, 52, 190, { seed: "ll5-kiln-brick-9", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
  ...roughLine(60, 86, 88, 86, { seed: "ll5-kiln-brick-10", stroke: "#6e675e", strokeWidth: 1.3, roughness: 1.2 }),
];

const KILN_EMBERS = [
  ...roughLine(62, 196, 86, 196, { seed: "ll5-kiln-ember-1", stroke: "#c8462f", strokeWidth: 2.4, roughness: 1.4 }),
  ...roughLine(60, 190, 76, 184, { seed: "ll5-kiln-ember-2", stroke: "#c8462f", strokeWidth: 1.8, roughness: 1.4 }),
  ...roughLine(88, 190, 74, 184, { seed: "ll5-kiln-ember-3", stroke: "#c8462f", strokeWidth: 1.8, roughness: 1.4 }),
  ...roughLine(68, 180, 80, 174, { seed: "ll5-kiln-ember-4", stroke: "#c8462f", strokeWidth: 1.6, roughness: 1.4 }),
  ...roughLine(70, 172, 78, 172, { seed: "ll5-kiln-ember-5", stroke: "#c8462f", strokeWidth: 1.4, roughness: 1.4 }),
];

const PYRO_RIM = roughEllipse(32, 32, 56, 56, {
  seed: "ll5-kiln-dial",
  stroke: "#23201c",
  strokeWidth: 2.2,
  roughness: 1.1,
});

function polar(cx: number, cy: number, r: number, deg: number) {
  const a = (deg * Math.PI) / 180;
  return { x: cx + Math.sin(a) * r, y: cy - Math.cos(a) * r };
}

const PYRO_TICKS = [-120, -60, 0, 60, 120].flatMap((deg) => {
  const a = polar(32, 32, 23.5, deg);
  const b = polar(32, 32, 27, deg);
  return roughLine(a.x, a.y, b.x, b.y, {
    seed: `ll5-kiln-dialtick-${deg}`,
    stroke: "#6e675e",
    strokeWidth: 1.2,
    roughness: 0.6,
  });
});

function PyroDial({ lr }: { lr: number }) {
  const angle = -120 + clamp(lr / 5e-3, 0, 1) * 240;
  const zero = polar(32, 32, 17.5, -120);
  const top = polar(32, 32, 18.5, 120);
  return (
    <svg className="ll5-kiln-pyro-dial" viewBox="0 0 64 64" aria-hidden="true" focusable="false">
      <circle cx="32" cy="32" r="28" fill="rgba(246,214,74,0.24)" />
      <Sketch paths={PYRO_RIM} />
      <g className="ll5-kiln-pyro-ticks">
        <Sketch paths={PYRO_TICKS} />
      </g>
      <text x={zero.x + 1} y={zero.y + 7} className="ll5-kiln-pyro-scale" textAnchor="middle">
        0
      </text>
      <text x={top.x - 2} y={top.y + 9} className="ll5-kiln-pyro-scale" textAnchor="middle">
        5e-3
      </text>
      <g
        className="ll5-kiln-pyro-needle"
        style={{ transform: `rotate(${angle}deg)` }}
      >
        <line x1="32" y1="32" x2="32" y2="14" stroke="#23201c" strokeWidth="2.6" strokeLinecap="round" />
      </g>
      <circle cx="32" cy="32" r="4.4" fill="#f6d64a" stroke="#23201c" strokeWidth="1.5" />
    </svg>
  );
}

function UprightCone({ x, y, seed }: { x: number; y: number; seed: string }) {
  return (
    <g>
      <polygon points={`${x},${y - 14} ${x - 5},${y + 1} ${x + 5},${y + 1}`} fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" />
      <line x1={x} y1={y - 10} x2={x} y2={y - 1} stroke="#6e675e" strokeWidth="1" strokeDasharray="2 2" />
      <RoughConeLine x={x} y={y} seed={seed} />
    </g>
  );
}
function RoughConeLine({ x, y, seed }: { x: number; y: number; seed: string }) {
  return (
    <g>
      <Sketch
        paths={roughLine(x - 4, y + 1, x + 4, y + 1, {
          seed,
          stroke: "#23201c",
          strokeWidth: 1.6,
          roughness: 0.9,
        })}
      />
    </g>
  );
}

export default function Ch5_2AdamW() {
  const reduced = usePrefersReducedMotion();
  const [entered, setEntered] = useState(reduced);
  const [peakUnits, setPeakUnits] = useState(30);
  const [warmup, setWarmup] = useState(40);
  const [step, setStep] = useState(40);
  const [tilePick, setTilePick] = useState<TileOption | null>(null);
  const [status, setStatus] = useState({ text: "", tick: 0 });
  const [chartW, setChartW] = useState(416);

  const sliderRowRef = useRef<HTMLDivElement>(null);
  const scrubRef = useRef<HTMLInputElement>(null);
  const chartRef = useRef<HTMLDivElement>(null);

  const preset: PresetKey | null =
    peakUnits === PRESETS.tiny.peakUnits && warmup === PRESETS.tiny.warmup
      ? "tiny"
      : peakUnits === PRESETS.llama.peakUnits && warmup === PRESETS.llama.warmup
        ? "llama"
        : null;
  const lastPresetRef = useRef<PresetKey>("tiny");
  if (preset) lastPresetRef.current = preset;
  const params = PRESETS[preset ?? lastPresetRef.current];
  const peak = peakUnits * 1e-4;
  const lr = lrAt(step, peak, warmup, TOTAL);
  const yMax = peak * 1.08;
  const ledger = useMemo(
    () => ledgerAt(peak, warmup, TOTAL, params.wd, params.b2, step),
    [peak, warmup, step, params.wd, params.b2]
  );

  useEffect(() => {
    if (reduced) {
      setEntered(true);
      return;
    }
    const t = window.setTimeout(() => setEntered(true), 30);
    return () => window.clearTimeout(t);
  }, [reduced]);

  useEffect(() => {
    const el = chartRef.current;
    if (!el) return;
    const measure = () => setChartW(el.clientWidth);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const row = sliderRowRef.current;
    const peakInput = row?.querySelector<HTMLInputElement>("#ll5-kiln-peak");
    const warmInput = row?.querySelector<HTMLInputElement>("#ll5-kiln-warmup");
    const scrub = scrubRef.current;
    if (!peakInput || !warmInput || !scrub) return;

    const onSliderRelease = () => {
      const units = Number(peakInput.value);
      const w = Number(warmInput.value);
      const s = Number(scrub.value);
      const key =
        units === PRESETS.tiny.peakUnits && w === PRESETS.tiny.warmup
          ? "tiny"
          : units === PRESETS.llama.peakUnits && w === PRESETS.llama.warmup
            ? "llama"
            : null;
      const name = key ? PRESETS[key].name : "custom";
      const p = units * 1e-4;
      setStatus((prev) => ({
        text: `${name}, peak ${fmtLr(p)}, warmup ${w}, step ${s}, lr ${fmtLr(lrAt(s, p, w, TOTAL))}`,
        tick: prev.tick + 1,
      }));
    };

    const onScrubRelease = () => {
      const s = Number(scrub.value);
      const p = Number(peakInput.value) * 1e-4;
      const w = Number(warmInput.value);
      setStatus((prev) => ({
        text: `step ${s}, lr ${fmtLr(lrAt(s, p, w, TOTAL))}`,
        tick: prev.tick + 1,
      }));
    };

    peakInput.addEventListener("change", onSliderRelease);
    warmInput.addEventListener("change", onSliderRelease);
    scrub.addEventListener("change", onScrubRelease);
    return () => {
      peakInput.removeEventListener("change", onSliderRelease);
      warmInput.removeEventListener("change", onSliderRelease);
      scrub.removeEventListener("change", onScrubRelease);
    };
  }, []);

  const announce = (text: string) => setStatus((s) => ({ text, tick: s.tick + 1 }));

  const applyPreset = (key: PresetKey) => {
    const p = PRESETS[key];
    const newPeak = p.peakUnits * 1e-4;
    setPeakUnits(p.peakUnits);
    setWarmup(p.warmup);
    announce(
      `${p.name}, peak ${fmtLr(newPeak)}, warmup ${p.warmup}, step ${step}, lr ${fmtLr(lrAt(step, newPeak, p.warmup, TOTAL))}`
    );
  };

  const chooseTile = (opt: TileOption) => {
    setTilePick(opt);
    announce(`${opt === "0" ? TILE_CORRECT : TILE_NUDGE[opt]} ${TILE_REVEAL}`);
  };

  const curve = buildCurve(peak, warmup, TOTAL);
  const curvePoints = curve
    .map((p) => `${xScale(p.step).toFixed(2)},${yScale(p.lr, yMax).toFixed(2)}`)
    .join(" ");

  const shownStep = entered ? step : 0;
  const shownLr = entered ? lr : lrAt(0, peak, warmup, TOTAL);
  const xNow = xScale(shownStep);
  const yNow = yScale(shownLr, yMax);
  const warmX0 = xScale(0);
  const warmX1 = xScale(warmup);
  const warmW = warmX1 - warmX0;
  const warmLabelX = warmW > 48 ? (warmX0 + warmX1) / 2 : warmX1 + 4;
  const warmLabelAnchor = warmW > 48 ? "middle" : "start";

  const xPeak = xScale(warmup);
  const yPeak = yScale(peak, yMax);
  const yFloor = yScale(0.1 * peak, yMax);
  const xEnd = xScale(TOTAL);

  const tagWidth = chartW < 320 ? 122 : chartW < 380 ? 132 : 148;
  const flipTag = (xNow / CW) * chartW + 12 + tagWidth > chartW - 2;

  const xTicks = [0, TOTAL / 2, TOTAL];

  const solved = tilePick === "0";
  const lrText = fmtLr(lr);
  const peakText = fmtLr(peak);

  return (
    <div className="ll5-root ll5-kiln">
      <div className="ll5-prose">
        <p>
          Learning rate is kiln heat: too hot at first and the first nudge overshoots. Llama 3 warms
          up linearly, then cools on a cosine to 0.1× peak.
        </p>
        <p>
          AdamW keeps two notebooks: m, average slope, and v, average squared slope. Their
          bias-corrected ratio sets the stride; decoupled decay shrinks the weight.
        </p>
      </div>

      <section className="ll5-kiln-scene" aria-label="Kiln and pyrometer chart">
        <div className="ll5-kiln-stage">
          <div className="ll5-kiln-side">
            <svg className="ll5-kiln-art" viewBox="0 0 172 230" aria-hidden="true" focusable="false">
              <path
                d="M18 204 V96 C18 60 44 38 74 38 C104 38 130 60 130 96 V204 Z"
                fill="#f4eee0"
                stroke="#23201c"
                strokeWidth="2.4"
              />
              <g className="ll5-kiln-bricks">
                <Sketch paths={KILN_MORTAR} />
              </g>
              <path
                d="M56 204 V158 C56 143 64 136 74 136 C84 136 92 143 92 158 V204 Z"
                fill="#2c2822"
                stroke="#23201c"
                strokeWidth="2"
              />
              <g className="ll5-kiln-embers">
                <Sketch paths={KILN_EMBERS} />
              </g>
              <line x1="32" y1="118" x2="116" y2="118" stroke="#23201c" strokeWidth="2.4" />
              <line x1="38" y1="121" x2="110" y2="121" stroke="#6e675e" strokeWidth="1.2" />
              {/* upright, leaning, slumped cone */}
              <polygon points="48,117 43,117 48,100" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.5" />
              <g transform="rotate(18 74 117)">
                <polygon points="74,117 69,117 74,101" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.5" />
              </g>
              <path d="M94 117 Q101 104 109 117 Z" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.5" />
              <text x="26" y="26" className="ll5-kiln-svghand">
                kiln
              </text>
              <text x="24" y="224" className="ll5-kiln-svghand ll5-kiln-conenote">
                cones bend at heat
              </text>
            </svg>

            <svg className="ll5-kiln-glyph" viewBox="0 0 64 64" aria-hidden="true" focusable="false">
              <path
                d="M7 57 V27 C7 14 17 7 32 7 C47 7 57 14 57 27 V57 Z"
                fill="#f4eee0"
                stroke="#23201c"
                strokeWidth="2.4"
              />
              <path d="M23 57 V42 C23 34 27 31 32 31 C37 31 41 34 41 42 V57 Z" fill="#2c2822" stroke="#23201c" strokeWidth="2" />
              <line x1="14" y1="32" x2="50" y2="32" stroke="#6e675e" strokeWidth="1.4" />
              <line x1="14" y1="44" x2="23" y2="44" stroke="#6e675e" strokeWidth="1.4" />
              <line x1="41" y1="44" x2="50" y2="44" stroke="#6e675e" strokeWidth="1.4" />
              <line x1="27" y1="53" x2="34" y2="49" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
              <line x1="30" y1="55" x2="37" y2="51" stroke="#c8462f" strokeWidth="2" strokeLinecap="round" />
              <line x1="25" y1="50" x2="31" y2="47" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" />
            </svg>

            <div className="ll5-kiln-pyro">
              <PyroDial lr={shownLr} />
              <span className="ll5-kiln-pyrolabel">lr</span>
              <span className="ll5-kiln-pyroval">{lrText}</span>
            </div>
          </div>

          <div className="ll5-kiln-chartwrap" ref={chartRef}>
            <svg
              className="ll5-kiln-chart"
              viewBox={`0 0 ${CW} ${CH}`}
              role="img"
              aria-label={`learning-rate schedule, current step ${step}, lr ${lrText}`}
            >
              {warmup > 0 && (
                <g>
                  <rect
                    className="ll5-kiln-band"
                    x={warmX0}
                    y={PADT}
                    width={Math.max(0, warmW)}
                    height={PLOTH}
                    fill="rgba(246,214,74,0.46)"
                  />
                  <text
                    x={warmLabelX}
                    y={PADT + 44}
                    textAnchor={warmLabelAnchor}
                    className="ll5-kiln-svghand"
                  >
                    warmup
                  </text>
                </g>
              )}

              <line
                x1={PADL}
                y1={yScale(0, yMax)}
                x2={PADL + PLOTW}
                y2={yScale(0, yMax)}
                stroke="#d8cfbe"
                strokeWidth="1"
                strokeDasharray="2 4"
              />
              <text x={PADL - 6} y={yScale(0, yMax) + 3.5} textAnchor="end" className="ll5-kiln-svgtext">
                0
              </text>

              <line x1={PADL} y1={PADT} x2={PADL} y2={PADT + PLOTH} stroke="#23201c" strokeWidth="1.8" />
              <line
                x1={PADL}
                y1={PADT + PLOTH}
                x2={PADL + PLOTW}
                y2={PADT + PLOTH}
                stroke="#23201c"
                strokeWidth="1.8"
              />

              {xTicks.map((s, i) => {
                const x = xScale(s);
                return (
                  <g key={s}>
                    <line
                      x1={x}
                      y1={PADT + PLOTH}
                      x2={x}
                      y2={PADT + PLOTH + 4}
                      stroke="#23201c"
                      strokeWidth="1.5"
                    />
                    <text
                      x={x}
                      y={PADT + PLOTH + 17}
                      textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
                      className="ll5-kiln-svgtext"
                    >
                      {s}
                    </text>
                  </g>
                );
              })}

              {/* peak tick label */}
              <line
                x1={PADL - 4}
                y1={yPeak}
                x2={PADL}
                y2={yPeak}
                stroke="#23201c"
                strokeWidth="1.4"
              />
              <text x={PADL - 6} y={yPeak + 3.5} textAnchor="end" className="ll5-kiln-svgtext">
                {peakText}
              </text>

              <text x="12" y="18" className="ll5-kiln-svgtext ll5-kiln-axisname">
                lr
              </text>
              <text
                x={PADL + PLOTW}
                y={PADT + PLOTH + 30}
                textAnchor="end"
                className="ll5-kiln-svgtext ll5-kiln-axisname"
              >
                step
              </text>

              {/* dashed floor and label */}
              <line
                x1={PADL}
                y1={yFloor}
                x2={PADL + PLOTW}
                y2={yFloor}
                stroke="#6e675e"
                strokeWidth="1.5"
                strokeDasharray="5 4"
              />
              <text x={PADL + 6} y={yFloor - 4} className="ll5-kiln-svghand ll5-kiln-floorlabel">
                0.1 × peak
              </text>

              {/* warmup highlighter already drawn as band; curve */}
              <polyline
                className="ll5-kiln-curve"
                points={curvePoints}
                fill="none"
                stroke="#2f5d8c"
                strokeWidth="2.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                pathLength={1}
              />

              <text
                x={PADL + PLOTW * 0.46}
                y={yScale(peak * 0.72, yMax) - 10}
                className="ll5-kiln-svghand ll5-kiln-curvenote"
              >
                cosine to 0.1 × peak
              </text>

              {/* ceramic cone markers */}
              <UprightCone x={xPeak} y={yPeak} seed="ll5-kiln-cone-peak" />
              <text
                x={xPeak}
                y={PADT - 4}
                textAnchor="middle"
                className="ll5-kiln-svghand"
              >
                peak
              </text>

              <g transform={`translate(${xEnd - 12} ${yFloor}) rotate(72)`}>
                <polygon points="0,-14 -5,1 5,1" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" />
                <line x1="0" y1="-10" x2="0" y2="-1" stroke="#6e675e" strokeWidth="1" strokeDasharray="2 2" />
              </g>
              <text
                x={xEnd}
                y={Math.min(PADT + PLOTH - 2, yFloor + 13)}
                textAnchor="end"
                className="ll5-kiln-svghand"
              >
                floor 0.1×
              </text>

              {/* firing line and nib */}
              <g
                className="ll5-kiln-fireline"
                style={{ transform: `translateX(${xNow}px)` }}
              >
                <line
                  x1="0"
                  y1={PADT}
                  x2="0"
                  y2={PADT + PLOTH}
                  stroke="#c8462f"
                  strokeWidth="1.8"
                  strokeDasharray="5 4"
                />
              </g>
              <g
                className="ll5-kiln-nib"
                style={{ transform: `translate(${xNow}px, ${yNow}px)` }}
              >
                <polygon points="0,0 -5.5,-11 5.5,-11" fill="#c8462f" stroke="#23201c" strokeWidth="1.2" />
              </g>
            </svg>

            <span
              className={`ll5-kiln-charttag${flipTag ? " ll5-is-flip" : ""}`}
              style={{
                left: `${(xNow / CW) * 100}%`,
                top: `${(yNow / CH) * 100}%`,
              }}
            >
              step {step} · lr {lrText}
            </span>
          </div>
        </div>

        <div className="ll5-kiln-presets">
          {(Object.keys(PRESETS) as PresetKey[]).map((key) => {
            const label = key === "tiny" ? "Tiny lab" : "Llama 3-style · peak 3e-4";
            const constLine =
              key === "tiny"
                ? "β1 0.9 · β2 0.999 · eps 1e-8 · wd 0.01"
                : "β1 0.9 · β2 0.95 · eps 1e-8 · wd 0.1";
            return (
              <div key={key} className="ll5-kiln-presetitem">
                <button
                  type="button"
                  className="ll5-kiln-preset"
                  aria-pressed={preset === key}
                  onClick={() => applyPreset(key)}
                >
                  {label}
                </button>
                <span className="ll5-kiln-constants">{constLine}</span>
                {key === "llama" && (
                  <MarginNote tone="pencil" className="ll5-kiln-warmnote">
                    8B warmup count not published
                  </MarginNote>
                )}
              </div>
            );
          })}
        </div>

        <div className="ll5-kiln-sliders" ref={sliderRowRef}>
          <div className="ll5-kiln-slider">
            <Slider
              id="ll5-kiln-peak"
              label="peak LR"
              min={1}
              max={50}
              step={1}
              value={peakUnits}
              onChange={(v) => setPeakUnits(clamp(Math.round(v), 1, 50))}
              minLabel="1e-4"
              maxLabel="5e-3"
              valueText={fmtLr(peakUnits * 1e-4)}
            />
          </div>
          <div className="ll5-kiln-slider">
            <Slider
              id="ll5-kiln-warmup"
              label="warmup"
              min={0}
              max={140}
              step={5}
              value={warmup}
              onChange={(v) => setWarmup(clamp(Math.round(v), 0, 140))}
              minLabel="0"
              maxLabel="140"
              valueText={`${warmup} steps`}
            />
          </div>
        </div>

        <div className="ll5-kiln-scrubzone">
          <div className="ll5-kiln-scrubwrap">
            <input
              ref={scrubRef}
              type="range"
              className="ll5-kiln-scrubber"
              aria-label="step"
              min={0}
              max={TOTAL}
              step={1}
              value={step}
              aria-valuetext={`step ${step}, lr ${lrText}`}
              onChange={(e) => setStep(clamp(Number(e.target.value), 0, TOTAL))}
            />
            <div className="ll5-kiln-scrubticks" aria-hidden="true">
              {[0, TOTAL / 2, TOTAL].map((s) => (
                <span key={s} className="ll5-kiln-scrubtick" style={{ left: `${(s / TOTAL) * 100}%` }}>
                  {s}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="ll5-kiln-ledger">
          <span className="ll5-kiln-paperclip" aria-hidden="true" />
          <p className="ll5-kiln-ledgerline">
            ledger · toy weight g_f[0] · start 1.0000 · grad 0.50
          </p>
          <p className="ll5-kiln-ledgerline ll5-kiln-ledgerlive">
            after step {step} · lr {lrText} · w {ledger.w.toFixed(4)} · m {ledger.m.toFixed(4)} · v{" "}
            {ledger.v.toFixed(6)}
          </p>
          <MarginNote tone="pencil" className="ll5-kiln-ledgernote">
            update k uses lr(k)
          </MarginNote>
        </div>

        <div className="ll5-kiln-check">
          <p className="ll5-kiln-checkprompt">With warmup, what is the learning rate at step 0?</p>
          <div className="ll5-kiln-tiles" role="group" aria-label="Clay tiles">
            {TILE_OPTIONS.map((opt) => (
              <button
                key={opt}
                type="button"
                className="ll5-kiln-tile"
                aria-pressed={tilePick === opt}
                onClick={() => chooseTile(opt)}
              >
                <svg className="ll5-kiln-tilecone" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                  <polygon points="12,3 5,21 19,21" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.6" />
                  <line x1="12" y1="7" x2="12" y2="18" stroke="#6e675e" strokeWidth="1" strokeDasharray="2 2" />
                </svg>
                <span className="ll5-kiln-tileval">{opt}</span>
                {solved && opt === "0" && <MintTick className="ll5-kiln-tiletick" />}
              </button>
            ))}
          </div>
          {tilePick !== null && (
            <>
              {solved ? (
                <p className="ll5-kiln-feedback ll5-is-good">
                  <MintTick className="ll5-kiln-fbtick" />
                  <span>{TILE_CORRECT}</span>
                </p>
              ) : (
                <p className="ll5-kiln-feedback ll5-is-nudge">
                  <span>{TILE_NUDGE[tilePick]}</span>
                </p>
              )}
              <p className={`ll5-kiln-reveal${solved ? " ll5-is-ink" : " ll5-is-pencil"}`}>
                {TILE_REVEAL}
              </p>
            </>
          )}
        </div>
      </section>

      <div className="ll5-prose ll5-prose-tight">
        <p>
          Scrub the firing line. Tiny lab peaks at 3e-3; the Llama 3-style preset uses the published
          3e-4 peak. The 8B warmup count is unpublished: set that dial yourself.
        </p>
      </div>

      <p className="ll5-bridge">Slopes become steps. Next: press play on the real run.</p>

      <PointNote>
        Point at <Py>w = w * (1 - lr * wd)</Py> (decoupled weight decay acts on the weight itself
        before the gradient step — it is never added to the gradient) and{" "}
        <Py>peak * step / warmup</Py> (linear warmup starts at 0, so step 0 has learning rate 0; the
        cosine branch settles at <Py>0.1 × peak</Py>).
      </PointNote>
      <CodeBlock
        code={OPTIM_CODE}
        label="optim.py"
        highlightLines={[6, 13]}
        output={OPTIM_OUT}
        className="ll5-code"
      />

      <p role="status" aria-live="polite" aria-atomic="true" className="ll5-sr-only">
        <span key={status.tick}>{status.text}</span>
      </p>
    </div>
  );
}
