import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { Sketch } from "../../../components/Doodle";
import { roughArrow, roughEllipse, roughLine } from "../../../lib/rough";
import { CANONICAL, LLAMA3_8B, TINY } from "../../data";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  DLOGITS,
  GATE_P1,
  GQA_MERGE,
  MintTick,
  PointNote,
  RMS_TOY,
  Rough,
  clamp,
  fmtSigned3,
  useRangeRelease,
} from "./parts";
import "./lesson.css";

const BACKPROP_CODE = `# backprop.py — blame at the logits, and a local slope for the gate
import numpy as np

logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])   # (6,) canonical row
target = 0                                           # " quiet"
z = logits - logits.max()
probs = np.exp(z) / np.exp(z).sum()                  # (6,)
dlogits = probs.copy()
dlogits[target] -= 1.0                               # (6,) p - one-hot

def silu(z):
    s = 1.0 / (1.0 + np.exp(-z))                     # keep sigmoid in s
    return z * s, s * (1.0 + z * (1.0 - s))          # value, derivative

z0, eps = 1.0, 1e-6
num = (silu(z0 + eps)[0] - silu(z0 - eps)[0]) / (2 * eps)   # numerical slope
print("dlogits", np.round(dlogits, 3))
print(f"silu'(1.0) slope={silu(z0)[1]:.4f} numeric={num:.4f}")`;

const BACKPROP_OUT = `dlogits [-0.576  0.257  0.156  0.086  0.052  0.026]
silu'(1.0) slope=0.9277 numeric=0.9277`;

type ValveId = "gqa" | "norm" | "gate" | "up" | "add";

const VALVE_ORDER: ValveId[] = ["gqa", "norm", "gate", "up", "add"];
const VALVE_NAMES: Record<ValveId, string> = {
  gqa: "GQA",
  norm: "RMSNorm",
  gate: "SiLU gate",
  up: "up path",
  add: "add",
};

const P3 = CANONICAL.probs[0].toFixed(3);
const RIGHT_CHIP = DLOGITS[0].toFixed(3);
const CHIPS = [RIGHT_CHIP, `+${P3}`, `+${Math.abs(DLOGITS[0]).toFixed(3)}`] as const;
const REVEAL_LINE = `dlogits(" quiet") = p - 1 = ${P3} - 1 = ${RIGHT_CHIP}; the other five stay +p.`;

function chipFeedback(chip: string): string {
  if (chip === RIGHT_CHIP) {
    return `Right: ${P3} - 1 = ${RIGHT_CHIP}; a negative gradient means gradient descent raises quiet's logit.`;
  }
  if (chip === CHIPS[1]) return `${P3} is only p; the target also subtracts 1.`;
  return `Subtract 1 from ${P3}: the sign goes negative.`;
}

/* ---------- geometry helpers ---------- */
function polar(cx: number, cy: number, r: number, deg: number) {
  const a = (deg * Math.PI) / 180;
  return { x: cx + Math.sin(a) * r, y: cy - Math.cos(a) * r };
}

function arcPath(cx: number, cy: number, r: number, startDeg: number, endDeg: number) {
  const a = polar(cx, cy, r, startDeg);
  const b = polar(cx, cy, r, endDeg);
  const large = Math.abs(endDeg - startDeg) > 180 ? 1 : 0;
  return `M ${a.x} ${a.y} A ${r} ${r} 0 ${large} 1 ${b.x} ${b.y}`;
}

/* ---------- header pipe art ---------- */
const HEADER_PIPE = [
  ...roughLine(112, 34, 452, 34, { seed: "ll5-bp-header", stroke: "#23201c", strokeWidth: 2, roughness: 1.2 }),
  ...roughLine(112, 42, 452, 42, { seed: "ll5-bp-header-b", stroke: "#23201c", strokeWidth: 2, roughness: 1.2 }),
];
const HEADER_TEE = [
  ...roughLine(452, 22, 452, 52, { seed: "ll5-bp-tee", stroke: "#23201c", strokeWidth: 2.2, roughness: 1 }),
  ...roughLine(452, 38, 472, 38, { seed: "ll5-bp-tee-stub", stroke: "#23201c", strokeWidth: 2, roughness: 1 }),
];
const HEADER_ARROWS = [
  ...roughArrow(112, 38, 68, 38, { seed: "ll5-bp-outlet", stroke: "#2f5d8c", strokeWidth: 2.2, roughness: 1.2 }),
  ...[168, 226, 284, 342, 400].flatMap((x) =>
    roughArrow(x + 18, 38, x, 38, {
      seed: `ll5-bp-harrow-${x}`,
      stroke: "#2f5d8c",
      strokeWidth: 1.9,
      roughness: 1,
    })
  ),
];
const HEADER_RAIL = roughArrow(330, 16, 14, 16, {
  seed: "ll5-bp-header-rail",
  stroke: "#2f5d8c",
  strokeWidth: 2.4,
  roughness: 1.3,
});

/* ---------- stubs, wheels, rings ---------- */
const STUB_PATHS = Object.fromEntries(
  VALVE_ORDER.map((id) => [
    id,
    roughLine(9, 0, 9, 20, { seed: `ll5-bp-stub-${id}-a`, stroke: "#23201c", strokeWidth: 2, roughness: 0.8 }).concat(
      roughLine(17, 0, 17, 20, { seed: `ll5-bp-stub-${id}-b`, stroke: "#23201c", strokeWidth: 2, roughness: 0.8 })
    ),
  ])
) as Record<ValveId, ReturnType<typeof roughLine>>;

const CLAMP_PATHS = [
  ...roughLine(4, 4, 26, 18, { seed: "ll5-bp-clamp-a", stroke: "#23201c", strokeWidth: 2.8, roughness: 0.6 }),
  ...roughLine(26, 4, 4, 18, { seed: "ll5-bp-clamp-b", stroke: "#23201c", strokeWidth: 2.8, roughness: 0.6 }),
];

const WHEEL_RIM: Record<ValveId, ReturnType<typeof roughEllipse>> = Object.fromEntries(
  VALVE_ORDER.map((id) => [
    id,
    roughEllipse(27, 27, 44, 44, {
      seed: `ll5-bp-wheel-${id}`,
      stroke: "#23201c",
      strokeWidth: 2.2,
      roughness: 1.2,
    }),
  ])
) as Record<ValveId, ReturnType<typeof roughEllipse>>;

const WHEEL_SPOKES = Object.fromEntries(
  VALVE_ORDER.map((id) => [
    id,
    [0, 60, 120].flatMap((deg) => {
      const a = polar(27, 27, 21, deg);
      const b = polar(27, 27, 21, deg + 180);
      return roughLine(a.x, a.y, b.x, b.y, {
        seed: `ll5-bp-spoke-${id}-${deg}`,
        stroke: "#23201c",
        strokeWidth: 1.9,
        roughness: 1.1,
      });
    }),
  ])
) as Record<ValveId, ReturnType<typeof roughLine>>;

const RING_PATHS = Object.fromEntries(
  VALVE_ORDER.map((id) => [
    id,
    roughEllipse(33, 33, 56, 56, {
      seed: `ll5-bp-ring-${id}`,
      stroke: "#c8462f",
      strokeWidth: 2.7,
      roughness: 2.4,
    }),
  ])
) as Record<ValveId, ReturnType<typeof roughEllipse>>;

/* ---------- mini dials ---------- */
const MINI_RIM: Record<ValveId, ReturnType<typeof roughEllipse>> = Object.fromEntries(
  VALVE_ORDER.map((id) => [
    id,
    roughEllipse(23, 23, 40, 40, {
      seed: `ll5-bp-dial-${id}`,
      stroke: "#23201c",
      strokeWidth: 1.8,
      roughness: 1.1,
    }),
  ])
) as Record<ValveId, ReturnType<typeof roughEllipse>>;
const MINI_ARC = arcPath(23, 23, 16.5, -120, 120);
const MINI_TICKS = [-120, -60, 0, 60, 120].flatMap((deg) => {
  const a = polar(23, 23, 13.5, deg);
  const b = polar(23, 23, 17.4, deg);
  return roughLine(a.x, a.y, b.x, b.y, {
    seed: `ll5-bp-mtick-${deg}`,
    stroke: "#6e675e",
    strokeWidth: 1.2,
    roughness: 0.6,
  });
});

/* ---------- plate dial ---------- */
const PLATE_RIM = roughEllipse(48, 48, 82, 82, {
  seed: "ll5-bp-plate",
  stroke: "#23201c",
  strokeWidth: 2.3,
  roughness: 1.2,
});
const PLATE_ARC = arcPath(48, 48, 33, -120, 120);
const PLATE_TICKS = [-120, -60, 0, 60, 120].flatMap((deg) => {
  const a = polar(48, 48, 28, deg);
  const b = polar(48, 48, 34, deg);
  return roughLine(a.x, a.y, b.x, b.y, {
    seed: `ll5-bp-ptick-${deg}`,
    stroke: "#6e675e",
    strokeWidth: 1.4,
    roughness: 0.6,
  });
});

function MiniDial({ id, angle }: { id: ValveId; angle: number }) {
  return (
    <svg className="ll5-bp-minidial" viewBox="0 0 46 46" aria-hidden="true" focusable="false">
      <circle cx="23" cy="23" r="20.4" fill="rgba(246,214,74,0.16)" />
      <Sketch paths={MINI_RIM[id]} />
      <path d={MINI_ARC} fill="none" stroke="#6e675e" strokeWidth="1.3" />
      <Rough paths={MINI_TICKS} />
      <g
        className="ll5-bp-minineedle"
        style={{ "--ll5-angle": `${angle}deg`, transform: `rotate(${angle}deg)` } as CSSProperties}
      >
        <line x1="23" y1="23" x2="23" y2="9.5" stroke="#23201c" strokeWidth="2.2" strokeLinecap="round" />
      </g>
      <circle cx="23" cy="23" r="3.3" fill="#f6d64a" stroke="#23201c" strokeWidth="1.4" />
    </svg>
  );
}

function PlateDial({ normalized, angle }: { normalized: number; angle?: number }) {
  const deg = angle ?? -120 + normalized * 240;
  return (
    <svg className="ll5-bp-platedial" viewBox="0 0 96 96" aria-hidden="true" focusable="false">
      <circle cx="48" cy="48" r="42" fill="rgba(246,214,74,0.18)" />
      <Sketch paths={PLATE_RIM} />
      <path d={PLATE_ARC} fill="none" stroke="#6e675e" strokeWidth="1.5" />
      <Rough paths={PLATE_TICKS} />
      <g className="ll5-bp-plateneedle" style={{ transform: `rotate(${deg}deg)` }}>
        <line x1="48" y1="48" x2="48" y2="16" stroke="#23201c" strokeWidth="3.2" strokeLinecap="round" />
      </g>
      <circle cx="48" cy="48" r="5.4" fill="#f6d64a" stroke="#23201c" strokeWidth="1.6" />
      <circle cx="48" cy="48" r="1.8" fill="#23201c" />
    </svg>
  );
}

export default function Ch5_1Backprop() {
  const reduced = usePrefersReducedMotion();
  const [entered, setEntered] = useState(reduced);
  const [settling, setSettling] = useState(!reduced);
  const [openValve, setOpenValve] = useState<ValveId>("gate");
  const [detached, setDetached] = useState(false);
  const [P, setP] = useState(1);
  const [pick, setPick] = useState<string | null>(null);
  const [status, setStatus] = useState({ text: "", tick: 0 });
  const sliderRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (reduced) {
      setEntered(true);
      setSettling(false);
      return;
    }
    const t1 = window.setTimeout(() => setEntered(true), 30);
    const t2 = window.setTimeout(() => setSettling(false), 360);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
    };
  }, [reduced]);

  const slopeAtP1: Record<ValveId, number> = {
    gqa: GQA_MERGE.tiny,
    norm: RMS_TOY.diag0,
    gate: GATE_P1.slope,
    up: GATE_P1.val,
    add: 1,
  };
  const slopeNow: Record<ValveId, number> = {
    gqa: GQA_MERGE.tiny,
    norm: RMS_TOY.diag0,
    gate: GATE_P1.slope,
    up: detached ? 0 : GATE_P1.val,
    add: 1,
  };
  const readingOf = (id: ValveId) => slopeNow[id] * P;
  const normalizedOf = (id: ValveId) => clamp(readingOf(id) / (2 * slopeAtP1[id]), 0, 1);
  const angleOf = (id: ValveId) => -120 + normalizedOf(id) * 240;
  const needleAngleOf = (id: ValveId) => (entered ? angleOf(id) : -120);
  const plateAngle = entered ? -120 + normalizedOf(openValve) * 240 : -120;

  const announce = (text: string) => setStatus((s) => ({ text, tick: s.tick + 1 }));

  const openStation = (id: ValveId) => {
    setOpenValve(id);
    announce(`${VALVE_NAMES[id]} gauge ${readingOf(id).toFixed(3)}`);
  };

  const toggleDetach = (next: boolean) => {
    setDetached(next);
    const reading = (next ? 0 : GATE_P1.val) * P;
    announce(
      next
        ? "up path detached, gauge 0.000"
        : `up path attached, gauge ${reading.toFixed(3)}`
    );
  };

  useRangeRelease(sliderRef, () => {
    announce(
      `upstream gradient ${P.toFixed(2)}, ${VALVE_NAMES[openValve]} gauge ${readingOf(openValve).toFixed(3)}`
    );
  });

  const chooseChip = (chip: string) => {
    setPick(chip);
    announce(`${chipFeedback(chip)} ${REVEAL_LINE}`);
  };

  const solved = pick === RIGHT_CHIP;
  const normSlopeText = RMS_TOY.diag0.toFixed(3);
  const gateSlopeText = GATE_P1.slope.toFixed(3);
  const gateValText = GATE_P1.val.toFixed(3);
  const gqaText = GQA_MERGE.tiny.toFixed(3);
  const readingText = readingOf(openValve).toFixed(3);

  let plateLines: ReactNode;
  if (openValve === "norm") {
    plateLines = (
      <>
        <p className="ll5-bp-plateline">y = g · x / rms(x)</p>
        <p className="ll5-bp-plateline">
          x = [{RMS_TOY.x.join(", ")}] · g = 1 · rms = {RMS_TOY.rms.toFixed(3)}
        </p>
        <p className="ll5-bp-plateline">
          slope on x[0] = (1 / rms) · (1 - y[0]² / C) = {normSlopeText}
        </p>
        <p className="ll5-bp-plateline">
          gauge = {normSlopeText} × P = {readingText}
        </p>
      </>
    );
  } else if (openValve === "gate") {
    plateLines = (
      <>
        <p className="ll5-bp-plateline">gate = silu(z) = z · s, with s = sigmoid(z)</p>
        <p className="ll5-bp-plateline">
          at z = 1.0: s = {GATE_P1.s.toFixed(3)}, gate = {gateValText}
        </p>
        <p className="ll5-bp-plateline">
          dsilu/dz = s · (1 + z · (1 - s)) = {gateSlopeText}
        </p>
        <p className="ll5-bp-plateline">
          gauge = {gateSlopeText} × P = {readingText}
        </p>
      </>
    );
  } else if (openValve === "up") {
    plateLines = (
      <>
        <p className="ll5-bp-plateline">up = x @ w_up → product = gate · up</p>
        <p className="ll5-bp-plateline">blame to up = blame arriving × gate</p>
        <p className="ll5-bp-plateline">
          {detached ? (
            <>
              attached: × {gateValText} ·{" "}
              <strong className="ll5-bp-activeopt">detached: × 0.000</strong>
            </>
          ) : (
            <>
              <strong className="ll5-bp-activeopt">attached: × {gateValText}</strong> · detached: ×
              0.000
            </>
          )}
        </p>
        <p className="ll5-bp-plateline">∂up/∂w_up = x</p>
        <p className="ll5-bp-plateline">
          gauge = {slopeNow.up.toFixed(3)} × P = {readingText}
        </p>
      </>
    );
  } else if (openValve === "add") {
    plateLines = (
      <>
        <p className="ll5-bp-plateline">x = x + edit → blame goes down both pipes</p>
        <p className="ll5-bp-plateline">∂(a + b)/∂a = 1 · ∂(a + b)/∂b = 1</p>
        <p className="ll5-bp-plateline">gauge = 1.000 × P = {readingText}</p>
      </>
    );
  } else {
    plateLines = (
      <>
        <p className="ll5-bp-plateline">forward: one KV head serves H / KV query heads</p>
        <p className="ll5-bp-plateline">
          Tiny: {TINY.heads} / {TINY.kvHeads} = {GQA_MERGE.tiny} · 8B: {LLAMA3_8B.heads} /{" "}
          {LLAMA3_8B.kvHeads} = {GQA_MERGE.big}
        </p>
        <p className="ll5-bp-plateline">reverse: dKV = dQ[0] + dQ[1]</p>
        <p className="ll5-bp-plateline">
          gauge = {gqaText} × P = {readingText} (two equal streams merge)
        </p>
      </>
    );
  }

  return (
    <div className={`ll5-root ll5-bp${settling && !reduced ? " ll5-is-settling" : ""}`}>
      <div className="ll5-prose">
        <p>Every operation on the forward path gets a local slope, and blame multiplies by it on the way back.</p>
        <p>
          At the logits, the right token&apos;s gradient is its probability minus one; the other five keep
          just their probability.
        </p>
      </div>

      <section className="ll5-bp-scene" aria-label="Hydraulic valve wall">
        <div className="ll5-bp-header">
          <svg className="ll5-bp-headersvg" viewBox="0 0 608 58" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <g className="ll5-bp-headerart">
              <Sketch paths={HEADER_PIPE} />
            </g>
            <Rough paths={[...HEADER_TEE, ...HEADER_ARROWS]} />
            <circle cx="452" cy="16" r="7" fill="#f6d64a" stroke="#23201c" strokeWidth="1.6" />
            <line x1="452" y1="16" x2="456" y2="12" stroke="#23201c" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
          <svg className="ll5-bp-headerrail" viewBox="0 0 350 30" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <Rough paths={HEADER_RAIL} />
          </svg>
          <MarginNote tone="ink" className="ll5-bp-headerlabel">
            blame flows backward ←
          </MarginNote>
          <span className="ll5-bp-intake">from loss · dL/dh in</span>
          <span className="ll5-bp-outlet">to the first layer</span>
        </div>

        <div className="ll5-bp-stations" role="group" aria-label="Valve stations">
          {VALVE_ORDER.map((id) => {
            const isOpen = openValve === id;
            const isUpDetached = id === "up" && detached;
            const reading = readingOf(id);
            return (
              <button
                key={id}
                type="button"
                className={`ll5-bp-station${isOpen ? " ll5-is-open" : ""}`}
                aria-pressed={isOpen}
                aria-label={`${VALVE_NAMES[id]} gauge ${reading.toFixed(3)}${isUpDetached ? ", detached" : ""}`}
                onClick={() => openStation(id)}
              >
                <span className="ll5-bp-stubwrap" aria-hidden="true">
                  <svg className="ll5-bp-stub" viewBox="0 0 26 20">
                    <g className="ll5-bp-pipeart">
                      <Sketch paths={STUB_PATHS[id]} />
                    </g>
                  </svg>
                  {isUpDetached && (
                    <svg className="ll5-bp-clamp" viewBox="0 0 30 22">
                      <Rough paths={CLAMP_PATHS} />
                      <circle cx="15" cy="11" r="3.1" fill="#f6d64a" stroke="#23201c" strokeWidth="1.2" />
                    </svg>
                  )}
                </span>
                {isUpDetached && (
                  <ShapeTag tone="red" className="ll5-bp-detachedtag">
                    detached
                  </ShapeTag>
                )}
                <span className="ll5-bp-wheelshell">
                  <svg className="ll5-bp-wheel" viewBox="0 0 54 54" aria-hidden="true" focusable="false">
                    <circle cx="27" cy="27" r="21" fill="rgba(246,214,74,0.42)" />
                    <Sketch paths={WHEEL_RIM[id]} />
                    <Rough paths={WHEEL_SPOKES[id]} />
                    {Array.from({ length: 12 }, (_, i) => {
                      const a = polar(27, 27, 23.5, i * 30);
                      const b = polar(27, 27, 25.6, i * 30);
                      return (
                        <line
                          key={i}
                          x1={a.x}
                          y1={a.y}
                          x2={b.x}
                          y2={b.y}
                          stroke="#6e675e"
                          strokeWidth="1.1"
                        />
                      );
                    })}
                    <circle cx="27" cy="27" r="5.6" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
                    <circle cx="27" cy="27" r="1.8" fill="#23201c" />
                  </svg>
                  {isOpen && (
                    <svg className="ll5-bp-ring" viewBox="0 0 66 66" aria-hidden="true" focusable="false">
                      <Rough paths={RING_PATHS[id]} />
                    </svg>
                  )}
                </span>
                <span className="ll5-bp-dialrow">
                  <MiniDial id={id} angle={needleAngleOf(id)} />
                  <span className="ll5-bp-reading">{reading.toFixed(3)}</span>
                </span>
                <span className="ll5-bp-name">{VALVE_NAMES[id]}</span>
              </button>
            );
          })}
        </div>

        <div className="ll5-bp-controls">
          <div className="ll5-bp-togglerow">
            <span className="ll5-bp-togglelabel">Detach gate</span>
            <Toggle
              id="ll5-bp-detach"
              label="Detach gate"
              checked={detached}
              onChange={toggleDetach}
              offText="off"
              onText="on"
            />
          </div>
          <div className="ll5-bp-sliderwrap" ref={sliderRef}>
            <Slider
              id="ll5-bp-upstream"
              label="upstream gradient"
              min={0}
              max={2}
              step={0.05}
              value={P}
              onChange={setP}
              minLabel="0.00"
              maxLabel="2.00"
              valueText={`P = ${P.toFixed(2)}`}
            />
          </div>
        </div>

        <div className="ll5-bp-plate">
          <div className="ll5-bp-platedialwrap">
            <PlateDial normalized={normalizedOf(openValve)} angle={plateAngle} />
          </div>
          <div key={openValve} className="ll5-bp-platetext">
            {plateLines}
          </div>
        </div>

        <div className="ll5-bp-check">
          <p className="ll5-bp-checkprompt">
            Which value drops into the slot for the correct logit, z(" quiet")?
          </p>
          <div className="ll5-bp-checkrow">
            <div className="ll5-bp-chips" role="group" aria-label="Sign chips">
              {CHIPS.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  className={`ll5-bp-chip${chip === RIGHT_CHIP && solved ? " ll5-is-seated" : ""}`}
                  aria-pressed={chip === RIGHT_CHIP && solved}
                  onClick={() => chooseChip(chip)}
                >
                  {chip}
                </button>
              ))}
            </div>
            <div className={`ll5-bp-slotplate${solved ? " ll5-is-solved" : ""}`}>
              <span className="ll5-bp-slotlabel">gradient on z(" quiet")</span>
              <span className="ll5-bp-slot">
                <span className="ll5-bp-slotvalue">{solved ? RIGHT_CHIP : "?"}</span>
              </span>
              {solved && <MintTick className="ll5-bp-slottick" />}
            </div>
          </div>

          {pick !== null && (
            <>
              {solved ? (
                <p className="ll5-bp-feedback ll5-is-good">
                  <MintTick className="ll5-bp-fbtick" />
                  <span>{chipFeedback(RIGHT_CHIP)}</span>
                </p>
              ) : (
                <p className="ll5-bp-feedback ll5-is-nudge">
                  <span>{chipFeedback(pick)}</span>
                </p>
              )}
              <div className={`ll5-bp-dlogits${solved ? " ll5-is-ink" : " ll5-is-pencil"}`}>
                <p className="ll5-bp-dlogitline">
                  <span>dlogits = [</span>
                  <span className="ll5-bp-dlogitgrid">
                    {DLOGITS.map((v, i) => (
                      <span key={i} className={`ll5-bp-dlogitval${i === 0 && !solved ? " ll5-is-circled" : ""}`}>
                        {fmtSigned3(v)}
                        {i < DLOGITS.length - 1 ? "," : ""}
                      </span>
                    ))}
                    <span className="ll5-bp-br-one">p - 1</span>
                    <span className="ll5-bp-br-five">+p</span>
                  </span>
                  <span>]</span>
                </p>
              </div>
              <p className="ll5-bp-reveal">{REVEAL_LINE}</p>
            </>
          )}
        </div>
      </section>

      <div className="ll5-prose ll5-prose-tight">
        <p>
          Click a valve to read its slope. The SiLU gate keeps sigmoid s plain. Detach the gate and the up
          path&apos;s slope drops to zero.
        </p>
        <p>The upstream slider sets the pressure arriving from the loss. At zero, nothing moves.</p>
      </div>

      <p className="ll5-bridge">Every weight has a slope. Next: how far does AdamW step?</p>

      <PointNote>
        Point at <Py>dlogits[target] -= 1.0</Py> (the single subtraction that turns probabilities into
        blame: only the chosen token gets <Py>p - 1</Py>, the other five keep <Py>+p</Py>) and{" "}
        <Py>s = 1.0 / (1.0 + np.exp(-z))</Py> (the sigmoid kept in its own variable <Py>s</Py>, so{" "}
        <Py>{"s * (1.0 + z * (1.0 - s))"}</Py> is unambiguous and matches the central-difference{" "}
        <Py>0.9277</Py>).
      </PointNote>
      <CodeBlock
        code={BACKPROP_CODE}
        label="backprop.py"
        highlightLines={[9, 12]}
        output={BACKPROP_OUT}
        className="ll5-code"
      />

      <p role="status" aria-live="polite" aria-atomic="true" className="ll5-sr-only">
        <span key={status.tick}>{status.text}</span>
      </p>
    </div>
  );
}
