import { useEffect, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY, QWEN25_7B, ropeAngle, fmt } from "../../data";
import { Live, RoughPaths, Tick } from "./parts";
import "./lesson.css";

type PairKey = "p0" | "p16" | "p31";

const CTX = QWEN25_7B.block;
const SEAT_MAX = CTX - 1;
const DEFAULT_SEAT = 8191;
const DEFAULT_PAIR = 8;
const BASE_HI = TINY.ropeTheta;
const BASE_LO = 10_000;
const KNOTS = [0, 1, DEFAULT_SEAT, SEAT_MAX] as const;
const PAIRS: { key: PairKey; n: number }[] = [
  { key: "p0", n: 0 },
  { key: "p16", n: 16 },
  { key: "p31", n: 31 },
];

function sliderToSeat(v: number): number {
  return Math.max(0, Math.min(SEAT_MAX, Math.round(Math.exp((v / 1000) * Math.log(CTX)) - 1)));
}

function seatToSlider(seat: number): number {
  return Math.round((1000 * Math.log(seat + 1)) / Math.log(CTX));
}

function fmtAngle(a: number): string {
  if (a >= 1000) {
    return a.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  }
  if (a >= 1) return a.toFixed(3);
  return a.toFixed(4);
}

function poleXPercent(seat: number): number {
  return 3 + (Math.log(seat + 1) / Math.log(CTX)) * 94;
}

function poleTopPercent(pct: number): number {
  return ((118 - 0.46 * pct) / 190) * 100;
}

function sceneText(seat: number, pair: number, base: number): string {
  const a = ropeAngle(seat, pair, 64, base);
  const fin = Number.isFinite(a);
  return `Seat ${fmt(seat)}, pair ${pair}, base ${
    base === BASE_HI ? "1,000,000" : "10,000"
  }: ${fmtAngle(a)} rad, ${fin ? "finite" : "overflow"}.`;
}

function pairLive(n: number): string {
  const a = ropeAngle(SEAT_MAX, n, 64, BASE_HI);
  return `Pair ${n} at seat ${fmt(SEAT_MAX)}: ${fmtAngle(a)} rad, ${Number.isFinite(a) ? "finite" : "overflow"}.`;
}

const NUDGE: Record<Exclude<PairKey, "p0">, string> = {
  p16: "Pair 16 lands at 131.071 rad; pair 0 turns further.",
  p31: "Pair 31 barely turns: 0.2018 rad. Look at pair 0.",
};
const REVEAL =
  "Pair 0 reaches 131,071.0 rad at seat 131,071; pair 31 reaches 0.2018 rad. Both stay finite.";

const POSITIONS_PY = `import numpy as np

dim, base, ctx = 64, 1_000_000, 131_072
pair = np.arange(dim // 2)
freq = base ** (-2 * pair / dim)                  # slowest to fastest pair
pos = np.array([0, 1, 8_191, ctx - 1])[:, None]
ang = pos * freq[None, :]                         # (4, 32) angles
print("pair 0 angle at last seat:", round(float(ang[-1, 0]), 1))
print("pair 31 angle at last seat:", round(float(ang[-1, 31]), 4))
print("finite:", bool(np.isfinite(ang).all()), "| seats:", ctx)`;

const POSITIONS_OUT = `pair 0 angle at last seat: 131071.0
pair 31 angle at last seat: 0.2018
finite: True | seats: 131072`;

const LOG_TICKS = [1, 10, 100, 1000, 10000, SEAT_MAX].map((s) => poleXPercent(s) * 10);

/** Raw log positions, nudged apart where the low seats would collide. */
const KNOT_POSITIONS = KNOTS.reduce<number[]>((acc, k) => {
  const raw = poleXPercent(k);
  const prev = acc.length > 0 ? acc[acc.length - 1] : -100;
  acc.push(Math.max(raw, prev + 15));
  return acc;
}, []);

const POLE_MAIN = roughLine(18, 118, 984, 72, {
  seed: "qw4-1-pole",
  stroke: "#9b7a45",
  strokeWidth: 6.5,
  roughness: 1.2,
});
const POLE_LIGHT = roughLine(20, 114, 984, 68, {
  seed: "qw4-1-pole-light",
  stroke: "#d8bf8a",
  strokeWidth: 1.8,
  roughness: 1.1,
});
const GATE = roughRect(2, 4, 16, 82, {
  seed: "qw4-1-gate",
  stroke: "#6b4f2a",
  strokeWidth: 2.2,
  roughness: 1.3,
  fill: "#c9a66b",
});
const CARRIAGE_CLAMP = roughRect(2, 8, 34, 20, {
  seed: "qw4-1-carriage",
  stroke: "#7a5a22",
  strokeWidth: 1.8,
  roughness: 1.3,
  fill: "#d9b45c",
});
const CARRIAGE_WHEEL_1 = roughEllipse(11, 31, 13, 13, {
  seed: "qw4-1-cw1",
  stroke: "#23201c",
  strokeWidth: 1.5,
  fill: "#8a6f4d",
});
const CARRIAGE_WHEEL_2 = roughEllipse(27, 31, 13, 13, {
  seed: "qw4-1-cw2",
  stroke: "#23201c",
  strokeWidth: 1.5,
  fill: "#8a6f4d",
});
const FLAG_UNDERLINE = roughLine(4, 6, 62, 5, {
  seed: "qw4-1-flagline",
  stroke: "#c8462f",
  strokeWidth: 1.9,
  roughness: 1.4,
});
const GAUGE_OUTLINE = roughRect(3, 3, 166, 86, {
  seed: "qw4-1-gauge",
  stroke: "#7a5a22",
  strokeWidth: 2,
  roughness: 1.3,
  fill: "#efe0b4",
});
const LAMP_RING = roughEllipse(28, 13, 46, 22, {
  seed: "qw4-1-lampring",
  stroke: "#c8462f",
  strokeWidth: 1.6,
  roughness: 1.6,
});
const PLATE_HOOK = roughLine(14, 2, 14, 14, {
  seed: "qw4-1-hook",
  stroke: "#7a5a22",
  strokeWidth: 2,
  roughness: 1.2,
});
export default function Ch4_1Positions() {
  const [seat, setSeat] = useState<number>(DEFAULT_SEAT);
  const [pair, setPair] = useState<number>(DEFAULT_PAIR);
  const [base, setBase] = useState<number>(BASE_HI);
  const [checkPick, setCheckPick] = useState<PairKey | null>(null);
  const [solved, setSolved] = useState(false);
  const [live, setLive] = useState({ text: "", seq: 0 });
  const revealRef = useRef<HTMLParagraphElement>(null);

  const angle = ropeAngle(seat, pair, 64, base);
  const finite = Number.isFinite(angle);
  const carriagePct = poleXPercent(seat);
  const needleDeg = ((angle % (2 * Math.PI)) / (2 * Math.PI)) * 180;

  useEffect(() => {
    if (solved && checkPick === "p0") {
      revealRef.current?.focus({ preventScroll: true });
    }
  }, [solved, checkPick]);

  const announce = (text: string) => setLive((p) => ({ text, seq: p.seq + 1 }));

  const onScrub = (v: number) => {
    const next = sliderToSeat(v);
    setSeat(next);
    announce(sceneText(next, pair, base));
  };

  const snapSeat = (next: number) => {
    setSeat(next);
    announce(sceneText(next, pair, base));
  };

  const onPair = (next: number) => {
    setPair(next);
    announce(sceneText(seat, next, base));
  };

  const onBase = (hi: boolean) => {
    const next = hi ? BASE_HI : BASE_LO;
    setBase(next);
    announce(sceneText(seat, pair, next));
  };

  const reset = () => {
    setSeat(DEFAULT_SEAT);
    setPair(DEFAULT_PAIR);
    setBase(BASE_HI);
    announce(sceneText(DEFAULT_SEAT, DEFAULT_PAIR, BASE_HI));
  };

  const onPlate = (key: PairKey, n: number) => {
    setPair(n);
    setCheckPick(key);
    if (key === "p0") setSolved(true);
    announce(pairLive(n));
  };

  const fbText =
    checkPick === null ? "" : checkPick === "p0" ? REVEAL : NUDGE[checkPick];
  const fbClass =
    checkPick === null ? "" : checkPick === "p0" ? " qw4-fb-good" : " qw4-fb-nudge";

  return (
    <section className="qw4-scene qw4-1" aria-label="RoPE seats on one long pole">
      <p className="qw4-prose">
        From the gate the pole runs to the horizon: 131,072 seats, numbered 0 to 131,071. RoPE
        turns each pair by seat × <Py>θ^(−2p/dim)</Py>. With θ = 1,000,000, pair 0 reaches
        131,071.0 rad at the last seat; pair 31 reaches 0.2018 rad. Every angle stays finite.
        Scrub the seat, tap a knot lantern, turn the pair dial, or swap θ.
      </p>

      <div className="qw4-1-body">
      <div className="qw4-1-top">
        <div className="qw4-1-polewrap">
          <svg
            className="qw4-1-polesvg"
            viewBox="0 0 1000 190"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            {[...POLE_MAIN, ...POLE_LIGHT].map((p, i) => (
              <path
                key={i}
                d={p.d}
                fill={p.fill}
                stroke={p.stroke}
                strokeWidth={p.strokeWidth}
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {Array.from({ length: 10 }, (_, i) => {
              const x = 942 + i * 6;
              const top = 30 + i * 2;
              return (
                <line
                  key={i}
                  x1={x}
                  y1={top + 46}
                  x2={x + 8}
                  y2={top}
                  stroke="#6e675e"
                  strokeWidth={1.2}
                  strokeLinecap="round"
                  opacity={0.72}
                />
              );
            })}
            <path
              d="M 30 176 L 970 176"
              fill="none"
              stroke="#6e675e"
              strokeWidth={1.5}
              strokeLinecap="round"
              strokeDasharray="3 5"
            />
            <path d="M 30 170 L 30 182 M 970 170 L 970 182" stroke="#6e675e" strokeWidth={1.5} strokeLinecap="round" />
            {LOG_TICKS.map((x, i) => (
              <line
                key={i}
                x1={x}
                y1={168}
                x2={x}
                y2={184}
                stroke="#6e675e"
                strokeWidth={1.4}
                strokeLinecap="round"
              />
            ))}
          </svg>

          <div className="qw4-1-gate" aria-hidden="true">
            <RoughPaths paths={GATE} viewBox="0 0 20 90" className="qw4-1-gatesvg" />
          </div>
          <span className="qw4-1-horizonnote" aria-hidden="true">
            gate → horizon
          </span>

          {KNOTS.map((k, idx) => {
            const pct = KNOT_POSITIONS[idx];
            const active = seat === k;
            return (
              <button
                key={k}
                type="button"
                className={`qw4-1-knot${active ? " is-active" : ""}`}
                data-knot={k}
                style={{
                  "--qw4-knot-x": `${pct}%`,
                  top: `${poleTopPercent(pct)}%`,
                } as CSSProperties}
                aria-label={fmt(k)}
                aria-pressed={active}
                onClick={() => snapSeat(k)}
              >
                <span className="qw4-1-knotstring" aria-hidden="true" />
                <span className="qw4-1-knotlantern" aria-hidden="true">
                  <i />
                </span>
                <span className="qw4-1-knottag">{fmt(k)}</span>
              </button>
            );
          })}

          <div
            className="qw4-1-carriage"
            style={{
              left: `clamp(42px, ${carriagePct}%, calc(100% - 42px))`,
              top: `${poleTopPercent(carriagePct)}%`,
            }}
          >
            <span className="qw4-1-flag">
              <span className="qw4-1-flagtext">seat {fmt(seat)}</span>
              <svg className="qw4-1-flagline" viewBox="0 0 68 10" aria-hidden="true" focusable="false">
                <RoughPaths paths={FLAG_UNDERLINE} viewBox="0 0 68 10" />
              </svg>
            </span>
            <svg className="qw4-1-clamp" viewBox="0 0 38 40" aria-hidden="true" focusable="false">
              <RoughPaths
                paths={[...CARRIAGE_CLAMP, ...CARRIAGE_WHEEL_1, ...CARRIAGE_WHEEL_2]}
                viewBox="0 0 38 40"
              />
            </svg>
          </div>

          <span className="qw4-1-loglavel" aria-hidden="true">
            log seat scale
          </span>
        </div>

        <div className="qw4-1-gaugewrap">
          <div className="qw4-1-gauge" role="group" aria-label="Angle window">
            <RoughPaths
              className="qw4-1-gaugebg"
              paths={GAUGE_OUTLINE}
              viewBox="0 0 172 92"
              preserveAspectRatio="none"
            />
            <span className="qw4-1-gaugetitle">angle window</span>
            <span className="qw4-1-readout">
              <span className="qw4-1-hl">
                pair {pair} · {fmtAngle(angle)} rad
              </span>
            </span>
            <div className="qw4-1-gaugebottom">
              <svg
                className="qw4-1-needlewin"
                viewBox="0 0 120 54"
                aria-hidden="true"
                focusable="false"
              >
                <path
                  d="M 16 46 A 44 44 0 0 1 104 46"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
                <path d="M 16 46 L 16 40 M 104 46 L 104 40" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
                <text x="86" y="38" fontSize="9" fill="#4d463f" fontFamily="ui-monospace, monospace">
                  2π
                </text>
                <text x="9" y="38" fontSize="9" fill="#4d463f" fontFamily="ui-monospace, monospace">
                  0
                </text>
                <line
                  className="qw4-1-needle"
                  x1="60"
                  y1="46"
                  x2="21"
                  y2="46"
                  stroke="#a43b27"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  style={{ transform: `rotate(${needleDeg}deg)`, transformOrigin: "60px 46px", transformBox: "view-box" }}
                />
                <circle cx="60" cy="46" r="3.6" fill="#7a5a22" />
              </svg>
              <span
                key={`${seat}-${pair}-${base}`}
                className={`qw4-1-lamp ${finite ? "is-finite" : "is-overflow"}`}
              >
                <span className="qw4-1-lamppip" aria-hidden="true" />
                <span className="qw4-1-lampword">{finite ? "finite" : "overflow"}</span>
                {finite && (
                  <svg className="qw4-1-lampring" viewBox="0 0 56 26" aria-hidden="true" focusable="false">
                    <RoughPaths paths={LAMP_RING} viewBox="0 0 56 26" />
                  </svg>
                )}
              </span>
            </div>
          </div>
          <MarginNote tone="pencil" className="qw4-1-dimnote">
            dim 64 · 32 pairs
          </MarginNote>
        </div>
      </div>

      <div className="qw4-1-controls">
        <div className="qw4-1-scrub">
          <div className="qw4-1-scrubhead">
            <label htmlFor="qw4-1-seat" className="qw4-1-fieldlabel">
              seat
            </label>
            <output htmlFor="qw4-1-seat" className="qw4-1-scrubout">
              {fmt(seat)}
            </output>
          </div>
          <input
            id="qw4-1-seat"
            type="range"
            min={0}
            max={1000}
            step={1}
            value={seatToSlider(seat)}
            onChange={(e) => onScrub(Number(e.target.value))}
            aria-label="seat"
            aria-valuetext={`seat ${fmt(seat)}`}
            className="qw4-1-range qw4-1-seatrange"
          />
          <div className="qw4-1-scrubends" aria-hidden="true">
            <span>0</span>
            <span>{fmt(SEAT_MAX)}</span>
          </div>
        </div>

        <div className="qw4-1-knotbtns" role="group" aria-label="Seat knots">
          {KNOTS.map((k) => (
            <button
              key={k}
              type="button"
              className={`qw4-1-knotbtn${seat === k ? " is-active" : ""}`}
              aria-pressed={seat === k}
              onClick={() => snapSeat(k)}
            >
              {fmt(k)}
            </button>
          ))}
        </div>

        <div className="qw4-1-dialrow">
          <div className="qw4-1-dial">
            <div
              className="qw4-1-knob"
              aria-hidden="true"
              style={{ transform: `rotate(${(pair / 31) * 360}deg)` }}
            >
              <span className="qw4-1-knobcap" />
              <span className="qw4-1-knobline" />
            </div>
            <div className="qw4-1-dialmain">
              <div className="qw4-1-dialhead">
                <label htmlFor="qw4-1-pair" className="qw4-1-fieldlabel">
                  pair
                </label>
                <output htmlFor="qw4-1-pair" className="qw4-1-dialout">
                  pair {pair} · 0–31
                </output>
              </div>
              <input
                id="qw4-1-pair"
                type="range"
                min={0}
                max={31}
                step={1}
                value={pair}
                onChange={(e) => onPair(Number(e.target.value))}
                aria-label="pair"
                aria-valuetext={`pair ${pair}`}
                className="qw4-1-range qw4-1-pairrange"
              />
            </div>
          </div>

          <div className="qw4-1-baserow">
            <span className="qw4-1-basetitle">RoPE θ</span>
            <Toggle
              id="qw4-1-base"
              label="RoPE θ"
              checked={base === BASE_HI}
              onChange={onBase}
              offText="10k"
              onText="1M"
            />
          </div>

          <button type="button" className="qw4-btn qw4-1-reset" onClick={reset}>
            Reset
          </button>
        </div>
      </div>

      <div className="qw4-1-check">
        <div className="qw4-1-plates" role="group" aria-label="Pair plates">
          {PAIRS.map((p) => {
            const hit = solved && p.key === "p0";
            return (
              <button
                key={p.key}
                type="button"
                className={`qw4-1-plate${hit ? " is-solved" : ""}${
                  checkPick === p.key && !hit ? " is-picked" : ""
                }`}
                aria-pressed={hit ? true : undefined}
                onClick={() => onPlate(p.key, p.n)}
              >
                <svg className="qw4-1-platehook" viewBox="0 0 28 16" aria-hidden="true" focusable="false">
                  <RoughPaths paths={PLATE_HOOK} viewBox="0 0 28 16" />
                </svg>
                <span className="qw4-1-platelabel">pair {p.n}</span>
                {hit && <Tick className="qw4-1-platetick" />}
              </button>
            );
          })}
        </div>
        <p className="qw4-check-prompt">At seat 131,071, tap the pair with the largest angle.</p>
        <p ref={revealRef} tabIndex={-1} className={`qw4-fb qw4-1-fb${fbClass}`}>
          {fbText}
        </p>
        <Live text={live.text} seq={live.seq} />
      </div>

      <CodeBlock
        code={POSITIONS_PY}
        label="4.1_positions.py"
        output={POSITIONS_OUT}
        className="qw4-code qw4-1-code"
      />
      </div>
    </section>
  );
}
