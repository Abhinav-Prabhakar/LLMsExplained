import { Fragment, useState, type CSSProperties } from "react";
import { TINY, fmt, geluTanh } from "../../data";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughRect } from "../../../lib/rough";
import {
  CURVE_PATH_40,
  PLOT_40,
  POINTS_40,
  SOLVED_ANN_40,
  checkAnn40,
  curvePoint,
  mark40,
  RoughPaths,
  Tick,
  type Live,
  type PointId,
} from "./parts";
import "./lesson.css";

const S4_0 = `import numpy as np

def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("gelu", np.round(gelu_tanh(x), 3))

rng = np.random.default_rng(0)
h = rng.normal(size=(5, 64))
w_gate = rng.normal(scale=0.1, size=(64, 256))
w_up = rng.normal(scale=0.1, size=(64, 256))
w_down = rng.normal(scale=0.1, size=(256, 64))
out = (gelu_tanh(h @ w_gate) * (h @ w_up)) @ w_down    # (5, 256) * (5, 256) -> (5, 64)
print(out.shape, w_gate.size + w_up.size + w_down.size)`;

const OUT_40 = `gelu [-0.045 -0.159  0.     0.841  1.955]
(5, 64) 49152`;

type Flow = "flowing" | "negative" | "zero" | "closed";

const X_TICKS: readonly { x: number; label: string; keep: boolean }[] = [
  { x: -4, label: "−4", keep: true },
  { x: -2, label: "−2", keep: false },
  { x: 0, label: "0", keep: true },
  { x: 2, label: "2", keep: false },
  { x: 4, label: "4", keep: true },
];

const Y_TICKS: readonly { y: number; label: string; keep: boolean }[] = [
  { y: 0, label: "0", keep: true },
  { y: 1, label: "1", keep: false },
  { y: 2, label: "2", keep: true },
  { y: 4, label: "4", keep: false },
];

/* Seeded rough accents (stable seeds so nothing jitters). */
const MEDAL_RING = roughEllipse(120, 15, 44, 44, {
  seed: "gm4-00-medal",
  stroke: "#C8462F",
  strokeWidth: 2.2,
  roughness: 1.5,
});
const MOULD_OUTLINE = roughRect(12, 72, 148, 17, {
  seed: "gm4-00-mould",
  stroke: "#5c4316",
  strokeWidth: 1.4,
  roughness: 1.2,
});

function BellowsWide() {
  return (
    <svg className="gm4-0-bellows-svg gm4-0-bellows-wide" viewBox="0 0 236 86" aria-hidden="true" focusable="false">
      <ellipse cx="120" cy="81" rx="104" ry="4" fill="rgba(35,32,28,0.08)" />
      <rect x="3" y="24" width="19" height="38" rx="5" fill="#c99a62" stroke="#3a2f24" strokeWidth="1.8" />
      <line x1="8" y1="30" x2="8" y2="56" stroke="#8a6238" strokeWidth="1.4" strokeLinecap="round" />
      <line x1="13" y1="28" x2="13" y2="58" stroke="#8a6238" strokeWidth="1.2" strokeLinecap="round" />
      <line x1="17" y1="32" x2="17" y2="54" stroke="#8a6238" strokeWidth="1" strokeLinecap="round" />
      <rect x="21" y="40" width="11" height="6" rx="2" fill="#7a5d3e" stroke="#3a2f24" strokeWidth="1.4" />
      <g className="gm4-0-bellows-move">
        <g className="gm4-0-chamber">
          <path d="M31 25 L160 9 L160 77 L31 61 Z" fill="#b97a45" stroke="#4a2f1b" strokeWidth="2" strokeLinejoin="round" />
          <path d="M31 25 L160 9 L160 22 L31 32 Z" fill="#d39a63" opacity="0.55" />
          <path d="M31 50 L160 62 L160 77 L31 61 Z" fill="#8f5a30" opacity="0.5" />
          {[18, 33, 48, 63, 74].map((y, i) => (
            <line
              key={i}
              x1="32"
              y1={43 + (y - 43) * 0.14}
              x2="159"
              y2={y}
              stroke="#7a4a24"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          ))}
          <path d="M36 30 L156 15" stroke="#f1c998" strokeWidth="1.6" strokeLinecap="round" opacity="0.7" />
        </g>
        <rect x="158" y="8" width="13" height="70" rx="2" fill="#cfa64f" stroke="#5c4316" strokeWidth="1.8" />
        <circle cx="164.5" cy="16" r="1.7" fill="#5c4316" />
        <circle cx="164.5" cy="70" r="1.7" fill="#5c4316" />
        <path d="M171 30 L216 37 L216 48 L171 55 Z" fill="#d8b25c" stroke="#5c4316" strokeWidth="1.8" strokeLinejoin="round" />
        <path d="M175 36 L211 41" stroke="#f6e2ac" strokeWidth="1.6" strokeLinecap="round" opacity="0.8" />
        <ellipse cx="216" cy="42.5" rx="2.6" ry="5.5" fill="#6b4f1e" />
      </g>
      <g stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" fill="none">
        <path d="M223 37 q4 -2 7 0" />
        <path d="M225 43 q5 -2 9 0" />
        <path d="M223 49 q4 -2 7 0" />
      </g>
    </svg>
  );
}

function BellowsTall() {
  return (
    <svg className="gm4-0-bellows-svg gm4-0-bellows-tall" viewBox="0 0 124 150" aria-hidden="true" focusable="false">
      <ellipse cx="62" cy="145" rx="52" ry="4" fill="rgba(35,32,28,0.08)" />
      <rect x="42" y="3" width="40" height="16" rx="5" fill="#c99a62" stroke="#3a2f24" strokeWidth="1.8" />
      <line x1="50" y1="7" x2="50" y2="15" stroke="#8a6238" strokeWidth="1.3" strokeLinecap="round" />
      <line x1="62" y1="6" x2="62" y2="16" stroke="#8a6238" strokeWidth="1.1" strokeLinecap="round" />
      <line x1="74" y1="7" x2="74" y2="15" stroke="#8a6238" strokeWidth="1.3" strokeLinecap="round" />
      <rect x="56" y="18" width="12" height="8" rx="2" fill="#7a5d3e" stroke="#3a2f24" strokeWidth="1.4" />
      <g className="gm4-0-bellows-move">
        <g className="gm4-0-chamber">
          <path d="M32 26 L92 26 L108 112 L16 112 Z" fill="#b97a45" stroke="#4a2f1b" strokeWidth="2" strokeLinejoin="round" />
          <path d="M32 26 L50 26 L30 112 L16 112 Z" fill="#d39a63" opacity="0.5" />
          <path d="M74 26 L92 26 L108 112 L86 112 Z" fill="#8f5a30" opacity="0.45" />
          {[28, 48, 68, 88, 104].map((x, i) => (
            <line
              key={i}
              x1={62 + (x - 62) * 0.2}
              y1="27"
              x2={x}
              y2="111"
              stroke="#7a4a24"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          ))}
        </g>
        <rect x="12" y="109" width="100" height="12" rx="2" fill="#cfa64f" stroke="#5c4316" strokeWidth="1.8" />
        <circle cx="20" cy="115" r="1.6" fill="#5c4316" />
        <circle cx="104" cy="115" r="1.6" fill="#5c4316" />
        <path d="M34 121 L44 142 L80 142 L90 121 Z" fill="#d8b25c" stroke="#5c4316" strokeWidth="1.8" strokeLinejoin="round" />
        <path d="M42 127 L48 139" stroke="#f6e2ac" strokeWidth="1.6" strokeLinecap="round" opacity="0.8" />
        <ellipse cx="62" cy="142" rx="18" ry="2.6" fill="#6b4f1e" />
      </g>
    </svg>
  );
}

function GatherSvg() {
  return (
    <svg className="gm4-0-gather-svg" viewBox="0 0 240 134" aria-hidden="true" focusable="false">
      <ellipse cx="120" cy="72" rx="58" ry="46" fill="rgba(246,214,74,0.22)" />
      <rect x="8" y="67" width="224" height="9" rx="4.5" fill="#c3cbcd" stroke="#4c5559" strokeWidth="1.6" />
      <rect x="2" y="63" width="16" height="17" rx="5" fill="#b08a4a" stroke="#5c4316" strokeWidth="1.6" />
      <line x1="24" y1="69.5" x2="90" y2="69.5" stroke="#eef3f4" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="120" cy="72" r="30" fill="#d9efe9" stroke="#4e7f79" strokeWidth="2" />
      <circle cx="120" cy="72" r="21" fill="rgba(246,214,74,0.35)" />
      <path d="M102 58 q10 -9 24 -7" fill="none" stroke="#ffffff" strokeWidth="3" strokeLinecap="round" opacity="0.85" />
      <g className="gm4-0-collar">
        <ellipse cx="120" cy="72" rx="38" ry="45" fill="none" stroke="#5c4316" strokeWidth="12" />
        <ellipse cx="120" cy="72" rx="38" ry="45" fill="none" stroke="#cfa64f" strokeWidth="8.5" />
        <ellipse cx="120" cy="72" rx="38" ry="45" fill="none" stroke="#f1dc9a" strokeWidth="2" strokeDasharray="10 18" opacity="0.8" />
        {[
          [82, 72],
          [158, 72],
          [102, 34],
          [138, 34],
          [102, 110],
          [138, 110],
        ].map(([cx, cy], i) => (
          <circle key={i} cx={cx} cy={cy} r="1.8" fill="#5c4316" />
        ))}
      </g>
      <circle cx="120" cy="15" r="14" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.9" />
      <text
        x="120"
        y="21.5"
        textAnchor="middle"
        fontFamily="'Patrick Hand', 'Segoe Print', cursive"
        fontSize="21"
        fill="#23201c"
      >
        ×
      </text>
      <RoughPaths paths={MEDAL_RING} viewBox="0 0 240 134" className="gm4-0-medalring" />
    </svg>
  );
}

function MouldSvg({ filled }: { filled: boolean }) {
  return (
    <svg className="gm4-0-mould-svg" viewBox="0 0 172 100" aria-hidden="true" focusable="false">
      <ellipse cx="86" cy="94" rx="74" ry="5" fill="rgba(35,32,28,0.08)" />
      {filled && <ellipse cx="86" cy="54" rx="30" ry="26" fill="rgba(246,214,74,0.28)" />}
      <path d="M18 76 L28 26 L68 36 L68 76 Z" fill="#c79a4b" stroke="#5c4316" strokeWidth="1.9" strokeLinejoin="round" />
      <path d="M154 76 L144 26 L104 36 L104 76 Z" fill="#c79a4b" stroke="#5c4316" strokeWidth="1.9" strokeLinejoin="round" />
      <path d="M26 31 L64 40" stroke="#f1dc9a" strokeWidth="2" strokeLinecap="round" opacity="0.8" />
      <path d="M146 31 L108 40" stroke="#f1dc9a" strokeWidth="2" strokeLinecap="round" opacity="0.8" />
      <rect x="12" y="74" width="148" height="14" rx="5" fill="#b98c44" stroke="#5c4316" strokeWidth="1.9" />
      <circle cx="24" cy="81" r="1.8" fill="#5c4316" />
      <circle cx="148" cy="81" r="1.8" fill="#5c4316" />
      <ellipse
        cx="86"
        cy="54"
        rx="19"
        ry="22"
        fill={filled ? "#d6ece7" : "#efe7d6"}
        stroke={filled ? "#4e7f79" : "#9b8a6d"}
        strokeWidth={filled ? 2 : 1.6}
        strokeDasharray={filled ? undefined : "4 4"}
      />
      {filled && (
        <>
          <ellipse cx="86" cy="54" rx="11" ry="13" fill="rgba(246,214,74,0.4)" />
          <path d="M76 46 q6 -7 14 -5" fill="none" stroke="#ffffff" strokeWidth="2.4" strokeLinecap="round" opacity="0.9" />
        </>
      )}
      <RoughPaths paths={MOULD_OUTLINE} viewBox="0 0 172 100" className="gm4-0-mould-rough" />
    </svg>
  );
}

export default function Ch4_0GeGlu() {
  const [x, setX] = useState(0);
  const [gateOn, setGateOn] = useState(true);
  const [picked, setPicked] = useState<PointId | null>(null);
  const [solved, setSolved] = useState(false);
  const [scene, setScene] = useState<Live>({
    text: "Probe x 0.00: gelu_tanh 0.000. Gate on, zero flow.",
    seq: 0,
  });
  const [check, setCheck] = useState<Live>({ text: "", seq: 0 });

  const g = geluTanh(x);
  const gateVal = gateOn ? g : 0;
  const flow: Flow = !gateOn ? "closed" : g > 0.0005 ? "flowing" : g < -0.0005 ? "negative" : "zero";
  const flowTag = !gateOn
    ? "gate closed · stream held"
    : flow === "flowing"
      ? "flowing"
      : flow === "negative"
        ? "small negative"
        : "zero flow";
  const multiplyText = gateOn ? `${g.toFixed(3)} × up` : "0 × up = 0";
  const mouldFilled = gateOn && Math.abs(g) > 0.0005;
  const mouldTag = mouldFilled ? "glass in the mould" : "waiting";
  const flex = 1 + (x / 4) * 0.08;
  const sw = flow === "flowing" ? 1.6 + Math.min(Math.abs(g), 3.9) * 0.55 : 2;
  const probe = curvePoint(x, g);
  const leader = `M${probe.px.toFixed(1)} ${probe.py.toFixed(1)} Q${((probe.px + 280) / 2 + (probe.px > 280 ? 46 : -46)).toFixed(1)} ${Math.min(probe.py - 70, 42).toFixed(1)} 280 12`;
  const leaderHead = "M274 23 L280 11 L286 23";
  const shapeSlip = `w_gate (${TINY.dModel}, ${TINY.hidden}) · w_up (${TINY.dModel}, ${TINY.hidden}) · w_down (${TINY.hidden}, ${TINY.dModel}) · ${fmt(TINY.layerGeGLU)} params`;

  const say = (text: string) => setScene((s) => ({ text, seq: s.seq + 1 }));
  const sayCheck = (text: string) => setCheck((c) => ({ text, seq: c.seq + 1 }));

  const onProbe = (v: number) => {
    const gv = geluTanh(v);
    const phrase = !gateOn
      ? "gate closed, stream held"
      : gv > 0.0005
        ? "flowing to the mould"
        : gv < -0.0005
          ? "small negative flow"
          : "zero flow";
    setX(v);
    say(`Probe x ${v.toFixed(2)}: gelu_tanh ${gv.toFixed(3)}. Gate ${gateOn ? "on" : "off"}; ${phrase}.`);
  };

  const onGate = (v: boolean) => {
    setGateOn(v);
    if (!v) {
      say("Gate closed: product 0, stream held.");
      return;
    }
    const gv = geluTanh(x);
    const phrase = gv > 0.0005 ? "flowing to the mould" : gv < -0.0005 ? "small negative flow" : "zero flow";
    say(`Gate open at x ${x.toFixed(2)}: gelu_tanh ${gv.toFixed(3)}, product ${gv.toFixed(3)} × up, ${phrase}.`);
  };

  const onPick = (id: PointId) => {
    const p = mark40(id);
    setX(p.x);
    setPicked(id);
    if (id === "B") setSolved(true);
    sayCheck(id === "B" || solved ? SOLVED_ANN_40 : checkAnn40(id));
  };

  return (
    <div className="gm4-scene gm4-0">
      <p className="gm4-handline">Squeeze the gate, then multiply.</p>

      <div className="gm4-0-furnace" style={{ "--gm4-flex": flex } as CSSProperties}>
        <div className="gm4-0-bellows">
          <div
            className="gm4-0-bellows-unit gm4-0-gate"
            data-on={gateOn}
          >
            <div className="gm4-0-bhead">
              <span className="gm4-hand gm4-0-blabel">gate</span>
              <code className="gm4-mono gm4-0-mono">gelu_tanh(h @ w_gate)</code>
            </div>
            <div className="gm4-0-bdraw">
              <BellowsWide />
              <BellowsTall />
            </div>
            <span className="gm4-0-gateslip">gate {gateVal.toFixed(3)}</span>
          </div>

          <div className="gm4-0-bellows-unit gm4-0-up">
            <div className="gm4-0-bhead">
              <span className="gm4-hand gm4-0-blabel">up</span>
              <code className="gm4-mono gm4-0-mono">h @ w_up</code>
            </div>
            <div className="gm4-0-bdraw">
              <BellowsWide />
              <BellowsTall />
            </div>
            <span className="gm4-0-upslip">up · steady</span>
          </div>
        </div>

        <div className="gm4-0-out">
          <span className="gm4-0-shapeslip gm4-0-shapeslip-h">h (5, 64)</span>
          <div className="gm4-0-gather">
            <GatherSvg />
            <div className="gm4-0-plate">
              <span className="gm4-0-plate-l1">gate × up</span>
              <span className="gm4-0-plate-l2">{multiplyText}</span>
            </div>
          </div>

          <div className="gm4-0-stream" data-flow={flow} style={{ "--gm4-sw": sw } as CSSProperties}>
            <svg className="gm4-0-stream-svg" viewBox="0 0 120 54" aria-hidden="true" focusable="false">
              <g className="gm4-0-stream-path">
                <path className="gm4-0-flow-wide" d="M8 8 C20 38 64 46 102 27" />
                <path className="gm4-0-flow-wide gm4-0-flowhead" d="M90 22 L103 27 L93 37" />
                <path className="gm4-0-flow-narrow" d="M60 2 C60 20 60 32 60 44" />
                <path className="gm4-0-flow-narrow gm4-0-flowhead" d="M52 35 L60 46 L68 35" />
              </g>
            </svg>
            <span className="gm4-0-stream-tag">{flowTag}</span>
          </div>

          <div className="gm4-0-mouldrow">
            <div className="gm4-0-mould">
              <MouldSvg filled={mouldFilled} />
              <span className="gm4-0-mould-label">w_down (256, 64)</span>
              <span className="gm4-0-mould-tags">
                <span className="gm4-0-status" data-on={mouldFilled}>
                  {mouldTag}
                </span>
                <span className="gm4-0-traytag">mlp (5, 64)</span>
              </span>
            </div>
            <div className="gm4-0-margin" aria-hidden="true">
              <MarginNote tone="pencil" className="gm4-0-downnote">
                gate × up, then down
              </MarginNote>
              <svg className="gm4-0-margin-arrow" viewBox="0 0 38 18" focusable="false">
                <path
                  d="M36 9 H6 M12 3 L5 9 L12 15"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
          </div>

          <p className="gm4-0-shape">{shapeSlip}</p>
        </div>
      </div>

      <div className="gm4-0-controls">
        <div className="gm4-0-slider">
          <Slider
            id="gm4-00-probe"
            label="Probe x"
            min={-4}
            max={4}
            step={0.25}
            value={x}
            onChange={onProbe}
            minLabel="−4"
            maxLabel="4"
            valueText={`probe x ${x.toFixed(2)}`}
          />
        </div>
        <div className="gm4-0-probe-slip" aria-hidden="true">
          x = {x.toFixed(2)} · gelu_tanh(x) = {g.toFixed(3)}
        </div>
        <div className="gm4-toggle gm4-0-toggle">
          <Toggle
            id="gm4-00-gate"
            label="Gate bellows"
            checked={gateOn}
            onChange={onGate}
            offText="off"
            onText="on"
          />
        </div>
      </div>

      <div className="gm4-0-board">
        <div className="gm4-0-board-hinges" aria-hidden="true">
          <span />
          <span />
        </div>
        <div className="gm4-0-plot">
          <svg
            className="gm4-0-plot-svg"
            viewBox={`0 0 ${PLOT_40.w} ${PLOT_40.h}`}
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            {[-4, -3, -2, -1, 1, 2, 3, 4].map((gx) => {
              const { px } = curvePoint(gx, 0);
              return (
                <line
                  key={`v${gx}`}
                  x1={px}
                  y1={PLOT_40.top}
                  x2={px}
                  y2={PLOT_40.h - PLOT_40.bottom}
                  stroke={gx % 2 === 0 ? "#cfc5b2" : "#e3dac8"}
                  strokeWidth="1"
                  strokeDasharray={gx % 2 === 0 ? "3 4" : "2 5"}
                />
              );
            })}
            {[0, 1, 2, 3, 4].map((gy) => {
              const { py } = curvePoint(0, gy);
              return (
                <line
                  key={`h${gy}`}
                  x1={PLOT_40.left}
                  y1={py}
                  x2={PLOT_40.w - PLOT_40.right}
                  y2={py}
                  stroke={gy % 2 === 0 ? "#cfc5b2" : "#e3dac8"}
                  strokeWidth="1"
                  strokeDasharray="3 4"
                />
              );
            })}
            {/* axes */}
            {(() => {
              const origin = curvePoint(0, 0);
              return (
                <>
                  <line
                    x1={PLOT_40.left}
                    y1={origin.py}
                    x2={PLOT_40.w - PLOT_40.right}
                    y2={origin.py}
                    stroke="#23201c"
                    strokeWidth="2.2"
                  />
                  <line
                    x1={origin.px}
                    y1={PLOT_40.top}
                    x2={origin.px}
                    y2={PLOT_40.h - PLOT_40.bottom}
                    stroke="#23201c"
                    strokeWidth="1.6"
                  />
                </>
              );
            })()}
            {/* curve */}
            <path
              d={CURVE_PATH_40}
              fill="none"
              stroke="#2f5d8c"
              strokeWidth="3.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
            {/* probe leader to readout slip */}
            <path d={leader} fill="none" stroke="#6e675e" strokeWidth="1.5" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
            <path d={leaderHead} fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
            {/* probe dot with highlighter halo */}
            <g className="gm4-0-probe" transform={`translate(${probe.px.toFixed(2)} ${probe.py.toFixed(2)})`}>
              <circle r="13" fill="rgba(246,214,74,0.8)" />
              <circle r="5.6" fill="#2f5d8c" stroke="#fbf7ee" strokeWidth="1.8" />
            </g>
          </svg>

          {X_TICKS.map((t) => {
            const { xPct } = curvePoint(t.x, 0);
            return (
              <span
                key={t.label}
                className={`gm4-0-xtick${t.keep ? " gm4-0-tick-keep" : ""}`}
                style={{ left: `${xPct}%` }}
                aria-hidden="true"
              >
                {t.label}
              </span>
            );
          })}
          {Y_TICKS.map((t) => {
            const { yPct } = curvePoint(0, t.y);
            return (
              <span
                key={t.label}
                className={`gm4-0-ytick${t.keep ? " gm4-0-tick-keep" : ""}`}
                style={{ top: `${yPct}%` }}
                aria-hidden="true"
              >
                {t.label}
              </span>
            );
          })}

          <div className="gm4-0-dipnote" aria-hidden="true">
            <MarginNote tone="pencil" className="gm4-0-dipnote-text">
              tanh-GELU: a small dip below zero
            </MarginNote>
            <svg className="gm4-0-dipnote-arrow" viewBox="0 0 42 34" focusable="false">
              <path
                d="M3 4 C16 8 28 16 36 29 M28 22 L36 30 L38 19"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>

          {POINTS_40.map((p) => {
            const c = curvePoint(p.x, p.y);
            const solvedHere = solved && p.id === "B";
            return (
              <Fragment key={p.id}>
                <button
                  type="button"
                  className={`gm4-0-pinbtn${picked === p.id ? " gm4-0-picked" : ""}${solvedHere ? " gm4-0-correct" : ""}`}
                  style={{ left: `${c.xPct}%`, top: `${c.yPct}%` }}
                  aria-label={p.aria}
                  onClick={() => onPick(p.id)}
                >
                  <span className="gm4-0-pin" aria-hidden="true">
                    {p.id}
                  </span>
                  {solvedHere && <Tick className="gm4-0-pintick" />}
                  <span
                    className="gm4-0-pintag"
                    style={{ transform: `translate(calc(-50% + ${p.tagDx}px), calc(-50% + ${p.tagDy}px))` }}
                    aria-hidden="true"
                  >
                    {p.id} {p.label}
                  </span>
                </button>
                <span
                  className={`gm4-0-pinlabel${solvedHere ? " gm4-0-correct" : ""}`}
                  style={{ left: `${c.xPct}%`, top: `${c.yPct}%` }}
                  aria-hidden="true"
                >
                  {p.id}
                  {solvedHere && <Tick className="gm4-0-pinlabel-tick" />}
                </span>
              </Fragment>
            );
          })}
        </div>
      </div>

      <div className="gm4-0-opttags" role="group" aria-label="Marked curve points">
        {POINTS_40.map((p) => {
          const solvedHere = solved && p.id === "B";
          return (
            <button
              key={p.id}
              type="button"
              className={`gm4-0-opttag${picked === p.id ? " gm4-0-picked" : ""}${solvedHere ? " gm4-0-correct" : ""}`}
              aria-label={p.aria}
              onClick={() => onPick(p.id)}
            >
              <span className="gm4-0-optleader" aria-hidden="true" />
              <span>{p.id} {p.label}</span>
              {solvedHere && <Tick className="gm4-0-opttick" />}
            </button>
          );
        })}
      </div>

      <section className="gm4-0-check" aria-label="Check yourself: deepest dip">
        <p className="gm4-0-prompt">Two marked points sit below zero. Tap the one at the curve&apos;s deepest dip.</p>
        <div className="gm4-0-feedback">
          {solved ? (
            <p className="gm4-0-reveal">
              <strong>B at (−1, −0.159).</strong> tanh-GELU dips just below zero near −1, unlike SiLU; it climbs to 0.841 at
              x = 1 and 1.955 at x = 2.
            </p>
          ) : picked ? (
            <p className="gm4-0-nudge gm4-hand">{mark40(picked).nudge}</p>
          ) : null}
          <div className="gm4-sr" aria-live="polite" aria-atomic="true">
            <span key={check.seq}>{check.text}</span>
          </div>
        </div>
      </section>

      <div className="gm4-sr" aria-live="polite" aria-atomic="true">
        <span key={scene.seq}>{scene.text}</span>
      </div>

      <p className="gm4-prose">
        A feed-forward block splits the row two ways. The gate path passes through tanh-GELU; the up path goes straight
        through. A multiply collar pairs them number by number, and <Py>w_down</Py> projects the 256-wide product back to
        64.
      </p>
      <p className="gm4-prose">
        In Tiny Gemma the three matrices hold 49,152 numbers: 3 × 64 × 256. The gate curve dips below zero near −1 —
        tanh-GELU, not SiLU — then climbs toward 2.
      </p>

      <CodeBlock code={S4_0} label="geglu.py" output={OUT_40} className="gm4-code" />
      <p className="gm4-codenote">
        <Py>0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))</Py> is Gemma 2&apos;s tanh-GELU (
        <Py>gelu_pytorch_tanh</Py>): the cubic bump and the tanh squash give that small dip below zero.{" "}
        <Py>(gelu_tanh(h @ w_gate) * (h @ w_up)) @ w_down</Py> lets gate and up both widen the row to 256, multiplies
        element-wise, then <Py>w_down</Py> brings it back to 64.
      </p>
      <p className="gm4-bridge">One cell sits inside a layer with attention. Next: the whole layer.</p>
    </div>
  );
}
