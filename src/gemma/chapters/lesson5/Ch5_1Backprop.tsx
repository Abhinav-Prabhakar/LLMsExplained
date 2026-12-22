import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  BACKPROP_TABS,
  CAP30_NOTE,
  probeSlope,
  SLOPE_DOTS,
  Tick,
} from "./parts";
import "./lesson.css";

const ROD_HIGHLIGHT = roughLine(46, 79, 514, 79, {
  seed: "gm5-51-rod",
  stroke: "rgba(251, 247, 238, 0.55)",
  strokeWidth: 2,
  roughness: 1.1,
});

const RINGS = [0, 1, 2, 3].map((i) =>
  roughEllipse(464 + i * 18, 81, 20, 34, {
    seed: `gm5-51-ring-${i}`,
    stroke: i < 2 ? "#C8462F" : "#6E675E",
    strokeWidth: 1.8,
    roughness: 1.2,
  })
);

const PENCIL_RINGS = [
  roughLine(54, 68, 54, 94, { seed: "gm5-51-ring-pencil-0", stroke: "rgba(110,103,94,0.6)", strokeWidth: 1.1 }),
  roughLine(70, 68, 70, 94, { seed: "gm5-51-ring-pencil-1", stroke: "rgba(110,103,94,0.5)", strokeWidth: 1.1 }),
  roughLine(86, 68, 86, 94, { seed: "gm5-51-ring-pencil-2", stroke: "rgba(110,103,94,0.4)", strokeWidth: 1.1 }),
];

const BLAME_ARROWS = [0, 1, 2, 3, 4].flatMap((i) => {
  const x = 500 - i * 82;
  return roughLine(x, 118, x - 54, 118, {
    seed: `gm5-51-blame-${i}`,
    stroke: "rgba(110, 103, 94, 0.72)",
    strokeWidth: 1.5,
  }).concat(
    roughLine(x - 54, 118, x - 45, 113, {
      seed: `gm5-51-blame-${i}-a`,
      stroke: "rgba(110, 103, 94, 0.72)",
      strokeWidth: 1.5,
    }),
    roughLine(x - 54, 118, x - 45, 123, {
      seed: `gm5-51-blame-${i}-b`,
      stroke: "rgba(110, 103, 94, 0.72)",
      strokeWidth: 1.5,
    })
  );
});

const CABINET_OUTLINE = roughRect(14, 10, 392, 140, {
  seed: "gm5-51-cabinet",
  stroke: "#23201C",
  strokeWidth: 1.8,
  roughness: 1.4,
});

const DOOR_A = roughLine(228, 26, 210, 136, {
  seed: "gm5-51-door-a",
  stroke: "#23201C",
  strokeWidth: 1.6,
  roughness: 1.3,
});

const DOOR_B = roughLine(286, 28, 304, 134, {
  seed: "gm5-51-door-b",
  stroke: "#23201C",
  strokeWidth: 1.6,
  roughness: 1.3,
});

const DOOR_ROWS = [46, 66, 86, 106, 122].flatMap((y, i) => [
  ...roughLine(54, y + 2, 190, y - 4, {
    seed: `gm5-51-doorrow-a-${i}`,
    stroke: "rgba(110, 103, 94, 0.45)",
    strokeWidth: 1.1,
    roughness: 1.1,
  }),
  ...roughLine(224, y - 4, 334, y + 2, {
    seed: `gm5-51-doorrow-b-${i}`,
    stroke: "rgba(110, 103, 94, 0.45)",
    strokeWidth: 1.1,
    roughness: 1.1,
  }),
]);

const PROBE_CURVE = Array.from({ length: 31 }, (_, i) => {
  const z = i * 5;
  const x = 14 + (z / 150) * 162;
  const y = 64 - probeSlope(z) * 54;
  return `${x.toFixed(1)},${y.toFixed(1)}`;
}).join(" ");

const FLIP_TAGS = ["+0.439", "-0.561", "+0.561", "-0.439"] as const;
const CORRECT_FLIP = "-0.561";

const NUDGES: Record<string, string> = {
  "+0.439": "That's the probability itself, 0.439104, not the gradient. The right token subtracts one.",
  "+0.561": "Right size, wrong sign: the true token's gradient is negative, so its logit gets pushed up.",
  "-0.439": "That's zero minus the probability; the gradient subtracts one from the true probability instead.",
};
const REVEAL =
  "For the right token the gradient is its probability minus one: 0.439104 - 1 = -0.561. The other five stay positive at their odds (0.266, 0.146, 0.080, 0.044, 0.024).";

const BACKPROP_PY = `import numpy as np

probs = np.array([0.439104, 0.266330, 0.146165, 0.080217, 0.044024, 0.024161])
target = np.array([1, 0, 0, 0, 0, 0])                  # " lens" is index 0
grad = probs - target
print("dlogits", np.round(grad, 3))
d_raw = grad[0] * (1 - np.tanh(3.1 / 30) ** 2)         # back through final cap
print("through final cap", f"{d_raw:.3f}")
for z, c in [(50.0, 50), (100.0, 50), (45.0, 30)]:
    print(f"slope at {z:5.1f} cap {c}: {1 - np.tanh(z / c) ** 2:.3f}")`;

const BACKPROP_OUT = `dlogits [-0.561  0.266  0.146  0.08   0.044  0.024]
through final cap -0.555
slope at  50.0 cap 50: 0.420
slope at 100.0 cap 50: 0.071
slope at  45.0 cap 30: 0.181`;

export default function Ch5_1Backprop() {
  const [active, setActive] = useState("softmax");
  const [status, setStatus] = useState(BACKPROP_TABS[0].announce);
  const [statusSeq, setStatusSeq] = useState(0);
  const [probeZ, setProbeZ] = useState(50);
  const [flipped, setFlipped] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [checkSeq, setCheckSeq] = useState(0);

  const tab = BACKPROP_TABS.find((t) => t.id === active) ?? BACKPROP_TABS[0];
  const slope = probeSlope(probeZ);

  const selectTab = (id: string) => {
    const next = BACKPROP_TABS.find((t) => t.id === id);
    if (!next) return;
    setActive(id);
    setStatus(next.announce);
    setStatusSeq((s) => s + 1);
  };

  const onProbe = (v: number) => {
    const s = probeSlope(v);
    setProbeZ(v);
    setStatus(
      `Slope probe z ${v}: 1 minus tanh squared of ${v} over 50 equals ${s.toFixed(3)}.`
    );
    setStatusSeq((seq) => seq + 1);
  };

  const pickFlip = (label: string) => {
    setPicked(label);
    if (solved) {
      setFeedback(REVEAL);
      setCheckSeq((s) => s + 1);
      return;
    }
    setFlipped(label);
    if (label === CORRECT_FLIP) {
      setSolved(true);
      setFeedback(REVEAL);
    } else {
      setFeedback(NUDGES[label]);
    }
    setCheckSeq((s) => s + 1);
  };

  return (
    <div className="gm5-scene gm5-1">
      <p className="gm5-handline">Follow blame back from the loss.</p>

      <div className="gm5-1-rodwrap">
        <svg
          className="gm5-1-rodsvg"
          viewBox="0 0 560 170"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <defs>
            <linearGradient id="gm5-1-rodgrad" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0" stopColor="rgba(214, 228, 226, 0.72)" />
              <stop offset="0.62" stopColor="rgba(226, 210, 194, 0.72)" />
              <stop offset="0.84" stopColor="#d0724f" />
              <stop offset="1" stopColor="#c8462f" />
            </linearGradient>
          </defs>
          <ellipse cx="280" cy="128" rx="248" ry="14" fill="rgba(35, 32, 28, 0.07)" />
          <rect x="24" y="70" width="512" height="20" rx="10" fill="url(#gm5-1-rodgrad)" stroke="#6e675e" strokeWidth="1.4" />
          {ROD_HIGHLIGHT.map((path, i) => (
            <path
              key={`rh-${i}`}
              d={path.d}
              fill="none"
              stroke={path.stroke}
              strokeWidth={path.strokeWidth}
              vectorEffect="non-scaling-stroke"
            />
          ))}
          <g className="gm5-1-rings">
            {PENCIL_RINGS.flat().map((path, i) => (
              <path
                key={`pr-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {RINGS.flat().map((path, i) => (
              <path
                key={`ring-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </g>
          <g className="gm5-1-blamearrows">
            {BLAME_ARROWS.map((path, i) => (
              <path
                key={`ba-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </g>
        </svg>

        <span className="gm5-1-losstag">loss 0.823</span>
        <span className="gm5-1-blame">blame ←</span>

        <div className="gm5-1-vwrap" aria-hidden="true">
          <span className="gm5-1-vline" />
          <svg className="gm5-1-varrow" viewBox="0 0 18 26" focusable="false">
            <path d="M9 2 L9 21 M3 16 L9 23 L15 16" />
          </svg>
          <span className="gm5-1-vlabel">blame flows down</span>
        </div>

        <div className="gm5-1-tabrow" role="group" aria-label="Backward stops along the rod">
          {BACKPROP_TABS.map((item) => {
            const isActive = item.id === active;
            return (
              <button
                key={item.id}
                type="button"
                className="gm5-1-tab"
                aria-pressed={isActive}
                onClick={() => selectTab(item.id)}
              >
                <svg className="gm5-1-clip" viewBox="0 0 22 18" aria-hidden="true" focusable="false">
                  <path d="M4 2 L4 11 C4 16 18 16 18 11 L18 2 M8 2 L8 9 C8 12 14 12 14 9 L14 2" />
                </svg>
                <span className="gm5-1-tablabel">{item.label}</span>
                {isActive && <span className="gm5-1-opentag">open</span>}
              </button>
            );
          })}
        </div>
      </div>

      <div className="gm5-1-slip">
        <div key={active} className="gm5-1-slipbody">
          <p className="gm5-1-sliphead">{tab.headline}</p>
          <div className="gm5-1-sliplines">
            {tab.monoLines.map((line) => (
              <span key={line} className="gm5-1-slipline">
                {line}
              </span>
            ))}
          </div>
          <span className="gm5-1-slipnote">{tab.note}</span>
        </div>
      </div>

      <div className="gm5-1-probe">
        <div className="gm5-1-probeslider">
          <Slider
            id="gm5-51-z"
            label="Slope probe z"
            min={0}
            max={150}
            step={1}
            value={probeZ}
            onChange={onProbe}
            minLabel="0"
            maxLabel="150"
            valueText={`z ${probeZ}, slope ${slope.toFixed(3)}`}
          />
          <p key={probeZ} className="gm5-1-slopeout">
            1 - tanh²(z/50) = {slope.toFixed(3)}
          </p>
        </div>

        <aside className="gm5-1-scrap" aria-label="Slope probe notes">
          <svg className="gm5-1-scrapsvg" viewBox="0 0 190 76" aria-hidden="true" focusable="false">
            <line x1="14" y1="64" x2="176" y2="64" className="gm5-1-scrapaxis" />
            <line x1="14" y1="64" x2="14" y2="8" className="gm5-1-scrapaxis" />
            <polyline points={PROBE_CURVE} className="gm5-1-scrapcurve" />
            {SLOPE_DOTS.map((dot, i) => {
              const x = 14 + (dot.z / 150) * 162;
              const y = 64 - probeSlope(dot.z) * 54;
              return (
                <circle key={i} cx={x} cy={y} r="3.2" className="gm5-1-scrapdot" />
              );
            })}
          </svg>
          <div className="gm5-1-scraplines">
            {SLOPE_DOTS.map((dot) => (
              <span key={dot.z} className="gm5-1-scrapline">
                z {dot.z} → {dot.s}
              </span>
            ))}
            <span className="gm5-1-scrapline gm5-1-scrapline-cap">{CAP30_NOTE}</span>
          </div>
        </aside>
      </div>

      <div className="gm5-1-cabinet">
        <div className="gm5-1-cabbox">
          <svg
            className="gm5-1-cabsvg"
            viewBox="0 0 420 162"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <rect x="16" y="12" width="388" height="136" rx="5" fill="rgba(214, 230, 226, 0.34)" />
            {CABINET_OUTLINE.map((path, i) => (
              <path
                key={`cab-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            <path
              d="M 26 22 L 212 14 L 196 140 L 34 132 Z"
              fill="rgba(219, 235, 232, 0.42)"
              stroke="rgba(47, 93, 140, 0.5)"
              strokeWidth="1.3"
            />
            <path
              d="M 404 22 L 220 14 L 304 138 L 396 132 Z"
              fill="rgba(219, 235, 232, 0.36)"
              stroke="rgba(47, 93, 140, 0.5)"
              strokeWidth="1.3"
            />
            {DOOR_ROWS.map((path, i) => (
              <path
                key={`dr-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {DOOR_A.map((path, i) => (
              <path
                key={`da-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {DOOR_B.map((path, i) => (
              <path
                key={`db-${i}`}
                d={path.d}
                fill="none"
                stroke={path.stroke}
                strokeWidth={path.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            <circle cx="34" cy="34" r="4.5" className="gm5-1-cabhinge" />
            <circle cx="34" cy="126" r="4.5" className="gm5-1-cabhinge" />
            <circle cx="396" cy="34" r="4.5" className="gm5-1-cabhinge" />
            <circle cx="396" cy="126" r="4.5" className="gm5-1-cabhinge" />
            <line x1="26" y1="152" x2="400" y2="152" className="gm5-1-cabrail" />
          </svg>
          <span className="gm5-1-cablabel">tied emb (256, 64)</span>
        </div>
        <p className="gm5-1-cabnote">same table as the entry catalog · no lm_head</p>

        <div className="gm5-1-cabinet-paper">
          <p className="gm5-1-prompt">
            The right token is &apos; lens&apos; at index 0. Flip the hinged tag showing its cross-entropy
            gradient.
          </p>
          <div className="gm5-1-hingetags" role="group" aria-label="Hinged gradient tags">
            {FLIP_TAGS.map((label) => {
              const isOpen = solved && label === CORRECT_FLIP;
              const isMiss = !solved && picked === label;
              return (
                <button
                  key={label}
                  type="button"
                  className={`gm5-1-flipbtn${isOpen ? " gm5-is-open" : ""}${
                    isMiss ? " gm5-1-missflip" : ""
                  }`}
                  aria-pressed={isOpen}
                  aria-expanded={flipped === label && solved}
                  aria-label={`Hinged tag ${label}`}
                  onClick={() => pickFlip(label)}
                >
                  <span className="gm5-1-hinge" aria-hidden="true" />
                  <span
                    key={isMiss ? `miss-${checkSeq}` : "rest"}
                    className={`gm5-1-flaptag${isMiss ? " gm5-1-missflap" : ""}`}
                  >
                    <span className="gm5-1-flipnum">{label}</span>
                    {isOpen && <Tick className="gm5-1-fliptick" />}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="gm5-1-checklive" aria-live="polite" aria-atomic="true">
          {feedback && (
            <p
              key={checkSeq}
              className={`gm5-feedback${solved ? " gm5-feedback-good" : " gm5-feedback-nudge"}`}
            >
              {feedback}
            </p>
          )}
        </div>
      </div>

      <div className="gm5-sr" aria-live="polite" aria-atomic="true">
        <p key={statusSeq}>{status}</p>
      </div>

      <div className="gm5-prose">
        <p>
          At softmax, blame is a subtraction: probability minus one for the right token, zero for the rest.
          The gradient is -0.561 on &apos; lens&apos; and the five rounded odds elsewhere.
        </p>
        <p>
          Blame walks back through the final cap, the tied catalog, a norm, GeGLU and the attention cap.
          Each tanh cap lets through 1 - tanh² of the blame: 0.420 at z = 50, only 0.071 at z = 100.
        </p>
      </div>

      <CodeBlock
        code={BACKPROP_PY}
        label="backprop.py"
        output={BACKPROP_OUT}
        className="gm5-code"
      />
      <p className="gm5-code-note">
        <Py>grad = probs - target</Py> — "softmax plus cross-entropy collapses to probability minus
        one-hot; the right token takes -0.561";{" "}
        <Py>d_raw = grad[0] * (1 - np.tanh(3.1 / 30) ** 2)</Py> — "one step back through the final
        30·tanh cap gives -0.555".
      </p>

      <p className="gm5-bridge">Next: the lab&apos;s own optimizer turns that blame into a weight update.</p>
    </div>
  );
}
