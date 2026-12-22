import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { TINY, QWEN25_7B, fmt } from "../../data";
import { Live, RoughPaths, Tick } from "./parts";
import "./lesson.css";

type Stage = 0 | 1 | 2;
type Flap = 1 | 2 | null;
type TagKey = "176" | "64" | "256";

const TAGS: { key: TagKey; label: string }[] = [
  { key: "176", label: "(2, 5, 176)" },
  { key: "64", label: "(2, 5, 64)" },
  { key: "256", label: "(2, 5, 256)" },
];

const NUDGE: Record<Exclude<TagKey, "64">, string> = {
  "176": "176 is SwiGLU's inner width; the edit returns to 64.",
  "256": "256 belongs to the vocab head; the stream stays 64.",
};
const REVEAL =
  "The stream keeps its width: each stall adds a (2, 5, 64) edit back onto the same rope.";
const LIVE_HIT =
  "Shape tag (2, 5, 64): the stream keeps its width; each stall adds a (2, 5, 64) edit back onto the same rope.";

const STAGE_TEXT: Record<Stage, string> = {
  0: "Cart at entrance. Row shape (2, 5, 64).",
  1: "Cart past stall 1: attention edit added. Row shape (2, 5, 64).",
  2: "Cart past stall 2: SwiGLU edit added. Row shape (2, 5, 64).",
};

const STACK_PY = `import numpy as np

def layer_params(d, nq, nkv, hd, h):
    qkv = d * nq * hd + nq * hd + 2 * (d * nkv * hd + nkv * hd)
    return qkv + d * d + 3 * d * h + 2 * d

x = np.zeros((2, 5, 64))
for i in range(2):                               # Tiny Qwen has two blocks
    x = x + np.zeros_like(x)                     # each block returns (2, 5, 64)
print("after 2 blocks:", x.shape)
tiny = layer_params(64, 4, 2, 16, 176)
real = layer_params(3584, 28, 4, 128, 18944)
print("tiny layer:", tiny, "| real layer:", real, "| real x28:", real * 28)`;

const STACK_OUT = `after 2 blocks: (2, 5, 64)
tiny layer: 46336 | real layer: 233057792 | real x28: 6525618176`;

const LANE_GROUND = roughLine(6, 234, 594, 234, {
  seed: "qw4-0-lane",
  stroke: "#8a7d6b",
  strokeWidth: 1.4,
  roughness: 1.6,
});
const SLATE_OUTLINE = roughRect(2, 2, 576, 54, {
  seed: "qw4-0-slate",
  stroke: "#d9d2c2",
  strokeWidth: 1.5,
  roughness: 1.4,
});
const CART_BED = roughLine(4, 21, 74, 21, {
  seed: "qw4-0-cart",
  stroke: "#8a6f4d",
  strokeWidth: 2.6,
  roughness: 1.3,
});
const CART_WHEEL_1 = roughEllipse(19, 29, 15, 15, {
  seed: "qw4-0-cart-w1",
  stroke: "#23201c",
  strokeWidth: 1.7,
  fill: "#c9a66b",
});
const CART_WHEEL_2 = roughEllipse(59, 29, 15, 15, {
  seed: "qw4-0-cart-w2",
  stroke: "#23201c",
  strokeWidth: 1.7,
  fill: "#c9a66b",
});
const PLUS_RING_1 = roughEllipse(20, 20, 38, 38, {
  seed: "qw4-0-plus-1",
  stroke: "#c8462f",
  strokeWidth: 1.9,
  roughness: 1.7,
});
const PLUS_RING_2 = roughEllipse(20, 20, 38, 38, {
  seed: "qw4-0-plus-2",
  stroke: "#c8462f",
  strokeWidth: 1.9,
  roughness: 1.7,
});
const STALL_FRAME_1 = [
  ...roughRect(3, 3, 134, 122, {
    seed: "qw4-0-stall-1",
    stroke: "#6b4f2a",
    strokeWidth: 1.7,
    roughness: 1.5,
  }),
];
const STALL_FRAME_2 = [
  ...roughRect(3, 3, 134, 122, {
    seed: "qw4-0-stall-2",
    stroke: "#6b4f2a",
    strokeWidth: 1.7,
    roughness: 1.5,
  }),
];
const TOTAL_UNDERLINE = roughLine(4, 7, 128, 5, {
  seed: "qw4-0-total",
  stroke: "#c8462f",
  strokeWidth: 2,
  roughness: 1.3,
});
const SAME_ROPE_ARROW = roughArrow(6, 15, 108, 7, {
  seed: "qw4-0-samerope",
  stroke: "#6e675e",
  strokeWidth: 1.6,
  roughness: 1.4,
});
const SLIP_PATH = roughLine(2, 8, 34, 8, {
  seed: "qw4-0-slip-arrow",
  stroke: "#6e675e",
  strokeWidth: 1.5,
  roughness: 1.2,
});

function stallPaths(n: 1 | 2) {
  return n === 1 ? STALL_FRAME_1 : STALL_FRAME_2;
}

export default function Ch4_0Stack() {
  const reduced = usePrefersReducedMotion();
  const [stage, setStage] = useState<Stage>(0);
  const [openFlap, setOpenFlap] = useState<Flap>(null);
  const [checkPick, setCheckPick] = useState<TagKey | null>(null);
  const [solved, setSolved] = useState(false);
  const [live, setLive] = useState({ text: "", seq: 0 });
  const timers = useRef<number[]>([]);
  const revealRef = useRef<HTMLParagraphElement>(null);

  const clearTimers = () => {
    for (const id of timers.current) window.clearTimeout(id);
    timers.current = [];
  };

  useEffect(() => () => clearTimers(), []);

  useEffect(() => {
    if (solved && checkPick === "64") {
      revealRef.current?.focus({ preventScroll: true });
    }
  }, [solved, checkPick]);

  const announce = (text: string) => setLive((p) => ({ text, seq: p.seq + 1 }));

  const step = () => {
    clearTimers();
    const next = Math.min(2, stage + 1) as Stage;
    setStage(next);
    announce(STAGE_TEXT[next]);
  };

  const run = () => {
    clearTimers();
    if (reduced) {
      setStage(2);
      announce(STAGE_TEXT[2]);
      return;
    }
    if (stage === 2) {
      announce(STAGE_TEXT[2]);
      return;
    }
    const targets: Stage[] = stage === 0 ? [1, 2] : [2];
    targets.forEach((target, idx) => {
      const id = window.setTimeout(() => {
        setStage(target);
        announce(STAGE_TEXT[target]);
      }, 450 * (idx + 1));
      timers.current.push(id);
    });
  };

  const reset = () => {
    clearTimers();
    setStage(0);
    setOpenFlap(null);
    announce(STAGE_TEXT[0]);
  };

  const toggleFlap = (n: 1 | 2) => {
    if (openFlap === n) {
      setOpenFlap(null);
      return;
    }
    setOpenFlap(n);
    announce(n === 1 ? "Stall 1 flap open: attention edit." : "Stall 2 flap open: SwiGLU edit.");
  };

  const onTag = (key: TagKey) => {
    setCheckPick(key);
    if (key === "64") {
      setSolved(true);
      announce(LIVE_HIT);
      return;
    }
    const label = key === "176" ? "(2, 5, 176)" : "(2, 5, 256)";
    announce(`Shape tag ${label}: ${NUDGE[key]}`);
  };

  const fbClass =
    checkPick === null
      ? ""
      : checkPick === "64"
        ? " qw4-fb-good"
        : " qw4-fb-nudge";
  const fbText =
    checkPick === null ? "" : checkPick === "64" ? REVEAL : NUDGE[checkPick];

  const renderStall = (n: 1 | 2) => {
    const kind = n === 1 ? "attention" : "SwiGLU";
    const done = stage >= n;
    const open = openFlap === n;
    return (
      <div className={`qw4-0-stallwrap qw4-0-s${n}${done ? " is-done" : ""}`}>
        <svg
          className="qw4-0-side qw4-0-side-h"
          viewBox="0 0 180 164"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <path
            d="M 4 164 C 4 112, 8 26, 48 18 L 132 18 C 172 26, 176 112, 176 164"
            fill="none"
            stroke="#2f5d8c"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeDasharray={done ? undefined : "6 6"}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <svg
          className="qw4-0-side qw4-0-side-v"
          viewBox="0 0 220 164"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <path
            d="M 4 8 C 60 0, 160 0, 208 10 C 220 48, 220 116, 208 154 C 160 162, 60 162, 4 156"
            fill="none"
            stroke="#2f5d8c"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeDasharray={done ? undefined : "6 6"}
            vectorEffect="non-scaling-stroke"
          />
        </svg>

        <button
          type="button"
          className={`qw4-0-stall${open ? " is-open" : ""}`}
          aria-expanded={open}
          aria-controls={`qw4-0-flap-${n}`}
          aria-label={`stall ${n} · ${kind}`}
          onClick={() => toggleFlap(n)}
        >
          <RoughPaths
            className="qw4-0-stallframe"
            paths={stallPaths(n)}
            viewBox="0 0 140 128"
            preserveAspectRatio="none"
          />
          <span className="qw4-0-awning" aria-hidden="true" />
          <span className="qw4-0-lantern" aria-hidden="true">
            <i />
          </span>
          <span className="qw4-0-counter" aria-hidden="true" />
          <span className="qw4-0-flap" aria-hidden="true" />
          <span className="qw4-0-stalllabel">
            stall {n} · {kind}
          </span>
        </button>

        <div id={`qw4-0-flap-${n}`} className="qw4-0-flapnote" hidden={!open}>
          <span className="qw4-0-flapmain">
            {n === 1 ? "attention edit (2, 5, 64)" : "SwiGLU edit (2, 5, 64)"}
          </span>
          {n === 2 && (
            <MarginNote tone="pencil" className="qw4-0-inside">
              176 inside, 64 back out
            </MarginNote>
          )}
        </div>

        <span className="qw4-0-edittag" aria-hidden="true">
          edit
        </span>
        <span className="qw4-0-plus" aria-hidden="true">
          <RoughPaths
            className="qw4-0-plusring"
            paths={n === 1 ? PLUS_RING_1 : PLUS_RING_2}
            viewBox="0 0 40 40"
          />
          <span className="qw4-0-plusmark">+</span>
        </span>
        {done && (
          <span className="qw4-0-editslip">
            <svg className="qw4-0-editslip-arrow" viewBox="0 0 38 14" aria-hidden="true" focusable="false">
              {SLIP_PATH.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill="none"
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  strokeLinecap="round"
                />
              ))}
            </svg>
            edit (2, 5, 64)
          </span>
        )}
      </div>
    );
  };

  return (
    <section className="qw4-scene qw4-0" aria-label="Two stalls on one residual stream">
      <p className="qw4-prose">
        One token row enters the lane as <Py>x</Py>, shape (2, 5, 64). Stall 1 sends a copy
        through attention, edits it, and adds it back onto the same stream. Stall 2 does the same
        with SwiGLU. The row keeps its width through both adds. Tap a stall to lift its flap and
        read the edit. Tiny Qwen runs two stalls; Qwen2.5-7B runs 28.
      </p>

      <div className="qw4-0-stage">
        <div className="qw4-0-lane" data-stage={stage}>
          <RoughPaths
            className="qw4-0-ground"
            paths={LANE_GROUND}
            viewBox="0 0 600 250"
            preserveAspectRatio="none"
          />

          <svg
            className="qw4-0-rope-h"
            viewBox="0 0 600 250"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <path
              d="M 7 170 C 170 184, 430 184, 593 170"
              fill="none"
              stroke="#2f5d8c"
              strokeWidth="4"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
            <path
              d="M 7 174 C 170 188, 430 188, 593 174"
              fill="none"
              stroke="#2f5d8c"
              strokeOpacity="0.28"
              strokeWidth="1.4"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <svg
            className="qw4-0-rope-v"
            viewBox="0 0 32 560"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <path
              d="M 16 10 C 12 150, 20 290, 16 420 C 14 480, 17 520, 16 550"
              fill="none"
              stroke="#2f5d8c"
              strokeWidth="4"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
            />
          </svg>

          <div className="qw4-0-post qw4-0-post-l" aria-hidden="true">
            <span className="qw4-0-postlabel">entrance</span>
          </div>
          <div className="qw4-0-post qw4-0-post-r" aria-hidden="true">
            <span className="qw4-0-postlabel">exit</span>
          </div>

          {renderStall(1)}
          {renderStall(2)}

          <div className="qw4-0-cart" data-stage={stage}>
            <svg
              className="qw4-0-cartsvg"
              viewBox="0 0 78 38"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths
                paths={[...CART_BED, ...CART_WHEEL_1, ...CART_WHEEL_2]}
                viewBox="0 0 78 38"
                className="qw4-0-cartbed"
              />
              {[0, 1, 2, 3, 4].map((b) => (
                <rect
                  key={b}
                  x={9 + b * 12}
                  y={4}
                  width={9}
                  height={9}
                  rx={1}
                  fill="#e6d3a8"
                  stroke="#6b4f2a"
                  strokeWidth={1.1}
                />
              ))}
            </svg>
            <span className="qw4-0-slip">
              <span className="qw4-0-sliphl">x (2, 5, 64)</span>
            </span>
          </div>

          <div className="qw4-0-sameroope" aria-hidden="true">
            <svg className="qw4-0-sameroope-svg" viewBox="0 0 116 24" aria-hidden="true" focusable="false">
              {SAME_ROPE_ARROW.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill="none"
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  strokeLinecap="round"
                />
              ))}
            </svg>
            <MarginNote tone="pencil" className="qw4-0-sameroope-note">
              same rope
            </MarginNote>
          </div>
        </div>

        <div className="qw4-0-below">
          <div className="qw4-0-slate">
            <RoughPaths
              className="qw4-0-slatebg"
              paths={SLATE_OUTLINE}
              viewBox="0 0 580 58"
              preserveAspectRatio="none"
            />
            <span className="qw4-0-slate-in">
              <span className="qw4-0-slate-item">
                Tiny layer {fmt(TINY.layer)}
                <span className="qw4-0-blocks qw4-0-blocks-tiny">2 blocks</span>
              </span>
              <span className="qw4-0-slate-dot" aria-hidden="true">
                ·
              </span>
              <span className="qw4-0-slate-item">
                7B layer {fmt(QWEN25_7B.layer)}
              </span>
              <span className="qw4-0-slate-dot" aria-hidden="true">
                ·
              </span>
              <span className="qw4-0-slate-item qw4-0-slate-total">
                × 28 = {fmt(QWEN25_7B.layersTotal)}
                <svg
                  className="qw4-0-totalunderline"
                  viewBox="0 0 134 10"
                  aria-hidden="true"
                  focusable="false"
                >
                  <RoughPaths
                    paths={TOTAL_UNDERLINE}
                    viewBox="0 0 134 10"
                    className="qw4-0-totalunderline-paths"
                  />
                </svg>
              </span>
              <span className="qw4-0-blocks qw4-0-blocks-7b">28 blocks</span>
            </span>
          </div>

          <div className="qw4-0-plate">
            <span className="qw4-0-plate-title">row shape</span>
            <span className="qw4-0-plate-shape">(2, 5, 64)</span>
            <MarginNote tone="pencil" className="qw4-0-plate-note">
              same width
            </MarginNote>
          </div>

          <div className="qw4-0-controls" role="group" aria-label="Cart controls">
            <button type="button" className="qw4-btn qw4-0-stepbtn" onClick={step}>
              Step
            </button>
            <button type="button" className="qw4-btn qw4-0-runbtn" onClick={run}>
              Run
            </button>
            <button type="button" className="qw4-btn qw4-0-resetbtn" onClick={reset}>
              Reset
            </button>
          </div>
        </div>
      </div>

      <div className="qw4-0-check">
        <div className="qw4-0-tags" role="group" aria-label="Row shape after both stalls">
          {TAGS.map((t) => {
            const hit = solved && t.key === "64";
            return (
              <button
                key={t.key}
                type="button"
                className={`qw4-0-tag${hit ? " is-solved" : ""}${
                  checkPick === t.key && !hit ? " is-picked" : ""
                }`}
                aria-pressed={hit ? true : undefined}
                onClick={() => onTag(t.key)}
              >
                <span className="qw4-0-taghole" aria-hidden="true" />
                <span className="qw4-0-taglabel">{t.label}</span>
                {hit && <Tick className="qw4-0-tagtick" />}
              </button>
            );
          })}
        </div>
        <p className="qw4-check-prompt">Tap the tag for the row shape after both stalls.</p>
        <p
          ref={revealRef}
          tabIndex={-1}
          className={`qw4-fb qw4-0-fb${fbClass}`}
        >
          {fbText}
        </p>
        <Live text={live.text} seq={live.seq} />
      </div>

      <CodeBlock
        code={STACK_PY}
        label="4.0_stack.py"
        output={STACK_OUT}
        className="qw4-code"
      />
    </section>
  );
}
