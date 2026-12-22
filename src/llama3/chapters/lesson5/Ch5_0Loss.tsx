import { useEffect, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { RoughBox, Sketch, Swoosh } from "../../../components/Doodle";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { CANONICAL } from "../../data";
import { MintTick, PointNote, Rough, clamp, lossState, type LossState } from "./parts";
import "./lesson.css";

const LOSS_CODE = `# loss.py — cross-entropy from the canonical six logits
import numpy as np

logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])   # (6,) one row of scores
target = 0                                           # " quiet" (index 0)

z = logits - logits.max()                            # shift: max becomes 0
log_probs = z - np.log(np.exp(z).sum())              # (6,) stable log-softmax
loss = -log_probs[target]                            # scalar: surprise at " quiet"
ppl = np.exp(loss)                                   # scalar: perplexity

np.set_printoptions(precision=3, suppress=True)
print("probs", np.exp(log_probs))                    # six odds, sum to 1
print(f"loss={loss:.3f} ppl={ppl:.2f}")`;

const LOSS_OUT = `probs [0.424 0.257 0.156 0.086 0.052 0.026]
loss=0.858 ppl=2.36`;

const CORRECT_A = "Right: 0.90 costs 0.105; 0.20 costs 1.609.";
const NUDGE_B = "0.20 is the smaller share, so surprise is larger.";
const REVEAL = "-ln(0.90) = 0.105; -ln(0.20) = 1.609. More probability on quiet, less surprise.";
const STAMP_A = "loss = -ln(0.90) = 0.105";
const STAMP_B = "loss = -ln(0.20) = 1.609";

const CARD_LABEL = {
  A: 'Card A: p of quiet equals 0.90. Tap if this card has the lower loss.',
  B: 'Card B: p of quiet equals 0.20. Tap if this card has the lower loss.',
} as const;

/* ---------- gauge geometry (viewBox 0 0 280 130) ---------- */
const GCX = 140;
const GCY = 102;

function gpt(angleDeg: number, r: number) {
  const a = (angleDeg * Math.PI) / 180;
  return { x: GCX + Math.sin(a) * r, y: GCY - Math.cos(a) * r };
}

const GAUGE_RIM = roughEllipse(GCX, GCY, 184, 184, {
  seed: "ll5-loss-gauge",
  stroke: "#23201c",
  strokeWidth: 2.3,
  roughness: 1.2,
});
const GAUGE_NEEDLE = roughLine(GCX, GCY, GCX, GCY - 58, {
  seed: "ll5-loss-needle",
  stroke: "#23201c",
  strokeWidth: 3.4,
  roughness: 0.8,
});
const GAUGE_TICKS = Array.from({ length: 9 }, (_, i) => {
  const v = i / 2;
  const angle = -60 + (v / 4) * 120;
  const major = i % 2 === 0;
  const p1 = gpt(angle, major ? 63 : 69);
  const p2 = gpt(angle, 75);
  return {
    v,
    major,
    paths: roughLine(p1.x, p1.y, p2.x, p2.y, {
      seed: `ll5-loss-tick-${i}`,
      stroke: major ? "#23201c" : "#6e675e",
      strokeWidth: major ? 2.2 : 1.5,
      roughness: 0.7,
    }),
  };
});
const GAUGE_LABELS = [0, 1, 2, 3, 4].map((v) => ({
  v,
  ...gpt(-60 + (v / 4) * 120, 50),
}));
const GAUGE_ARC = (() => {
  const a = gpt(-90, 88);
  const b = gpt(90, 88);
  return `M ${a.x} ${a.y} A 88 88 0 0 1 ${b.x} ${b.y} Z`;
})();
const GAUGE_SCALE_ARC = (() => {
  const a = gpt(-72, 72);
  const b = gpt(72, 72);
  return `M ${a.x} ${a.y} A 72 72 0 0 1 ${b.x} ${b.y}`;
})();

/* ---------- check card geometry (viewBox 0 0 104 78) ---------- */
const CARD_RIM = {
  A: roughRect(3, 3, 98, 72, {
    seed: "ll5-loss-cardA",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.6,
  }),
  B: roughRect(3, 3, 98, 72, {
    seed: "ll5-loss-cardB",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.6,
  }),
};
const CARD_ARC = {
  A: roughEllipse(52, 62, 64, 64, {
    seed: "ll5-loss-cardA-arc",
    stroke: "#23201c",
    strokeWidth: 2,
    roughness: 1.1,
  }),
  B: roughEllipse(52, 62, 64, 64, {
    seed: "ll5-loss-cardB-arc",
    stroke: "#23201c",
    strokeWidth: 2,
    roughness: 1.1,
  }),
};
const CARD_NEEDLE = (p: number) => -80 + p * 160;

function summaryText(z: number, s: LossState): string {
  return `z quiet ${z.toFixed(2)}, probability ${s.p.toFixed(3)}, loss ${s.loss.toFixed(3)}, perplexity ${s.ppl.toFixed(2)}`;
}

function GaugeFace({ loss, needleDeg, className = "" }: { loss: number; needleDeg: number; className?: string }) {
  return (
    <div className={`ll5-loss-gaugewrap ${className}`.trim()}>
      <svg
        className="ll5-loss-gauge"
        viewBox="0 0 280 130"
        preserveAspectRatio="none"
        role="img"
        aria-label={`loss gauge, 0 to 4 scale, needle at ${loss.toFixed(3)}`}
      >
        <defs>
          <clipPath id="ll5-loss-gauge-clip">
            <rect x="16" y="0" width="248" height="102" />
          </clipPath>
        </defs>
        <path d={GAUGE_ARC} fill="rgba(246,214,74,0.2)" stroke="none" />
        <g clipPath="url(#ll5-loss-gauge-clip)">
          <Sketch paths={GAUGE_RIM} />
        </g>
        <path d={GAUGE_SCALE_ARC} fill="none" stroke="#6e675e" strokeWidth="1.4" />
        <line x1="46" y1="102" x2="234" y2="102" stroke="#23201c" strokeWidth="1.8" />
        {GAUGE_TICKS.map((t) => (
          <Rough key={t.v} paths={t.paths} />
        ))}
        {GAUGE_LABELS.map((l) => (
          <text key={l.v} x={l.x} y={l.y} className="ll5-loss-gaugetick" textAnchor="middle" dominantBaseline="middle">
            {l.v}
          </text>
        ))}
        <g className="ll5-loss-needle" style={{ transform: `rotate(${needleDeg}deg)` }}>
          <Sketch paths={GAUGE_NEEDLE} />
        </g>
        <circle cx={GCX} cy={GCY} r="7.2" fill="#fbf7ee" stroke="#23201c" strokeWidth="2" />
        <circle cx={GCX} cy={GCY} r="2.6" fill="#23201c" />
        <text x={GCX} y="123" className="ll5-loss-gaugeword" textAnchor="middle">
          loss
        </text>
      </svg>
    </div>
  );
}

function CardDial({ which, p }: { which: "A" | "B"; p: number }) {
  return (
    <svg className="ll5-loss-carddial" viewBox="0 0 104 78" aria-hidden="true" focusable="false">
      <defs>
        <clipPath id={`ll5-loss-cardclip-${which}`}>
          <rect x="0" y="0" width="104" height="62" />
        </clipPath>
      </defs>
      <g clipPath={`url(#ll5-loss-cardclip-${which})`}>
        <Sketch paths={CARD_ARC[which]} />
      </g>
      <Rough paths={CARD_RIM[which]} />
      <line x1="22" y1="62" x2="82" y2="62" stroke="#23201c" strokeWidth="1.6" />
      <circle cx="12" cy="12" r="3.2" fill="#f6d64a" stroke="#23201c" strokeWidth="1.2" />
      <circle cx="92" cy="12" r="3.2" fill="#f6d64a" stroke="#23201c" strokeWidth="1.2" />
      <text x="15" y="56" className="ll5-loss-cardscale" textAnchor="middle">
        0
      </text>
      <text x="89" y="56" className="ll5-loss-cardscale" textAnchor="middle">
        1
      </text>
      <g
        className="ll5-loss-cardneedle"
        style={{ transform: `rotate(${CARD_NEEDLE(p)}deg)` }}
      >
        <line x1="52" y1="62" x2="52" y2="36" stroke="#c8462f" strokeWidth="2.6" strokeLinecap="round" />
      </g>
      <circle cx="52" cy="62" r="4.4" fill="#f6d64a" stroke="#23201c" strokeWidth="1.6" />
    </svg>
  );
}

export default function Ch5_0Loss() {
  const reduced = usePrefersReducedMotion();
  const [z0, setZ0] = useState(3.0);
  const [pick, setPick] = useState<"A" | "B" | null>(null);
  const [status, setStatus] = useState({ text: "", tick: 0 });
  const [entered, setEntered] = useState(reduced);
  const [entrance, setEntrance] = useState(!reduced);

  const state = lossState(z0);
  const { logits, p, loss, ppl } = state;

  useEffect(() => {
    if (reduced) {
      setEntered(true);
      setEntrance(false);
      return;
    }
    const t1 = window.setTimeout(() => setEntered(true), 30);
    const t2 = window.setTimeout(() => setEntrance(false), 560);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
    };
  }, [reduced]);

  const announce = (text: string) => setStatus((s) => ({ text, tick: s.tick + 1 }));

  const step = (delta: number) => {
    const next = clamp(Math.round((z0 + delta) * 10) / 10, 0, 6);
    setZ0(next);
    announce(summaryText(next, lossState(next)));
  };

  const reset = () => {
    setZ0(3.0);
    announce(summaryText(3.0, lossState(3.0)));
  };

  const choose = (which: "A" | "B") => {
    setPick(which);
    if (which === "A") {
      announce(`${CORRECT_A} ${REVEAL}`);
    } else {
      announce(`${NUDGE_B} ${REVEAL}`);
    }
  };

  const needleDeg = -60 + (clamp(loss / 4, 0, 1)) * 120;
  const shownAngle = entered ? needleDeg : -60;
  const lossDigits = loss.toFixed(3).replace(".", "").split("");

  return (
    <div className={`ll5-root ll5-loss${entrance ? " ll5-is-entering" : ""}`}>
      <div className="ll5-prose">
        <p>
          Cross-entropy boils the six odds down to one number: minus the log of the share given to the
          right token, <Py>" quiet"</Py>.
        </p>
        <p>
          Raise its logit and the share climbs, so surprise falls. Lower it and the cost rises. The
          other five shift together, keeping their gaps.
        </p>
      </div>

      <section className="ll5-loss-scene" aria-label="Surprise odometer and gauge board">
        <div className="ll5-loss-boardhead">
          <span className="ll5-loss-nameplate">prompt "{CANONICAL.prompt}"</span>
          <span className="ll5-loss-targetflag">
            <Swoosh seed="ll5-loss-swoosh" color="#F6D64A">
              target
            </Swoosh>{" "}
            <span className="ll5-loss-flagtok">" quiet"</span>
          </span>
        </div>

        <RoughBox seed="ll5-loss-board" className="ll5-loss-board">
          <div className="ll5-loss-boardin">
            <GaugeFace loss={loss} needleDeg={shownAngle} />
            <div className="ll5-loss-odo">
              <p className="ll5-loss-odotitle">cross-entropy loss</p>
              <div className="ll5-loss-window">
                <span className="ll5-loss-knurl" aria-hidden="true" />
                {lossDigits.map((d, col) => {
                  const digit = Number(d);
                  const shown = entered ? digit : 0;
                  return (
                    <span key={col} className={`ll5-loss-wheelwrap${col === 1 ? " ll5-loss-wheelwrap-dec" : ""}`}>
                      {col === 1 && (
                        <span className="ll5-loss-decimal" aria-hidden="true">
                          .
                        </span>
                      )}
                      <span className="ll5-loss-wheel" aria-hidden="true">
                        <span
                          className="ll5-loss-drum"
                          style={{
                            transform: `translateY(${-shown}em)`,
                            transitionDelay: entrance ? `${col * 60}ms` : undefined,
                          }}
                        >
                          {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => (
                            <span key={n} className="ll5-loss-drumdigit">
                              {n}
                            </span>
                          ))}
                        </span>
                      </span>
                    </span>
                  );
                })}
                <span className="ll5-loss-knurl" aria-hidden="true" />
              </div>
              <p className="ll5-loss-ppl">perplexity {ppl.toFixed(2)}</p>
            </div>
          </div>
          <div className="ll5-loss-arrownote" aria-hidden="true">
            <svg viewBox="0 0 46 22" className="ll5-loss-arrowsvg" focusable="false">
              <Rough
                paths={roughArrow(2, 16, 40, 8, {
                  seed: "ll5-loss-arrow",
                  stroke: "#6e675e",
                  strokeWidth: 1.8,
                })}
              />
            </svg>
            <span>loss = -ln p(" quiet")</span>
          </div>
        </RoughBox>

        <div className="ll5-loss-stepper">
          <span className="ll5-loss-zlabel">z(" quiet") = {z0.toFixed(2)}</span>
          <div className="ll5-loss-knobs" role="group" aria-label="Adjust quiet logit">
            <button
              type="button"
              className="ll5-loss-knob"
              aria-label="lower quiet logit by 0.5"
              disabled={z0 <= 0}
              onClick={() => step(-0.5)}
            >
              -0.5
            </button>
            <button
              type="button"
              className="ll5-loss-knob"
              aria-label="lower quiet logit by 0.1"
              disabled={z0 <= 0}
              onClick={() => step(-0.1)}
            >
              -0.1
            </button>
            <button
              type="button"
              className="ll5-loss-knob"
              aria-label="raise quiet logit by 0.1"
              disabled={z0 >= 6}
              onClick={() => step(0.1)}
            >
              +0.1
            </button>
            <button
              type="button"
              className="ll5-loss-knob"
              aria-label="raise quiet logit by 0.5"
              disabled={z0 >= 6}
              onClick={() => step(0.5)}
            >
              +0.5
            </button>
          </div>
          <button type="button" className="ll5-loss-reset" onClick={reset}>
            Reset to canonical
          </button>
        </div>

        <div className="ll5-loss-tagszone">
          <div className="ll5-loss-tags" role="group" aria-label="Six candidate logits">
            {CANONICAL.tokens.map((tok, i) => (
              <span
                key={tok}
                className={`ll5-loss-tag${i === CANONICAL.target ? " ll5-is-target" : ""}`}
              >
                {i === CANONICAL.target && (
                  <>
                    <span className="ll5-loss-punch" aria-hidden="true" />
                    <span className="ll5-loss-tagflag">target</span>
                  </>
                )}
                <span className="ll5-loss-tagtext">
                  "{tok}" {logits[i].toFixed(2)}
                </span>
              </span>
            ))}
          </div>
          <div className="ll5-loss-tagsfoot">
            <span className="ll5-loss-readout">p(" quiet") = {p.toFixed(3)}</span>
            <MarginNote tone="pencil" className="ll5-loss-sumnote">
              sum stays 10.00 · others shift together
            </MarginNote>
          </div>
        </div>

        <div className="ll5-loss-check">
          <p className="ll5-loss-checkprompt">Which gauge card shows the lower loss?</p>
          <div className="ll5-loss-cards" role="group" aria-label="Gauge card pair">
            {(["A", "B"] as const).map((which) => {
              const cp = which === "A" ? 0.9 : 0.2;
              const isPick = pick === which;
              const isCorrect = which === "A" && pick === "A";
              return (
                <button
                  key={which}
                  type="button"
                  className={`ll5-loss-card${isPick ? " ll5-is-picked" : ""}${
                    isCorrect ? " ll5-is-correct" : ""
                  }`}
                  aria-label={CARD_LABEL[which]}
                  aria-pressed={isPick}
                  onClick={() => choose(which)}
                >
                  <CardDial which={which} p={cp} />
                  <span className="ll5-loss-cardbody">
                    <span className="ll5-loss-cardname">Card {which}</span>
                    <span className="ll5-loss-cardread">p(" quiet") = {cp.toFixed(2)}</span>
                    {pick !== null && (
                      <span
                        className={`ll5-loss-stamp${which === "A" ? " ll5-is-a" : " ll5-is-b"}`}
                      >
                        {which === "A" ? STAMP_A : STAMP_B}
                      </span>
                    )}
                  </span>
                  {isCorrect && <MintTick className="ll5-loss-cardtick" />}
                </button>
              );
            })}
          </div>
          {pick === "A" && (
            <p className="ll5-loss-feedback ll5-is-good">
              <MintTick className="ll5-loss-fbtick" />
              <span>{CORRECT_A}</span>
            </p>
          )}
          {pick === "B" && (
            <p className="ll5-loss-feedback ll5-is-nudge">
              <span>{NUDGE_B}</span>
            </p>
          )}
          {pick !== null && <p className="ll5-loss-reveal">{REVEAL}</p>}
        </div>
      </section>

      <div className="ll5-prose ll5-prose-tight">
        <p>
          Perplexity is e raised to the loss, the same surprise without the logarithm: {ppl.toFixed(2)}{" "}
          here.
        </p>
      </div>

      <p className="ll5-bridge">One score per guess. Next: how blame travels back from it.</p>

      <PointNote>
        Point at <Py>log_probs = z - np.log(np.exp(z).sum())</Py> (subtracting the max and then the
        log-sum-exp keeps every <Py>exp</Py> finite; the six log-probabilities come straight out) and{" "}
        <Py>loss = -log_probs[target]</Py> (cross-entropy reads only the target&apos;s entry; the other
        five matter only through the sum that sets the shares).
      </PointNote>
      <CodeBlock code={LOSS_CODE} label="loss.py" highlightLines={[8, 9]} output={LOSS_OUT} className="ll5-code" />

      <p role="status" aria-live="polite" aria-atomic="true" className="ll5-sr-only">
        <span key={status.tick}>{status.text}</span>
      </p>
    </div>
  );
}
