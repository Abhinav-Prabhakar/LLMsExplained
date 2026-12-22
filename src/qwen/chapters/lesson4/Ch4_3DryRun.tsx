import { useEffect, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY, PROMPT, CANONICAL, softmax } from "../../data";
import { Live, RoughPaths, Tick } from "./parts";
import "./lesson.css";

type StageNum = 1 | 2 | 3 | 4 | 5 | 6;

const STAGES = [
  { tag: "ids", stamp: "ids (T,)" },
  { tag: "x", stamp: `x (T, ${TINY.dModel})` },
  { tag: "q", stamp: `q (T, ${TINY.heads}, ${TINY.headDim})` },
  { tag: "blocks", stamp: `blocks (T, ${TINY.dModel})` },
  { tag: "logits", stamp: `logits (${TINY.vocab},)` },
  { tag: "odds", stamp: "probs (6,)" },
] as const;

const PROBS = softmax(CANONICAL.logits);
const P_TEXT = PROBS.map((p) => p.toFixed(3));
const LOSS = (-Math.log(PROBS[0])).toFixed(6);
const SUM_TEXT = P_TEXT.reduce((a, s) => a + Number(s), 0).toFixed(3);
const CORRECT = 1;

const quoted = (i: number) => `"${CANONICAL.tokens[i]}"`;

const NUDGE: Record<number, string> = {
  0: "That's the winner at 0.448; look one lantern down.",
  2: "Third at 0.149; second place sits between.",
  3: "Fourth at 0.082; second place is brighter.",
  4: "Fifth at 0.050; second place is near the top.",
  5: "Dimmest at 0.025; second place is near the top.",
};

const DRY_RUN_PY = `import numpy as np

cands = [" stall", " gate", " ledger", " crate", " shutters", " curtain"]
logits = np.array([3.2, 2.6, 2.1, 1.5, 1.0, 0.3])
e = np.exp(logits - logits.max()); p = e / e.sum()
print([f"{v:.3f}" for v in p])
print("top:", repr(cands[p.argmax()]), "p =", f"{p.max():.3f}",
      "| loss:", f"{-np.log(p[0]):.6f}")`;

const DRY_RUN_OUT = `['0.448', '0.246', '0.149', '0.082', '0.050', '0.025']
top: ' stall' p = 0.448 | loss: 0.802088`;

const PLANKS = [
  ...roughLine(10, 34, 590, 33, {
    seed: "qw4-3-counter-1",
    stroke: "#6b4f2a",
    strokeWidth: 1.6,
    roughness: 1.5,
  }),
  ...roughLine(10, 62, 590, 63, {
    seed: "qw4-3-counter-2",
    stroke: "#6b4f2a",
    strokeWidth: 1.6,
    roughness: 1.5,
  }),
  ...roughLine(10, 88, 590, 87, {
    seed: "qw4-3-counter-3",
    stroke: "#6b4f2a",
    strokeWidth: 1.4,
    roughness: 1.5,
  }),
];
const LEVER_PLATE = roughRect(12, 72, 40, 18, {
  seed: "qw4-3-lever",
  stroke: "#7a5a22",
  strokeWidth: 2,
  roughness: 1.3,
  fill: "#d9b45c",
});
const LEVER_ARM = roughLine(32, 76, 32, 16, {
  seed: "qw4-3-lever-arm",
  stroke: "#b08d3f",
  strokeWidth: 5.5,
  roughness: 1.1,
});
const LEVER_KNOB = roughEllipse(32, 12, 14, 14, {
  seed: "qw4-3-lever-knob",
  stroke: "#7a5a22",
  strokeWidth: 1.8,
  fill: "#e6c873",
});
const LAST_RING = roughEllipse(32, 20, 58, 36, {
  seed: "qw4-3-slip-last",
  stroke: "#c8462f",
  strokeWidth: 1.8,
  roughness: 1.6,
});

function Qtok({ i, className = "" }: { i: number; className?: string }) {
  return <span className={`qw4-3-qtok ${className}`.trim()}>{quoted(i)}</span>;
}

function stageLive(s: StageNum): string {
  const idx = s - 1;
  const stamp = STAGES[idx].stamp;
  if (s === 6) {
    return `Stage 6 of 6: ${stamp}. Six odds lit. Top ${quoted(0)} p ${P_TEXT[0]}, loss ${LOSS}.`;
  }
  return `Stage ${s} of 6: ${stamp}. Odds dark.`;
}

function pickLive(i: number): string {
  const head = `Pinned ${quoted(i)}: p ${P_TEXT[i]}.`;
  if (i === CORRECT) {
    return `${head} Second place: behind ${quoted(0)} at ${P_TEXT[0]}, ahead of ${quoted(2)} at ${P_TEXT[2]}.`;
  }
  return `${head} ${NUDGE[i]}`;
}

export default function Ch4_3DryRun() {
  const [stage, setStage] = useState<StageNum>(1);
  const [pinned, setPinned] = useState<number | null>(null);
  const [checkPick, setCheckPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [live, setLive] = useState({ text: "", seq: 0 });
  const [pulse, setPulse] = useState(0);
  const revealRef = useRef<HTMLParagraphElement>(null);

  const lit = stage === 6;

  useEffect(() => {
    if (solved && checkPick === CORRECT) {
      revealRef.current?.focus({ preventScroll: true });
    }
  }, [solved, checkPick]);

  const announce = (text: string) => setLive((p) => ({ text, seq: p.seq + 1 }));

  const goStage = (next: StageNum) => {
    setStage(next);
    setPulse((p) => p + 1);
    announce(stageLive(next));
  };

  const step = () => {
    const next = Math.min(6, stage + 1) as StageNum;
    goStage(next);
  };

  const back = () => {
    const next = Math.max(1, stage - 1) as StageNum;
    goStage(next);
  };

  const reset = () => {
    setStage(1);
    setPinned(null);
    setPulse((p) => p + 1);
    announce(stageLive(1));
  };

  const pickOdds = (i: number) => {
    if (stage < 6) setStage(6);
    setPinned(i);
    setCheckPick(i);
    if (i === CORRECT) setSolved(true);
    announce(pickLive(i));
  };

  const fbClass =
    checkPick === null ? "" : checkPick === CORRECT ? " qw4-fb-good" : " qw4-fb-nudge";
  const hit = checkPick === CORRECT && solved;

  const pinnedMain =
    pinned !== null ? (
      <>
        <Qtok i={pinned} /> · p {P_TEXT[pinned]}
      </>
    ) : lit ? (
      <>
        top <Qtok i={0} /> · p {P_TEXT[0]} · loss {LOSS}
      </>
    ) : (
      "tap a lantern to pin p"
    );

  return (
    <section className="qw4-scene qw4-3" aria-label="Tiny Qwen dry run at the stall counter">
      <p className="qw4-prose">
        The prompt waits on a paper ticket: &quot;{PROMPT}&quot;. Six token lanterns carry it
        across the counter; Step, Back, or a tap stamps each shape. At the last lantern the six
        odds lanterns light behind the counter, bars sized to <Py>p</Py>. <Qtok i={0} /> leads at{" "}
        {P_TEXT[0]}; the six odds sum to {SUM_TEXT}.
      </p>

      <div className="qw4-3-stage" data-stage={stage}>
        <div className="qw4-3-oddsrack" role="group" aria-label="Six odds lanterns">
          {CANONICAL.tokens.map((_, i) => {
            const isPinned = pinned === i;
            return (
              <button
                key={CANONICAL.tokens[i]}
                type="button"
                className={`qw4-3-odds${lit ? " is-lit" : ""}${
                  lit && isPinned ? " is-pinned" : ""
                }${lit && i === 0 ? " is-top" : ""}${
                  solved && i === CORRECT ? " is-solved" : ""
                }`}
                style={{ "--qw4-i": i } as CSSProperties}
                aria-pressed={isPinned}
                aria-label={lit ? `${quoted(i)} p ${P_TEXT[i]}` : quoted(i)}
                onClick={() => pickOdds(i)}
              >
                <span className="qw4-3-oddslabel">
                  <Qtok i={i} />
                </span>
                {lit && (
                  <span className="qw4-3-bar" aria-hidden="true">
                    <span
                      className="qw4-3-barfill"
                      style={{ width: `${(PROBS[i] / PROBS[0]) * 100}%` }}
                    />
                  </span>
                )}
                {lit && <span className="qw4-3-oddsval">{P_TEXT[i]}</span>}
                {lit && i === 0 && <span className="qw4-3-toptag">top</span>}
                {lit && isPinned && (
                  <>
                    <span className="qw4-3-pinring" aria-hidden="true" />
                    <span className="qw4-3-pin" aria-hidden="true" />
                  </>
                )}
                {solved && i === CORRECT && <Tick className="qw4-3-oddstick" />}
              </button>
            );
          })}
        </div>

        <div className="qw4-3-chalk" aria-hidden={!lit}>
          {lit && (
            <>
              <span className="qw4-3-chalk-sum">sum {SUM_TEXT}</span>
              <span className="qw4-3-chalk-top">
                top <Qtok i={0} /> · p {P_TEXT[0]} · loss {LOSS}
              </span>
            </>
          )}
        </div>

        <div className="qw4-3-middle">
          <div className="qw4-3-counter">
            <RoughPaths
              className="qw4-3-planks"
              paths={PLANKS}
              viewBox="0 0 600 100"
              preserveAspectRatio="none"
            />
            <span className="qw4-3-notches" aria-hidden="true">
              {STAGES.map((s, idx) => (
                <i
                  key={s.tag}
                  className={`qw4-3-notch${stage > idx ? " is-on" : ""}${
                    stage === idx + 1 ? " is-now" : ""
                  }`}
                />
              ))}
            </span>
            <span className="qw4-3-ticket">
              <span className="qw4-3-tapetape" aria-hidden="true" />
              {PROMPT}
            </span>
            <div className="qw4-3-tokenrow" role="group" aria-label="Token lanterns">
              {STAGES.map((s, idx) => {
                const n = (idx + 1) as StageNum;
                const active = stage === n;
                return (
                  <button
                    key={s.tag}
                    type="button"
                    className={`qw4-3-token${active ? " is-active" : ""}`}
                    aria-current={active ? "step" : undefined}
                    onClick={() => goStage(n)}
                  >
                    <span className="qw4-3-tokenhook" aria-hidden="true" />
                    <span className="qw4-3-tokenlantern" aria-hidden="true">
                      <i />
                    </span>
                    <span className="qw4-3-tokentag">{s.tag}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <button type="button" className="qw4-3-lever" onClick={step} aria-label="Step">
            <svg
              className="qw4-3-leversvg"
              viewBox="0 0 64 96"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths paths={LEVER_PLATE} viewBox="0 0 64 96" />
              <path
                className="qw4-3-leverarc"
                d="M 42 18 C 53 29, 57 42, 55 56"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.3"
                strokeLinecap="round"
                strokeDasharray="3 4"
              />
              <path
                className="qw4-3-leverarc"
                d="M 47 64 C 47 76, 43 84, 35 88"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.3"
                strokeLinecap="round"
                strokeDasharray="3 4"
              />
              <g key={pulse} className="qw4-3-leverarm">
                <RoughPaths paths={LEVER_ARM} viewBox="0 0 64 96" />
                <RoughPaths paths={LEVER_KNOB} viewBox="0 0 64 96" />
              </g>
            </svg>
            <span className="qw4-3-leverlabel">Step</span>
          </button>

          <div className="qw4-3-ctrls">
            <button type="button" className="qw4-btn qw4-3-back" onClick={back}>
              Back
            </button>
            <button type="button" className="qw4-btn qw4-3-reset" onClick={reset}>
              Reset
            </button>
          </div>
        </div>

        <div className="qw4-3-sliparea">
          <div className="qw4-3-checkout">
            <div className="qw4-3-stamps">
              {STAGES.map((s, idx) => {
                const earned = stage > idx;
                const isLast = idx === STAGES.length - 1;
                return (
                  <span
                    key={s.tag}
                    className={`qw4-3-stampwrap${isLast ? " is-last" : ""}`}
                  >
                    <span className={`qw4-3-stamp${earned ? " is-earned" : ""}`}>
                      <span className="qw4-3-stampin">{earned ? s.stamp : ""}</span>
                    </span>
                    {isLast && (
                      <svg
                        className="qw4-3-lastring"
                        viewBox="0 0 64 40"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                        focusable="false"
                      >
                        {LAST_RING.map((p, i) => (
                          <path
                            key={i}
                            d={p.d}
                            fill="none"
                            stroke={p.stroke}
                            strokeWidth={p.strokeWidth}
                            strokeLinecap="round"
                            vectorEffect="non-scaling-stroke"
                          />
                        ))}
                      </svg>
                    )}
                  </span>
                );
              })}
            </div>
            <span className="qw4-3-lastnote" aria-hidden="true">
              <MarginNote tone="pencil">last row only</MarginNote>
              <svg className="qw4-3-lastarrow" viewBox="0 0 44 26" aria-hidden="true" focusable="false">
                <path
                  d="M 37 2 C 35 11, 25 18, 12 23"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
                <path
                  d="M 13 12 L 11 23 L 22 20"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
          </div>

          <div className="qw4-3-pinned">
            <span className="qw4-3-pinnedmain">{pinnedMain}</span>
            {lit && <span className="qw4-3-pinnedsum">sum {SUM_TEXT}</span>}
          </div>
        </div>
      </div>

      <div className="qw4-3-check">
        <p className="qw4-check-prompt">Tap the second-place lantern — not the winner.</p>
        <p ref={revealRef} tabIndex={-1} className={`qw4-fb qw4-3-fb${fbClass}`}>
          {checkPick === null ? (
            ""
          ) : hit ? (
            <>
              <Qtok i={1} /> is second at p {P_TEXT[1]}: behind <Qtok i={0} /> ({P_TEXT[0]}), ahead
              of <Qtok i={2} /> ({P_TEXT[2]}).
            </>
          ) : (
            NUDGE[checkPick]
          )}
        </p>
        <Live text={live.text} seq={live.seq} />
      </div>

      <CodeBlock
        code={DRY_RUN_PY}
        label="4.3_dry_run.py"
        output={DRY_RUN_OUT}
        className="qw4-code"
      />
    </section>
  );
}
