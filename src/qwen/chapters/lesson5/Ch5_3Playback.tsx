import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Sketch } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughLine, roughRect } from "../../../lib/rough";
import { fmt } from "../../data";
import tinyRun from "../../lab/tinyRun.json";
import {
  RightStamp,
  TOY_BYTES,
  TOY_CORRECT,
  TOY_NUDGES,
  TOY_REVEAL,
  TOY_TARGETS,
  type ToyTarget,
} from "./parts";
import "./lesson.css";

type RunPoint = readonly [number, number];
type RunCheckpoint = { step: number; loss: number; sample: string };

const POINTS: readonly RunPoint[] = tinyRun.loss_steps.map((p) => [p[0], p[1]] as const);
const LAST_IDX = POINTS.length - 1;
const FIRST_STEP = POINTS[0][0];
const LAST_STEP = POINTS[LAST_IDX][0];
const MAX_LOSS = Math.max(...POINTS.map(([, loss]) => loss));
const CHECKPOINTS: readonly RunCheckpoint[] = tinyRun.checkpoints;
const NEXT = tinyRun.next_token;
const MAX_PROB = Math.max(...NEXT.probs);
const TOP_IDX = NEXT.probs.indexOf(MAX_PROB);
const CFG = tinyRun.config;
const TINY_RUN_SIGN = `Tiny Qwen run · ${fmt(CFG.params)} params · ${fmt(LAST_STEP)} steps`;

function checkpointBulbIndex(step: number): number {
  const exact = POINTS.findIndex(([s]) => s === step);
  if (exact >= 0) return exact;
  let k = 0;
  for (let j = 0; j < POINTS.length; j++) if (POINTS[j][0] <= step) k = j;
  return k;
}

const CP_IDX = CHECKPOINTS.map((c) => checkpointBulbIndex(c.step));

const xPct = (step: number) => ((step - FIRST_STEP) / (LAST_STEP - FIRST_STEP)) * 100;
const yPct = (loss: number) => 8 + (1 - loss / MAX_LOSS) * 76;

const WIRE_D = POINTS.map(([step, loss], idx) => {
  const x = xPct(step);
  const y = yPct(loss);
  if (idx === 0) return `M ${x.toFixed(2)} ${y.toFixed(2)}`;
  const [pStep, pLoss] = POINTS[idx - 1];
  const px = xPct(pStep);
  const py = yPct(pLoss);
  return `Q ${((px + x) / 2).toFixed(2)} ${((py + y) / 2 + 0.6).toFixed(2)} ${x.toFixed(2)} ${y.toFixed(2)}`;
}).join(" ");

const WIRE_PATHS = [{ d: WIRE_D, stroke: "#23201c", strokeWidth: 1.6, fill: "none" }];

const LASH_PATHS = [
  ...roughLine(2, 8, 16, 14, { seed: "qw5-playback-wire-lash-a", stroke: "#23201c", strokeWidth: 1.5, roughness: 1.2 }),
  ...roughLine(2, 16, 16, 10, { seed: "qw5-playback-wire-lash-b", stroke: "#23201c", strokeWidth: 1.5, roughness: 1.2 }),
  ...roughLine(2, 26, 16, 20, { seed: "qw5-playback-wire-lash-c", stroke: "#6e675e", strokeWidth: 1.2, roughness: 1.2 }),
];

const PLAQUE_PATHS = roughRect(3, 3, 230, 144, {
  seed: "qw5-playback-plaque",
  stroke: "rgba(251, 247, 238, 0.55)",
  strokeWidth: 1.4,
  roughness: 1.5,
});

const TICKET_PATHS = roughRect(3, 3, 334, 58, {
  seed: "qw5-playback-ticket",
  stroke: "#23201c",
  strokeWidth: 1.5,
  roughness: 1.4,
});

const STUB_PATHS: Record<ToyTarget, ReturnType<typeof roughRect>> = {
  e: roughRect(3, 3, 94, 46, { seed: "qw5-playback-stub-e", stroke: "#23201c", strokeWidth: 1.5, roughness: 1.3 }),
  "␣": roughRect(3, 3, 94, 46, { seed: "qw5-playback-stub-space", stroke: "#23201c", strokeWidth: 1.5, roughness: 1.3 }),
  l: roughRect(3, 3, 94, 46, { seed: "qw5-playback-stub-l", stroke: "#23201c", strokeWidth: 1.5, roughness: 1.3 }),
};

const TOY_STUB_LABEL: Record<ToyTarget, string> = { e: "e", "␣": "␣", l: "l" };

const CODE = `import json

run = json.load(open("src/qwen/lab/tinyRun.json"))
print("params:", run["config"]["params"], "| steps:", run["config"]["steps"])
print("loss:", run["loss_steps"][0][1], "->", run["final_loss"])
print("checkpoints:", [(c["step"], c["loss"]) for c in run["checkpoints"]])
print("sample:", run["checkpoints"][-1]["sample"].splitlines()[0])
tok = run["next_token"]
print("top:", repr(tok["candidates"][0]), "p =", round(tok["probs"][0], 6))`;

const OUTPUT = `params: 125504 | steps: 700
loss: 5.513595 -> 0.075409
checkpoints: [(0, 5.513595), (70, 0.592749), (175, 0.112618), (350, 0.093943), (525, 0.082885), (700, 0.075409)]
sample: the lantern merchant opened the stall.
top: ' stall' p = 0.809585`;

export default function Ch5_3Playback() {
  const [i, setI] = useState(LAST_IDX);
  const [playing, setPlaying] = useState(false);
  const [pick, setPick] = useState<ToyTarget | null>(null);
  const [status, setStatus] = useState("");
  const [seq, setSeq] = useState(0);
  const reduced = usePrefersReducedMotion();
  const scrubRef = useRef<HTMLDivElement>(null);
  const iRef = useRef(i);
  iRef.current = i;

  const cur = POINTS[i];
  const curStep = cur[0];
  const curLoss = cur[1];
  const atLast = i === LAST_IDX;

  let activeCp = 0;
  for (let k = 0; k < CHECKPOINTS.length; k++) if (CHECKPOINTS[k].step <= curStep) activeCp = k;

  const say = (text: string) => {
    setStatus(text);
    setSeq((s) => s + 1);
  };

  useEffect(() => {
    if (!playing) return;
    if (reduced) {
      setPlaying(false);
      return;
    }
    if (i >= LAST_IDX) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => {
      const next = i + 1;
      setI(next);
      if (next >= LAST_IDX) {
        setPlaying(false);
        const [s, l] = POINTS[next];
        setStatus(`last bulb: step ${s}, loss ${l.toFixed(2)}`);
        setSeq((n) => n + 1);
      }
    }, 90);
    return () => window.clearTimeout(timer);
  }, [playing, i, reduced]);

  useEffect(() => {
    const el = scrubRef.current;
    if (!el) return;
    const onRelease = () => {
      const [s, l] = POINTS[iRef.current];
      setStatus(`step ${s}, loss ${l.toFixed(2)}`);
      setSeq((n) => n + 1);
    };
    el.addEventListener("change", onRelease);
    return () => el.removeEventListener("change", onRelease);
  }, []);

  const wrapNextCheckpoint = (from: number) => {
    const nxt = CP_IDX.find((k) => k > from);
    return nxt === undefined ? CP_IDX[0] : nxt;
  };
  const prevCheckpoint = (from: number) => {
    let found = CP_IDX[0];
    for (const k of CP_IDX) if (k < from) found = k;
    return found;
  };
  const nextCheckpoint = (from: number) => {
    const nxt = CP_IDX.find((k) => k > from);
    return nxt === undefined ? CP_IDX[CP_IDX.length - 1] : nxt;
  };

  const onPlay = () => {
    if (reduced) {
      const n = wrapNextCheckpoint(i);
      setI(n);
      const [s, l] = POINTS[n];
      say(`checkpoint step ${s}, loss ${l.toFixed(2)}`);
      return;
    }
    if (playing) {
      setPlaying(false);
      say(`paused at step ${curStep}, loss ${curLoss.toFixed(2)}`);
      return;
    }
    const start = atLast ? 0 : i;
    setI(start);
    setPlaying(true);
    say("playing");
  };

  const jumpTo = (n: number) => {
    setPlaying(false);
    setI(n);
    const [s, l] = POINTS[n];
    say(`step ${s}, loss ${l.toFixed(2)}`);
  };

  const onReset = () => jumpTo(LAST_IDX);

  const chooseStub = (t: ToyTarget) => {
    setPick(t);
    say(`${TOY_NUDGES[t]} ${TOY_REVEAL}`);
  };

  const backDisabled = i <= CP_IDX[0];
  const stepDisabled = i >= CP_IDX[CP_IDX.length - 1];
  const toyHit = pick === TOY_CORRECT;

  const slipLines = (sample: string) =>
    sample
      .split("\n")
      .slice(0, 3)
      .map((line, idx) => (
        <span key={idx} className="qw5-53-slipline">
          {line}
        </span>
      ));

  const renderSlip = (c: RunCheckpoint, k: number, extraClass: string) => {
    const filled = c.step <= curStep;
    const active = k === activeCp;
    return (
      <div
        key={`${c.step}-${extraClass}`}
        className={`qw5-53-slip${filled ? " qw5-is-filled" : ""}${active ? " qw5-is-active" : ""}${extraClass}`}
      >
        <span className="qw5-53-peg" aria-hidden="true" />
        {filled ? (
          <>
            <span className="qw5-53-sliphead">{`step ${c.step} · loss ${c.loss.toFixed(2)}`}</span>
            <span className="qw5-53-slipbody">{slipLines(c.sample)}</span>
          </>
        ) : (
          <span className="qw5-53-slipblank" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
          </span>
        )}
      </div>
    );
  };

  const activeCheckpoint = CHECKPOINTS[activeCp];

  return (
    <div className="qw5-playback">
      <div className="qw5-53-scene">
        <p className="qw5-53-sign">
          {TINY_RUN_SIGN}
        </p>

        <div className="qw5-53-stage">
          <span className="qw5-53-pole qw5-53-pole-l" aria-hidden="true">
            <svg viewBox="0 0 18 32">
              <Sketch paths={LASH_PATHS} />
            </svg>
          </span>
          <span className="qw5-53-pole qw5-53-pole-r" aria-hidden="true">
            <svg viewBox="0 0 18 32">
              <Sketch paths={LASH_PATHS} />
            </svg>
          </span>

          <div className="qw5-53-plot">
            <svg className="qw5-53-wireline" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <Sketch paths={WIRE_PATHS} />
            </svg>
            {POINTS.map(([step, loss], idx) => (
              <span
                key={step}
                className={`qw5-53-bulb${idx <= i ? " qw5-is-lit" : ""}`}
                style={{ left: `${xPct(step)}%`, top: `${yPct(loss)}%` }}
                aria-hidden="true"
              />
            ))}
            {CHECKPOINTS.map((c, k) => {
              const [s, l] = POINTS[CP_IDX[k]];
              return (
                <span
                  key={`knot-${s}`}
                  className={`qw5-53-knot${c.step <= curStep ? " qw5-is-lit" : ""}`}
                  style={{ left: `${xPct(s)}%`, top: `${yPct(l)}%` }}
                  aria-hidden="true"
                />
              );
            })}
            <div
              className="qw5-53-playhead"
              style={
                {
                  left: `${xPct(curStep)}%`,
                  top: `${yPct(curLoss)}%`,
                  "--qw5-shift": xPct(curStep) < 14 ? "0%" : xPct(curStep) > 86 ? "-100%" : "-50%",
                } as CSSProperties
              }
            >
              <span className="qw5-53-clip" aria-hidden="true" />
              <span className="qw5-53-playtag">{`step ${curStep} · loss ${curLoss.toFixed(2)}`}</span>
            </div>
          </div>
          <span className="qw5-53-fall" aria-hidden="true">
            loss falls →
          </span>
        </div>

        <div className="qw5-53-slips">{CHECKPOINTS.map((c, k) => renderSlip(c, k, ""))}</div>

        <div className="qw5-53-narrow">
          <div className="qw5-53-knotrow" aria-hidden="true">
            {CHECKPOINTS.map((c) => (
              <span key={`narrow-knot-${c.step}`} className={`qw5-53-knotpeg${c.step <= curStep ? " qw5-is-lit" : ""}`}>
                <i />
                <em>{`step ${c.step}`}</em>
              </span>
            ))}
            <span className="qw5-53-knotcount">
              {`checkpoint ${activeCp + 1} of ${CHECKPOINTS.length}`}
            </span>
          </div>
          {renderSlip(activeCheckpoint, activeCp, " qw5-53-activeslip")}
        </div>

        <div className="qw5-53-lower">
          <div className="qw5-53-plaque">
            <svg className="qw5-53-plaqueart" viewBox="0 0 236 150" preserveAspectRatio="none" aria-hidden="true">
              <Sketch paths={PLAQUE_PATHS} />
            </svg>
            <div className="qw5-53-plaquehead">
              <span className="qw5-53-plaquetitle">next token</span>
              <span className="qw5-53-plaqueloss">{`final loss ${tinyRun.final_loss.toFixed(2)}`}</span>
            </div>
            {atLast ? (
              <div className="qw5-53-bars">
                {NEXT.candidates.map((cand, j) => {
                  const isTop = j === TOP_IDX;
                  return (
                    <div key={cand} className={`qw5-53-bar${isTop ? " qw5-is-top" : ""}`}>
                      <span className="qw5-53-barlabel">{`"${cand}"`}</span>
                      <span className="qw5-53-bartrack">
                        <span
                          className="qw5-53-barfill"
                          style={{ width: `${(NEXT.probs[j] / MAX_PROB) * 100}%` }}
                        />
                      </span>
                      <span className="qw5-53-barprob">{NEXT.probs[j].toFixed(3)}</span>
                      {isTop && (
                        <span className="qw5-53-topmark">
                          <svg viewBox="0 0 22 12" aria-hidden="true">
                            <path d="M20 6 H4 M8 2 L4 6 L8 10" />
                          </svg>
                          top
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="qw5-53-flap">reach the last bulb</div>
            )}
            <p className="qw5-53-plaqueprompt">{`prompt "${tinyRun.prompt}"`}</p>
          </div>
        </div>
      </div>

      <div className="qw5-53-controls">
        <button type="button" className="doodle-btn qw5-53-play" aria-label={playing ? "Pause" : "Play"} onClick={onPlay}>
          {playing ? "Pause" : "Play"}
        </button>
        <button
          type="button"
          className="doodle-btn qw5-53-nav"
          disabled={backDisabled}
          onClick={() => jumpTo(prevCheckpoint(i))}
        >
          Back
        </button>
        <button
          type="button"
          className="doodle-btn qw5-53-nav qw5-53-stepnav"
          disabled={stepDisabled}
          onClick={() => jumpTo(nextCheckpoint(i))}
        >
          Step
        </button>
        <div className="qw5-53-scrubwrap" ref={scrubRef}>
          <label htmlFor="qw5-53-scrub" className="qw5-53-scrublabel">
            loss point
          </label>
          <input
            id="qw5-53-scrub"
            type="range"
            className="qw5-53-scrub"
            min={0}
            max={LAST_IDX}
            step={1}
            value={i}
            aria-valuetext={`step ${curStep}, loss ${curLoss.toFixed(2)}`}
            onChange={(e) => {
              setPlaying(false);
              setI(Number(e.target.value));
            }}
          />
          <div className="qw5-53-scrubends">
            <span>{`step ${FIRST_STEP}`}</span>
            <span>{`step ${LAST_STEP}`}</span>
          </div>
        </div>
        <button type="button" className="doodle-btn qw5-53-resetbtn" onClick={onReset}>
          Reset to final
        </button>
      </div>

      <div className="qw5-53-check">
        <p className="qw5-53-prompt">Toy batch ticket: tap the target stub paired with input slot 2.</p>
        <span className="qw5-53-toylabel" aria-hidden="true">
          toy batch ticket · not the run
        </span>
        <div className="qw5-53-ticket">
          <svg className="qw5-53-ticketart" viewBox="0 0 340 64" preserveAspectRatio="none" aria-hidden="true">
            <Sketch paths={TICKET_PATHS} />
          </svg>
          <div className="qw5-53-slots" role="list" aria-label="Toy input bytes">
            {TOY_BYTES.map((byte, idx) => (
              <span key={idx} role="listitem" className={`qw5-53-slot${idx === 2 ? " qw5-is-ringed" : ""}`}>
                {idx === 2 && <span className="qw5-53-slot2">slot 2</span>}
                <span className="qw5-53-byte">{byte}</span>
                <span className="qw5-53-slotidx">{idx}</span>
              </span>
            ))}
          </div>
          <div className="qw5-53-perf" aria-hidden="true" />
          <div className="qw5-53-stubs" role="group" aria-label="Target stubs">
            {TOY_TARGETS.map((t) => {
              const isHit = pick === t && t === TOY_CORRECT;
              return (
                <button
                  key={t}
                  type="button"
                  className={`qw5-53-stub${pick === t ? " qw5-is-picked" : ""}${isHit ? " qw5-is-hit" : ""}`}
                  aria-label={`Target stub ${TOY_STUB_LABEL[t]}: tap if this is the next byte after slot 2`}
                  aria-pressed={pick === t}
                  onClick={() => chooseStub(t)}
                >
                  <svg className="qw5-53-stubart" viewBox="0 0 100 52" preserveAspectRatio="none" aria-hidden="true">
                    <Sketch paths={STUB_PATHS[t]} />
                  </svg>
                  <span className="qw5-53-stubbyte">{t}</span>
                  {isHit && <RightStamp className="qw5-53-stubstamp" />}
                </button>
              );
            })}
          </div>
        </div>
        {pick !== null && (
          <div className="qw5-53-feedback">
            <p className={toyHit ? "qw5-fb qw5-fb-hit" : "qw5-fb qw5-fb-miss"}>{TOY_NUDGES[pick]}</p>
            <p className="qw5-reveal">{TOY_REVEAL}</p>
          </div>
        )}
      </div>

      <p role="status" aria-live="polite" aria-atomic="true" className="qw5-sr">
        <span key={seq}>{status}</span>
      </p>

      <div className="qw5-prose">
        <p>
          The stall's wire holds the whole run: each bulb is one point from the lab file, hanging left to right in step
          order, and each checkpoint pegs a sample slip beneath its knot. Scrub, step back, or press Play to light bulbs
          up to the playhead. Read every loss straight from the file and print it to two decimals. At the last bulb the
          counter plaque turns those final odds into bars, so the blank slips become a sentence. That is the whole
          training loop.
        </p>
      </div>

      <CodeBlock code={CODE} label="5.3_train_curve.py" output={OUTPUT} className="qw5-code" />
    </div>
  );
}
