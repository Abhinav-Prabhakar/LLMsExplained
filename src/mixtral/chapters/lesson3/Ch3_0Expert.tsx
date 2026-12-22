import { useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { MIXTRAL_8X7B, TINY } from "../../data";
import { RingDoodle, RoughPaths, TickDoodle, withCommas } from "./parts";
import "./lesson.css";

const MATRIX_PARAMS = TINY.dModel * TINY.expertHidden;
const PER_BENCH = 3 * MATRIX_PARAMS;
const PER_LAYER = TINY.experts * PER_BENCH;
const REAL_PER_BENCH = 3 * MIXTRAL_8X7B.dModel * MIXTRAL_8X7B.expertHidden;

const MILL_ALT =
  "Flour mill: x (5, 64) feeds GATE (x @ Wg, then SiLU) and UP (x @ Wu); they multiply elementwise in the trough; DOWN (x @ Wd) returns y (5, 64). One bench has 12,288 parameters.";

type Station = "gate" | "up" | "down";

const STATION_MSG: Record<Station, string> = {
  gate: "GATE: x times Wg, then SiLU. Shape (5, 64). 4,096 parameters.",
  up: "UP: x times Wu. Shape (5, 64). 4,096 parameters.",
  down: "DOWN: the mixed row times Wd. Shape (5, 64). 4,096 parameters.",
};

const EXPERT_CODE = `import numpy as np

def silu(z):
    return z / (1 + np.exp(-z))

def swiglu(x, Wg, Wu, Wd):
    return (silu(x @ Wg) * (x @ Wu)) @ Wd        # (T, h) ⊙ (T, h) → (T, d)

T, d, h = 5, 64, 64
rng = np.random.default_rng(0)
Wg, Wu, Wd = (rng.normal(scale=0.1, size=s) for s in ((d, h), (d, h), (h, d)))
x = rng.normal(size=(T, d))                      # 5 tokens, 64 numbers each
y = swiglu(x, Wg, Wu, Wd)
print(y.shape, Wg.size + Wu.size + Wd.size)`;

const EXPERT_OUT = `(5, 64) 12288`;

const CHECK_PROMPT = "Which piece is copied 8 times in every Mixtral layer?";
const CHECK_OPTS = ["SwiGLU feed-forward expert", "GQA attention block", "Router matrix"] as const;
const CHECK_NUDGES = [
  "",
  "Attention stays shared — one GQA block per layer.",
  `One tiny router per layer (${TINY.dModel}×${TINY.experts} in Tiny) feeds all eight experts.`,
] as const;
const CHECK_REVEAL = `The SwiGLU expert: gate (SiLU), up, down — ${withCommas(PER_BENCH)} params each in Tiny, ${withCommas(
  REAL_PER_BENCH
)} each in real Mixtral, eight per layer.`;

function Readout({
  stage,
  copies,
}: {
  stage: "gate" | "up" | "trough" | "down" | "all";
  copies: 1 | 8;
}) {
  if (stage === "gate") {
    return (
      <>
        GATE · <Py>x @ Wg</Py> → SiLU · <Py>(5, 64)</Py> · {withCommas(MATRIX_PARAMS)} params
      </>
    );
  }
  if (stage === "up") {
    return (
      <>
        UP · <Py>x @ Wu</Py> · <Py>(5, 64)</Py> · {withCommas(MATRIX_PARAMS)} params
      </>
    );
  }
  if (stage === "down") {
    return (
      <>
        DOWN · mixed row @ <Py>Wd</Py> · <Py>(5, 64)</Py> · {withCommas(MATRIX_PARAMS)} params
      </>
    );
  }
  if (stage === "trough") {
    return (
      <>
        <Py>silu(x @ Wg) ⊙ (x @ Wu)</Py> · multiply elementwise
      </>
    );
  }
  return (
    <>
      <Py>y (5, 64)</Py> · {withCommas(PER_BENCH)} params per bench
      {copies === 8 ? ` · 8 benches = ${withCommas(PER_LAYER)}` : ""}
    </>
  );
}

export default function Ch3_0Expert() {
  const reduced = usePrefersReducedMotion();
  const [active, setActive] = useState<"gate" | "up" | "down" | "all">("gate");
  const [copies, setCopies] = useState<1 | 8>(1);
  const [running, setRunning] = useState(false);
  const [flow, setFlow] = useState<0 | 1 | 2 | 3 | null>(null);
  const [pickedTag, setPickedTag] = useState<number | null>(null);
  const [liveMsg, setLiveMsg] = useState(STATION_MSG.gate);
  const timers = useRef<number[]>([]);

  const clearTimers = () => {
    timers.current.forEach((t) => window.clearTimeout(t));
    timers.current = [];
  };

  useEffect(
    () => () => {
      timers.current.forEach((t) => window.clearTimeout(t));
      timers.current = [];
    },
    []
  );

  const paths = useMemo(
    () => ({
      gateMark: roughLine(2, 4, 138, 4, {
        seed: "mx3-mill-gate",
        stroke: "#2f5d8c",
        strokeWidth: 2,
        roughness: 1.8,
      }),
      upMark: roughLine(2, 4, 138, 4, {
        seed: "mx3-mill-up",
        stroke: "#6e675e",
        strokeWidth: 1.8,
        roughness: 1.8,
      }),
      troughRim: roughLine(3, 5, 266, 5, {
        seed: "mx3-mill-trough",
        stroke: "#6e675e",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      stone: roughEllipse(50, 50, 86, 86, {
        seed: "mx3-mill-down",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.7,
      }),
      chute: roughArrow(4, 8, 64, 36, {
        seed: "mx3-silu-chute",
        stroke: "#2f5d8c",
        strokeWidth: 1.7,
        roughness: 1.6,
      }),
      stamp: [
        ...roughRect(2, 2, 236, 78, {
          seed: "mx3-copy-stamp",
          stroke: "#c8462f",
          strokeWidth: 2.2,
          roughness: 1.5,
        }),
        ...roughRect(7, 7, 226, 68, {
          seed: "mx3-copy-stamp-inner",
          stroke: "#c8462f",
          strokeWidth: 1.2,
          roughness: 1.7,
        }),
      ],
    }),
    []
  );

  const selectStation = (s: Station) => {
    if (running) return;
    setActive(s);
    setLiveMsg(STATION_MSG[s]);
  };

  const sendBatch = () => {
    if (running) return;
    const finalMsg =
      `Batch done: y has shape (5, 64). ${withCommas(PER_BENCH)} parameters per bench.` +
      (copies === 8 ? ` 8 benches: ${withCommas(PER_LAYER)}.` : "");
    if (reduced) {
      clearTimers();
      setRunning(false);
      setFlow(null);
      setActive("all");
      setLiveMsg(finalMsg);
      return;
    }
    clearTimers();
    setRunning(true);
    setFlow(0);
    const at = (ms: number, fn: () => void) => {
      timers.current.push(window.setTimeout(fn, ms));
    };
    at(300, () => setFlow(1));
    at(600, () => setFlow(2));
    at(900, () => setFlow(3));
    at(1200, () => {
      setFlow(null);
      setRunning(false);
      setActive("all");
      setLiveMsg(finalMsg);
    });
  };

  const toggleCopies = (on: boolean) => {
    setCopies(on ? 8 : 1);
    setLiveMsg(
      on
        ? `8 benches: ${withCommas(PER_LAYER)} expert parameters per layer.`
        : `1 bench: ${withCommas(PER_BENCH)} parameters.`
    );
  };

  const pickTag = (i: number) => {
    setPickedTag(i);
    setLiveMsg(i === 0 ? CHECK_REVEAL : CHECK_NUDGES[i]);
  };

  const stage: "gate" | "up" | "trough" | "down" | "all" =
    running && flow !== null
      ? flow === 0
        ? "gate"
        : flow === 1
          ? "up"
          : flow === 2
            ? "trough"
            : "down"
      : active;

  const stationOn = (s: Station) =>
    running
      ? (flow === 0 && s === "gate") || (flow === 1 && s === "up") || (flow === 3 && s === "down")
      : active === s;

  return (
    <div className="mx3-expert">
      <h2 className="mx3-subhead">One SwiGLU bench, copied eight times.</h2>

      <section className="mx3-scene mx3-mill" aria-label="SwiGLU flour mill">
        <svg className="mx3-sr-only" role="img" aria-label={MILL_ALT} viewBox="0 0 1 1">
          <path d="M0 0h1v1H0z" />
        </svg>

        <span className="mx3-nobias">
          <MarginNote tone="pencil">no bias</MarginNote>
        </span>

        <div className="mx3-station-group" role="group" aria-label="Choose a mill station">
          <div className="mx3-mill-flow">
            <div className="mx3-mill-top">
              <div className="mx3-slip mx3-xslip">
                <ShapeTag tone="blue">x (5, 64)</ShapeTag>
                <span className="mx3-slip-note">5 tokens, 64 numbers each</span>
              </div>

              <div className={`mx3-hopper mx3-hopper-gate${stationOn("gate") ? " mx3-is-on" : ""}`}>
                <div className="mx3-chute">
                  <span className="mx3-chute-label">SiLU chute</span>
                  <span className="mx3-chute-eq">
                    <Py>SiLU(z) = z / (1 + e⁻ᶻ)</Py>
                  </span>
                  <svg className="mx3-chute-arrow" viewBox="0 0 72 46" aria-hidden="true">
                    <RoughPaths paths={paths.chute} />
                  </svg>
                  <MarginNote tone="blue" className="mx3-chute-note">
                    SiLU smooths the gate
                  </MarginNote>
                </div>
                <button
                  type="button"
                  className="mx3-stationbtn mx3-stationbtn-gate"
                  aria-pressed={!running && active === "gate"}
                  aria-describedby="mx3-0-live"
                  onClick={() => selectStation("gate")}
                >
                  GATE
                </button>
                <svg className="mx3-underline" viewBox="0 0 140 8" preserveAspectRatio="none" aria-hidden="true">
                  <RoughPaths paths={paths.gateMark} />
                </svg>
                <div className="mx3-hopper-tags">
                  <Py>x @ Wg</Py>
                  <Py>Wg (64, 64)</Py>
                </div>
                <span className="mx3-params">{withCommas(MATRIX_PARAMS)} params each</span>
              </div>

              <div className={`mx3-hopper mx3-hopper-up${stationOn("up") ? " mx3-is-on" : ""}`}>
                <div className="mx3-chute mx3-up-mouth" aria-hidden="true">
                  <span className="mx3-chute-label">second feed</span>
                </div>
                <button
                  type="button"
                  className="mx3-stationbtn mx3-stationbtn-up"
                  aria-pressed={!running && active === "up"}
                  aria-describedby="mx3-0-live"
                  onClick={() => selectStation("up")}
                >
                  UP
                </button>
                <svg className="mx3-underline" viewBox="0 0 140 8" preserveAspectRatio="none" aria-hidden="true">
                  <RoughPaths paths={paths.upMark} />
                </svg>
                <div className="mx3-hopper-tags">
                  <Py>x @ Wu</Py>
                  <Py>Wu (64, 64)</Py>
                </div>
                <span className="mx3-params">{withCommas(MATRIX_PARAMS)} params each</span>
              </div>
            </div>

            <div className="mx3-mill-bottom">
              <div className={`mx3-trough${running && flow === 2 ? " mx3-is-flow" : ""}`}>
                <span className="mx3-cross" aria-hidden="true">
                  ⊗
                </span>
                <span className="mx3-trough-formula">
                  <Py>silu(x @ Wg)</Py> ⊙ <Py>(x @ Wu)</Py> → <Py>(5, 64)</Py>
                </span>
                <span className="mx3-trough-label">multiply elementwise</span>
                <svg
                  className="mx3-trough-rim"
                  viewBox="0 0 270 10"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                >
                  <RoughPaths paths={paths.troughRim} />
                </svg>
              </div>

              <div className={`mx3-millstone${stationOn("down") ? " mx3-is-on" : ""}`}>
                <svg className="mx3-stone-art" viewBox="0 0 100 100" aria-hidden="true">
                  <RoughPaths paths={paths.stone} />
                </svg>
                <button
                  type="button"
                  className="mx3-stationbtn mx3-stationbtn-down"
                  aria-pressed={!running && active === "down"}
                  aria-describedby="mx3-0-live"
                  onClick={() => selectStation("down")}
                >
                  DOWN
                </button>
                <span className="mx3-stone-tag">
                  <Py>@ Wd → (5, 64)</Py>
                </span>
                <span className="mx3-stone-w">
                  <Py>Wd (64, 64)</Py>
                </span>
                <span className="mx3-params">{withCommas(MATRIX_PARAMS)} params each</span>
              </div>

              <div className={`mx3-slip mx3-yslip${active === "all" && !running ? " mx3-is-done" : ""}`}>
                <ShapeTag tone="mint">y (5, 64)</ShapeTag>
                <span className="mx3-slip-note">poured by DOWN</span>
              </div>
            </div>
          </div>
        </div>

        <div className="mx3-readout-row">
          <p className="mx3-readout">
            <Readout stage={stage} copies={copies} />
          </p>
        </div>

        <div className="mx3-actions">
          <button type="button" className="mx3-send" onClick={sendBatch} disabled={running}>
            Send the batch
          </button>
          <p className="mx3-helper">Tap a station, or send the batch.</p>
        </div>

        <div className="mx3-benchstrip">
          <p className="mx3-bench-line">
            <Py>Wg (64, 64)</Py> · <Py>Wu (64, 64)</Py> · <Py>Wd (64, 64)</Py> ={" "}
            <strong>{withCommas(PER_BENCH)} params per bench</strong>
          </p>
          <p className="mx3-bench-real">
            real: {withCommas(REAL_PER_BENCH)} each ·{" "}
            <span className="mx3-bench-total">
              total {withCommas(copies === 8 ? PER_LAYER : PER_BENCH)}
            </span>
          </p>
          <p className="mx3-bench-hand">
            <MarginNote tone="pencil">4,096 each</MarginNote> ·{" "}
            <span className="mx3-tally">
              {withCommas(MATRIX_PARAMS)} × 3 = {withCommas(PER_BENCH)}
            </span>{" "}
            · <MarginNote tone="ink">one bench = {withCommas(PER_BENCH)}</MarginNote>
          </p>
          <p className="mx3-caption">
            Tiny (5, 64) · real y (B, T, {MIXTRAL_8X7B.dModel})
          </p>
        </div>

        <div className={`mx3-copyblock${copies === 8 ? " mx3-is-eight" : ""}`}>
          {copies === 8 && (
            <span className="mx3-ghosts" aria-hidden="true">
              {Array.from({ length: 7 }, (_, i) => (
                <span key={i} className="mx3-ghost" />
              ))}
            </span>
          )}
          <div className="mx3-copy-body">
            <div className="mx3-stamp">
              <svg
                className="mx3-stamp-frame"
                viewBox="0 0 240 82"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <RoughPaths paths={paths.stamp} />
              </svg>
              <span className="mx3-stamp-mark" aria-hidden="true">
                ×8
              </span>
              <span className="mx3-stamp-text">
                {copies === 8 ? (
                  <>
                    ×8 copies per layer = {withCommas(PER_LAYER)}
                  </>
                ) : (
                  <>1 bench = {withCommas(PER_BENCH)} params</>
                )}
              </span>
            </div>
            <p className="mx3-copy-hand">
              {copies === 8 ? (
                <MarginNote tone="red">
                  {TINY.experts} × {withCommas(PER_BENCH)} = {withCommas(PER_LAYER)}
                </MarginNote>
              ) : (
                <MarginNote tone="pencil">one bench = {withCommas(PER_BENCH)}</MarginNote>
              )}
            </p>
          </div>
          <div className="mx3-toggle-wrap">
            <Toggle
              id="mx3-copies"
              label="Expert copies"
              checked={copies === 8}
              onChange={toggleCopies}
              offText="1 bench"
              onText="8 benches"
            />
          </div>
        </div>
      </section>

      <div className="mx3-prose">
        <p>
          A token row arrives with {TINY.dModel} numbers. Gate and up each make {TINY.expertHidden} new
          numbers; SiLU smooths the gate, and the two multiply elementwise in the trough.
        </p>
        <p>
          One millstone mixes those {TINY.expertHidden} products back to {TINY.dModel}. Gate, up, down:{" "}
          {withCommas(PER_BENCH)} weights, no bias.
        </p>
        <p className="mx3-bridge">Eight copies, one per expert. Next: who picks between them?</p>
      </div>

      <section className="mx3-check mx3-copycheck" aria-label="Check yourself: which piece is copied">
        <p className="mx3-check-prompt">{CHECK_PROMPT}</p>
        <div className="mx3-hangwire" aria-hidden="true" />
        <div className="mx3-copytags" role="group" aria-label="Choose the copied piece">
          {CHECK_OPTS.map((opt, i) => {
            const chosen = pickedTag === i;
            const correct = chosen && i === 0;
            const wrong = chosen && i !== 0;
            return (
              <button
                key={opt}
                type="button"
                className={`mx3-copytag${chosen ? " mx3-is-chosen" : ""}${
                  correct ? " mx3-is-correct" : ""
                }${wrong ? " mx3-is-nudge" : ""}`}
                aria-pressed={chosen}
                aria-describedby="mx3-0-live"
                onClick={() => pickTag(i)}
              >
                {wrong && <RingDoodle seed={`mx3-tag-ring-${i}`} className="mx3-tag-ring" />}
                <span className="mx3-copytag-text">{opt}</span>
                {chosen && (
                  <span className="mx3-tag-stamp" aria-hidden="true">
                    ×8
                  </span>
                )}
                {correct && <TickDoodle className="mx3-tick mx3-tag-tick" />}
              </button>
            );
          })}
        </div>
        <p
          id="mx3-0-live"
          role="status"
          aria-live="polite"
          className={`mx3-live${pickedTag === 0 ? " mx3-live-good" : pickedTag !== null ? " mx3-live-nudge" : ""}`}
        >
          {liveMsg}
        </p>
      </section>

      <section className="mx3-code" aria-label="Python: one SwiGLU expert">
        <CodeBlock label="expert.py" code={EXPERT_CODE} output={EXPERT_OUT} />
        <p className="mx3-code-caption">S3.0 · expert.py · one bench</p>
        <ul className="mx3-points">
          <li>
            <Py>return (silu(x @ Wg) * (x @ Wu)) @ Wd</Py> — GATE goes through <Py>silu</Py>, then
            multiplies the UP branch elementwise (not added), and DOWN mixes the 64 products back to
            64 numbers.
          </li>
          <li>
            <Py>Wg.size + Wu.size + Wd.size</Py> — three <Py>64 × 64</Py> matrices ={" "}
            <Py>3 × 4,096 = 12,288</Py> parameters for one bench. No biases anywhere; <Py>x</Py> is 5
            tokens × 64 numbers and the seed-0 weights are stand-ins.
          </li>
        </ul>
      </section>
    </div>
  );
}
