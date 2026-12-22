import { useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  FRAMES,
  GHOST_SLOTS,
  numpyVec,
  RoughPaths,
  stageAnnouncement,
  Tick,
  TRAJ,
  TRAJ_RMS,
} from "./parts";
import type { GhostLetter, Stage, WrapMode } from "./parts";
import "./lesson.css";

const SANDWICH_CODE = `import numpy as np

eps = 1e-6
rms = lambda z, w: z / np.sqrt((z ** 2).mean() + eps) * (1 + w)
attn = lambda z: np.tanh(z)                  # stand-in for attention + wo
mlp = lambda z: 0.5 * z + 0.1                # stand-in for GeGLU
x = np.array([1.0, -2.0, 0.5, 3.0])
w0 = np.zeros(4)                             # all four norm weights start at 0
x = x + rms(attn(rms(x, w0)), w0)            # post_attention_norm wraps attn
print("after attn", np.round(x, 3), f"rms {np.sqrt((x ** 2).mean()):.3f}")
x = x + rms(mlp(rms(x, w0)), w0)             # post_feedforward_norm wraps mlp
print("after mlp ", np.round(x, 3), f"rms {np.sqrt((x ** 2).mean()):.3f}")`;

const SANDWICH_OUT = `after attn [ 1.73  -3.182  0.89   4.385] rms 2.878
after mlp  [ 2.47  -4.018  1.36   5.976] rms 3.867`;

const INITIAL_STATUS = stageAnnouncement("sandwich", 0);

export default function Ch2_3Sandwich() {
  const reduced = usePrefersReducedMotion();
  const timers = useRef<number[]>([]);
  const [mode, setMode] = useState<WrapMode>("sandwich");
  const [stage, setStage] = useState<Stage>(0);
  const [running, setRunning] = useState(false);
  const [openSlot, setOpenSlot] = useState<"pre" | "post">("pre");
  const [status, setStatus] = useState({ msg: INITIAL_STATUS, n: 0 });
  const [pick, setPick] = useState<GhostLetter | null>(null);
  const [missed, setMissed] = useState<GhostLetter[]>([]);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<{
    kind: "none" | "reveal" | "nudge";
    idx: number;
    n: number;
  }>({ kind: "none", idx: 0, n: 0 });

  const announce = (msg: string) => setStatus((s) => ({ msg, n: s.n + 1 }));

  const art = useMemo(() => {
    const column = [
      ...roughLine(82, 28, 82, 390, {
        seed: "gm2-23-column-l",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.3,
      }),
      ...roughLine(116, 28, 116, 390, {
        seed: "gm2-23-column-r",
        stroke: "#6e675e",
        strokeWidth: 1.6,
        roughness: 1.3,
      }),
      ...roughLine(90, 32, 90, 384, {
        seed: "gm2-23-column-glint",
        stroke: "#b8ad9b",
        strokeWidth: 1,
        roughness: 1.1,
      }),
      ...roughLine(72, 24, 126, 24, {
        seed: "gm2-23-mouth",
        stroke: "#8b6a35",
        strokeWidth: 2.4,
        roughness: 1.3,
      }),
      ...roughLine(20, 38, 20, 288, {
        seed: "gm2-23-bypass-l",
        stroke: "#2f5d8c",
        strokeWidth: 2.2,
        roughness: 1.3,
      }),
      ...roughLine(28, 38, 28, 288, {
        seed: "gm2-23-bypass-r",
        stroke: "#2f5d8c",
        strokeWidth: 2.2,
        roughness: 1.3,
      }),
      ...roughLine(20, 288, 84, 288, {
        seed: "gm2-23-bypass-in-l",
        stroke: "#2f5d8c",
        strokeWidth: 2.2,
        roughness: 1.3,
      }),
      ...roughLine(28, 288, 84, 288, {
        seed: "gm2-23-bypass-in-r",
        stroke: "#2f5d8c",
        strokeWidth: 2.2,
        roughness: 1.3,
      }),
      ...roughArrow(52, 274, 86, 288, {
        seed: "gm2-23-merge-l",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.2,
      }),
      ...roughArrow(146, 274, 114, 288, {
        seed: "gm2-23-merge-r",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.2,
      }),
    ];
    const ringPre = [
      ...roughEllipse(55, 16, 104, 26, {
        seed: "gm2-23-ring-pre",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.4,
      }),
      ...roughLine(96, 8, 102, 10, {
        seed: "gm2-23-clasp-pre",
        stroke: "#8b6a35",
        strokeWidth: 2.6,
        roughness: 1.1,
      }),
    ];
    const ringPost = [
      ...roughEllipse(55, 16, 104, 26, {
        seed: "gm2-23-ring-post",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.4,
      }),
      ...roughLine(96, 8, 102, 10, {
        seed: "gm2-23-clasp-post",
        stroke: "#8b6a35",
        strokeWidth: 2.6,
        roughness: 1.1,
      }),
    ];
    const station = [
      ...roughRect(2, 2, 116, 62, {
        seed: "gm2-23-station",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.5,
      }),
      ...roughLine(14, 12, 106, 12, {
        seed: "gm2-23-station-line",
        stroke: "#b8ad9b",
        strokeWidth: 1.1,
        roughness: 1,
      }),
    ];
    const junction = roughEllipse(21, 19, 38, 34, {
      seed: "gm2-23-add",
      stroke: "#8b6a35",
      strokeWidth: 2.2,
      roughness: 1.3,
    });
    const tray = [
      ...roughRect(2, 2, 248, 90, {
        seed: "gm2-23-tray",
        stroke: "#8b6a35",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      ...roughLine(12, 82, 240, 82, {
        seed: "gm2-23-tray-dish",
        stroke: "#b8ad9b",
        strokeWidth: 1.1,
        roughness: 1,
      }),
    ];
    return { column, ringPre, ringPost, station, junction, tray };
  }, []);

  useEffect(() => {
    return () => {
      timers.current.forEach((id) => window.clearTimeout(id));
      timers.current = [];
    };
  }, []);

  const frame = FRAMES[stage];
  const row = TRAJ[mode][stage];
  const rms = TRAJ_RMS[mode][stage];
  const openName = openSlot === "pre" ? frame.pre : frame.post;
  const openEq = openSlot === "pre" ? frame.preEq : frame.postEq;
  const openNote = openSlot === "pre" ? frame.preNote : frame.postNote;

  const cancelRun = () => {
    timers.current.forEach((id) => window.clearTimeout(id));
    timers.current = [];
  };

  const changeMode = (on: boolean) => {
    const next: WrapMode = on ? "sandwich" : "pre";
    cancelRun();
    setRunning(false);
    setStage(0);
    setMode(next);
    if (next === "pre") setOpenSlot("pre");
    announce(stageAnnouncement(next, 0));
  };

  const stepOnce = () => {
    if (stage === 2 || running) return;
    cancelRun();
    const next = (stage + 1) as Stage;
    setStage(next);
    announce(stageAnnouncement(mode, next));
  };

  const run = () => {
    if (stage === 2 || running) return;
    if (reduced) {
      cancelRun();
      setStage(2);
      announce(stageAnnouncement(mode, 2));
      return;
    }
    cancelRun();
    setRunning(true);
    const targets: Stage[] = stage === 0 ? [1, 2] : [2];
    targets.forEach((target, idx) => {
      const id = window.setTimeout(() => {
        setStage(target);
        announce(stageAnnouncement(mode, target));
        if (idx === targets.length - 1) setRunning(false);
      }, 600 * (idx + 1));
      timers.current.push(id);
    });
  };

  const reset = () => {
    cancelRun();
    setRunning(false);
    setStage(0);
    announce(stageAnnouncement(mode, 0));
  };

  const openCollar = (slot: "pre" | "post") => {
    setOpenSlot(slot);
    const name = slot === "pre" ? frame.pre : frame.post;
    const eq = slot === "pre" ? frame.preEq : frame.postEq;
    announce(`${name}: ${eq}.`);
  };

  const tapGhost = (letter: GhostLetter, correct: boolean, idx: number) => {
    setPick(letter);
    if (correct) {
      setSolved(true);
      setFeedback((f) => ({ kind: "reveal", idx, n: f.n + 1 }));
    } else {
      if (!missed.includes(letter)) setMissed((prev) => [...prev, letter]);
      setFeedback((f) => ({
        kind: solved ? "reveal" : "nudge",
        idx,
        n: f.n + 1,
      }));
    }
  };

  return (
    <div className="gm2-23">
      <p className="gm2-hand gm2-23-hand">Step the row down the tower.</p>

      <div className="gm2-23-main">
        <div className="gm2-23-toggle">
          <Toggle
            id="gm2-23-wrap"
            label="Norm wrap"
            checked={mode === "sandwich"}
            onChange={changeMode}
            offText="pre-norm only"
            onText="sandwich (pre + post)"
          />
        </div>

        <div className="gm2-23-actions">
          <button
            type="button"
            className="gm2-23-action gm2-23-action--step"
            disabled={stage === 2 || running}
            onClick={stepOnce}
          >
            Step
          </button>
          <button
            type="button"
            className="gm2-23-action"
            disabled={stage === 2 || running}
            onClick={run}
          >
            Run
          </button>
          <button
            type="button"
            className="gm2-23-action"
            disabled={stage === 0 && !running}
            onClick={reset}
          >
            Reset
          </button>
        </div>

        <div className="gm2-23-slip">
          <span className="gm2-23-tape" aria-hidden="true" />
          <p className="gm2-23-slip-name gm2-mono">{openName}</p>
          <p className="gm2-23-eq gm2-mono">{openEq}</p>
          <p className="gm2-23-slip-note gm2-hand">{openNote}</p>
        </div>

        <div className="gm2-23-tower">
          <div className="gm2-23-canvas">
            <RoughPaths
              paths={art.column}
              className="gm2-23-column-art"
              viewBox="0 0 260 512"
              preserveAspectRatio="none"
            />

            <span className="gm2-23-mouth gm2-hand">x in</span>
            <MarginNote tone="pencil" className="gm2-23-bypass-note">
              x skips the station
            </MarginNote>

            <div className="gm2-23-ring gm2-23-ring--pre" aria-hidden="true">
              <RoughPaths
                paths={art.ringPre}
                className="gm2-23-ring-art"
                viewBox="0 0 110 32"
                preserveAspectRatio="none"
              />
            </div>

            <div className="gm2-23-station" key={frame.station}>
              <RoughPaths
                paths={art.station}
                className="gm2-23-station-art"
                viewBox="0 0 120 66"
                preserveAspectRatio="none"
              />
              <span className="gm2-23-station-label gm2-hand">
                {frame.station}
              </span>
            </div>

            {!reduced && stage > 0 && (
              <span
                key={`${mode}-${stage}`}
                className="gm2-23-slug"
                aria-hidden="true"
              />
            )}

            {mode === "sandwich" && (
              <div className="gm2-23-ring gm2-23-ring--post" aria-hidden="true">
                <RoughPaths
                  paths={art.ringPost}
                  className="gm2-23-ring-art"
                  viewBox="0 0 110 32"
                  preserveAspectRatio="none"
                />
              </div>
            )}

            <div className="gm2-23-junction" aria-hidden="true">
              <RoughPaths
                paths={art.junction}
                className="gm2-23-junction-art"
                viewBox="0 0 42 38"
              />
              <span className="gm2-23-plus gm2-hand">+</span>
            </div>

            <div className="gm2-23-tray">
              <RoughPaths
                paths={art.tray}
                className="gm2-23-tray-art"
                viewBox="0 0 252 94"
                preserveAspectRatio="none"
              />
              <span className="gm2-23-tray-tag gm2-hand">{frame.trayLabel}</span>
              <MarginNote tone="pencil" className="gm2-23-layer-note">
                {stage === 0 ? "layer start" : stage === 2 ? "layer complete" : ""}
              </MarginNote>
              <div className="gm2-23-tray-lines" key={`${mode}-${stage}`}>
                <p className="gm2-23-row-x gm2-mono">{`x ${numpyVec(row, 3)}`}</p>
                <p className="gm2-23-row-rms gm2-mono">{`rms ${rms}`}</p>
              </div>
            </div>

            <p className="gm2-23-tally gm2-hand">one layer · two adds</p>

            <div className="gm2-23-ghosts">
              {GHOST_SLOTS.map((slot, idx) => {
                const isOk = solved && slot.correct;
                const isPick = pick === slot.letter;
                const isMiss = missed.includes(slot.letter);
                return (
                  <button
                    key={slot.letter}
                    type="button"
                    className={`gm2-23-ghost gm2-23-ghost--${slot.letter.toLowerCase()}${
                      isPick ? " gm2-23-ghost--pick" : ""
                    }${isMiss ? " gm2-23-ghost--miss" : ""}${
                      isOk ? " gm2-23-ghost--ok" : ""
                    }`}
                    aria-label={slot.aria}
                    aria-pressed={isPick}
                    onClick={() => tapGhost(slot.letter, slot.correct, idx)}
                  >
                    <span className="gm2-23-ghost-letter gm2-hand">{slot.letter}</span>
                    {isOk && (
                      <span className="gm2-23-ghost-tick" aria-hidden="true">
                        <Tick />
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="gm2-23-tags">
            {(["pre", "post"] as const).map((slot) => {
              if (slot === "post" && mode !== "sandwich") return null;
              const name = slot === "pre" ? frame.pre : frame.post;
              const isOpen = openSlot === slot;
              return (
                <button
                  key={slot}
                  type="button"
                  className={`gm2-23-tag gm2-23-tag--${slot}${
                    isOpen ? " gm2-23-tag--open" : ""
                  }`}
                  aria-pressed={isOpen}
                  aria-expanded={isOpen}
                  onClick={() => openCollar(slot)}
                >
                  <span className="gm2-23-tag-name gm2-mono">{name}</span>
                  {isOpen && <span className="gm2-23-open gm2-hand">open</span>}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      <p id="gm2-23-live" className="gm2-sr-only" role="status" aria-live="polite">
        <span key={status.n}>{status.msg}</span>
      </p>

      <div className="gm2-check gm2-23-check">
        <p className="gm2-check-prompt">
          Three ghost slots are pencilled around the tower. Tap the slot where{" "}
          <span className="gm2-mono">post_attention_layernorm</span> belongs.
        </p>
        <p
          id="gm2-23-check-live"
          className="gm2-23-feedback"
          role="status"
          aria-live="polite"
        >
          {feedback.kind === "reveal" && (
            <span key={feedback.n}>
              Between the station&apos;s output and the add:{" "}
              <Py>x = x + post_attention_layernorm(attn(input_layernorm(x)))</Py>. The
              post-norm trims attention&apos;s output before it joins the residual.
            </span>
          )}
          {feedback.kind === "nudge" && (
            <span key={feedback.n}>{GHOST_SLOTS[feedback.idx].nudge}</span>
          )}
        </p>
      </div>

      <div className="gm2-prose">
        <p>
          Each Gemma 2 layer uses four RMSNorms, plus one final norm after both layers. A
          pre-norm trims the row a sublayer reads; a post-norm trims what the sublayer writes.
        </p>
        <p>
          So each sublayer sits in a sandwich: norm, sublayer, norm, then add to the residual.
          A plain pre-norm block would leave the post-norm off.
        </p>
        <p className="gm2-bridge">
          Clean rows are ready. Lesson 3 sends them through Gemma 2&apos;s attention.
        </p>
      </div>

      <section className="gm2-code" aria-label="Python: sandwich norms">
        <CodeBlock label="sandwich.py" code={SANDWICH_CODE} output={SANDWICH_OUT} />
        <ul className="gm2-points">
          <li>
            <code className="gm2-code-inline">
              x = x + rms(attn(rms(x, w0)), w0)  # post_attention_norm wraps attn
            </code>{" "}
            — two norms around one sublayer: the inner <Py>rms</Py> is the pre-norm on x, the
            outer <Py>rms</Py> is the post-norm on attention&apos;s output; then the add.
          </li>
          <li>
            <code className="gm2-code-inline">
              x = x + rms(mlp(rms(x, w0)), w0)  # post_feedforward_norm wraps mlp
            </code>{" "}
            — the MLP repeats the same sandwich; the row and its RMS change after each add.
          </li>
        </ul>
      </section>
    </div>
  );
}
