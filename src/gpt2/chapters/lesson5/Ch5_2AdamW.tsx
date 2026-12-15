import { useCallback, useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { AdamPlot } from "./AdamPlot";
import { AdamClock } from "./AdamClock";
import { AdamLevers } from "./AdamLevers";
import {
  CLOCK_TOTAL,
  advanceSim,
  initialSim,
  lrAt,
  lrMult,
  type SimState,
} from "./math";
import { OPTIM_OUT, OPTIM_PY } from "./snippets";
import "./lesson.css";

function liveScore(sim: SimState): string {
  return `step ${sim.n} · AdamW w = ${sim.adam.w.toFixed(4)} · loss ${(0.1 * (sim.adam.w - 3) ** 2).toFixed(4)} · SGD w = ${sim.sgd.w.toFixed(4)} · loss ${(0.1 * (sim.sgd.w - 3) ** 2).toFixed(4)}`;
}

const INITIAL_LIVE = liveScore(initialSim());

export default function Ch5_2AdamW() {
  const reduced = usePrefersReducedMotion();
  const [lr, setLr] = useState(0.1);
  const [wd, setWd] = useState(0.01);
  const [clockOn, setClockOn] = useState(false);
  const [sim, setSim] = useState<SimState>(initialSim);
  const [bursting, setBursting] = useState(false);
  const [resetFlash, setResetFlash] = useState(false);
  const [scoreLive, setScoreLive] = useState(INITIAL_LIVE);

  const flashTimer = useRef<number | null>(null);
  const burstTimer = useRef<number | null>(null);

  const cancelBurst = useCallback(() => {
    if (burstTimer.current !== null) {
      window.clearTimeout(burstTimer.current);
      burstTimer.current = null;
    }
    setBursting(false);
  }, []);

  useEffect(
    () => () => {
      if (flashTimer.current !== null) window.clearTimeout(flashTimer.current);
      if (burstTimer.current !== null) window.clearTimeout(burstTimer.current);
    },
    []
  );

  const flashReset = useCallback(() => {
    setResetFlash(true);
    if (flashTimer.current !== null) window.clearTimeout(flashTimer.current);
    flashTimer.current = window.setTimeout(() => {
      setResetFlash(false);
      flashTimer.current = null;
    }, 1400);
  }, []);

  const resetForSettings = useCallback(() => {
    cancelBurst();
    setSim(initialSim());
    setScoreLive(INITIAL_LIVE);
    flashReset();
  }, [cancelBurst, flashReset]);

  const handleLr = (v: number) => {
    setLr(v);
    resetForSettings();
  };

  const handleWd = (v: number) => {
    setWd(v);
    resetForSettings();
  };

  const handleClock = (v: boolean) => {
    setClockOn(v);
    resetForSettings();
  };

  const resetAll = () => {
    cancelBurst();
    if (flashTimer.current !== null) {
      window.clearTimeout(flashTimer.current);
      flashTimer.current = null;
    }
    setResetFlash(false);
    setSim(initialSim());
    setScoreLive(INITIAL_LIVE);
  };

  const clockDone = clockOn && sim.t >= CLOCK_TOTAL;

  const stepOnce = () => {
    if (bursting || clockDone) return;
    const next = advanceSim(sim, lr, wd, clockOn, 1)[0];
    if (!next) return;
    setSim(next);
    setScoreLive(liveScore(next));
    if (resetFlash) setResetFlash(false);
  };

  const runTen = () => {
    if (bursting || clockDone) return;
    const snaps = advanceSim(sim, lr, wd, clockOn, 10);
    if (snaps.length === 0) return;
    setResetFlash(false);
    const finalSnap = snaps[snaps.length - 1];
    if (reduced) {
      setSim(finalSnap);
      setScoreLive(liveScore(finalSnap));
      return;
    }
    setBursting(true);
    let i = 0;
    const tick = () => {
      const snap = snaps[i];
      setSim(snap);
      i += 1;
      if (i < snaps.length) {
        burstTimer.current = window.setTimeout(tick, 70);
      } else {
        burstTimer.current = null;
        setBursting(false);
        setScoreLive(liveScore(snap));
      }
    };
    burstTimer.current = window.setTimeout(tick, 70);
  };

  const onScrubClock = (v: number) => {
    if (bursting) return;
    const clamped = Math.max(0, Math.min(CLOCK_TOTAL - 1, v));
    setSim((prev) => ({ ...prev, t: clamped }));
  };

  const displayIdx = Math.min(sim.t, CLOCK_TOTAL - 1);
  const mult = lrMult(displayIdx);
  const effLr = lrAt(displayIdx, lr);
  const lrReadout = clockOn
    ? `this step: peak ${lr.toFixed(2)} × ${mult.toFixed(3)} = ${effLr.toFixed(4)}`
    : `steady lr ${lr.toFixed(2)}`;

  const primaryLabel = clockDone ? "Clock done" : "Step";

  return (
    <div className="l5-scene l5-adam">
      <AdamPlot
        adam={sim.adam}
        sgd={sim.sgd}
        n={sim.n}
        lr={lr}
        wd={wd}
        adamTrail={sim.adamTrail}
        sgdTrail={sim.sgdTrail}
        scoreLive={scoreLive}
      />

      <div className="l5-adam-controls">
        <div className="l5-adam-sliders">
          <Slider
            id="adam-lr"
            label="learning rate"
            min={0}
            max={0.3}
            step={0.01}
            value={lr}
            onChange={handleLr}
            minLabel="0.00"
            maxLabel="0.30"
            valueText={lr.toFixed(2)}
          />
          <Slider
            id="adam-wd"
            label="weight decay"
            min={0}
            max={0.3}
            step={0.01}
            value={wd}
            onChange={handleWd}
            minLabel="0.00"
            maxLabel="0.30"
            valueText={wd.toFixed(2)}
          />
        </div>

        <div className="l5-adam-actions">
          <div className="l5-adam-btns">
            <button
              type="button"
              className="doodle-btn l5-adam-stepbtn"
              onClick={stepOnce}
              disabled={bursting || clockDone}
            >
              {primaryLabel}
            </button>
            <button
              type="button"
              className="doodle-btn l5-adam-runbtn"
              onClick={runTen}
              disabled={bursting || clockDone}
            >
              Run 10 steps
            </button>
            <button type="button" className="l5-adam-resetbtn" onClick={resetAll}>
              Reset
            </button>
          </div>
          <div className="l5-adam-togglewrap">
            <span className="l5-adam-togglelabel">Ride the LR clock</span>
            <Toggle
              id="adam-clock-toggle"
              label="Ride the LR clock"
              checked={clockOn}
              onChange={handleClock}
              offText="off"
              onText="on"
            />
          </div>
          <p className="l5-adam-lrreadout">{lrReadout}</p>
        </div>
      </div>

      <p className="l5-adam-flash" role="status" aria-live="polite">
        {resetFlash ? "Reset: new settings, fresh walkers." : ""}
      </p>

      <AdamClock
        clockOn={clockOn}
        t={sim.t}
        lr={lr}
        onScrub={onScrubClock}
        disabled={bursting}
      />

      <AdamLevers />

      <div className="l5-prose">
        <p>
          SGD steps straight along the slope. AdamW&apos;s hiker keeps two notebooks: momentum, a running average of
          gradients, and variance, a running average of squared gradients. Their ratio keeps steps steady even on tiny
          slopes.
        </p>
        <p>
          Weight decay shrinks every weight a hair each step — a pull toward zero that stops weights drifting huge.
        </p>
        <p>
          The learning rate is the stride. The clock warms it up linearly, then eases it along a cosine to a tenth of
          peak.
        </p>
      </div>

      <CodeBlock code={OPTIM_PY} label="optim.py" output={OPTIM_OUT} className="l5-code" />
      <p className="l5-bridge">Every piece exists. Press play on a real run.</p>
    </div>
  );
}
