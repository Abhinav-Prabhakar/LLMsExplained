import { useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { softcap } from "../../data";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  AT100,
  CAPS,
  CHECK32_PROMPT,
  SCALES,
  SCALES_32_SLIP,
  SOFTCAP_CODE,
  SOFTCAP_OUT,
  round2Trim,
  scaleByKey,
  scaleMsg32,
  scene32Initial,
  sliderMsg32,
  stopFeedback32,
  type ScaleOpt,
  type Stop32,
  Paths,
} from "./parts";
import "./lesson.css";

export default function Ch3_2Softcap() {
  const reduced = usePrefersReducedMotion();
  const [raw, setRaw] = useState(100);
  const [scaleKey, setScaleKey] = useState<ScaleOpt["key"]>("1");
  const [stop, setStop] = useState<Stop32>(10);
  const [solved, setSolved] = useState(false);
  const [sceneMsg, setSceneMsg] = useState(() => scene32Initial(100, SCALES[0], 10));
  const [checkMsg, setCheckMsg] = useState("");
  const [checkKind, setCheckKind] = useState<"nudge" | "solved">("nudge");
  const [checkCount, setCheckCount] = useState(0);
  const timer = useRef<number | null>(null);

  const scale = scaleByKey(scaleKey);
  const z = raw * scale.value;
  const out = softcap(z, stop);
  const zText = round2Trim(z);
  const outText = out.toFixed(2);
  const frac = Math.max(0, Math.min(1, Math.min(out, 50) / 50));
  const needleDeg = -90 + frac * 180;
  const knobDeg = Math.max(0, CAPS.indexOf(stop)) * 90;

  const clearTimer = () => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
  };

  useEffect(() => clearTimer, []);

  const art = useMemo(() => {
    const ticks = Array.from({ length: 6 }, (_, i) => {
      const a = Math.PI - (i / 5) * Math.PI;
      const x1 = 72 + Math.cos(a) * 40;
      const y1 = 68 - Math.sin(a) * 40;
      const x2 = 72 + Math.cos(a) * 48;
      const y2 = 68 - Math.sin(a) * 48;
      return roughLine(x1, y1, x2, y2, {
        seed: `gm3-12-dial-${i}`,
        stroke: i === 5 ? "#c8462f" : "#6e675e",
        strokeWidth: 1.6,
        roughness: 1,
      });
    });
    return {
      ticks,
      press: [
        ...roughRect(26, 102, 268, 96, {
          seed: "gm3-12-press",
          stroke: "#8a6a2f",
          strokeWidth: 2.4,
          roughness: 1.2,
          fill: "#d8b56a",
        }),
      ],
      rollers: [
        ...roughRect(54, 112, 174, 18, {
          seed: "gm3-12-rollers-top",
          stroke: "#6e675e",
          strokeWidth: 2,
          roughness: 1,
          fill: "#cfd6d8",
        }),
        ...roughRect(54, 136, 174, 18, {
          seed: "gm3-12-rollers-bottom",
          stroke: "#6e675e",
          strokeWidth: 2,
          roughness: 1,
          fill: "#cfd6d8",
        }),
        ...roughEllipse(52, 121, 20, 20, {
          seed: "gm3-12-rollend-t",
          stroke: "#8a6a2f",
          strokeWidth: 1.8,
          roughness: 1.1,
          fill: "#b99a55",
        }),
        ...roughEllipse(52, 145, 20, 20, {
          seed: "gm3-12-rollend-b",
          stroke: "#8a6a2f",
          strokeWidth: 1.8,
          roughness: 1.1,
          fill: "#b99a55",
        }),
        ...roughRect(0, 124, 44, 24, {
          seed: "gm3-12-feed",
          stroke: "#6e675e",
          strokeWidth: 1.4,
          roughness: 1.1,
          fill: "#fbf7ee",
        }),
      ],
      knob: [
        ...roughEllipse(272, 168, 46, 46, {
          seed: "gm3-12-knob",
          stroke: "#6e675e",
          strokeWidth: 2.4,
          roughness: 1.1,
          fill: "#b99a55",
        }),
        ...roughEllipse(272, 168, 30, 30, {
          seed: "gm3-12-knob-in",
          stroke: "#8a6a2f",
          strokeWidth: 1.6,
          roughness: 1.1,
        }),
      ],
      tray: [
        ...roughRect(3, 5, 394, 136, {
          seed: "gm3-12-tray",
          stroke: "#8a6a2f",
          strokeWidth: 2,
          roughness: 1.4,
          fill: "#efe2bf",
        }),
      ],
      beforeArrow: roughArrow(4, 8, 76, 22, { seed: "gm3-12-before-arrow", stroke: "#6e675e", strokeWidth: 1.6 }),
      scaleArrow: roughArrow(4, 10, 66, 20, { seed: "gm3-12-scale-arrow", stroke: "#2f5d8c", strokeWidth: 1.8 }),
      testArrow: roughArrow(4, 10, 70, 34, { seed: "gm3-12-test-arrow", stroke: "#c8462f", strokeWidth: 1.9 }),
      stamp: [
        ...roughRect(2, 2, 118, 62, {
          seed: "gm3-12-stamp",
          stroke: "#275a3a",
          strokeWidth: 2.1,
          roughness: 1.4,
        }),
        ...roughLine(18, 34, 34, 50, { seed: "gm3-12-stamp-a", stroke: "#275a3a", strokeWidth: 3.2 }),
        ...roughLine(34, 50, 76, 16, { seed: "gm3-12-stamp-b", stroke: "#275a3a", strokeWidth: 3.2 }),
      ],
    };
  }, []);

  const scheduleSliderMsg = (nextRaw: number) => {
    const msg = sliderMsg32(nextRaw, scale, stop);
    if (reduced) {
      setSceneMsg(msg);
      return;
    }
    clearTimer();
    timer.current = window.setTimeout(() => {
      setSceneMsg(msg);
      timer.current = null;
    }, 200);
  };

  const onSlider = (v: number) => {
    setRaw(v);
    scheduleSliderMsg(v);
  };

  const pickScale = (key: ScaleOpt["key"]) => {
    clearTimer();
    const next = scaleByKey(key);
    setScaleKey(key);
    setSceneMsg(scaleMsg32(raw, next, stop));
  };

  const pressStop = (cap: Stop32) => {
    clearTimer();
    setStop(cap);
    setCheckCount((n) => n + 1);
    const res = stopFeedback32(cap, solved);
    setSolved(res.solved);
    setCheckKind(res.kind);
    setCheckMsg(res.text);
  };

  return (
    <section className="gm3-root gm3-12" aria-label="Brass softcap press">
      <p className="gm3-handline">Two rollers squeeze hard scores toward the middle.</p>
      <p className="gm3-sr-only" aria-live="polite">
        {sceneMsg}
      </p>

      <div className="gm3-12-stage">
        <div className="gm3-12-left">
          <div className="gm3-12-slider">
            <Slider
              id="gm3-12-raw"
              label="Raw score into the press"
              min={-150}
              max={150}
              step={1}
              value={raw}
              onChange={onSlider}
              minLabel="−150"
              maxLabel="150"
              valueText={`raw score ${raw}`}
            />
          </div>

          <div className="gm3-12-scales">
            <span className="gm3-hand gm3-12-scalecap">
              scale first
              <svg viewBox="0 0 72 28" aria-hidden="true">
                <Paths paths={art.scaleArrow} />
              </svg>
            </span>
            <div className="gm3-12-scalechips" role="group" aria-label="Query scale">
              {SCALES.map((s) => (
                <button
                  key={s.key}
                  type="button"
                  className={`gm3-12-scalechip${scaleKey === s.key ? " is-active" : ""}`}
                  aria-pressed={scaleKey === s.key}
                  onClick={() => pickScale(s.key)}
                >
                  {s.chip}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="gm3-12-right">
          <div className="gm3-12-presswrap">
            <svg className="gm3-12-pressart" viewBox="0 0 320 222" aria-hidden="true">
              <Paths paths={art.press} />
              <Paths paths={art.rollers} />
              <Paths paths={art.knob} />
              <path d="M 24 68 A 48 48 0 0 1 120 68" fill="none" stroke="#6e675e" strokeWidth="1.8" />
              {Array.from({ length: 6 }, (_, i) => {
                const a = Math.PI - (i / 5) * Math.PI;
                return (
                  <text
                    key={i}
                    x={72 + Math.cos(a) * 34}
                    y={72 - Math.sin(a) * 34}
                    textAnchor="middle"
                    fontSize="9"
                    fill="#6e675e"
                    fontFamily="ui-monospace, Menlo, monospace"
                  >
                    {i * 10}
                  </text>
                );
              })}
              <Paths paths={art.ticks.flat()} />
              <g
                className="gm3-12-needle"
                style={{ transform: `rotate(${needleDeg}deg)`, transformOrigin: "72px 68px", transformBox: "view-box" }}
              >
                <line x1="72" y1="68" x2="72" y2="28" stroke="#2f5d8c" strokeWidth="2.4" strokeLinecap="round" />
              </g>
              <circle cx="72" cy="68" r="4" fill="#23201c" />
              <g
                className="gm3-12-knobpointer"
                style={{ transform: `rotate(${knobDeg}deg)`, transformOrigin: "272px 168px", transformBox: "view-box" }}
              >
                <line x1="272" y1="168" x2="272" y2="150" stroke="#23201c" strokeWidth="3" strokeLinecap="round" />
              </g>
            </svg>
            <span className="gm3-12-dialread gm3-mono">{outText}</span>
            <span className="gm3-12-capstamp gm3-hand">cap 50</span>
            <span className="gm3-hand gm3-12-beforecap">
              before mask and softmax
              <svg viewBox="0 0 82 30" aria-hidden="true">
                <Paths paths={art.beforeArrow} />
              </svg>
            </span>
          </div>

          <div className="gm3-12-formula-wrap">
            <span className="gm3-12-formula gm3-mono">
              {raw} × {scale.label} = {zText} → {stop}·tanh({zText}/{stop}) = {outText}
            </span>
          </div>

          <div className="gm3-12-knobzone">
            <p className="gm3-12-prompt">{CHECK32_PROMPT}</p>
            <div className="gm3-12-knobhead">
              <span className="gm3-hand gm3-12-knobtag">stop knob</span>
              <span className="gm3-hand gm3-12-knobnote">cap {stop} selected</span>
            </div>
            <div className="gm3-12-stops" role="group" aria-label="Stop knob">
              {CAPS.map((cap) => (
                <button
                  key={cap}
                  type="button"
                  className={`gm3-12-stop${stop === cap ? " is-active" : ""}`}
                  aria-pressed={stop === cap}
                  onClick={() => pressStop(cap)}
                >
                  Cap {cap}
                </button>
              ))}
            </div>
          </div>

          <div className="gm3-12-tray">
            <svg className="gm3-12-trayart" viewBox="0 0 400 146" preserveAspectRatio="none" aria-hidden="true">
              <Paths paths={art.tray} />
            </svg>
            <div className="gm3-12-tiles">
              <div className="gm3-12-livetile">
                <span className="gm3-12-livevalue gm3-mono">{outText}</span>
                <span className="gm3-12-livesub gm3-mono">
                  cap {stop} · raw {raw} · scale ×{scale.label}
                </span>
              </div>
              <div className={`gm3-12-testtile${solved ? " is-solved" : ""}`}>
                <span className="gm3-12-testtext gm3-mono">
                  raw score 100 → {AT100[50]}
                </span>
                <span className="gm3-12-whichstop gm3-hand">
                  which stop?
                  <svg className="gm3-12-testarrow" viewBox="0 0 80 48" aria-hidden="true">
                    <Paths paths={art.testArrow} />
                  </svg>
                </span>
                {solved && (
                  <svg className="gm3-12-stamp" viewBox="0 0 122 66" aria-hidden="true">
                    <Paths paths={art.stamp} />
                  </svg>
                )}
              </div>
            </div>
            <p className={`gm3-check-msg gm3-12-checkmsg${checkKind === "nudge" ? " is-nudge" : " is-solved"}`} aria-live="polite">
              {checkMsg && <span key={checkCount}>{checkMsg}</span>}
            </p>
          </div>
        </div>
      </div>

      <div className="gm3-12-slips">
        <span className="gm3-12-tapeslip">{SCALES_32_SLIP[0]}</span>
        <span className="gm3-12-tapeslip">{SCALES_32_SLIP[1]}</span>
        <span className="gm3-12-tapeslip gm3-12-slip27">
          <span className="gm3-12-under27">27B: 1/√144 = 0.0833</span> (not 1/128: 0.0884)
        </span>
        <span className="gm3-12-tapeslip">Final logit cap is separate: 30·tanh(x/30); raw 45 → 27.15</span>
      </div>

      <div className="gm3-prose gm3-12-prose">
        <p>
          Attention scores get big fast. Gemma 2 multiplies by the query scale first, then squeezes every score with{" "}
          <Py>50·tanh(x/50)</Py>.
        </p>
        <p>
          A raw score of 100 leaves the 50-cap as 48.20; 150 leaves as 49.75. The cap runs before the mask and softmax,
          so masked future cells never pass through tanh.
        </p>
        <p>
          27B uses <Py>query_pre_attn_scalar</Py> 144, not head width 128, so its scale is 0.0833, not 0.0884. Separately,
          the final logit cap is <Py>30·tanh(x/30)</Py>.
        </p>
      </div>

      <div className="gm3-snippet">
        <CodeBlock code={SOFTCAP_CODE} label="softcap.py" output={SOFTCAP_OUT} />
        <ul className="gm3-points">
          <li>
            <Py>cap = lambda x, c: c * np.tanh(x / c)</Py> — the attention softcap uses c = 50; a raw 100 comes out
            48.20, squeezed under the 50 ceiling
          </li>
          <li>
            <Py>1 / np.sqrt(q)</Py> — query scales: 0.25 for Tiny (16), 0.0625 for 2B/9B (256), 0.0833 for 27B (144); the
            final logit cap (30 at 45 → 27.15) is a different cap at the exit head.
          </li>
        </ul>
      </div>

      <div className="gm3-bridgewrap">
        <MarginNote tone="pencil">Next: the same attention, line by line in NumPy.</MarginNote>
      </div>
    </section>
  );
}
