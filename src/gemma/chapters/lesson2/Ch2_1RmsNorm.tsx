import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY } from "../../data";
import {
  DEFAULT_W,
  f2,
  f4,
  gainOf,
  numpyVec,
  outOf,
  rmsOf,
  RoughPaths,
  STRIPS,
  STRIP_CORRECT,
  Tick,
  X_ROW,
  xhatOf,
} from "./parts";
import "./lesson.css";

const RMSNORM_CODE = `import numpy as np

eps = 1e-6
x = np.array([1.2, -0.8, 2.4, -2.8])
w = np.array([0.1, -0.05, 0.2, 0.05])            # starts at 0; (1 + w) is the gain
rms = np.sqrt((x ** 2).mean() + eps)             # no centring
xhat = x / rms
out = xhat * (1 + w)                             # unit-offset, not plain w
print(f"rms {rms:.4f}")
print("xhat", np.round(xhat, 4))
print("out ", np.round(out, 4))
print("plain gain", np.round(xhat * w, 4))`;

const RMSNORM_OUT = `rms 1.9799
xhat [ 0.6061 -0.4041  1.2122 -1.4142]
out  [ 0.6667 -0.3839  1.4546 -1.4849]
plain gain [ 0.0606  0.0202  0.2424 -0.0707]`;

type FeedbackKind = "none" | "reveal" | "nudge";

function outsText(vals: readonly number[]): string {
  return vals.map((v) => f4(v)).join(", ");
}

const ROOT_XHAT = xhatOf(X_ROW);
const INIT_OUT = outOf(ROOT_XHAT, gainOf(DEFAULT_W, true));
const INIT_MSG =
  `Row 1.2, -0.8, 2.4, -2.8: RMS ${f4(rmsOf(X_ROW))}. Gain 1 + w gives output ` +
  `${outsText(INIT_OUT)}. Editing w1 = 0.10.`;

export default function Ch2_1RmsNorm() {
  const [w, setW] = useState<number[]>(() => [...DEFAULT_W]);
  const [sel, setSel] = useState(0);
  const [unit, setUnit] = useState(true);
  const [status, setStatus] = useState({ msg: INIT_MSG, n: 0 });
  const [flipped, setFlipped] = useState<number[]>([]);
  const [missed, setMissed] = useState<number[]>([]);
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: FeedbackKind; idx: number; n: number }>({
    kind: "none",
    idx: 0,
    n: 0,
  });

  const announce = (msg: string) => setStatus((s) => ({ msg, n: s.n + 1 }));

  const art = useMemo(() => {
    const bed = [
      ...roughRect(2, 2, 326, 120, {
        seed: "gm2-21-bed",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1.5,
      }),
      ...roughRect(12, 38, 42, 48, {
        seed: "gm2-21-chuck",
        stroke: "#23201c",
        strokeWidth: 1.8,
        roughness: 1.3,
      }),
      ...roughLine(54, 62, 318, 62, {
        seed: "gm2-21-rod",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.2,
      }),
      ...roughLine(286, 20, 286, 104, {
        seed: "gm2-21-carriage",
        stroke: "#2f5d8c",
        strokeWidth: 1.8,
        roughness: 1.3,
      }),
      ...roughArrowCarriage(),
    ];
    const seg = (i: number) =>
      roughRect(2, 2, 62, 52, {
        seed: `gm2-21-seg-${i}`,
        stroke: "#2f5d8c",
        strokeWidth: 1.7,
        roughness: 1.3,
      });
    const wheel = [
      ...roughEllipse(26, 26, 44, 44, {
        seed: "gm2-21-wheel",
        stroke: "#8b6a35",
        strokeWidth: 2.2,
        roughness: 1.4,
      }),
      ...roughLine(26, 8, 26, 14, {
        seed: "gm2-21-wheel-t1",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1,
      }),
      ...roughLine(26, 38, 26, 44, {
        seed: "gm2-21-wheel-t2",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1,
      }),
      ...roughLine(8, 26, 14, 26, {
        seed: "gm2-21-wheel-t3",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1,
      }),
      ...roughLine(38, 26, 44, 26, {
        seed: "gm2-21-wheel-t4",
        stroke: "#8b6a35",
        strokeWidth: 2,
        roughness: 1,
      }),
    ];
    const pane = [
      ...roughRect(2, 2, 252, 206, {
        seed: "gm2-21-pane",
        stroke: "#6e675e",
        strokeWidth: 1.8,
        roughness: 1.5,
      }),
      ...roughLine(18, 72, 238, 72, {
        seed: "gm2-21-grid-1",
        stroke: "#b8ad9b",
        strokeWidth: 1,
        roughness: 0.9,
      }),
      ...roughLine(18, 110, 238, 110, {
        seed: "gm2-21-grid-2",
        stroke: "#b8ad9b",
        strokeWidth: 1,
        roughness: 0.9,
      }),
      ...roughLine(18, 148, 238, 148, {
        seed: "gm2-21-grid-3",
        stroke: "#b8ad9b",
        strokeWidth: 1,
        roughness: 0.9,
      }),
    ];
    const strike = roughLine(0, 8, 46, 2, {
      seed: "gm2-21-strike",
      stroke: "#c8462f",
      strokeWidth: 1.8,
      roughness: 1.4,
    });
    return { bed, seg, wheel, pane, strike };
  }, []);

  const rms = rmsOf(X_ROW);
  const xhat = ROOT_XHAT;
  const gain = gainOf(w, unit);
  const out = outOf(xhat, gain);
  const atDefault = w.every((v, i) => Math.abs(v - DEFAULT_W[i]) < 1e-9);
  const allZero = w.every((v) => Math.abs(v) < 1e-9);
  const EPS_LABEL = `eps = ${TINY.eps.toExponential(0)}`;

  const selectSeg = (i: number) => {
    setSel(i);
    const curOut = outOf(xhat, gainOf(w, unit));
    announce(
      `Editing w${i + 1} = ${f2(w[i])} on component ${i + 1}. Output ${outsText(curOut)}.`
    );
  };

  const changeW = (v: number) => {
    setW((prev) => prev.map((old, i) => (i === sel ? v : old)));
  };

  const toggleUnit = (next: boolean) => {
    setUnit(next);
    const curOut = outOf(xhat, gainOf(w, next));
    if (next) {
      announce(`Unit-offset 1 + w gain: output ${outsText(curOut)}.`);
    } else {
      announce(`Plain w gain: output ${outsText(curOut)}. Gemma 2 uses 1 + w.`);
    }
  };

  const zeroW = () => {
    setW([0, 0, 0, 0]);
    if (unit) {
      announce(
        `All w = 0. Gain 1 + w is 1 for every component; output equals xhat: ${outsText(xhat)}.`
      );
    } else {
      announce("All w = 0. Plain gain is 0; output is 0.0000, 0.0000, 0.0000, 0.0000.");
    }
  };

  const resetW = () => {
    const next = [...DEFAULT_W];
    setW(next);
    const curOut = outOf(xhat, gainOf(next, unit));
    announce(`Dials reset to 0.10, -0.05, 0.20, 0.05. Output ${outsText(curOut)}.`);
  };

  const tapStrip = (i: number) => {
    setPick(i);
    if (!flipped.includes(i)) setFlipped((prev) => [...prev, i]);
    if (i === STRIP_CORRECT) {
      setSolved(true);
      setFeedback((f) => ({ kind: "reveal", idx: i, n: f.n + 1 }));
    } else {
      if (!missed.includes(i)) setMissed((prev) => [...prev, i]);
      setFeedback((f) => ({
        kind: solved ? "reveal" : "nudge",
        idx: i,
        n: f.n + 1,
      }));
    }
  };

  const wheelDeg = (w[sel] / 0.5) * 120;

  return (
    <div className="gm2-21">
      <p className="gm2-hand gm2-21-hand">Turn the dial. Trim the row.</p>

      <section className="gm2-21-stage" aria-label="Glass-cutting lathe">
        <div className="gm2-21-toggle">
          <Toggle
            id="gm2-21-gain"
            label="Norm gain"
            checked={unit}
            onChange={toggleUnit}
            offText="plain w"
            onText="1 + w"
          />
        </div>

        <div className="gm2-21-lathe">
          <div className="gm2-21-bed">
            <RoughPaths
              paths={art.bed}
              className="gm2-21-bed-art"
              viewBox="0 0 330 124"
              preserveAspectRatio="none"
            />
            <div className="gm2-21-segs" role="group" aria-label="Row components">
              {X_ROW.map((x, i) => (
                <button
                  key={i}
                  type="button"
                  className={`gm2-21-seg${sel === i ? " gm2-21-seg--sel" : ""}`}
                  aria-pressed={sel === i}
                  aria-label={`Component ${i + 1}, value ${x}, w${i + 1} = ${f2(w[i])}`}
                  onClick={() => selectSeg(i)}
                >
                  <RoughPaths
                    paths={art.seg(i)}
                    className="gm2-21-seg-art"
                    viewBox="0 0 66 56"
                    preserveAspectRatio="none"
                  />
                  <span className="gm2-21-seg-x gm2-mono">{String(x)}</span>
                  <span className="gm2-21-seg-w gm2-hand">
                    w{i + 1} {f2(w[i])}
                  </span>
                </button>
              ))}
            </div>
            <span className="gm2-21-edit gm2-hand" key={sel}>{`editing w${sel + 1}`}</span>
            <span
              className="gm2-21-wheel"
              style={{ transform: `rotate(${wheelDeg}deg)` }}
              aria-hidden="true"
            >
              <RoughPaths paths={art.wheel} viewBox="0 0 52 52" />
            </span>
            <span className="gm2-21-wheel-label gm2-hand" aria-hidden="true">
              w
            </span>
          </div>

          <div className="gm2-21-controls">
            <div className="gm2-21-slider-wrap">
              <Slider
                id="gm2-21-w"
                label={`w${sel + 1}`}
                min={-0.5}
                max={0.5}
                step={0.01}
                value={w[sel]}
                onChange={changeW}
                minLabel="-0.50"
                maxLabel="0.50"
                valueText={`w${sel + 1} = ${f2(w[sel])}`}
              />
            </div>
            <div className="gm2-21-btns">
              <button
                type="button"
                className="gm2-21-btn"
                disabled={atDefault}
                onClick={resetW}
              >
                Reset dials
              </button>
              <button
                type="button"
                className="gm2-21-btn"
                disabled={allZero}
                onClick={zeroW}
              >
                Zero w
              </button>
            </div>
            <p className="gm2-21-formula gm2-hand">
              rms = √(<span className="gm2-21-formula-ul">Σx² / N</span> + eps)
            </p>
          </div>
        </div>

        <div className="gm2-21-pane-col">
          <div className="gm2-21-pane">
            <RoughPaths
              paths={art.pane}
              className="gm2-21-pane-art"
              viewBox="0 0 256 210"
              preserveAspectRatio="none"
            />
            <div className="gm2-21-pane-head">
              <span className="gm2-21-eps gm2-mono">{EPS_LABEL}</span>
              <span className="gm2-21-gain-tag gm2-hand">
                {unit ? "gain = 1 + w" : "gain = w"}
              </span>
            </div>
            <div className="gm2-21-lines">
              <p className="gm2-21-line">
                <span className="gm2-21-k gm2-mono">rms</span>
                <span className="gm2-21-v gm2-mono" key={`rms-${f4(rms)}`}>
                  {f4(rms)}
                </span>
              </p>
              <p className="gm2-21-line">
                <span className="gm2-21-k gm2-mono">xhat</span>
                <span className="gm2-21-v gm2-mono" key={`xhat-${numpyVec(xhat, 4)}`}>
                  {numpyVec(xhat, 4)}
                </span>
              </p>
              <p className="gm2-21-line">
                <span className="gm2-21-k gm2-mono">gain</span>
                <span className="gm2-21-v gm2-mono" key={`gain-${numpyVec(gain, 2)}`}>
                  {numpyVec(gain, 2)}
                </span>
              </p>
              <p className="gm2-21-line">
                <span className="gm2-21-k gm2-mono">out</span>
                <span className="gm2-21-v gm2-mono" key={`out-${numpyVec(out, 4)}`}>
                  {numpyVec(out, 4)}
                </span>
              </p>
            </div>
            <div className="gm2-21-notes">
              <MarginNote tone="pencil" className="gm2-21-note">
                no mean subtraction{" "}
                <span className="gm2-21-strike">
                  <span>x − mean</span>
                  <RoughPaths paths={art.strike} viewBox="0 0 48 12" />
                </span>
              </MarginNote>
              <MarginNote tone="pencil" className="gm2-21-note">
                no beta
              </MarginNote>
              <MarginNote tone="pencil" className="gm2-21-note">
                xhat stays put
              </MarginNote>
              <MarginNote tone="pencil" className="gm2-21-note">
                w starts at 0 → 1 + w = 1
              </MarginNote>
            </div>
          </div>
        </div>
      </section>

      <p id="gm2-21-live" className="gm2-sr-only" role="status" aria-live="polite">
        <span key={status.n}>{status.msg}</span>
      </p>

      <div className="gm2-check gm2-21-check">
        <p className="gm2-check-prompt">
          Tap the strip that comes out of RMSNorm (w = 0) almost unchanged.
        </p>
        <div className="gm2-21-strips" role="group" aria-label="Glass strips">
          {STRIPS.map((s, i) => {
            const isOk = solved && i === STRIP_CORRECT;
            const isTurned = flipped.includes(i) || isOk;
            const isMiss = missed.includes(i) && !isOk;
            return (
              <button
                key={s.inputText}
                type="button"
                className={`gm2-21-strip${isTurned ? " gm2-21-strip--open" : ""}${
                  isMiss ? " gm2-21-strip--miss" : ""
                }${isOk ? " gm2-21-strip--ok" : ""}`}
                aria-label={`Strip with input [${s.input.join(", ")}]: tap to see its RMSNorm output`}
                aria-pressed={pick === i}
                onClick={() => tapStrip(i)}
              >
                <span className="gm2-21-strip-in gm2-mono">{s.inputText}</span>
                {isMiss && (
                  <span className="gm2-21-strip-back" aria-hidden="true">
                    <svg viewBox="0 0 26 14" focusable="false">
                      <path
                        d="M23 6 C17 2 9 3 3 9 M3 9 l6 -1 M3 9 l1 -6"
                        fill="none"
                        stroke="#6e675e"
                        strokeWidth="1.7"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </span>
                )}
                <span
                  className={`gm2-21-strip-out gm2-mono${
                    isTurned ? " gm2-21-strip-out--clear" : ""
                  }`}
                >
                  {isTurned ? `out ${s.out}` : "out"}
                </span>
                {isOk && (
                  <span className="gm2-21-strip-tick" aria-hidden="true">
                    <Tick />
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <p
          id="gm2-21-check-live"
          className="gm2-21-feedback"
          role="status"
          aria-live="polite"
        >
          {feedback.kind === "reveal" && (
            <span key={feedback.n}>
              <Py>[1, -1]</Py> has RMS 1, so dividing by it gives{" "}
              <Py>[1.000, -1.000]</Py> — unchanged. With w = 0, (1 + w) = 1 adds nothing more.
            </span>
          )}
          {feedback.kind === "nudge" && (
            <span key={feedback.n}>{STRIPS[feedback.idx].nudge}</span>
          )}
        </p>
      </div>

      <div className="gm2-prose">
        <p>
          RMSNorm squares the row, averages, takes the square root (plus eps = 1e-6), and
          divides every number by it. It never subtracts the mean.
        </p>
        <p>
          Then each number is multiplied by <Py>(1 + w)</Py>. Gemma 2&apos;s norm weights start
          at zero, so the gain starts at one, not zero.
        </p>
        <p className="gm2-bridge">
          Trimmed rows move on to RoPE, which turns each pair by seat.
        </p>
      </div>

      <section className="gm2-code" aria-label="Python: RMSNorm">
        <CodeBlock label="rmsnorm.py" code={RMSNORM_CODE} output={RMSNORM_OUT} />
        <ul className="gm2-points">
          <li>
            <code className="gm2-code-inline">
              rms = np.sqrt((x ** 2).mean() + eps)  # no centring
            </code>{" "}
            — square, average, root: no mean is subtracted, only eps = 1e-6 is added inside
            the root.
          </li>
          <li>
            <code className="gm2-code-inline">
              out = xhat * (1 + w)  # unit-offset, not plain w
            </code>{" "}
            — weights start at zero and are stored as an offset, so <Py>(1 + w)</Py> starts at
            one; the plain-gain line shows what <Py>w</Py> alone would give.
          </li>
        </ul>
      </section>
    </div>
  );
}

function roughArrowCarriage(): ReturnType<typeof roughLine> {
  return [
    ...roughLine(278, 24, 294, 24, {
      seed: "gm2-21-carriage-top",
      stroke: "#23201c",
      strokeWidth: 2,
      roughness: 1.2,
    }),
    ...roughEllipse(286, 24, 12, 12, {
      seed: "gm2-21-carriage-wheel",
      stroke: "#23201c",
      strokeWidth: 1.6,
      roughness: 1.1,
    }),
  ];
}

