import { useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../kit/ui";
import { fmt2, meanStd, RAW_ROW, RAW_STATS, signed2, Z_ROW } from "./data";
import "./lesson.css";

type Mode = "raw" | "normalized";
type Chip = "flat at 0" | "all 1s" | "twice as tall";

const CHIPS: Chip[] = ["flat at 0", "all 1s", "twice as tall"];
const CHIP_NUDGE: Record<Exclude<Chip, "flat at 0">, string> = {
  "all 1s": "Ones would be beta = 1. Gamma multiplies; zero times anything is zero.",
  "twice as tall": "Larger gamma stretches the bars. What does a multiplier of zero do instead?",
};
const RULER_TICKS = [-4, -3, -2, -1, 0, 1, 2, 3, 4];

const NORM_CODE = `import numpy as np

t = np.arange(64)
raw = np.round(1.5 + 0.9 * np.sin(0.37 * t + 0.4) + 0.45 * np.cos(0.91 * t), 2)
x = np.stack([raw, -0.5 * raw + 2.0])[None, :, :]       # (B=1, T=2, C=64)
gamma = np.ones(64, dtype=np.float32)                   # ln_1 gamma, (64,)
beta = np.zeros(64, dtype=np.float32)                   # ln_1 beta,  (64,)

def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

y = layer_norm(x, gamma, beta)                          # ln_f reuses this
print(x.shape, y.shape)
print(x[0, 0].mean().round(2), x[0, 0].std().round(2))
print(y[0, 0].mean().round(2), y[0, 0].std().round(2))
print(y[0, 1].mean().round(2), y[0, 1].std().round(2))`;

const NORM_OUT = `(1, 2, 64) (1, 2, 64)
1.54 0.7
-0.0 1.0
0.0 1.0`;

function Tick({ className = "" }: { className?: string }) {
  return (
    <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className={`l2-tick ${className}`.trim()}>
      <path d="M3.5 13.2 9.2 18.6 20.5 5.4" fill="none" stroke="#2f6b45" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M5.2 14.8 9.4 17.4" fill="none" stroke="#bfe3c6" strokeWidth="3.2" strokeLinecap="round" />
    </svg>
  );
}

function normalizeAnnouncement(
  g: number,
  b: number,
  stats: { mean: number; std: number },
  sliderMove: boolean
): string {
  if (g === 0) {
    return `gamma is 0: every bar sits at beta. mean ${fmt2(stats.mean)}, std ${fmt2(stats.std)}.`;
  }
  if (!sliderMove && g === 1 && b === 0) return "Normalized: mean 0.00, std 1.00.";
  return `gamma ${g.toFixed(1)}, beta ${b.toFixed(1)}: mean ${fmt2(stats.mean)}, std ${fmt2(stats.std)}.`;
}

export default function Ch2_2Norm() {
  const [mode, setMode] = useState<Mode>("raw");
  const [gamma, setGamma] = useState(1.0);
  const [beta, setBeta] = useState(0.0);
  const [dim, setDim] = useState(0);
  const [tween, setTween] = useState(false);
  const [announcement, setAnnouncement] = useState("Raw row: mean 1.54, std 0.70.");
  const [chip, setChip] = useState<Chip | null>(null);
  const barsRef = useRef<HTMLDivElement>(null);
  const dimRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const out = useMemo(() => Z_ROW.map((z) => gamma * z + beta), [gamma, beta]);
  const stats = mode === "raw" ? RAW_STATS : meanStd(out);
  const values = mode === "raw" ? RAW_ROW : out;
  const meanTop = 50 - (stats.mean / 4) * 50;

  const readout =
    mode === "raw"
      ? `d${dim} · raw ${fmt2(RAW_ROW[dim])}`
      : `d${dim} · raw ${fmt2(RAW_ROW[dim])} -> ${signed2(out[dim])}`;

  const selectDim = (idx: number, focus: boolean) => {
    const d = Math.max(0, Math.min(63, idx));
    setDim(d);
    setTween(false);
    if (mode === "raw") {
      setAnnouncement(`dim ${d}: raw ${fmt2(RAW_ROW[d])}.`);
    } else {
      setAnnouncement(`dim ${d}: raw ${fmt2(RAW_ROW[d])}, out ${fmt2(out[d])}.`);
    }
    if (focus) dimRefs.current[d]?.focus();
  };

  const onBarKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      selectDim(Math.min(63, i + 1), true);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      selectDim(Math.max(0, i - 1), true);
    } else if (e.key === "Home") {
      e.preventDefault();
      selectDim(0, true);
    } else if (e.key === "End") {
      e.preventDefault();
      selectDim(63, true);
    }
  };

  const onBarsPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    const cols = dimRefs.current.filter((el): el is HTMLButtonElement => el !== null);
    if (cols.length === 0) return;
    let nearest = 0;
    let best = Infinity;
    cols.forEach((el, i) => {
      const r = el.getBoundingClientRect();
      const d = Math.abs(e.clientX - (r.left + r.width / 2));
      if (d < best) {
        best = d;
        nearest = i;
      }
    });
    e.preventDefault();
    selectDim(nearest, false);
    dimRefs.current[nearest]?.focus({ preventScroll: true });
  };

  const toggleMode = (next: Mode) => {
    if (next === mode) return;
    setMode(next);
    setTween(true);
    if (next === "raw") {
      setAnnouncement("Raw row: mean 1.54, std 0.70.");
    } else {
      setAnnouncement(normalizeAnnouncement(gamma, beta, meanStd(out), false));
    }
  };

  const onSlider = (kind: "gamma" | "beta", raw: number) => {
    const g = kind === "gamma" ? raw : gamma;
    const b = kind === "beta" ? raw : beta;
    setGamma(g);
    setBeta(b);
    setMode("normalized");
    setTween(false);
    const nextRegression = Z_ROW.map((z) => g * z + b);
    setAnnouncement(normalizeAnnouncement(g, b, meanStd(nextRegression), true));
  };

  const tapChip = (c: Chip) => {
    setChip(c);
    setMode("normalized");
    setBeta(0);
    setGamma(0);
    setTween(true);
    setAnnouncement("gamma is 0: every bar sits at beta. mean 0.00, std 0.00.");
  };

  const tryAgain = () => {
    setChip(null);
    setGamma(1.0);
    setBeta(0.0);
    setMode("raw");
    setTween(true);
    setAnnouncement("Raw row: mean 1.54, std 0.70.");
  };

  return (
    <div className={`l2-root l2-norm${tween ? " is-tween" : ""}${gamma === 0 ? " is-flat" : ""}`}>
      <div className="l2-prose">
        <h2 className="l2-subhead">Centre, then rescale.</h2>
        <p>
          One row at a time, LayerNorm subtracts the row&apos;s mean, then divides by its standard
          deviation. The bars stop leaning high and spread to a steady width.
        </p>
        <p>
          Two learned dials remain: <Py>gamma</Py> stretches the spread, <Py>beta</Py> shifts the
          centre. Real ones have 64 values each; here one slider moves all 64 together.
        </p>
      </div>

      <section className="l2-stage l2-norm-stage" aria-label="LayerNorm ruler">
        <div className="l2-mode-toggle l2-norm-toggle" role="group" aria-label="Row view">
          <button
            type="button"
            aria-pressed={mode === "raw"}
            className={`l2-mode-btn${mode === "raw" ? " is-active" : ""}`}
            onClick={() => toggleMode("raw")}
          >
            <span className="l2-hl">Raw</span>
          </button>
          <button
            type="button"
            aria-pressed={mode === "normalized"}
            className={`l2-mode-btn${mode === "normalized" ? " is-active" : ""}`}
            onClick={() => toggleMode("normalized")}
          >
            <span className="l2-hl">Normalized</span>
          </button>
        </div>

        <div className="l2-stamps" aria-label="Row statistics">
          <span className="l2-rubber-stamp l2-stamp-mean">mean {fmt2(stats.mean)}</span>
          <span className="l2-rubber-stamp l2-stamp-std">std {fmt2(stats.std)}</span>
        </div>

        <div className="l2-ruler-area">
          <div className="l2-ruler" aria-hidden="true">
            <div className="l2-ruler-ticks">
              {RULER_TICKS.map((v) => (
                <span
                  key={v}
                  className={`l2-ruler-tick${Math.abs(v) % 2 === 1 ? " is-odd" : ""}${Math.abs(v) === 2 ? " is-half" : ""}${v === 0 ? " is-zero" : ""}${Math.abs(v) === 4 ? " is-end" : ""}`}
                  style={{ left: `${((v + 4) / 8) * 100}%` }}
                >
                  <span className="l2-ruler-mark" />
                  <span className="l2-ruler-label">{v > 0 ? `+${v}` : v}</span>
                </span>
              ))}
            </div>
          </div>
          <span className="l2-eps-tape" aria-hidden="true">
            eps = 1e-5
          </span>
        </div>

        <div className="l2-brace-std" aria-hidden="true">
          <svg viewBox="0 0 400 14" preserveAspectRatio="none">
            <path d="M4 3 C 140 3, 160 10, 200 10 C 240 10, 260 3, 396 3" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
          </svg>
          <span>÷ std</span>
        </div>

        <div className="l2-plot">
          <div className="l2-zero-line" aria-hidden="true" />
          <div className="l2-mean-clamp" style={{ top: `${meanTop}%` }} aria-hidden="true">
            <span className="l2-clamp">mean</span>
          </div>
          {mode === "raw" && (
            <span className="l2-mean-note" style={{ top: `calc(${meanTop}% - 25px)` }} aria-hidden="true">
              <span>centre 1.54</span>
              <svg focusable="false" viewBox="0 0 14 16">
                <path d="M7 2 V12 M2.5 8 7 12.5 11.5 8" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
          )}
          <div
            ref={barsRef}
            className="l2-bars"
            role="group"
            aria-label="64 row values. Use Left and Right arrows to change the selected dimension, or tap a bar."
            onPointerDown={onBarsPointerDown}
          >
            {values.map((v, i) => {
              const h = (Math.abs(v) / 4) * 50;
              const top = v >= 0 ? 50 - h : 50;
              return (
                <button
                  key={i}
                  type="button"
                  ref={(el) => {
                    dimRefs.current[i] = el;
                  }}
                  tabIndex={i === dim ? 0 : -1}
                  aria-pressed={i === dim}
                  aria-label={
                    mode === "raw"
                      ? `d${i}: raw ${fmt2(RAW_ROW[i])}`
                      : `d${i}: raw ${fmt2(RAW_ROW[i])}, out ${fmt2(out[i])}`
                  }
                  className={`l2-bar-col${i === dim ? " is-selected" : ""}`}
                  onClick={(e) => {
                    if (e.detail > 0 && e.clientX > 0) {
                      const cols = dimRefs.current.filter(
                        (el): el is HTMLButtonElement => el !== null
                      );
                      let nearest = i;
                      let best = Infinity;
                      cols.forEach((el, idx) => {
                        const r = el.getBoundingClientRect();
                        const dist = Math.abs(e.clientX - (r.left + r.width / 2));
                        if (dist < best) {
                          best = dist;
                          nearest = idx;
                        }
                      });
                      selectDim(nearest, false);
                    } else {
                      selectDim(i, false);
                    }
                  }}
                  onKeyDown={(e) => onBarKey(e, i)}
                >
                  <span className="l2-bar" style={{ top: `${top}%`, height: `${h}%` }} />
                </button>
              );
            })}
          </div>
          <span className="l2-zero-note" aria-hidden="true">
            0 stays 0
          </span>
        </div>

        <div className="l2-readout" aria-label="Selected dimension">
          {readout}
        </div>

        <div className="l2-sliders">
          <div className="l2-slider-block">
            <div className="l2-slider-head">
              <label htmlFor="l2-gamma" className="l2-slider-label">
                gamma · spread
              </label>
              <output htmlFor="l2-gamma" className="l2-slider-value">
                {gamma.toFixed(1)}
              </output>
            </div>
            <div className="l2-slider-wrap" style={{ "--ghost": 1 / 1.5 } as CSSProperties}>
              <span className="l2-ghost-tick" aria-hidden="true">
                <span className="l2-ghost-label">default</span>
              </span>
              <input
                id="l2-gamma"
                type="range"
                min={0}
                max={1.5}
                step={0.1}
                value={gamma}
                aria-valuetext={`gamma ${gamma.toFixed(1)}`}
                className="l2-range"
                onChange={(e) => onSlider("gamma", Number(e.target.value))}
              />
              <div className="l2-slider-ends" aria-hidden="true">
                <span>0.0</span>
                <span>1.5</span>
              </div>
            </div>
            <MarginNote tone="blue" className="l2-slider-arrow">
              stretches the spread
            </MarginNote>
          </div>

          <div className="l2-slider-block">
            <div className="l2-slider-head">
              <label htmlFor="l2-beta" className="l2-slider-label">
                beta · shift
              </label>
              <output htmlFor="l2-beta" className="l2-slider-value">
                {beta.toFixed(1)}
              </output>
            </div>
            <div className="l2-slider-wrap" style={{ "--ghost": 0.5 } as CSSProperties}>
              <span className="l2-ghost-tick" aria-hidden="true">
                <span className="l2-ghost-label">default</span>
              </span>
              <input
                id="l2-beta"
                type="range"
                min={-1}
                max={1}
                step={0.1}
                value={beta}
                aria-valuetext={`beta ${beta.toFixed(1)}`}
                className="l2-range"
                onChange={(e) => onSlider("beta", Number(e.target.value))}
              />
              <div className="l2-slider-ends" aria-hidden="true">
                <span>-1.0</span>
                <span>+1.0</span>
              </div>
            </div>
            <MarginNote tone="blue" className="l2-slider-arrow">
              shifts the centre
            </MarginNote>
          </div>
        </div>

        <div className="l2-norm-notes">
          <span className="l2-hand-note">one slider = all 64 here</span>
          <span className="l2-hand-note">real gamma/beta: 64 entries each</span>
        </div>

        <span className="l2-mini-stamp-label l2-norm-stamp">illustrative row, real LayerNorm</span>

        <div aria-live="polite" className="l2-sr-only">
          {announcement}
        </div>
      </section>

      <section className="l2-pred" aria-label="Check yourself: predict the bars">
        <p className="l2-pred-sentence">
          With beta at 0, move gamma to 0. The 64 bars go{" "}
          <span className={`l2-pred-blank${chip ? " is-filled" : ""}`}>{chip ?? "\u00a0\u00a0\u00a0\u00a0\u00a0\u00a0"}</span>
          .
        </p>
        <div className="l2-pred-chips" role="group" aria-label="Pick the result">
          {CHIPS.map((c) => (
            <button
              key={c}
              type="button"
              aria-pressed={chip === c}
              className={`l2-pred-chip${chip === c ? " is-picked" : ""}${chip === "flat at 0" && c === "flat at 0" ? " is-correct" : ""}`}
              onClick={() => tapChip(c)}
            >
              <span>{c}</span>
              {chip === "flat at 0" && c === "flat at 0" && <Tick />}
            </button>
          ))}
        </div>
        <div className="l2-pred-feedback" aria-live="polite">
          {chip && chip !== "flat at 0" && (
            <p className="l2-feedback l2-feedback-nudge">{CHIP_NUDGE[chip]}</p>
          )}
          {chip === "flat at 0" && (
            <p className="l2-feedback l2-feedback-good">
              <Tick />
              <span>
                Flat at 0: gamma × z + beta = 0 × z + 0 = 0. Every value is 0.00, mean 0.00, std
                0.00. Nudge gamma back to 1 to bring them back.
              </span>
            </p>
          )}
        </div>
        {chip && (
          <button type="button" className="l2-linkbtn" onClick={tryAgain}>
            Try it again
          </button>
        )}
      </section>

      <div className="l2-prose">
        <p>
          Tiny GPT-2 uses this before attention, before the MLP, and once at the end (
          <Py>eps = 1e-5</Py>).
        </p>
      </div>

      <section className="l2-code" aria-label="Python: LayerNorm">
        <CodeBlock label="norm.py" code={NORM_CODE} output={NORM_OUT} highlightLines={[10, 11, 12]} />
        <ul className="l2-points">
          <li>
            <Py>x.mean(axis=-1, keepdims=True)</Py> / <Py>x.var(axis=-1, keepdims=True)</Py> —
            statistics run across the last axis, one row at a time; <code>var</code> is biased,{" "}
            <code>ddof=0</code>.
          </li>
          <li>
            <Py>np.sqrt(var + eps)</Py> — the <code>1e-5</code> guard; <code>ln_f</code> calls the
            same function later. The second row confirms each row normalizes independently.
          </li>
        </ul>
        <div className="l2-code-shapes">
          <ShapeTag tone="blue">x (B, T, C)</ShapeTag>
          <ShapeTag>gamma (C,)</ShapeTag>
          <ShapeTag tone="mint">y (B, T, C)</ShapeTag>
        </div>
      </section>
    </div>
  );
}
