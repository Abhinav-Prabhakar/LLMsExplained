import { useMemo, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { BANK_A, BANK_Z } from "./l4data";
import { fmt2, fmt3, geluTanh, signed2, useWidth } from "./parts";
import "./lesson.css";

const GELU_CODE = `# gelu.py — a soft switch, then the MLP funnel 64 -> 256 -> 64
import numpy as np

def gelu(x):                                  # GPT-2's tanh approximation
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

print([round(float(gelu(x)), 3) for x in [-2, -0.75, 0, 0.5, 1, 2]])
# -> [-0.045, -0.17, 0.0, 0.346, 0.841, 1.955]

rng = np.random.default_rng(0)
x  = rng.standard_normal((1, 5, 64))          # (B, T, C)
W1, b1 = rng.standard_normal((64, 256)) * 0.02, np.zeros(256)   # c_fc
W2, b2 = rng.standard_normal((256, 64)) * 0.02, np.zeros(64)    # c_proj
hidden = gelu(x @ W1 + b1)                    # (1, 5, 256)
out = hidden @ W2 + b2                        # (1, 5, 64)
print(hidden.shape, out.shape)`;

const GELU_OUT = `[-0.045, -0.17, 0.0, 0.346, 0.841, 1.955]
(1, 5, 256) (1, 5, 64)`;

const DEFAULT_NEURON = 239;
const MAX_A = 2.803;
const MAX_LEAK = 0.17;
const X_MIN = -3;
const X_MAX = 3;
const Y_MIN = -0.5;
const Y_MAX = 3.2;

type FlagKey = "A" | "B" | "C";
const FLAGS: { key: FlagKey; idx: number }[] = [
  { key: "A", idx: 129 },
  { key: "B", idx: 160 },
  { key: "C", idx: 227 },
];
const FLAG_BY_IDX: Record<number, FlagKey> = { 129: "A", 160: "B", 227: "C" };

const NUDGE_B =
  "B leaks more than it looks: GELU(−0.35) = −0.127. Try the most negative z — further left the curve flattens out.";
const NUDGE_C =
  "C is your brightest dimmer: GELU(2.81) = 2.80. Look for the most negative z instead.";
const NUDGE_OK =
  "Barely lit. GELU(−2.74) = −0.008: that far left, the curve is flat and almost zero.";

/** Representative neuron of each 4-neuron bundle (largest |GELU|), used in the 280px bundle grid. */
const BUNDLE_REP: number[] = Array.from({ length: 64 }, (_, b) => {
  let best = b * 4;
  for (let k = 1; k < 4; k++) {
    if (Math.abs(BANK_A[b * 4 + k]) > Math.abs(BANK_A[best])) best = b * 4 + k;
  }
  return best;
});

function dimmerFill(a: number): string {
  const t = Math.max(0, Math.min(1, a / MAX_A));
  const paper = [247, 241, 226];
  const hl = [246, 214, 74];
  const gold = [178, 128, 26];
  const [from, to, u] = t < 0.5 ? [paper, hl, t / 0.5] : [hl, gold, (t - 0.5) / 0.5];
  const c = from.map((v, i) => Math.round(v + (to[i] - v) * u));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function clampX(v: number): number {
  return Math.max(X_MIN, Math.min(X_MAX, Math.round(v / 0.05) * 0.05));
}

function plotFrame(vw: number, vh: number) {
  const pl = 22;
  const pr = vw - 8;
  const pt = 8;
  const pb = 26;
  const ph = vh - pt - pb;
  return { pl, pr, pt, pb, ph, vw, vh };
}

type BankMode = "wide" | "mid" | "narrow";
const BANK_DIMS: Record<
  BankMode,
  { cols: number; rows: number; cw: number; ch: number; gx: number; gy: number; vw: number; vh: number }
> = {
  wide: { cols: 16, rows: 16, cw: 14, ch: 14, gx: 2, gy: 2, vw: 254, vh: 254 },
  mid: { cols: 32, rows: 8, cw: 8, ch: 13, gx: 2, gy: 2, vw: 318, vh: 118 },
  narrow: { cols: 16, rows: 4, cw: 14, ch: 16, gx: 2, gy: 2, vw: 254, vh: 70 },
};

export default function Ch4_0Gelu() {
  const [rootRef, width] = useWidth<HTMLDivElement>();
  const [x, setX] = useState(-1);
  const [selected, setSelected] = useState(DEFAULT_NEURON);
  const [hover, setHover] = useState<number | null>(null);
  const [kbdPreview, setKbdPreview] = useState<number | null>(null);
  const [pulseKey, setPulseKey] = useState(0);
  const [check, setCheck] = useState<"open" | "B" | "C" | "correct">("open");

  const mode: BankMode = width <= 300 ? "narrow" : width <= 400 ? "mid" : "wide";
  const dims = BANK_DIMS[mode];
  const narrowPlot = width <= 300;
  const widePlot = width >= 600;

  // ----- curve geometry -----
  const vw = narrowPlot ? 260 : widePlot ? 184 : 244;
  const vh = narrowPlot ? 120 : widePlot ? 164 : 148;
  const g = plotFrame(vw, vh);
  const plotBottom = g.pt + g.ph;
  const px = (v: number) => g.pl + ((v - X_MIN) / (X_MAX - X_MIN)) * (g.pr - g.pl);
  const py = (v: number) => g.pt + ((Y_MAX - v) / (Y_MAX - Y_MIN)) * g.ph;
  const y0 = py(0);

  const curves = useMemo(() => {
    const N = 120;
    const geluPts: string[] = [];
    for (let i = 0; i <= N; i++) {
      const xv = X_MIN + ((X_MAX - X_MIN) * i) / N;
      const X = g.pl + (i / N) * (g.pr - g.pl);
      const Y = g.pt + ((Y_MAX - geluTanh(xv)) / (Y_MAX - Y_MIN)) * g.ph;
      geluPts.push(`${i === 0 ? "M" : "L"}${X.toFixed(2)},${Y.toFixed(2)}`);
    }
    const yO = g.pt + ((Y_MAX - 0) / (Y_MAX - Y_MIN)) * g.ph;
    const y3 = g.pt + ((Y_MAX - 3) / (Y_MAX - Y_MIN)) * g.ph;
    const xm = g.pl + (g.pr - g.pl) / 2;
    const relu = `M${g.pl},${yO.toFixed(2)} L${xm.toFixed(2)},${yO.toFixed(2)} L${g.pr},${y3.toFixed(2)}`;
    return { gelu: geluPts.join(" "), relu, xm, yO };
  }, [g.pl, g.pr, g.pt, g.ph, g.vw, g.vh]);

  const gx = geluTanh(x);
  const rx = Math.max(0, x);
  const kx = px(x);
  const kyG = py(gx);
  const kyR = py(rx);

  // ----- knob drag (pointer capture); the range slider is the tap/keyboard route -----
  const plotRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const setXFromClient = (clientX: number) => {
    const svg = plotRef.current;
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    const vx = ((clientX - r.left) / r.width) * g.vw;
    const t = Math.max(0, Math.min(1, (vx - g.pl) / (g.pr - g.pl)));
    setX(clampX(X_MIN + t * (X_MAX - X_MIN)));
  };
  const onKnobDown = (e: ReactPointerEvent<SVGGElement>) => {
    e.preventDefault();
    dragging.current = true;
    plotRef.current?.setPointerCapture(e.pointerId);
    setXFromClient(e.clientX);
  };
  const onPlotMove = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (dragging.current) setXFromClient(e.clientX);
  };
  const endDrag = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (!dragging.current) return;
    dragging.current = false;
    if (plotRef.current?.hasPointerCapture(e.pointerId)) plotRef.current.releasePointerCapture(e.pointerId);
  };

  const onSliderKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const t = e.target as HTMLInputElement;
    if (t.type !== "range") return;
    let next: number | null = null;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      next = x + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 0.25 : 0.05);
    } else if (e.key === "Home") next = X_MIN;
    else if (e.key === "End") next = X_MAX;
    if (next !== null) {
      e.preventDefault();
      setX(clampX(next));
    }
  };

  // ----- dimmer bank -----
  const bankRef = useRef<SVGSVGElement>(null);
  const previewIdx = hover ?? kbdPreview;
  const shown = previewIdx ?? selected;
  const shownZ = BANK_Z[shown];
  const shownA = BANK_A[shown];
  const shownReLU = Math.max(0, shownZ);
  const checkDone = check === "correct";
  const shownFlag = FLAG_BY_IDX[shown] as FlagKey | undefined;
  const shownCapped = !checkDone && shownFlag !== undefined;

  const pin = (i: number) => {
    setSelected(i);
    setKbdPreview(i);
    setPulseKey((k) => k + 1);
  };
  const answer = (key: FlagKey) => {
    if (checkDone) return;
    const flag = FLAGS.find((f) => f.key === key);
    if (flag) {
      setSelected(flag.idx);
      setKbdPreview(flag.idx);
      setPulseKey((k) => k + 1);
    }
    setCheck(key === "A" ? "correct" : key);
  };

  const hitIndex = (e: ReactPointerEvent<SVGSVGElement>): number | null => {
    const r = e.currentTarget.getBoundingClientRect();
    const vx = ((e.clientX - r.left) / r.width) * dims.vw;
    const vy = ((e.clientY - r.top) / r.height) * dims.vh;
    const col = Math.floor(vx / (dims.cw + dims.gx));
    const row = Math.floor(vy / (dims.ch + dims.gy));
    if (col < 0 || col >= dims.cols || row < 0 || row >= dims.rows) return null;
    if (vx - col * (dims.cw + dims.gx) > dims.cw) return null;
    if (vy - row * (dims.ch + dims.gy) > dims.ch) return null;
    const cell = row * dims.cols + col;
    return mode === "narrow" ? BUNDLE_REP[cell] : cell;
  };

  const onBankKey = (e: KeyboardEvent<SVGSVGElement>) => {
    const cur = kbdPreview ?? selected;
    let next: number | null = null;
    const colStep = mode === "narrow" ? 4 : 1;
    const rowStep = mode === "narrow" ? 64 : mode === "mid" ? 32 : 16;
    if (e.key === "ArrowRight") next = Math.min(255, cur + colStep);
    else if (e.key === "ArrowLeft") next = Math.max(0, cur - colStep);
    else if (e.key === "ArrowDown") next = Math.min(255, cur + rowStep);
    else if (e.key === "ArrowUp") next = Math.max(0, cur - rowStep);
    else if (e.key === "PageDown") next = Math.min(255, cur + 16);
    else if (e.key === "PageUp") next = Math.max(0, cur - 16);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 255;
    else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      const flag = FLAG_BY_IDX[cur];
      if (flag && !checkDone) answer(flag);
      else pin(cur);
      return;
    } else return;
    e.preventDefault();
    setKbdPreview(next);
  };

  const flagHit = (e: ReactPointerEvent<SVGSVGElement>): FlagKey | null => {
    if (checkDone || mode === "narrow") return null;
    const hit = hitIndex(e);
    if (hit !== null && FLAG_BY_IDX[hit]) return FLAG_BY_IDX[hit];
    const r = e.currentTarget.getBoundingClientRect();
    const vx = ((e.clientX - r.left) / r.width) * dims.vw;
    const vy = ((e.clientY - r.top) / r.height) * dims.vh;
    for (const f of FLAGS) {
      const col = f.idx % dims.cols;
      const row = Math.floor(f.idx / dims.cols);
      const fx = col * (dims.cw + dims.gx) + 10;
      const fy = row * (dims.ch + dims.gy) - 10;
      if (vx >= fx && vx <= fx + 46 && vy >= fy && vy <= fy + 11) return f.key;
    }
    return null;
  };

  const onBankPointerMove = (e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.pointerType === "touch") return;
    const flag = flagHit(e);
    if (flag) {
      const f = FLAGS.find((x) => x.key === flag);
      setHover(f ? f.idx : null);
      return;
    }
    setHover(hitIndex(e));
  };
  const onBankClick = (e: ReactPointerEvent<SVGSVGElement>) => {
    const flagged = flagHit(e);
    if (flagged) {
      answer(flagged);
      return;
    }
    const hit = hitIndex(e);
    if (hit === null) return;
    const flag = FLAG_BY_IDX[hit];
    if (flag && !checkDone) answer(flag);
    else pin(hit);
  };

  const ringCell = (idx: number) => {
    if (mode === "narrow") {
      const b = Math.floor(idx / 4);
      return { x: (b % 16) * 16, y: Math.floor(b / 16) * 18 };
    }
    const col = idx % dims.cols;
    const row = Math.floor(idx / dims.cols);
    return { x: col * (dims.cw + dims.gx), y: row * (dims.ch + dims.gy) };
  };
  const selRing = ringCell(selected);
  const prevRing = hover !== null ? ringCell(hover) : kbdPreview !== null ? ringCell(kbdPreview) : null;

  const checkPrompt = checkDone
    ? "Uncovered. All three are live dimmers now."
    : "Tap the dimmer that ends up barely lit.";
  const stateNote =
    x < 0
      ? "GELU keeps a little negative glow on the left."
      : "Above zero they agree. The softness lives on the left.";
  const hint = mode === "narrow" ? "Tap a dimmer." : "Hover or tap any dimmer to read its neuron.";
  const checkFeedback =
    check === "open" ? null : check === "correct" ? NUDGE_OK : check === "B" ? NUDGE_B : NUDGE_C;

  const ringEl = (cell: { x: number; y: number }, cls: string, key: string) =>
    mode === "narrow" ? (
      <rect key={key} className={cls} x={cell.x - 1.5} y={cell.y - 1.5} width={17} height={19} rx={2.5} />
    ) : (
      <rect
        key={key}
        className={cls}
        x={cell.x - 1.5}
        y={cell.y - 1.5}
        width={dims.cw + 3}
        height={dims.ch + 3}
        rx={2.5}
      />
    );

  return (
    <div ref={rootRef} className={`l4-root l4-gelu l4-gelu-${mode}${width >= 600 ? " l4-gelu-two" : ""}`}>
      <div className="l4-gelu-grid">
        {/* ---------------- Left: graph-paper slip, slider, state note ---------------- */}
        <div className="l4-gelu-left">
          <div className="l4-slip">
            <span className="l4-tape l4-tape-l" aria-hidden="true" />
            <span className="l4-tape l4-tape-r" aria-hidden="true" />
            <h3 className="l4-slip-title">A softer switch.</h3>
            <div className="l4-slip-body">
              <svg
                ref={plotRef}
                className="l4-plot"
                viewBox={`0 0 ${vw} ${vh}`}
                role="img"
                aria-label={`GELU and ReLU at x = ${fmt2(x)}: GELU ${fmt3(gx)}, ReLU ${fmt3(rx)}.`}
                onPointerMove={onPlotMove}
                onPointerUp={endDrag}
                onPointerCancel={endDrag}
              >
                {/* faint hand-ruled grid */}
                <g className="l4-grid" aria-hidden="true">
                  {[-2.5, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 2.5].map((t) => (
                    <line key={`v${t}`} x1={px(t)} y1={g.pt} x2={px(t)} y2={g.pt + g.ph} />
                  ))}
                  {[0.5, 1, 1.5, 2, 2.5, 3].map((t) => (
                    <line key={`h${t}`} x1={g.pl} y1={py(t)} x2={g.pr} y2={py(t)} />
                  ))}
                </g>
                {/* axes */}
                <line className="l4-axis" x1={g.pl} y1={y0} x2={g.pr} y2={y0} />
                <line className="l4-axis" x1={curves.xm} y1={g.pt} x2={curves.xm} y2={g.pt + g.ph} />
                <g className="l4-ticklbl" aria-hidden="true">
                  <text x={g.pl} y={y0 + 12} textAnchor="middle">−3</text>
                  <text x={g.pr} y={y0 + 12} textAnchor="middle">3</text>
                  {[1, 2, 3].map((t) => (
                    <text key={t} x={curves.xm + 4} y={py(t) - 3}>
                      {t}
                    </text>
                  ))}
                </g>

                {/* curves */}
                <path className="l4-curve-relu" d={curves.relu} fill="none" />
                <path className="l4-curve-gelu" d={curves.gelu} fill="none" />

                {/* notes */}
                <text className="l4-plot-note l4-plot-note-red" x={px(-2.82)} y={py(0.66)}>
                  ReLU stays at 0
                </text>
                <text className="l4-plot-note l4-plot-note-ink" x={px(1.58)} y={py(3.08)}>
                  GELU
                </text>
                <text className="l4-plot-note l4-plot-note-red" x={px(2.18)} y={py(1.72)}>
                  ReLU
                </text>
                {/* bracket hugging the GELU dip */}
                <path
                  className="l4-dip-bracket"
                  d={`M${px(-1.12).toFixed(1)},${(plotBottom - 1).toFixed(1)} Q${px(-0.75).toFixed(1)},${(plotBottom + 5).toFixed(1)} ${px(-0.38).toFixed(1)},${(plotBottom - 1).toFixed(1)}`}
                  fill="none"
                />
                <text className="l4-plot-note l4-plot-note-ink" x={px(-2.3)} y={plotBottom + 17}>
                  leak: −0.17 at x ≈ −0.75
                </text>

                {/* pen guides + dots + brass knob */}
                <line className="l4-guide" x1={kx} y1={kyG} x2={kx} y2={y0} />
                <line className="l4-guide" x1={kx} y1={y0} x2={kx} y2={kyR} />
                <g className="l4-dot-g" style={{ transform: `translate(${kx}px, ${kyR}px)` }}>
                  <circle r={4.2} fill="#FBF7EE" stroke="#C8462F" strokeWidth={2.4} />
                </g>
                <g className="l4-dot-g" style={{ transform: `translate(${kx}px, ${kyG}px)` }}>
                  <circle r={3.8} fill="#23201C" stroke="#FBF7EE" strokeWidth={1.2} />
                </g>
                <g
                  className="l4-knob"
                  style={{ transform: `translate(${kx}px, ${y0}px)` }}
                  onPointerDown={onKnobDown}
                >
                  <circle r={15} fill="transparent" style={{ touchAction: "none" }} />
                  <circle r={6.5} fill="#D9B45A" stroke="#23201C" strokeWidth={1.6} />
                  <circle r={2.4} fill="#FBF7EE" stroke="#23201C" strokeWidth={1} />
                </g>
              </svg>

              <div className="l4-tags">
                <span className="l4-readtag l4-readtag-ink">
                  <span className="l4-readtag-k">GELU(x) =</span>
                  <span className="l4-readtag-v">{fmt3(gx)}</span>
                </span>
                <span className="l4-readtag l4-readtag-red">
                  <span className="l4-readtag-k">ReLU(x) =</span>
                  <span className="l4-readtag-v">{fmt3(rx)}</span>
                </span>
              </div>
            </div>
          </div>

          <p className="l4-body l4-gelu-p1">
            ReLU is a hard switch: below zero, a neuron goes dead. GELU is softer. It lets a little negative signal
            leak through, then bends smoothly into the line above zero.
          </p>

          <div className="l4-slider" onKeyDown={onSliderKey}>
            <Slider
              id="l4-gelu-x"
              label="x"
              min={X_MIN}
              max={X_MAX}
              step={0.05}
              value={x}
              onChange={(v) => setX(clampX(v))}
              minLabel="−3"
              maxLabel="+3"
              valueText={`x = ${fmt2(x)}`}
            />
          </div>
          <p className="l4-pencil-note" aria-live="polite">
            {stateNote}
          </p>
        </div>

        {/* ---------------- Right: MLP funnel + dimmer bank ---------------- */}
        <div className="l4-gelu-right">
          <p className="l4-prompt-hand">{checkPrompt}</p>

          {mode === "narrow" && (
            <div className="l4-pinned" role="group" aria-label="Pinned dimmers">
              <button
                type="button"
                className={`l4-pin${selected === shown ? " is-current" : ""}`}
                onClick={() => pin(selected)}
                aria-label={`Selected neuron ${selected}, z ${fmt3(BANK_Z[selected])}, GELU ${fmt3(BANK_A[selected])}`}
              >
                <span className="l4-pin-top">now #{selected}</span>
                <span className="l4-pin-dimwrap" aria-hidden="true">
                  <span
                    className="l4-pin-dim"
                    style={{ background: dimmerFill(Math.max(BANK_A[selected], 0)) }}
                  />
                  <span className="l4-pin-zero" />
                  {BANK_A[selected] < 0 && (
                    <span
                      className="l4-pin-notch"
                      style={{ height: `${Math.max(2, Math.min(1, -BANK_A[selected] / MAX_LEAK) * 7)}px` }}
                    />
                  )}
                </span>
                <span className="l4-pin-z">z {fmt3(BANK_Z[selected])}</span>
              </button>
              {FLAGS.map((f) => {
                const capped = !checkDone;
                const fa = BANK_A[f.idx];
                return (
                  <button
                    key={f.key}
                    type="button"
                    className={`l4-pin${selected === f.idx ? " is-current" : ""}${capped ? " is-capped" : ""}`}
                    onClick={() => (capped ? answer(f.key) : pin(f.idx))}
                    aria-label={
                      capped
                        ? `Flagged dimmer ${f.key}, neuron ${f.idx}, z ${signed2(BANK_Z[f.idx])}`
                        : `Neuron ${f.idx}, z ${fmt3(BANK_Z[f.idx])}, GELU ${fmt3(fa)}`
                    }
                  >
                    <span className="l4-pin-top">
                      {f.key} #{f.idx}
                    </span>
                    <span className="l4-pin-dimwrap" aria-hidden="true">
                      <span
                        className="l4-pin-dim"
                        style={capped ? undefined : { background: dimmerFill(Math.max(fa, 0)) }}
                      >
                        {capped && <span className="l4-pin-cap">{f.key}</span>}
                      </span>
                      {!capped && <span className="l4-pin-zero" />}
                      {!capped && fa < 0 && (
                        <span
                          className="l4-pin-notch"
                          style={{ height: `${Math.max(2, Math.min(1, -fa / MAX_LEAK) * 7)}px` }}
                        />
                      )}
                    </span>
                    <span className="l4-pin-z">z {signed2(BANK_Z[f.idx])}</span>
                  </button>
                );
              })}
            </div>
          )}

          <div className={`l4-funnel l4-funnel-${mode}`}>
            <div className="l4-funnel-head" aria-hidden="true">
              <span>64 in</span>
              <span>256 neurons</span>
              <span>64 out</span>
            </div>
            <div className="l4-bank-row">
              {mode === "wide" && (
                <svg className="l4-fan l4-fan-in" viewBox="0 0 22 254" aria-hidden="true">
                  {Array.from({ length: 64 }, (_, i) => (
                    <line
                      key={i}
                      x1={1}
                      y1={108 + (i / 63) * 38}
                      x2={21}
                      y2={3 + (i / 63) * 248}
                    />
                  ))}
                </svg>
              )}
              <div className="l4-bank">
                <svg
                  ref={bankRef}
                  className={`l4-bank-svg l4-bank-svg-${mode}`}
                  viewBox={`0 0 ${dims.vw} ${dims.vh}`}
                  tabIndex={0}
                  role="img"
                  aria-label={
                    shownCapped
                      ? `Dimmer bank, 256 neurons. Flagged dimmer ${shownFlag}, neuron ${shown}, z ${fmt3(shownZ)} under tape. Use arrow keys to move, Enter to choose it.`
                      : `Dimmer bank, 256 neurons. Neuron ${shown}: z ${fmt3(shownZ)}, GELU ${fmt3(shownA)}, ReLU ${fmt3(shownReLU)}. Use arrow keys to move${checkDone ? "" : ", Enter to choose a flagged dimmer"}.`
                  }
                  onKeyDown={onBankKey}
                  onFocus={() => setKbdPreview(selected)}
                  onBlur={() => setKbdPreview(null)}
                  onPointerMove={onBankPointerMove}
                  onPointerLeave={() => setHover(null)}
                  onClick={onBankClick}
                >
                  {mode === "narrow"
                    ? Array.from({ length: 64 }, (_, b) => {
                        const mean = (BANK_A[b * 4] + BANK_A[b * 4 + 1] + BANK_A[b * 4 + 2] + BANK_A[b * 4 + 3]) / 4;
                        const col = b % 16;
                        const row = Math.floor(b / 16);
                        const cx = col * (dims.cw + dims.gx);
                        const cy = row * (dims.ch + dims.gy);
                        const zeroY = cy + dims.ch - 4.5;
                        const depth = mean < 0 ? Math.min(1, -mean / MAX_LEAK) : 0;
                        return (
                          <g key={b}>
                            <rect
                              className={`l4-dim-fill${checkDone ? "" : " l4-dim-sweep"}`}
                              x={cx}
                              y={cy}
                              width={dims.cw}
                              height={dims.ch}
                              rx={2}
                              fill={dimmerFill(Math.max(mean, 0))}
                              style={checkDone ? undefined : { animationDelay: `${b * 8}ms` }}
                            />
                            <line className="l4-zero" x1={cx + 2.5} y1={zeroY} x2={cx + dims.cw - 2.5} y2={zeroY} />
                            {depth > 0 && (
                              <line
                                className="l4-leak"
                                x1={cx + dims.cw / 2}
                                y1={zeroY}
                                x2={cx + dims.cw / 2}
                                y2={zeroY + Math.max(1.1, depth * 3.8)}
                              />
                            )}
                          </g>
                        );
                      })
                    : Array.from({ length: 256 }, (_, i) => {
                        const col = i % dims.cols;
                        const row = Math.floor(i / dims.cols);
                        const cx = col * (dims.cw + dims.gx);
                        const cy = row * (dims.ch + dims.gy);
                        const capped = !checkDone && FLAG_BY_IDX[i];
                        const a = BANK_A[i];
                        const zeroY = cy + dims.ch - 4;
                        const notchMax = dims.ch >= 14 ? 4.6 : 3.6;
                        const depth = a < 0 ? Math.min(1, -a / MAX_LEAK) : 0;
                        if (capped) {
                          return (
                            <g key={i} aria-hidden="true">
                              <rect
                                x={cx}
                                y={cy}
                                width={dims.cw}
                                height={dims.ch}
                                rx={2}
                                fill="#EDE3CF"
                                stroke="rgba(35,32,28,0.45)"
                                strokeWidth={0.8}
                                strokeDasharray="2 1.6"
                              />
                              <text
                                className="l4-cap-letter"
                                x={cx + dims.cw / 2}
                                y={cy + dims.ch / 2 + 3.2}
                                textAnchor="middle"
                              >
                                {FLAG_BY_IDX[i]}
                              </text>
                              <g className="l4-cap-flag">
                                <rect
                                  x={cx + 10}
                                  y={cy - 10}
                                  width={46}
                                  height={11}
                                  rx={1.5}
                                />
                                <text x={cx + 33} y={cy - 1.6} textAnchor="middle">
                                  {FLAG_BY_IDX[i]} · z {signed2(BANK_Z[i])}
                                </text>
                              </g>
                            </g>
                          );
                        }
                        return (
                          <g key={i}>
                            <rect
                              className={`l4-dim-fill${checkDone ? "" : " l4-dim-sweep"}`}
                              x={cx}
                              y={cy}
                              width={dims.cw}
                              height={dims.ch}
                              rx={dims.cw < 10 ? 1.2 : 2}
                              fill={dimmerFill(a)}
                              style={checkDone ? undefined : { animationDelay: `${i * 2}ms` }}
                            />
                            <line className="l4-zero" x1={cx + 1.5} y1={zeroY} x2={cx + dims.cw - 1.5} y2={zeroY} />
                            {depth > 0 && (
                              <line
                                className="l4-leak"
                                x1={cx + dims.cw / 2}
                                y1={zeroY}
                                x2={cx + dims.cw / 2}
                                y2={zeroY + Math.max(0.8, depth * notchMax)}
                              />
                            )}
                          </g>
                        );
                      })}

                  {prevRing && prevRing !== selRing && ringEl(prevRing, "l4-ring-prev", "ringPrev")}
                  {ringEl(selRing, "l4-ring-sel", "ringSel")}
                  {ringEl(selRing, "l4-ring-ink", "ringInk")}
                </svg>
              </div>
              {mode === "wide" && (
                <svg className="l4-fan l4-fan-out" viewBox="0 0 22 254" aria-hidden="true">
                  {Array.from({ length: 64 }, (_, i) => (
                    <line
                      key={i}
                      x1={1}
                      y1={3 + (i / 63) * 248}
                      x2={21}
                      y2={108 + (i / 63) * 38}
                    />
                  ))}
                </svg>
              )}
            </div>
            <p className="l4-funnel-caption">
              {mode === "narrow"
                ? "each bundle = 4 neurons' GELU output"
                : "each dimmer = one neuron's GELU output"}
            </p>
          </div>

          <p className="l4-body l4-gelu-p2">
            The MLP widens the token&apos;s 64 numbers into 256 dimmers, lets GELU set each one, then sums them back
            to 64.
          </p>

          <div key={pulseKey} className="l4-readout" aria-live="polite">
            {shownCapped ? (
              <>
                dimmer {shownFlag} · neuron {shown} · z = {fmt3(shownZ)} · GELU hidden under the tape
              </>
            ) : (
              <>
                neuron {shown} · z = {fmt3(shownZ)} · GELU ={" "}
                <span className={shownA < 0 ? "l4-neg" : undefined}>{fmt3(shownA)}</span> · ReLU ={" "}
                {fmt3(shownReLU)}
              </>
            )}
          </div>
          <p className="l4-hint">{hint}</p>

          <p className="l4-feedback l4-gelu-feedback" aria-live="polite">
            {checkFeedback && (
              <span className={check === "correct" ? "l4-good" : "l4-nudge"}>{checkFeedback}</span>
            )}
          </p>
        </div>
      </div>

      <p className="l4-bridge">Every position runs the same MLP. Next: wrap it beside attention.</p>

      <p className="l4-code-note">
        Point at <code>def gelu(x)</code> and <code>hidden = gelu(x @ W1 + b1)</code>: the 64 → 256 widening, then
        the 256 → 64 narrowing.
      </p>
      <CodeBlock
        code={GELU_CODE}
        label="lesson4/gelu.py"
        highlightLines={[4, 14]}
        output={GELU_OUT}
      />
    </div>
  );
}
