import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { GREEDY_IDX, SEED_U, TOKENS, computeSampling, fmtChance, fmtU, softmaxT, tokenWord } from "./sampling";
import "./lesson.css";

const SAMPLING_PY = `# sampling.py — temperature, then top-k, then top-p, then one seeded draw
import numpy as np

tokens = [" mat", " rug", " floor", " sofa", " bed", " moon"]
logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])   # (6,)

def next_token(logits, rng, temperature=1.0, top_k=None, top_p=None):
    p = np.exp((logits - logits.max()) / temperature)
    p /= p.sum()                                    # (6,) after temperature
    order = np.argsort(-p, kind="stable")
    keep = np.ones(len(p), dtype=bool)
    if top_k is not None:
        keep[order[top_k:]] = False                 # drop all but the k best
    if top_p is not None:
        cum = np.cumsum(p * keep)
        keep &= cum <= top_p + 1e-12
        keep[order[np.argmax(cum >= top_p)]] = True # keep the crossing ticket
    q = np.where(keep, p, 0.0)
    q /= q.sum()                                    # (6,) renormalized tail
    u = rng.random()                                # one number from the drum
    i = int(np.searchsorted(np.cumsum(q), u))       # walk the ticket strip
    return tokens[i], q, u

rng = np.random.default_rng(7)
for name, kw in [("plain", {}), ("T=0.5", {"temperature": 0.5}),
                 ("top-k=3", {"top_k": 3}), ("top-p=0.85", {"top_p": 0.85})]:
    tok, q, u = next_token(logits, rng, **kw)
    print(f"{name:10s} u={u:.4f} -> {tok!r:8s} q={np.round(q, 3)}")`;

const SAMPLING_OUT = `plain      u=0.6251 -> ' rug'   q=[0.428 0.235 0.157 0.096 0.058 0.026]
T=0.5      u=0.8972 -> ' floor' q=[0.663 0.2   0.09  0.033 0.012 0.002]
top-k=3    u=0.7757 -> ' rug'   q=[0.522 0.286 0.192 0.    0.    0.   ]
top-p=0.85 u=0.2252 -> ' mat'   q=[0.467 0.256 0.172 0.104 0.    0.   ]`;

interface DrawRec {
  n: number;
  u: number;
  tokenIdx: number;
  lo: number;
  hi: number;
}

function makeRec(n: number, u: number, T: number, k: number, p: number): DrawRec {
  const r = computeSampling(T, k, p, u);
  return { n, u, tokenIdx: r.tokenIdx, lo: r.lo, hi: r.hi };
}

function DrumDoodle() {
  return (
    <svg viewBox="0 0 38 34" className="l6-drum" aria-hidden="true" focusable="false">
      <g fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <ellipse cx="16" cy="19" rx="11.5" ry="10.5" fill="#f4eee0" />
        <path d="M6.5 16c3.5-4.4 15.5-4.4 19 0" />
        <path d="M11 10.5 8.6 3.4l4.2 1.2 2.2 5.4M19 10.6l3.2-5.6 3.2 1.9-3 5.5" />
        <path d="M27.5 19H34M31 19v7.5M26.5 26.5h9" />
        <path d="M4 23c2.3 6.4 12.8 8.6 21 3.2" />
      </g>
    </svg>
  );
}

interface SliderProps {
  id: string;
  label: string;
  display: string;
  ariaText: string;
  min: number;
  max: number;
  step: number;
  value: number;
  minLabel: string;
  maxLabel: string;
  note: string;
  fill: number;
  decLabel: string;
  incLabel: string;
  onChange: (v: number) => void;
}

function KnobSlider({
  id,
  label,
  display,
  ariaText,
  min,
  max,
  step,
  value,
  minLabel,
  maxLabel,
  note,
  fill,
  decLabel,
  incLabel,
  onChange,
}: SliderProps) {
  const style = { "--fill": `${Math.max(0, Math.min(100, fill))}%` } as CSSProperties;
  return (
    <div className="l6-slider">
      <label htmlFor={id} className="l6-slider-label">
        {label}
      </label>
      <input
        id={id}
        type="range"
        className="l6-range"
        style={style}
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={ariaText}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <output htmlFor={id} className="l6-slider-value">
        {display}
      </output>
      <span className="l6-steppers">
        <button
          type="button"
          className="l6-step"
          aria-label={decLabel}
          disabled={value <= min + 1e-9}
          onClick={() => onChange(value - step)}
        >
          −
        </button>
        <button
          type="button"
          className="l6-step"
          aria-label={incLabel}
          disabled={value >= max - 1e-9}
          onClick={() => onChange(value + step)}
        >
          +
        </button>
      </span>
      <span className="l6-slider-ends" aria-hidden="true">
        <span>{minLabel}</span>
        <span className="l6-slider-note">{note}</span>
        <span>{maxLabel}</span>
      </span>
    </div>
  );
}

interface StripLabel {
  i: number;
  val: number;
  left: number;
  row: number;
}

function layoutStripLabels(edges: { i: number; val: number }[], width: number): { labels: StripLabel[]; rows: number } {
  if (width <= 0 || edges.length === 0) return { labels: [], rows: 0 };
  // 32px fits "0.663" in Patrick Hand at 13px; 44px tossed out six-label defaults.
  const W = width < 430 ? 31 : 34;
  const maxRows = width < 430 ? 2 : 3;
  const placed: StripLabel[] = [];
  const rowRight: number[] = [];

  const openRow = (left: number) => {
    const found = rowRight.findIndex((r) => r <= left - 2);
    if (found >= 0) return found;
    if (rowRight.length < maxRows) {
      rowRight.push(-Infinity);
      return rowRight.length - 1;
    }
    return -1;
  };

  const refreshRow = (row: number) => {
    const onRow = placed.filter((p) => p.row === row);
    rowRight[row] = onRow.length ? Math.max(...onRow.map((p) => p.left + W)) : -Infinity;
  };

  edges.forEach((e, idx) => {
    const last = idx === edges.length - 1;
    const left = last
      ? Math.max(0, width - W)
      : Math.max(0, Math.min(width - W, e.val * width - W / 2));
    let row = openRow(left);
    if (row === -1) {
      if (!last) return; // drop the crowded intermediate, keep the 1.000 edge
      // Free the rightmost occupied row by dropping its last label, then retry.
      while (row === -1 && placed.length) {
        let worst = -1;
        for (let r = 0; r < rowRight.length; r++) {
          if (worst === -1 || rowRight[r] > rowRight[worst]) worst = r;
        }
        if (worst === -1) break;
        let drop = -1;
        placed.forEach((p, k) => {
          if (p.row === worst && (drop === -1 || p.left > placed[drop].left)) drop = k;
        });
        if (drop === -1) break;
        placed.splice(drop, 1);
        refreshRow(worst);
        row = openRow(left);
      }
      if (row === -1) return;
    }
    rowRight[row] = left + W;
    placed.push({ ...e, left, row });
  });
  const rows = placed.length ? Math.max(...placed.map((p) => p.row)) + 1 : 0;
  return { labels: placed, rows };
}

export default function Ch6_0Sampling() {
  const reducedMotion = usePrefersReducedMotion();
  const [T, setT] = useState(1.0);
  const [k, setK] = useState(6);
  const [p, setP] = useState(1.0);
  const [history, setHistory] = useState<DrawRec[]>(() => [makeRec(1, SEED_U[0], 1.0, 6, 1.0)]);
  const [dare, setDare] = useState<{ idx: number; kind: "yes" | "watch" } | null>(null);
  const [stripW, setStripW] = useState(0);

  const stripRef = useRef<HTMLDivElement>(null);
  const slipLogRef = useRef<HTMLDivElement>(null);
  const tweenRef = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (tweenRef.current !== null) cancelAnimationFrame(tweenRef.current);
    },
    []
  );

  useEffect(() => {
    const el = stripRef.current;
    if (!el) return;
    const measure = () => setStripW(el.clientWidth);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = slipLogRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [history.length]);

  const draws = history.length;
  const u = SEED_U[draws - 1];
  const res = useMemo(() => computeSampling(T, k, p, u), [T, k, p, u]);
  const latest = history[history.length - 1];

  const cancelTween = () => {
    if (tweenRef.current !== null) {
      cancelAnimationFrame(tweenRef.current);
      tweenRef.current = null;
    }
  };

  const changeT = (v: number) => {
    cancelTween();
    setT(Math.round(Math.min(2, Math.max(0, v)) * 10) / 10);
    if (dare) setDare(null);
  };
  const changeK = (v: number) => {
    cancelTween();
    setK(Math.min(6, Math.max(1, Math.round(v))));
    if (dare) setDare(null);
  };
  const changeP = (v: number) => {
    cancelTween();
    setP(Math.round(Math.min(1, Math.max(0.1, v)) * 20) / 20);
    if (dare) setDare(null);
  };

  const doDraw = () => {
    if (history.length >= 12) return;
    cancelTween();
    setHistory((h) => {
      if (h.length >= 12) return h;
      const n = h.length + 1;
      return [...h, makeRec(n, SEED_U[n - 1], T, k, p)];
    });
  };

  const reset = () => {
    cancelTween();
    setT(1.0);
    setK(6);
    setP(1.0);
    setHistory([makeRec(1, SEED_U[0], 1.0, 6, 1.0)]);
    setDare(null);
  };

  const glideTToZero = () => {
    cancelTween();
    if (reducedMotion) {
      setT(0);
      return;
    }
    const from = T;
    if (from === 0) return;
    const start = performance.now();
    const dur = 360;
    const tick = (now: number) => {
      const f = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - f, 3);
      setT(Math.round(from * (1 - eased) * 10) / 10);
      if (f < 1) {
        tweenRef.current = requestAnimationFrame(tick);
      } else {
        setT(0);
        tweenRef.current = null;
      }
    };
    tweenRef.current = requestAnimationFrame(tick);
  };

  const onDare = (i: number) => {
    if (i === GREEDY_IDX) {
      cancelTween();
      setDare({ idx: i, kind: "yes" });
    } else {
      setDare({ idx: i, kind: "watch" });
      glideTToZero();
    }
  };

  // Exact nudges, priority top → bottom.
  const pMat = (T > 0 ? softmaxT(T)[0] : 1) * 100;
  let nudge: string | null = null;
  if (T === 0) nudge = "T = 0: one ticket keeps everything. That's greedy.";
  else if (k === 1) nudge = "top-k 1 is greedy in disguise.";
  else if (T === 2) nudge = 'T = 2.0: the long shots grow — " moon" is up to 7.2%.';
  else if (res.keptCount === 1) nudge = `Only " mat" fits: on its own it is already ${pMat.toFixed(1)}%.`;
  else if (Math.abs(p - 0.85) < 1e-9 && T === 1 && res.keptCount === 4)
    nudge = "Kept 4 of 6: three tickets reach 0.821; sofa pushes past 0.85 (0.916).";
  else if (Math.abs(p - 0.85) < 1e-9 && T === 0.5 && res.keptCount === 2)
    nudge = "At T = 0.5, top-p 0.85 keeps just two tickets: 0.663, then 0.863.";
  else if (k === 4 && T === 1 && res.keptCount === 4 && (p === 1 || p >= 0.85))
    nudge = "Top-k 4 and top-p 0.85 keep the same four tickets here: 0.467, 0.256, 0.172, 0.104.";

  const sampledWord = tokenWord(res.tokenIdx);
  const liveMsg = [
    nudge ?? "",
    `Draw ${draws}: u = ${fmtU(u)}. Greedy → " mat". Sampled → "${sampledWord}".`,
    `Last printed: draw ${latest.n}, u = ${fmtU(latest.u)}, "${tokenWord(latest.tokenIdx)}" from ${latest.lo.toFixed(3)} to ${latest.hi.toFixed(3)}.`,
  ]
    .filter(Boolean)
    .join(" ");

  const cut = TOKENS.map((_, i) => i).filter((i) => !res.keep[i]);
  const edges = TOKENS.map((_, i) => ({ i, val: res.cum[i] })).filter((e) => res.keep[e.i]);
  const { labels: stripLabels, rows: stripRows } = useMemo(() => layoutStripLabels(edges, stripW), [edges, stripW]);
  const showBrace = Math.abs(p - 0.85) < 1e-9 && T === 1 && res.keep[3];
  const flagText = `#${draws} u = ${fmtU(u)}`;

  const braceVars = {
    "--brace-a": `${(res.cum[2] ?? 0.8205) * 100}`,
    "--brace-b": `${(res.cum[3] ?? 0.916) * 100}`,
  } as CSSProperties;

  return (
    <div className="l6 l6-s0">
      <p className="l6-lede">
        Always taking the top bar sounds safe, until every prompt ends the same sensible way. Sampling lets the long
        shots win sometimes — on purpose.
      </p>

      <div className="l6-prompt-row" aria-hidden="true">
        <span className="l6-prompt-strip">the cat sat on the</span>
        <svg className="l6-prompt-arrow" viewBox="0 0 96 46" focusable="false">
          <path d="M4 8 C 30 6, 56 12, 70 36" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" />
          <path d="M59 31 L70 37 L75 25" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <span className="l6-prompt-note">next token?</span>
      </div>

      <div className="l6-rail">
        <div className="l6-spike">
          <div className="l6-spike-wire" aria-hidden="true">
            {cut.length === 0 ? (
              <span className="l6-spike-empty">·</span>
            ) : (
              cut.map((i) => (
                <span key={i} className="l6-spike-stub" style={{ transform: `rotate(${(i % 2 === 0 ? -1 : 1) * (3 + i)}deg)` }}>
                  {tokenWord(i)}
                </span>
              ))
            )}
          </div>
          <span className="l6-spike-label">cut before the draw</span>
          {cut.length > 0 && (
            <span className="sr-only">
              Cut tickets: {cut.map((i) => tokenWord(i)).join(", ")}. They can never win.
            </span>
          )}
        </div>

        <div className="l6-tickets" role="group" aria-label="Tickets in rank order, best to worst">
          {TOKENS.map((tok, i) => {
            const kept = res.keep[i];
            const q = kept ? res.q[i] : 0;
            const win = kept && res.tokenIdx === i;
            if (!kept) {
              return (
                <div key={i} className="l6-ticket is-cut" style={{ "--q": 0 } as CSSProperties}>
                  <span className="l6-ticket-label">
                    <span className="l6-token is-struck">{`"${tok}"`}</span>
                  </span>
                  <span className="l6-stub l6-stub-cut" aria-hidden="true">
                    <span className="l6-rank">{i + 1}</span>
                    <svg className="l6-nick" viewBox="0 0 18 12" focusable="false">
                      <path d="M2 2 L15 9 M14 3 L3 10" fill="none" stroke="#c8462f" strokeWidth="1.8" strokeLinecap="round" />
                    </svg>
                  </span>
                  <span className="l6-cut-word">cut</span>
                </div>
              );
            }
            return (
              <button
                key={i}
                type="button"
                tabIndex={-1}
                className={`l6-ticket${win ? " is-win" : ""}${i === GREEDY_IDX ? " is-greedy" : ""}`}
                style={{ "--q": q } as CSSProperties}
                disabled={draws >= 12}
                onClick={doDraw}
                aria-label={`Draw a token — ticket "${tokenWord(i)}", ${(q * 100).toFixed(1)} percent`}
              >
                <span className="l6-ticket-label">
                  {i === GREEDY_IDX && <span className="l6-greedy-note">greedy pick</span>}
                  <span className="l6-token">
                    {`"${tok}"`}
                    {i === GREEDY_IDX && (
                      <svg className="l6-greedy-ring" viewBox="0 0 74 34" aria-hidden="true" focusable="false">
                        <ellipse cx="37" cy="17" rx="35" ry="14.5" fill="none" stroke="#6e675e" strokeWidth="1.7" />
                        <path d="M10 8 C 28 2, 54 4, 68 12" fill="none" stroke="#6e675e" strokeWidth="1.2" strokeLinecap="round" />
                      </svg>
                    )}
                  </span>
                  <span className="l6-chance">
                    <span className="l6-chance-long">{fmtChance(q, false)}</span>
                    <span className="l6-chance-short">{fmtChance(q, true)}</span>
                  </span>
                </span>
                <span className="l6-stub" aria-hidden="true">
                  <span className="l6-perf" />
                  <span className="l6-rank">{i + 1}</span>
                </span>
              </button>
            );
          })}
        </div>

        <div className="l6-height-note" aria-hidden="true">
          <svg viewBox="0 0 14 130" className="l6-height-arrow" focusable="false">
            <path d="M7 6 V124" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
            <path d="M2 14 L7 5 L12 14 M2 116 L7 125 L12 116" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <span className="l6-height-text">
            <span className="l6-wide-only">height = chance after renorm</span>
            <span className="l6-compact-only">↕ height = chance</span>
          </span>
        </div>
      </div>

      <div className="l6-strip-block">
        <div className="l6-strip-head">
          <span className="l6-strip-label">cumulative strip (0 → 1)</span>
          <span className="l6-strip-readout" aria-live="off">
            kept {res.keptCount} of 6 · mass {res.massBefore.toFixed(3)} → 1.000
          </span>
        </div>
        <div className="l6-strip-wrap" ref={stripRef}>
          <div
            className={`l6-flag${u > 0.5 ? " is-left" : " is-right"}`}
            style={{ left: `${Math.max(0, Math.min(100, u * 100))}%` }}
            aria-hidden="true"
          >
            <span className="l6-flag-stem" />
            <span className="l6-flag-tag">
              <span className="l6-flag-hole" />
              <span className="l6-flag-text">{flagText}</span>
            </span>
          </div>
          <div className="l6-strip" title={flagText}>
            {TOKENS.map((_, i) =>
              res.keep[i] ? (
                <div
                  key={i}
                  className={`l6-seg${res.tokenIdx === i ? " is-win" : ""}`}
                  style={{ width: `${res.q[i] * 100}%` }}
                  data-token={tokenWord(i)}
                />
              ) : null
            )}
          </div>
          <div className="l6-strip-scale" aria-hidden="true">
            <span>0</span>
            <span>1</span>
          </div>
          <div className="l6-boundaries" style={{ height: `${stripRows * 15}px` }} aria-hidden="true">
            {stripLabels.map((l) => (
              <span key={l.i} className="l6-bound" style={{ left: `${l.left}px`, top: `${l.row * 15}px` }}>
                {l.val.toFixed(3)}
              </span>
            ))}
          </div>
          {showBrace && (
            <div className="l6-brace" style={braceVars}>
              <svg className="l6-brace-svg l6-wide-only" viewBox="0 0 60 10" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <path d="M1 1 C 13 1, 18 3, 22 7 C 26 3, 31 3, 38 6 C 44 3, 48 1, 59 1" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
              <span className="l6-brace-note">
                <span className="l6-wide-only">crosses 0.85 → stays</span>
                <span className="l6-compact-only">sofa crosses 0.85 → stays</span>
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="l6-after-strip">
        <p className="l6-nudge" aria-hidden="true">
          {nudge ?? "\u00a0"}
        </p>
        <p className="l6-greedy-note-line">greedy pick: " mat" (same every time)</p>
      </div>

      <p className="l6-lede l6-lede-before-controls">
        Temperature reshapes the bars. Top-k and top-p tear up tickets before the draw. Whatever survives is
        renormalized: its chances stretch back to fill 1.
      </p>

      <div className="l6-controls">
        <div className="l6-sliders">
          <KnobSlider
            id="l6-temp"
            label="Temperature"
            display={T.toFixed(1)}
            ariaText={T.toFixed(1)}
            min={0}
            max={2}
            step={0.1}
            value={T}
            minLabel="0.0"
            maxLabel="2.0"
            note="← sharper · flatter →"
            fill={(T / 2) * 100}
            decLabel="Decrease Temperature by 0.1"
            incLabel="Increase Temperature by 0.1"
            onChange={changeT}
          />
          <KnobSlider
            id="l6-topk"
            label="Top-k"
            display={k === 6 ? "all 6" : `${k}`}
            ariaText={k === 6 ? "all 6" : `${k} of 6`}
            min={1}
            max={6}
            step={1}
            value={k}
            minLabel="1"
            maxLabel="6"
            note="keep the k best"
            fill={((k - 1) / 5) * 100}
            decLabel="Decrease Top-k by 1"
            incLabel="Increase Top-k by 1"
            onChange={changeK}
          />
          <KnobSlider
            id="l6-topp"
            label="Top-p"
            display={p >= 0.999 ? "off" : p.toFixed(2)}
            ariaText={p >= 0.999 ? "off, 1.00" : p.toFixed(2)}
            min={0.1}
            max={1}
            step={0.05}
            value={p}
            minLabel="0.10"
            maxLabel="1.00"
            note="smallest pile reaching p"
            fill={((p - 0.1) / 0.9) * 100}
            decLabel="Decrease Top-p by 0.05"
            incLabel="Increase Top-p by 0.05"
            onChange={changeP}
          />
        </div>

        <button type="button" className="doodle-btn l6-draw" onClick={doDraw} disabled={draws >= 12}>
          <DrumDoodle />
          <span>{draws >= 12 ? "drum empty — reset" : "Draw a token"}</span>
        </button>

        <button type="button" className="l6-reset" onClick={reset}>
          Reset
        </button>

        <div className="l6-dare">
          <span className="l6-dare-arrow" aria-hidden="true">
            <svg viewBox="0 0 34 26" focusable="false">
              <path d="M30 5 C 20 6, 10 12, 5 21" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />
              <path d="M3 13 L4 22 L13 20" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <p className="l6-dare-prompt">Dare: what if Temperature hits 0? Who wins every draw?</p>
          <div className="l6-dare-opts">
            {TOKENS.map((_, i) => (
              <button
                key={i}
                type="button"
                className={`l6-dare-btn${dare?.idx === i ? (dare.kind === "yes" ? " is-yes" : " is-watch") : ""}`}
                aria-pressed={dare?.idx === i}
                onClick={() => onDare(i)}
              >
                {`"${TOKENS[i]}"`}
              </button>
            ))}
          </div>
          <p className="l6-dare-reveal" role="status" aria-live="polite">
            {dare?.kind === "yes"
              ? '" mat" — yes. At T = 0 the top bar takes all the mass: 100%, every draw. That\'s greedy.'
              : dare?.kind === "watch"
                ? 'Watch the tickets: at T = 0 every bar but " mat" folds to nothing. That\'s greedy. Try again.'
                : ""}
          </p>
        </div>

        <div className="l6-slip" aria-label="Ticket slip">
          <span className="l6-slip-tear" aria-hidden="true" />
          <span className="l6-slip-title">ticket slip</span>
          <div className="l6-slip-log" ref={slipLogRef}>
            {history.map((rec, idx) => (
              <div
                key={rec.n}
                className={`l6-slip-draw${history.length > 1 && idx === history.length - 1 ? " is-fresh" : ""}`}
              >
                <div className="l6-slip-line" style={{ "--d": "0ms" } as CSSProperties}>
                  DRAW {rec.n} · u = {fmtU(rec.u)}
                </div>
                <div className="l6-slip-line" style={{ "--d": "80ms" } as CSSProperties}>
                  → <span className="l6-tok-pre">{`"${TOKENS[rec.tokenIdx]}"`}</span> ({rec.lo.toFixed(3)} –{" "}
                  {rec.hi.toFixed(3)})
                </div>
              </div>
            ))}
          </div>
          <div className="l6-slip-rows">
            <div className="l6-slip-row">
              greedy → <span className="l6-tok-pre">" mat"</span>
            </div>
            <div className="l6-slip-row">
              sampled → <span className="l6-tok-pre l6-sampled-tok">{`"${TOKENS[res.tokenIdx]}"`}</span>
            </div>
          </div>
          {res.tokenIdx === GREEDY_IDX && <span className="l6-same-stamp">same as greedy</span>}
        </div>
      </div>

      <div className="sr-only" aria-live="polite">
        {liveMsg}
      </div>

      <div className="l6-code">
        <CodeBlock code={SAMPLING_PY} label="sampling.py" output={SAMPLING_OUT} highlightLines={[17, 21]} />
        <p className="l6-point">
          <code>keep[order[np.argmax(cum &gt;= top_p)]] = True</code> — top-p keeps the smallest pile whose total
          reaches p, <em>including</em> the ticket that crosses p; and <code>np.searchsorted(np.cumsum(q), u)</code> —
          one uniform number walked along the cumulative strip (same distribution as <code>rng.choice(6, p=q)</code>,
          which draws through a different RNG call). Greedy is <code>int(np.argmax(logits))</code> → <code>0</code> (
          <code>" mat"</code>), identical to <code>top_k=1</code>.
        </p>
      </div>

      <p className="l6-bridge">Six logits, three knobs, one draw. Next: producing those logits without re-reading the page.</p>
    </div>
  );
}
