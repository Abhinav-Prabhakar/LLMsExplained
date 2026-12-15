import { Fragment, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { roughLine, roughRect } from "../../../lib/rough";
import { CANONICAL, GPT2_SMALL, TINY } from "../../data";
import { BOOTH_ROWS, BOOTH_X } from "./l4data";
import { Rough, fmtInt, useWidth } from "./parts";
import "./lesson.css";

const HEAD_CODE = `# head.py — stack, polish once with ln_f, tie the head to wte
import numpy as np
rng = np.random.default_rng(0)
V, C = 256, 64

def ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

wte = rng.standard_normal((V, C)) * 0.02          # (256, 64): one table, two jobs
x = rng.standard_normal((1, 5, C))                # after stacking 2 blocks (4.1): (1, 5, 64)
x = ln(x, np.ones(C), np.zeros(C))                # ln_f once at the top: (1, 5, 64)
logits = x @ wte.T                                # tied head, no bias: (1, 5, 256)
print(x.shape, logits.shape, int(logits[0, -1].argmax()))
print("tied:", 120_576, "| untied:", 120_576 + V * C, "| GPT-2 untied:", 124_439_808 + 50_257 * 768)`;

const HEAD_OUT = `(1, 5, 64) (1, 5, 256) 207
tied: 120576 | untied: 136960 | GPT-2 untied: 163037184`;

const TOKENS = CANONICAL.tokens;
const LOGITS = CANONICAL.logits;
const CHIPS = [1, 5, 64, 256] as const;

const TINY_WTE = TINY.vocab * TINY.embd;
const GPT2_WTE = GPT2_SMALL.vocab * GPT2_SMALL.embd;
const SCALES = {
  tiny: {
    layers: TINY.layers,
    blockParams: 49984,
    lnf: TINY.embd * 2,
    vocab: TINY.vocab,
    embd: TINY.embd,
    wte: TINY_WTE,
    tied: TINY.params,
    untied: TINY.params + TINY_WTE,
  },
  gpt2: {
    layers: GPT2_SMALL.layers,
    blockParams: 7087872,
    lnf: GPT2_SMALL.embd * 2,
    vocab: GPT2_SMALL.vocab,
    embd: GPT2_SMALL.embd,
    wte: GPT2_WTE,
    tied: GPT2_SMALL.params,
    untied: GPT2_SMALL.params + GPT2_WTE,
  },
} as const;
type Scale = keyof typeof SCALES;

const TIED_NOTE = "Tied: the head adds 0 new numbers; it reuses wte as it is.";
const UNTIED_NOTE =
  "Untied: a second dictionary of +16,384 numbers (Tiny) or +38,597,376 (GPT-2). Same six scores.";
const GPT2_NOTE = "Twelve drawers, 7,087,872 numbers each; ln_f 1,536; wte 38,597,376.";
const MOON_NOTE = "Every row gets a score — even moon.";
const ALL_SIX_NOTE = "All six scored: mat 3.0, rug 2.4, floor 2.0, sofa 1.5, bed 1.0, moon 0.2.";

const OK_TEXT =
  "Stamped: (1, 5, 256). The inner 64s cancelled — five positions, 256 candidate scores each.";
const NUDGE_CLOSE = "Close: 64 is x's width. Multiplying by wte.T (64, 256) stretches the last slot to 256.";
const NUDGE_FIRST = "x keeps its batch and its five positions: (1, 5, __). Only the last slot changes.";
const NUDGE_GENERIC =
  "Not yet. wte.T is (64, 256), so the inner 64s cancel: batch and positions stay, only the last slot stretches 64 → 256.";

const CABINET = roughRect(4, 4, 62, 42, { seed: "l4-2-cabinet", stroke: "#23201C", strokeWidth: 1.8, roughness: 1.2 });
const CABINET_SHELVES = [19, 31].flatMap((y, i) => [
  ...roughLine(6, y, 64, y, { seed: `l4-2-cab-s${i}`, stroke: "#23201C", strokeWidth: 1.3 }),
  ...roughLine(31, y + 4, 39, y + 4, { seed: `l4-2-cab-k${i}`, stroke: "#23201C", strokeWidth: 1.7 }),
]);
const GHOST = roughRect(4, 4, 62, 42, { seed: "l4-2-ghost", stroke: "#6E675E", strokeWidth: 1.7, roughness: 1.4 });

const GAUGE_CX = 92;
const GAUGE_CY = 80;
const gaugePt = (deg: number, r: number) => {
  const a = (deg * Math.PI) / 180;
  return { x: GAUGE_CX + Math.sin(a) * r, y: GAUGE_CY - Math.cos(a) * r };
};
const gaugeAngle = (v: number) => -80 + 160 * (v / 3);
const ARC_START = gaugePt(-80, 62);
const ARC_END = gaugePt(80, 62);
const GAUGE_ARC = `M${ARC_START.x.toFixed(1)},${ARC_START.y.toFixed(1)} A62 62 0 0 1 ${ARC_END.x.toFixed(1)},${ARC_END.y.toFixed(1)}`;
const GAUGE_TICKS = [0, 1, 2, 3].map((v) => {
  const deg = gaugeAngle(v);
  return { v, o: gaugePt(deg, 62), i: gaugePt(deg, 51), l: gaugePt(deg, 42) };
});

type Mode = "wide" | "mid" | "narrow";

function TickStrip({
  values,
  width,
  height,
  bars = 64,
}: {
  values: readonly number[];
  width: number;
  height: number;
  bars?: number;
}) {
  const vals =
    bars < values.length
      ? Array.from({ length: bars }, (_, b) => {
          const g = values.length / bars;
          const s = Math.floor(b * g);
          const e = Math.floor((b + 1) * g);
          let sum = 0;
          for (let k = s; k < e; k++) sum += values[k];
          return sum / Math.max(1, e - s);
        })
      : values;
  const max = Math.max(...vals.map((v) => Math.abs(v)), 0.0001);
  const step = width / vals.length;
  const mid = height / 2;
  return (
    <svg className="l4-ticks" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      {vals.map((v, i) => {
        const h = Math.max(0.8, (Math.abs(v) / max) * (mid - 1.5));
        const x = (i + 0.5) * step;
        return (
          <line
            key={i}
            x1={x}
            x2={x}
            y1={mid - h}
            y2={mid + h}
            stroke="#23201C"
            strokeWidth={bars < 64 ? Math.max(1.2, step * 0.55) : Math.max(0.7, step * 0.55)}
            strokeLinecap="round"
          />
        );
      })}
    </svg>
  );
}

export default function Ch4_2TieHead() {
  const [rootRef, width] = useWidth<HTMLDivElement>();
  const mode: Mode = width <= 300 ? "narrow" : width < 600 ? "mid" : "wide";

  const [scale, setScale] = useState<Scale>("tiny");
  const [tied, setTied] = useState(true);
  const [pinned, setPinned] = useState<number[]>([]);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [focusIdx, setFocusIdx] = useState<number | null>(null);
  const [lastPinned, setLastPinned] = useState<number | null>(null);
  const [tabIdx, setTabIdx] = useState(0);
  const [note, setNote] = useState(TIED_NOTE);
  const [blanks, setBlanks] = useState<(number | null)[]>([null, null, null]);

  const sc = SCALES[scale];
  const allPinned = pinned.length === 6;
  const activeIdx = hoverIdx ?? focusIdx ?? lastPinned;
  const activeVal = activeIdx !== null ? LOGITS[activeIdx] : 0;
  const needleDeg = gaugeAngle(activeVal);

  const boothRef = useRef<HTMLDivElement>(null);
  const xCardRef = useRef<HTMLDivElement>(null);
  const cardRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [line, setLine] = useState<{ x1: number; y1: number; x2: number; y2: number } | null>(null);

  useLayoutEffect(() => {
    const compute = () => {
      const booth = boothRef.current;
      const xc = xCardRef.current;
      if (!booth || !xc) return;
      if (activeIdx === null) {
        setLine(null);
        return;
      }
      const card = cardRefs.current[activeIdx];
      if (!card) {
        setLine(null);
        return;
      }
      const br = booth.getBoundingClientRect();
      const xr = xc.getBoundingClientRect();
      const cr = card.getBoundingClientRect();
      setLine({
        x1: xr.left - br.left + xr.width / 2,
        y1: xr.bottom - br.top,
        x2: cr.left - br.left + cr.width / 2,
        y2: cr.top - br.top + 2,
      });
    };
    compute();
    const booth = boothRef.current;
    if (!booth || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(compute);
    ro.observe(booth);
    return () => ro.disconnect();
  }, [activeIdx, mode, width, pinned.length, scale, allPinned, note]);

  const switchScale = (s: Scale) => {
    if (s === scale) return;
    setScale(s);
    setNote(s === "gpt2" ? GPT2_NOTE : tied ? TIED_NOTE : UNTIED_NOTE);
  };
  const toggleTied = () => {
    const next = !tied;
    setTied(next);
    setNote(next ? TIED_NOTE : UNTIED_NOTE);
  };
  const pinCard = (i: number) => {
    setLastPinned(i);
    setPinned((p) => (p.includes(i) ? p : [...p, i]));
  };
  const onCardKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    const cols = mode === "narrow" ? 1 : mode === "mid" ? 2 : 3;
    const rows = 6 / cols;
    const col = i % cols;
    const row = Math.floor(i / cols);
    let next: number | null = null;
    if (e.key === "ArrowRight") next = row * cols + ((col + 1) % cols);
    else if (e.key === "ArrowLeft") next = row * cols + ((col - 1 + cols) % cols);
    else if (e.key === "ArrowDown") next = ((row + 1) % rows) * cols + col;
    else if (e.key === "ArrowUp") next = ((row - 1 + rows) % rows) * cols + col;
    else if (e.key === "Escape") {
      e.preventDefault();
      setHoverIdx(null);
      setFocusIdx(null);
      setLastPinned(null);
      e.currentTarget.blur();
      return;
    }
    if (next !== null) {
      e.preventDefault();
      setTabIdx(next);
      cardRefs.current[next]?.focus();
    }
  };

  const slots: (number | null)[] = allPinned
    ? [...pinned].sort((a, b) => LOGITS[b] - LOGITS[a])
    : Array.from({ length: 6 }, (_, n) => (n < pinned.length ? pinned[n] : null));

  // check tag
  const addChip = (v: number) => {
    setBlanks((b) => {
      const idx = b.findIndex((x) => x === null);
      if (idx === -1) return b;
      const next = [...b];
      next[idx] = v;
      return next;
    });
  };
  const clearBlank = (i: number) =>
    setBlanks((b) => {
      if (b[i] === null) return b;
      const next = [...b];
      next[i] = null;
      return next;
    });
  const filled = blanks.every((b) => b !== null);
  let checkOk = false;
  let checkText = "";
  if (filled) {
    const [a, b, c] = blanks as number[];
    if (a === 1 && b === 5 && c === 256) {
      checkOk = true;
      checkText = OK_TEXT;
    } else if (a === 1 && b === 5 && c === 64) checkText = NUDGE_CLOSE;
    else if (a !== 1) checkText = NUDGE_FIRST;
    else checkText = NUDGE_GENERIC;
  }

  const wteLabel = `wte (${fmtInt(sc.vocab)} × ${sc.embd}) · ${fmtInt(sc.wte)}${
    scale === "tiny" ? " · one table, two jobs" : ""
  }`;
  const headLabel = `head (${fmtInt(sc.vocab)} × ${sc.embd}) · +${fmtInt(sc.wte)}`;
  const pct = scale === "tiny" ? "(+13.6%)" : "(+31.0%)";
  const moonActive = activeIdx === 5;

  return (
    <div ref={rootRef} className={`l4-root l4-tie l4-tie-${mode}`}>
      <h3 className="l4-hand-heading">Stack the blocks, share the dictionary.</h3>
      <p className="l4-margin-note">One table reads. The same table guesses.</p>

      <div className="l4-tie-grid">
        {/* ------------------------- Left: tower ------------------------- */}
        <div className="l4-tie-left">
          <div className="l4-selector" role="group" aria-label="Model size">
            <button
              type="button"
              aria-pressed={scale === "tiny"}
              className={scale === "tiny" ? "is-on" : ""}
              onClick={() => switchScale("tiny")}
            >
              Tiny · 2 drawers
            </button>
            <button
              type="button"
              aria-pressed={scale === "gpt2"}
              className={scale === "gpt2" ? "is-on" : ""}
              onClick={() => switchScale("gpt2")}
            >
              GPT-2 · 12 drawers
            </button>
          </div>

          <div className="l4-tower-strip">
            {mode === "wide" && (
              <div className="l4-xout">
                <div className="l4-xout-card">
                  <TickStrip values={BOOTH_X} width={140} height={24} />
                </div>
                <span className="l4-xout-label">x after ln_f · final row (64 numbers)</span>
              </div>
            )}

            <div className="l4-lnf">
              {mode === "wide" && (
                <span className="l4-up-arrow" aria-hidden="true">
                  ↑
                </span>
              )}
              <span className="l4-lnf-plate">
                <svg className="l4-lnf-glyph" viewBox="0 0 26 12" aria-hidden="true">
                  <rect x="1" y="2" width="24" height="8" rx="1.5" fill="#E8CF8C" stroke="#6B5218" strokeWidth="1.2" />
                  {[4, 8, 12, 16, 20].map((x) => (
                    <line key={x} x1={x} y1="3" x2={x} y2={x % 8 === 0 ? 8 : 6.5} stroke="#6B5218" strokeWidth="1" />
                  ))}
                </svg>
                ln_f · {fmtInt(sc.lnf)}
              </span>
              <span className="l4-lnf-note">ln_f once, at the top</span>
            </div>

            <div className="l4-chest-block">
              {mode === "narrow" ? (
                <div className={`l4-chest-ticks l4-chest-ticks-${scale}`} role="img" aria-label={`${sc.layers} block drawers`}>
                  {Array.from({ length: sc.layers }, (_, i) => (
                    <span key={i} className="l4-drawer-tick" />
                  ))}
                  <span className="l4-chest-count">×{sc.layers}</span>
                </div>
              ) : (
                <div className={`l4-chest l4-chest-${mode} l4-chest-${scale}`} key={`${scale}-${mode}`} role="list">
                  {Array.from({ length: sc.layers }, (_, i) => (
                    <div
                      key={i}
                      className="l4-drawer"
                      role="listitem"
                      tabIndex={scale === "gpt2" ? 0 : undefined}
                      title={scale === "gpt2" ? `block · ${fmtInt(sc.blockParams)}` : undefined}
                      aria-label={scale === "gpt2" ? `Drawer ${i + 1}: block · ${fmtInt(sc.blockParams)}` : undefined}
                    >
                      <span className="l4-pull" aria-hidden="true" />
                      {scale === "tiny" && mode === "wide" ? (
                        <span className="l4-drawer-lbl">block · {fmtInt(sc.blockParams)}</span>
                      ) : scale === "gpt2" ? (
                        <span className="l4-drawer-tip">block · {fmtInt(sc.blockParams)}</span>
                      ) : null}
                    </div>
                  ))}
                </div>
              )}
              {(scale === "gpt2" || mode === "mid") && (
                <span className="l4-side-tally">block · {fmtInt(sc.blockParams)}</span>
              )}
              {mode === "wide" && <div className="l4-xin">x in (1, 5, 64)</div>}
              {mode !== "wide" && <span className="l4-strip-xin">x in (1, 5, 64)</span>}
            </div>
          </div>

          <p className="l4-body l4-tie-p1">
            Two blocks or twelve, the shape never changes: one 64-number row per token. Stack the drawers, polish
            the top row once with ln_f, and it is ready to vote.
          </p>

          <button
            type="button"
            role="switch"
            aria-checked={tied}
            aria-label={`Head: ${tied ? "tied to wte" : "separate table"}`}
            className={`l4-headswitch${tied ? " is-tied" : ""}`}
            onClick={toggleTied}
          >
            <svg className="l4-lock" viewBox="0 0 28 34" aria-hidden="true">
              <path
                d={tied ? "M8,16 V11 a6,6 0 0 1 12,0 V16" : "M8,16 V11 a6,6 0 0 1 12,0 V7"}
                fill="none"
                stroke="#23201C"
                strokeWidth="2.4"
                strokeLinecap="round"
              />
              <rect x="4" y="15" width="20" height="15" rx="3" fill={tied ? "#F6D64A" : "#FBF7EE"} stroke="#23201C" strokeWidth="2" />
              <circle cx="14" cy="22" r="2.1" fill="#23201C" />
              <line x1="14" y1="23" x2="14" y2="26.5" stroke="#23201C" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
            <span>{tied ? "Head: tied to wte" : "Head: separate table"}</span>
          </button>

          <div className="l4-cabs">
            <div className="l4-cab l4-cab-wte">
              <svg viewBox="0 0 70 50" aria-hidden="true">
                <rect x="4" y="4" width="62" height="42" fill="#F4EEE0" />
                <Rough paths={[...CABINET, ...CABINET_SHELVES]} />
              </svg>
              <span className="l4-cab-lbl">{wteLabel}</span>
            </div>
            {!tied && (
              <div className="l4-cab l4-cab-ghost">
                <svg viewBox="0 0 70 50" aria-hidden="true">
                  <g strokeDasharray="4 3">
                    <Rough paths={GHOST} />
                  </g>
                </svg>
                <span className="l4-cab-lbl">{headLabel}</span>
              </div>
            )}
          </div>

          <div className={`l4-tally${tied ? "" : " is-untied"}`}>
            <span className="l4-tally-scale">{scale === "tiny" ? "Tiny: " : "GPT-2 small: "}</span>
            <span className={`l4-tally-num${tied ? " is-on" : ""}`}>
              {fmtInt(sc.tied)} tied
            </span>{" "}
            <span aria-hidden="true">→</span>{" "}
            <span className={`l4-tally-num${tied ? "" : " is-on"}`}>
              {fmtInt(sc.untied)} untied
            </span>{" "}
            <span className="l4-tally-pct">{pct}</span>
          </div>

          <p className="l4-feedback l4-tie-feedback" aria-live="polite">
            {note}
          </p>
        </div>

        {/* ------------------------- Right: voting booth ------------------------- */}
        <div className="l4-booth" ref={boothRef}>
          {line && (
            <svg className="l4-pointer" aria-hidden="true">
              <path
                key={activeIdx ?? "none"}
                className="l4-pointer-path"
                d={`M${line.x1.toFixed(1)},${line.y1.toFixed(1)} C${line.x1.toFixed(1)},${(line.y1 + 26).toFixed(1)} ${line.x2.toFixed(1)},${(line.y2 - 26).toFixed(1)} ${line.x2.toFixed(1)},${line.y2.toFixed(1)}`}
                fill="none"
                stroke="#2F5D8C"
                strokeWidth={2.2}
                strokeLinecap="round"
                pathLength={1}
              />
              <circle cx={line.x1} cy={line.y1} r={3.4} fill="#2F5D8C" />
              <circle cx={line.x2} cy={line.y2} r={3.4} fill="#FBF7EE" stroke="#2F5D8C" strokeWidth={2} />
            </svg>
          )}

          <p className="l4-booth-title">the voting booth (pocket 64-wide demo)</p>

          <div className="l4-booth-top">
            <div className="l4-xcard" ref={xCardRef}>
              <div className="l4-xcard-strip">
                <TickStrip values={BOOTH_X} width={128} height={26} />
              </div>
              <span className="l4-xcard-lbl">x · final row after ln_f, 64 numbers</span>
            </div>

            <div className="l4-meter">
              <svg className="l4-gauge" viewBox="0 0 184 96" aria-hidden="true">
                <path d={GAUGE_ARC} fill="none" stroke="#6E675E" strokeWidth={1.6} strokeLinecap="round" />
                {GAUGE_TICKS.map((t) => (
                  <g key={t.v}>
                    <line x1={t.o.x} y1={t.o.y} x2={t.i.x} y2={t.i.y} stroke="#23201C" strokeWidth={t.v === 0 ? 1.6 : 2} strokeLinecap="round" />
                    <text x={t.l.x} y={t.l.y + 4} textAnchor="middle" className="l4-gauge-num">
                      {t.v}
                    </text>
                  </g>
                ))}
                <g
                  className="l4-needle"
                  style={{ transform: `rotate(${needleDeg}deg)`, transformOrigin: `${GAUGE_CX}px ${GAUGE_CY}px` }}
                >
                  <line x1={GAUGE_CX} y1={GAUGE_CY} x2={GAUGE_CX} y2={GAUGE_CY - 56} stroke="#C8462F" strokeWidth={2.6} strokeLinecap="round" />
                  <path d={`M${GAUGE_CX - 3.5},${GAUGE_CY - 56} L${GAUGE_CX},${GAUGE_CY - 63} L${GAUGE_CX + 3.5},${GAUGE_CY - 56} Z`} fill="#C8462F" />
                </g>
                <circle cx={GAUGE_CX} cy={GAUGE_CY} r={5.5} fill="#D9B45A" stroke="#23201C" strokeWidth={1.6} />
              </svg>
              <span className="l4-meter-tag">x · row = {activeVal.toFixed(2)}</span>
              <p className={`l4-moon-note${moonActive ? " is-on" : ""}`} aria-live="polite">
                {moonActive ? MOON_NOTE : "\u00A0"}
              </p>
            </div>
          </div>

          <p className="l4-body l4-tie-p2">
            Every candidate row of wte is an answer key. Dot the final row with each key — the score is that
            candidate&apos;s logit.
          </p>

          <div role="list" className="l4-cards" aria-label="Candidate rows of wte">
            {TOKENS.map((tok, i) => {
              const isPinned = pinned.includes(i);
              const isActive = activeIdx === i;
              const score = isActive || isPinned ? LOGITS[i].toFixed(2) : null;
              return (
                <div role="listitem" key={tok} className="l4-card-cell">
                  <button
                    ref={(el) => {
                      cardRefs.current[i] = el;
                    }}
                    type="button"
                    className={`l4-card${isActive ? " is-active" : ""}${isPinned ? " is-pinned" : ""}`}
                    tabIndex={tabIdx === i ? 0 : -1}
                    aria-label={`"${tok}": row of wte${score ? `, score ${score}` : ""}${isPinned ? ", pinned" : ""}`}
                    onFocus={() => {
                      setTabIdx(i);
                      setFocusIdx(i);
                    }}
                    onBlur={() => setFocusIdx((f) => (f === i ? null : f))}
                    onPointerEnter={(e) => {
                      if (e.pointerType !== "touch") setHoverIdx(i);
                    }}
                    onPointerLeave={(e) => {
                      if (e.pointerType !== "touch") setHoverIdx((h) => (h === i ? null : h));
                    }}
                    onClick={() => pinCard(i)}
                    onKeyDown={(e) => onCardKey(e, i)}
                  >
                    <span className="l4-card-token">&quot;{tok}&quot;</span>
                    <span className="l4-card-strip">
                      <TickStrip
                        values={BOOTH_ROWS[i]}
                        width={96}
                        height={20}
                        bars={mode === "narrow" ? 16 : 64}
                      />
                    </span>
                    <span className={`l4-score${score ? "" : " is-empty"}`}>{score ?? "—"}</span>
                  </button>
                </div>
              );
            })}
          </div>

          <div className="l4-slip" aria-live="polite">
            <div className="l4-slip-head">
              <span className="l4-slip-title">ranking slip</span>
              {allPinned && <span className="l4-stamp l4-rank-stamp">ranked</span>}
            </div>
            {mode === "narrow" ? (
              allPinned ? (
                <span className="l4-slip-leader">top pick: &quot; mat&quot; 3.0</span>
              ) : (
                <div className="l4-slip-slots l4-slip-slots-compact">
                  {slots.map((idx, n) => (
                    <span key={n} className="l4-slot">
                      {idx === null ? "—" : `"${TOKENS[idx]}"`}
                    </span>
                  ))}
                </div>
              )
            ) : (
              <>
                <div className="l4-slip-slots">
                  {slots.map((idx, n) => (
                    <span key={n} className={`l4-slot${allPinned && n === 0 ? " is-top" : ""}`}>
                      <span className="l4-slot-n" aria-hidden="true">
                        {n + 1}
                      </span>
                      {idx === null ? (
                        <span className="l4-slot-dash">—</span>
                      ) : (
                        <>
                          <span className="l4-slot-tok">&quot;{TOKENS[idx]}&quot;</span>
                          <span className="l4-slot-score">{LOGITS[idx].toFixed(2)}</span>
                        </>
                      )}
                    </span>
                  ))}
                </div>
                {allPinned && <span className="l4-slip-leader">top pick: &quot; mat&quot; 3.0</span>}
              </>
            )}
            {allPinned && <p className="l4-feedback l4-booth-feedback">{ALL_SIX_NOTE}</p>}
          </div>
        </div>
      </div>

      {/* ------------------------- Check: parcel tag ------------------------- */}
      <div className={`l4-tagcheck${checkOk ? " is-ok" : ""}`}>
        <span className="l4-tag-hole" aria-hidden="true" />
        <div className="l4-tag-main">
          <p className="l4-prompt-hand">Stamp the shape of logits.</p>
          <p className="l4-tag-mult">x (1, 5, 64) @ wte.T (64, 256)</p>
          <p className="l4-tag-logits">
            <span className="l4-tag-logits-k">logits:</span>
            <span className="l4-paren">(</span>
            {blanks.map((b, i) => (
              <Fragment key={i}>
                {i > 0 && <span className="l4-comma">,</span>}
                <button
                  type="button"
                  className={`l4-blank${b === null ? "" : " is-filled"}`}
                  aria-label={b === null ? `Blank ${i + 1}, empty` : `Blank ${i + 1}: ${b}. Tap to clear`}
                  onClick={() => clearBlank(i)}
                  disabled={checkOk}
                >
                  {b === null ? "__" : b}
                </button>
              </Fragment>
            ))}
            <span className="l4-paren">)</span>
          </p>
        </div>
        <div className="l4-tag-side">
          <div className="l4-chips" role="group" aria-label="Number chips">
            {CHIPS.map((c) => (
              <button key={c} type="button" className="l4-chip" aria-label={`Chip ${c}`} onClick={() => addChip(c)} disabled={checkOk}>
                {c}
              </button>
            ))}
          </div>
          <button type="button" className="l4-clear" onClick={() => setBlanks([null, null, null])} disabled={checkOk}>
            clear
          </button>
        </div>
        {checkOk && <span className="l4-stamp l4-stamped">STAMPED</span>}
        <p className={`l4-feedback l4-tag-feedback${checkOk ? " l4-good" : checkText ? " l4-nudge" : ""}`} aria-live="polite">
          {checkText}
        </p>
      </div>

      <p className="l4-bridge">Scores in hand. Next, run the whole machine from prompt to probabilities.</p>

      <p className="l4-code-note">
        Point at <code>logits = x @ wte.T</code> (same wte, transposed, no head bias) and{" "}
        <code>x = ln(x, …)</code>: ln_f runs once at the top, after every block.
      </p>
      <CodeBlock code={HEAD_CODE} label="lesson4/head.py" highlightLines={[12, 13]} output={HEAD_OUT} />
    </div>
  );
}
