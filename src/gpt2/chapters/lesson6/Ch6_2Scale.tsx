import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  DIALS,
  MATCH_TOTAL,
  PRESETS,
  TARGET,
  TINY_CFG,
  countParams,
  fmtApproxM,
  fmtInt,
  fmtMB,
  fmtMiB,
  sameCfg,
  type DialSpec,
  type Gpt2Config,
  type Preset,
  type PresetId,
} from "./config";
import "./lesson.css";

const GPT2_PARAMS_PY = `# gpt2_params.py — count parameters with GPT-2's biases and a tied LM head
CONFIGS = {  # name: (vocab, ctx, n_embd, n_head, n_layer)
    "Tiny GPT-2":   (256,   64,   64,  4,  2),
    "GPT-2 small":  (50257, 1024, 768, 12, 12),
    "GPT-2 medium": (50257, 1024, 1024, 16, 24),
    "GPT-2 large":  (50257, 1024, 1280, 20, 36),
    "GPT-2 XL":     (50257, 1024, 1600, 25, 48),
}

def count_params(vocab, ctx, n, n_layer):
    block = (2 * n                             # ln_1 (gamma, beta)
             + (3 * n * n + 3 * n)             # c_attn: W (n×3n) + b (3n)
             + (n * n + n)                     # attn c_proj: W + b
             + 2 * n                           # ln_2
             + (4 * n * n + 4 * n)             # c_fc: W (n×4n) + b (4n)
             + (4 * n * n + n))                # mlp c_proj: W + b
    return vocab * n + ctx * n + n_layer * block + 2 * n   # wte(tied) + wpe + ln_f

for name, (V, C, n, h, L) in CONFIGS.items():
    p = count_params(V, C, n, L)
    print(f"{name:12s} {p:>13,}  ({p/1e6:7.2f}M)  fp32 {p*4/2**20:8.1f} MiB")`;

const GPT2_PARAMS_OUT = `Tiny GPT-2         120,576  (   0.12M)  fp32      0.5 MiB
GPT-2 small    124,439,808  ( 124.44M)  fp32    474.7 MiB
GPT-2 medium   354,823,168  ( 354.82M)  fp32   1353.5 MiB
GPT-2 large    774,030,080  ( 774.03M)  fp32   2952.7 MiB
GPT-2 XL     1,557,611,200  (1557.61M)  fp32   5941.8 MiB`;

interface Shown {
  wte: number;
  wpe: number;
  block: number;
  blocksTotal: number;
  lnF: number;
  total: number;
  nLayer: number;
}

function toShown(c: Gpt2Config): Shown {
  const d = countParams(c);
  return { wte: d.wte, wpe: d.wpe, block: d.block, blocksTotal: d.blocksTotal, lnF: d.lnF, total: d.total, nLayer: c.nLayer };
}

function clampStep(spec: DialSpec, raw: number): number {
  if (!Number.isFinite(raw)) return spec.min;
  const snapped = Math.round(raw / spec.step) * spec.step;
  return Math.max(spec.min, Math.min(spec.max, snapped));
}

const CX = 50;
const CY = 46;
const DIAL_VB_H = 106;

function polar(deg: number, r: number) {
  const rad = (deg * Math.PI) / 180;
  return { x: CX + r * Math.sin(rad), y: CY - r * Math.cos(rad) };
}

function arcPath(a0: number, a1: number, r: number) {
  const p0 = polar(a0, r);
  const p1 = polar(a1, r);
  const large = Math.abs(a1 - a0) > 180 ? 1 : 0;
  return `M ${p0.x.toFixed(2)} ${p0.y.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`;
}

function Dial({
  spec,
  value,
  onChange,
}: {
  spec: DialSpec;
  value: number;
  onChange: (v: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);

  const angleFor = (v: number) => -135 + 270 * ((v - spec.min) / (spec.max - spec.min));
  const angle = angleFor(value);
  const aMax = angleFor(spec.bracketMax);

  const { mainArc, bracketArc, ticks, hatch } = useMemo(() => {
    const t: { x1: number; y1: number; x2: number; y2: number; major: boolean }[] = [];
    for (let i = 0; i <= 10; i++) {
      const a = -135 + (270 * i) / 10;
      const major = i === 0 || i === 5 || i === 10;
      const p1 = polar(a, major ? 29.5 : 31);
      const p2 = polar(a, 35.5);
      t.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, major });
    }
    const h: { x1: number; y1: number; x2: number; y2: number }[] = [];
    const end = angleFor(spec.bracketMax);
    if (end < 134.5) {
      for (let k = 0; k < 6; k++) {
        const a = end + ((135 - end) * (k + 0.5)) / 6;
        const p1 = polar(a, 35);
        const p2 = polar(a, 40.5);
        h.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y });
      }
    }
    return {
      mainArc: arcPath(-135, 135, 34),
      bracketArc: arcPath(-135, end, 40.5),
      ticks: t,
      hatch: h,
    };
  }, [spec]);

  const updateFromPointer = (e: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const vx = ((e.clientX - rect.left) / rect.width) * 100;
    const vy = ((e.clientY - rect.top) / rect.height) * DIAL_VB_H;
    const dx = vx - CX;
    const dy = vy - CY;
    let ang = (Math.atan2(dx, -dy) * 180) / Math.PI;
    if (ang < -135) ang = -135;
    if (ang > 135) ang = 135;
    const frac = (ang + 135) / 270;
    onChange(clampStep(spec, spec.min + frac * (spec.max - spec.min)));
  };

  const onKeyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    let next: number | null = null;
    const big = spec.step * 4;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") next = value + spec.step;
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = value - spec.step;
    else if (e.key === "PageUp") next = value + big;
    else if (e.key === "PageDown") next = value - big;
    else if (e.key === "Home") next = spec.min;
    else if (e.key === "End") next = spec.max;
    if (next === null) return;
    e.preventDefault();
    onChange(clampStep(spec, next));
  };

  const bracketP0 = polar(-135, 36);
  const bracketP1 = polar(-135, 44.5);
  const bracketP2 = polar(aMax, 36);
  const bracketP3 = polar(aMax, 44.5);

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 100 ${DIAL_VB_H}`}
      className="l6-dial-svg"
      role="slider"
      tabIndex={0}
      aria-label={`${spec.label} (${spec.keyName})`}
      aria-valuemin={spec.min}
      aria-valuemax={spec.max}
      aria-valuenow={value}
      aria-valuetext={`${spec.label} ${value}`}
      onPointerDown={(e) => {
        e.preventDefault();
        e.currentTarget.setPointerCapture(e.pointerId);
        svgRef.current?.focus();
        dragging.current = true;
        updateFromPointer(e);
      }}
      onPointerMove={(e) => {
        if (dragging.current) updateFromPointer(e);
      }}
      onPointerUp={(e) => {
        dragging.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      }}
      onPointerCancel={(e) => {
        dragging.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      }}
      onKeyDown={onKeyDown}
    >
      <path d={mainArc} fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
      {ticks.map((t, i) => (
        <line
          key={i}
          x1={t.x1}
          y1={t.y1}
          x2={t.x2}
          y2={t.y2}
          stroke={t.major ? "#23201c" : "#6e675e"}
          strokeWidth={t.major ? 1.8 : 1.2}
          strokeLinecap="round"
        />
      ))}
      {hatch.map((h, i) => (
        <line key={i} x1={h.x1} y1={h.y1} x2={h.x2} y2={h.y2} stroke="#6e675e" strokeWidth="1.2" opacity="0.75" strokeLinecap="round" />
      ))}
      <path d={bracketArc} fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
      <line x1={bracketP0.x} y1={bracketP0.y} x2={bracketP1.x} y2={bracketP1.y} stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
      <line x1={bracketP2.x} y1={bracketP2.y} x2={bracketP3.x} y2={bracketP3.y} stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" />
      <text x="50" y="97" textAnchor="middle" className="l6-dial-zone">
        Tiny → small
      </text>
      <g className="l6-needle" style={{ transform: `rotate(${angle}deg)` }}>
        <line x1="50" y1="46" x2="50" y2="19" stroke="#23201c" strokeWidth="2.5" strokeLinecap="round" />
        <line x1="50" y1="48" x2="50" y2="54" stroke="#23201c" strokeWidth="1.6" strokeLinecap="round" />
      </g>
      <circle cx="50" cy="46" r="4.6" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.7" />
      <circle cx="50" cy="46" r="1.5" fill="#23201c" />
    </svg>
  );
}

function LeverSwitch({ vocab }: { vocab: number }) {
  const right = vocab === 50257;
  return (
    <svg viewBox="0 0 150 58" className="l6-lever-svg" aria-hidden="true" focusable="false">
      <rect x="39" y="8" width="72" height="42" rx="6" fill="#f4eee0" stroke="#6e675e" strokeWidth="1.6" />
      <circle cx="45.5" cy="14" r="1.5" fill="#6e675e" />
      <circle cx="104.5" cy="14" r="1.5" fill="#6e675e" />
      <circle cx="45.5" cy="44" r="1.5" fill="#6e675e" />
      <circle cx="104.5" cy="44" r="1.5" fill="#6e675e" />
      <circle cx="54.4" cy="14.5" r="3.2" fill={right ? "#fbf7ee" : "#f6d64a"} stroke="#23201c" strokeWidth="1.6" />
      <circle cx="95.6" cy="14.5" r="3.2" fill={right ? "#f6d64a" : "#fbf7ee"} stroke="#23201c" strokeWidth="1.6" />
      <g className="l6-lever-blade" style={{ transform: `rotate(${right ? 35 : -35}deg)` }}>
        <line x1="75" y1="44" x2="75" y2="12" stroke="#23201c" strokeWidth="3" strokeLinecap="round" />
        <circle cx="75" cy="10" r="5" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.8" />
      </g>
      <circle cx="75" cy="44" r="3.4" fill="#6e675e" />
    </svg>
  );
}

const RECEIPTS: {
  id: "A" | "B" | "C";
  layers: string;
  heads: string;
  width: string;
  ctx: string;
  vocab: string;
  markVocab: boolean;
  total: string;
  msg: string;
}[] = [
  {
    id: "A",
    layers: "12 layers",
    heads: "12 heads",
    width: "768 wide",
    ctx: "1,024 ctx",
    vocab: "50,257 vocab",
    markVocab: false,
    total: "= 124,439,808",
    msg: "Count A: 38,597,376 + 786,432 + 12 × 7,087,872 + 1,536 = 124,439,808. A matches the card. Look at the vocab on each slip.",
  },
  {
    id: "B",
    layers: "12 layers",
    heads: "12 heads",
    width: "768 wide",
    ctx: "1,024 ctx",
    vocab: "50,000 vocab",
    markVocab: true,
    total: "= 124,242,432",
    msg: "B is off. 50,000 vocab is 257 rows short: 257 × 768 = 197,376 parameters missing → 124,242,432.",
  },
  {
    id: "C",
    layers: "12 layers",
    heads: "6 heads",
    width: "768 wide",
    ctx: "1,024 ctx",
    vocab: "50,257 vocab",
    markVocab: false,
    total: "= 124,439,808",
    msg: "Heads don't change the count: six heads of 128 use the same c_attn matrix as twelve heads of 64. C still totals 124,439,808. Check each slip's vocabulary.",
  },
];

export default function Ch6_2Scale() {
  const reducedMotion = usePrefersReducedMotion();
  const [cfg, setCfg] = useState<Gpt2Config>({ ...TINY_CFG });
  const [preset, setPreset] = useState<PresetId | null>("tiny");
  const [sweeping, setSweeping] = useState(false);
  const [shown, setShown] = useState<Shown>(() => toShown(TINY_CFG));
  const [receiptPick, setReceiptPick] = useState<"A" | "B" | "C" | null>(null);
  const [matchAnn, setMatchAnn] = useState("");

  const shownRef = useRef(shown);
  shownRef.current = shown;
  const rafRef = useRef<number | null>(null);
  const sweepTimer = useRef<number | null>(null);
  const prevMatched = useRef(false);
  const radioRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  useEffect(
    () => () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      if (sweepTimer.current !== null) window.clearTimeout(sweepTimer.current);
    },
    []
  );

  const derived = countParams(cfg);
  const ticked = {
    layers: cfg.nLayer === TARGET.nLayer,
    heads: cfg.nHead === TARGET.nHead,
    width: cfg.nEmbd === TARGET.nEmbd,
    context: cfg.ctx === TARGET.ctx,
    vocab: cfg.vocab === TARGET.vocab,
  };
  const tickedCount = [ticked.layers, ticked.heads, ticked.width, ticked.context, ticked.vocab].filter(Boolean).length;
  const matched = tickedCount === 5;

  useEffect(() => {
    if (matched && !prevMatched.current) {
      setMatchAnn(
        `Match. GPT-2 small: ${fmtInt(derived.total)} parameters, about ${fmtMiB(derived.total)} mebibytes in float32.`
      );
    } else if (!matched && prevMatched.current) {
      setMatchAnn("");
    }
    prevMatched.current = matched;
  }, [matched, derived.total]);

  const cancelTween = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  };

  const manualChange = (patch: Partial<Gpt2Config>) => {
    cancelTween();
    const next = { ...cfg, ...patch };
    if (next.vocab === cfg.vocab && next.ctx === cfg.ctx && next.nEmbd === cfg.nEmbd && next.nHead === cfg.nHead && next.nLayer === cfg.nLayer) return;
    setCfg(next);
    setPreset(null);
    setSweeping(false);
    setShown(toShown(next));
  };

  const applyPreset = (p: Preset) => {
    cancelTween();
    setCfg(p.cfg);
    setPreset(p.id);
    setSweeping(true);
    if (sweepTimer.current !== null) window.clearTimeout(sweepTimer.current);
    sweepTimer.current = window.setTimeout(() => {
      setSweeping(false);
      sweepTimer.current = null;
    }, 260);
    const target = toShown(p.cfg);
    if (reducedMotion) {
      setShown(target);
      return;
    }
    const from = shownRef.current;
    const start = performance.now();
    const dur = 260;
    const tick = (now: number) => {
      const f = Math.min(1, (now - start) / dur);
      const e = 1 - Math.pow(1 - f, 3);
      setShown({
        wte: from.wte + (target.wte - from.wte) * e,
        wpe: from.wpe + (target.wpe - from.wpe) * e,
        block: from.block + (target.block - from.block) * e,
        blocksTotal: from.blocksTotal + (target.blocksTotal - from.blocksTotal) * e,
        lnF: from.lnF + (target.lnF - from.lnF) * e,
        total: from.total + (target.total - from.total) * e,
        nLayer: target.nLayer,
      });
      if (f < 1) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
        setShown(target);
      }
    };
    rafRef.current = requestAnimationFrame(tick);
  };

  const changeParam = (spec: DialSpec, raw: number) => {
    const v = clampStep(spec, raw);
    if (v === cfg[spec.key]) return;
    manualChange({ [spec.key]: v } as Partial<Gpt2Config>);
  };

  const setVocab = (v: number) => {
    if (v === cfg.vocab) return;
    manualChange({ vocab: v });
  };

  const onRadioKey = (e: KeyboardEvent<HTMLButtonElement>, cur: string) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const other = cur === "bytes" ? "bpe" : "bytes";
      setVocab(other === "bytes" ? 256 : 50257);
      radioRefs.current[other]?.focus();
    }
  };

  // Exact nudge priority, top → bottom.
  let nudge: string | null = null;
  if (sameCfg(cfg, TINY_CFG)) {
    nudge = "Tiny GPT-2 starts here. Turn the dials, or take a preset tag.";
  } else if (!derived.wholeHeads) {
    nudge = `${cfg.nEmbd} ÷ ${cfg.nHead} isn't a whole head. Heads must split the width evenly.`;
  } else if (tickedCount === 4 && cfg.vocab === 256) {
    nudge = "Four ticks. The last one is the vocab lever: 256 bytes → 50,257 BPE.";
  } else if (tickedCount === 4 && cfg.nEmbd !== 768) {
    nudge = `${cfg.nEmbd} wide gives ${fmtInt(derived.total)}. The card wants 768 — one step up.`;
  } else if (tickedCount === 4 && cfg.ctx !== TARGET.ctx) {
    const short = MATCH_TOTAL - derived.total;
    nudge =
      short > 0
        ? `Context ${cfg.ctx} gives ${fmtInt(derived.total)} — only ${fmtInt(short)} short. The card wants 1,024.`
        : `Context ${cfg.ctx} gives ${fmtInt(derived.total)}. The card wants 1,024.`;
  } else if (matched) {
    nudge = "MATCH. 12 × 7,087,872 + 38,597,376 + 786,432 + 1,536 = 124,439,808.";
  }

  const cardItems: { key: string; label: string; ok: boolean }[] = [
    { key: "layers", label: "layers 12", ok: ticked.layers },
    { key: "heads", label: "heads 12", ok: ticked.heads },
    { key: "width", label: "width 768", ok: ticked.width },
    { key: "context", label: "context 1,024", ok: ticked.context },
    { key: "vocab", label: "vocab 50,257", ok: ticked.vocab },
  ];

  const dispCount = (spec: DialSpec, v: number) => (spec.key === "ctx" ? fmtInt(v) : String(v));
  const pickMsg = receiptPick ? RECEIPTS.find((r) => r.id === receiptPick)!.msg : "";
  const pickB = receiptPick === "B";

  return (
    <div className="l6 l6-s2">
      <p className="l6-lede">
        Tiny GPT-2 fits in your pocket: 2 layers, 64 numbers wide, 120,576 parameters. GPT-2 small is the same machine
        with every knob turned up.
      </p>

      <div className={`l6-bench-scene${matched ? " is-matched" : ""}`}>
        <div className="l6-target">
          <div className={`l6-target-card${matched ? " is-matched" : ""}`}>
            <span className="l6-masking-tape" aria-hidden="true" />
            <span className="l6-card-title">Target card · GPT-2 small</span>
            <ul className="l6-card-list">
              {cardItems.map((it, idx) => (
                <li key={it.key} className={it.ok ? "is-on" : ""}>
                  <span className="l6-checkbox" aria-hidden="true">
                    {it.ok && (
                      <svg className="l6-tickmark" viewBox="0 0 20 20" style={{ "--i": idx } as CSSProperties} focusable="false">
                        <path d="M4 11.2 L8.4 15 L16 5.4" fill="none" stroke="#275a3a" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    )}
                  </span>
                  <span>{it.label}</span>
                  <span className="sr-only">{it.ok ? " — matched" : " — not yet"}</span>
                </li>
              ))}
            </ul>
            <p className="l6-card-total">
              <span className="l6-card-total-text">
                = 124,439,808 parameters (≈ 124M) · float32: 474.7 MiB
              </span>
            </p>
            <span className="l6-dogear" aria-hidden="true" />
          </div>
          <p className="l6-bench-nudge">{nudge ?? "\u00a0"}</p>
        </div>

        <div className={`l6-readout${matched ? " is-matched" : ""}`}>
          {matched && (
            <div className="l6-stamp" aria-hidden="true">
              <svg viewBox="0 0 200 116" className="l6-stamp-rings" focusable="false">
                <ellipse cx="100" cy="58" rx="94" ry="52" fill="none" stroke="#c8462f" strokeWidth="4" />
                <ellipse cx="100" cy="58" rx="86" ry="44" fill="none" stroke="#c8462f" strokeWidth="2" />
              </svg>
              <span className="l6-stamp-big">MATCH</span>
              <span className="l6-stamp-mid">GPT-2 small</span>
              <span className="l6-stamp-small">124,439,808</span>
            </div>
          )}
          <div className="l6-readout-total" aria-live="off">
            {fmtInt(shown.total)}
          </div>
          <div className="l6-readout-params">parameters</div>
          <div className="l6-readout-mem">
            ≈ {fmtApproxM(derived.total)}M · float32 {fmtMiB(derived.total)} MiB ({fmtMB(derived.total)} MB)
          </div>
          {derived.wholeHeads ? (
            <div className="l6-readout-head">head_dim {derived.headDim} · mlp {derived.mlp}</div>
          ) : (
            <>
              <div className="l6-readout-head l6-readout-warn">
                head_dim {cfg.nEmbd} ÷ {cfg.nHead} — not a whole number
              </div>
              <div className="l6-readout-warn">Heads must split the width evenly.</div>
            </>
          )}
        </div>

        <div className="l6-tape" aria-label="Parameter receipt" title={`wte ${fmtInt(shown.wte)} · wpe ${fmtInt(shown.wpe)} · blocks ${fmtInt(shown.blocksTotal)} · ln_f ${fmtInt(shown.lnF)} · parameters ${fmtInt(shown.total)}`}>
          <span className="l6-tape-slot" aria-hidden="true" />
          <div className="l6-tape-strip">
            <span className="l6-paperclip" aria-hidden="true">
              <svg viewBox="0 0 18 40" focusable="false">
                <path d="M5 12 v20 a4 4 0 0 0 8 0 V8 a5.5 5.5 0 0 0 -11 0 v24 a7 7 0 0 0 14 0 V12" fill="none" stroke="#6e675e" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
            </span>
            <div className="l6-tape-row">
              <span className="l6-tape-label">wte (tied head)</span>
              <span className="l6-tape-val">{fmtInt(shown.wte)}</span>
            </div>
            <div className="l6-tape-row">
              <span className="l6-tape-label">wpe</span>
              <span className="l6-tape-val">{fmtInt(shown.wpe)}</span>
            </div>
            <div className="l6-tape-row l6-tape-blocks">
              <span className="l6-tape-label">blocks</span>
              <span className="l6-tape-mid">
                {Math.round(shown.nLayer)} × {fmtInt(shown.block)}
              </span>
              <span className="l6-tape-val">{fmtInt(shown.blocksTotal)}</span>
            </div>
            <div className="l6-tape-row">
              <span className="l6-tape-label">ln_f</span>
              <span className="l6-tape-val">{fmtInt(shown.lnF)}</span>
            </div>
            <div className="l6-tape-rule" aria-hidden="true" />
            <div className="l6-tape-row l6-tape-total">
              <span className="l6-tape-label">parameters</span>
              <span className="l6-tape-val">{fmtInt(shown.total)}</span>
            </div>
          </div>
        </div>

        <div className={`l6-bench${sweeping ? " is-sweeping" : ""}${matched ? " is-match" : ""}`}>
          <div className="l6-bench-plank">
            <div className="l6-dials">
              {DIALS.map((spec) => {
                const value = cfg[spec.key];
                const id = `l6-slider-${spec.key}`;
                return (
                  <div key={spec.key} className="l6-param">
                    <div className="l6-dial-col l6-wide-only">
                      <Dial spec={spec} value={value} onChange={(v) => changeParam(spec, v)} />
                      <div className="l6-dial-value">{dispCount(spec, value)}</div>
                      <div className="l6-dial-label">
                        {spec.label} <span className="l6-dial-key">({spec.keyName})</span>
                      </div>
                    </div>
                    <div className="l6-param-mobile l6-compact-only">
                      <div className="l6-param-head">
                        <label htmlFor={id} className="l6-param-label">
                          {spec.label} <span className="l6-dial-key">({spec.keyName})</span>
                        </label>
                        <output htmlFor={id} className="l6-param-val">
                          {dispCount(spec, value)}
                        </output>
                      </div>
                      <input
                        id={id}
                        type="range"
                        className="l6-range"
                        style={{ "--fill": `${((value - spec.min) / (spec.max - spec.min)) * 100}%` } as CSSProperties}
                        min={spec.min}
                        max={spec.max}
                        step={spec.step}
                        value={value}
                        aria-valuetext={`${spec.label} ${value}`}
                        onChange={(e) => changeParam(spec, Number(e.target.value))}
                      />
                    </div>
                    <div className="l6-param-steppers">
                      <button
                        type="button"
                        className="l6-step"
                        aria-label={`Decrease ${spec.label} by ${spec.step}`}
                        disabled={value <= spec.min}
                        onClick={() => changeParam(spec, value - spec.step)}
                      >
                        −
                      </button>
                      <button
                        type="button"
                        className="l6-step"
                        aria-label={`Increase ${spec.label} by ${spec.step}`}
                        disabled={value >= spec.max}
                        onClick={() => changeParam(spec, value + spec.step)}
                      >
                        +
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="l6-lever" role="radiogroup" aria-label="vocab">
              <span className="l6-lever-title">vocab</span>
              <div className="l6-lever-plate l6-wide-only">
                <LeverSwitch vocab={cfg.vocab} />
              </div>
              <div className="l6-lever-opts">
                <button
                  ref={(el) => {
                    radioRefs.current.bytes = el;
                  }}
                  id="l6-vocab-bytes"
                  type="button"
                  role="radio"
                  aria-checked={cfg.vocab === 256}
                  tabIndex={cfg.vocab === 256 ? 0 : -1}
                  className="l6-lever-btn"
                  onClick={() => setVocab(256)}
                  onKeyDown={(e) => onRadioKey(e, "bytes")}
                >
                  <span className="l6-wide-only">bytes 256</span>
                  <span className="l6-compact-only">256 bytes</span>
                </button>
                <button
                  ref={(el) => {
                    radioRefs.current.bpe = el;
                  }}
                  id="l6-vocab-bpe"
                  type="button"
                  role="radio"
                  aria-checked={cfg.vocab === 50257}
                  tabIndex={cfg.vocab === 50257 ? 0 : -1}
                  className="l6-lever-btn"
                  onClick={() => setVocab(50257)}
                  onKeyDown={(e) => onRadioKey(e, "bpe")}
                >
                  <span className="l6-wide-only">BPE 50,257</span>
                  <span className="l6-compact-only">50,257 BPE</span>
                </button>
              </div>
              <p className="l6-lever-note">wte rows: vocab × width</p>
            </div>
          </div>
          <div className="l6-bench-legs l6-wide-only" aria-hidden="true">
            <span />
            <span />
          </div>
        </div>

        <p className="l6-lede l6-bench-para">
          Layers stack blocks. Heads split the width into equal slices. Context adds one position row per token.
          Vocabulary adds one row to the dictionary at both ends.
        </p>

        <div className="l6-presets">
          <div className="l6-preset-row" role="group" aria-label="Presets">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`l6-preset${preset === p.id ? " is-active" : ""}`}
                aria-pressed={preset === p.id}
                onClick={() => applyPreset(p)}
              >
                <span className="l6-preset-long">{p.tag}</span>
                <span className="l6-preset-short">{p.tagShort}</span>
                {preset === p.id && (
                  <span className="l6-preset-flag" aria-hidden="true">
                    preset
                  </span>
                )}
              </button>
            ))}
          </div>
          <p className="l6-preset-note">Names are rounded; the receipt is exact.</p>
        </div>

        <section className="l6-receipts" aria-label="Which receipt is off?">
          <p className="l6-receipts-prompt">
            One receipt doesn't match the card. Which one is off?
            <svg className="l6-receipts-arrow" viewBox="0 0 46 24" aria-hidden="true" focusable="false">
              <path d="M4 5 C 16 4, 28 9, 38 19 M28 18 L39 20 L37 9" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </p>
          <div className="l6-receipt-row">
            {RECEIPTS.map((r) => {
              const picked = receiptPick === r.id;
              return (
                <button
                  key={r.id}
                  type="button"
                  className={`l6-receipt l6-receipt-${r.id}${picked ? " is-picked" : ""}${picked && r.id === "B" ? " is-right" : ""}`}
                  aria-pressed={picked}
                  onClick={() => setReceiptPick(r.id)}
                >
                  <span className="l6-receipt-tear" aria-hidden="true" />
                  <span className="l6-receipt-id">{r.id}</span>
                  <span className="l6-receipt-cfg">
                    {r.layers} · {r.heads} · {r.width} · {r.ctx} ·{" "}
                    {r.markVocab ? (
                      <span className="l6-receipt-vocab">
                        {r.vocab}
                        {picked && (
                          <svg className="l6-receipt-ring" viewBox="0 0 104 30" aria-hidden="true" focusable="false">
                            <ellipse cx="52" cy="15" rx="50" ry="12.5" fill="none" stroke="#c8462f" strokeWidth="1.9" />
                            <path d="M14 7 C 36 2, 70 3, 92 10" fill="none" stroke="#c8462f" strokeWidth="1.3" strokeLinecap="round" />
                          </svg>
                        )}
                      </span>
                    ) : (
                      r.vocab
                    )}
                  </span>
                  <span className="l6-receipt-total">{r.total}</span>
                  {picked && r.id === "B" && (
                    <span className="l6-receipt-tick" aria-hidden="true">
                      <svg viewBox="0 0 20 20" focusable="false">
                        <circle cx="10" cy="10" r="8.6" fill="#bfe3c6" stroke="#275a3a" strokeWidth="1.5" />
                        <path d="M5.6 10.4 8.8 13.4 14.6 6.8" fill="none" stroke="#275a3a" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <p className={`l6-receipt-feedback${pickB ? " is-good" : ""}`} aria-live="polite">
            {pickMsg}
          </p>
        </section>
      </div>

      <div className="sr-only" aria-live="polite">
        {matchAnn}
      </div>

      <div className="l6-code">
        <CodeBlock code={GPT2_PARAMS_PY} label="gpt2_params.py" output={GPT2_PARAMS_OUT} highlightLines={[11, 12, 13, 14, 15, 16, 17]} />
        <p className="l6-code-note">
          The snippet prints MiB to one decimal, so Tiny shows 0.5 MiB; the UI shows two decimals under 10 MiB: 0.46
          MiB, 482,304 bytes = 471 KiB. Both are the same 120,576 × 4 bytes.
        </p>
        <p className="l6-point">
          <code>vocab * n + ctx * n + n_layer * block + 2 * n</code> — <code>wte</code> is counted once because the LM
          head is tied (no second matrix, no output bias), and every bias plus LayerNorm's γ and β sits inside{" "}
          <code>block</code>.
        </p>
      </div>

      <p className="l6-bridge">That's the machine. Turn the page and unfold the whole thing.</p>
    </div>
  );
}
