import { useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughLine, roughRect } from "../../../lib/rough";
import { fmt } from "../../data";
import {
  CONTEXT_SCALE_62,
  LabSlider,
  PRESETS_62,
  SCALE_CODE,
  SCALE_OUT,
  SCALES_62,
  TickStamp,
  countParams,
  sameCfg,
  type Preset62,
  type ScaleCfg,
  type ScaleKey62,
} from "./parts";
import "./lesson.css";

const MSG_HEADS = "Width ÷ Q heads isn't whole; adjust width or heads.";
const MSG_GROUPS = "KV heads must divide Q heads evenly.";
const MSG_TINY = "Tiny Llama: 125,248 numbers, 489.25 KiB in float32.";
const MSG_EXACT_8B = "8B exact: 1,050,673,152 + 6,979,584,000 + 4,096.";
const MSG_DOUBLE_VOCAB = "Double vocab: +1,050,673,152, new total 9,080,934,400.";
const MSG_DOUBLE_WIDTH = "Double width: +10,177,744,896, new total 18,208,006,144.";

const CHECK_PROMPT = "Fixed 8B shape: which change adds more parameters?";
const CHECK_NOTE = "head_dim stays 128 → 64 Q heads";
const CHECK_A_NUDGE = "Vocab stretches two tables; width stretches every layer.";
const CHECK_B_REVEAL =
  "d_model. Doubling width with head_dim fixed at 128 (64 Q heads), 8 KV heads, hidden 14,336 and 32 layers adds 10,177,744,896 → 18,208,006,144. Doubling vocab adds 1,050,673,152 → 9,080,934,400.";

const INITIAL_8B: ScaleCfg = { ...PRESETS_62[1].cfg };

const SLIDE_STRIPS = [
  ...roughRect(4, 10, 338, 15, { seed: "ll6-slide-top", stroke: "#6b5218", strokeWidth: 1.4, roughness: 1.1 }),
  ...roughRect(4, 28, 338, 15, { seed: "ll6-slide-bottom", stroke: "#6b5218", strokeWidth: 1.4, roughness: 1.1 }),
  ...roughRect(150, 5, 50, 43, { seed: "ll6-slide-cursor", stroke: "#b8872e", strokeWidth: 1.8, roughness: 1.2 }),
];

const CALIPER_PATHS = [
  ...roughLine(16, 20, 108, 14, { seed: "ll6-cal-upper", stroke: "#b8872e", strokeWidth: 3.4, roughness: 1.1 }),
  ...roughLine(16, 32, 96, 84, { seed: "ll6-cal-lower", stroke: "#b8872e", strokeWidth: 3.4, roughness: 1.1 }),
  ...roughLine(16, 20, 16, 32, { seed: "ll6-cal-hinge", stroke: "#8a651f", strokeWidth: 2.4, roughness: 0.8 }),
  ...roughLine(54, 28, 66, 56, { seed: "ll6-cal-arm", stroke: "#b8872e", strokeWidth: 2.2, roughness: 1 }),
  ...roughRect(96, 10, 10, 16, { seed: "ll6-cal-tip-a", stroke: "#8a651f", strokeWidth: 1.5, roughness: 0.8 }),
  ...roughRect(86, 78, 12, 12, { seed: "ll6-cal-tip-b", stroke: "#8a651f", strokeWidth: 1.5, roughness: 0.8 }),
];

function SheetProps() {
  const slideTicks = useMemo(() => Array.from({ length: 18 }, (_, i) => 10 + i * 19.5), []);
  return (
    <>
      <svg
        className="ll6-2-sliderule"
        viewBox="0 0 360 52"
        preserveAspectRatio="none"
        aria-hidden="true"
        focusable="false"
      >
        <rect x="154" y="9" width="42" height="35" rx="2" fill="rgba(246,214,74,0.45)" />
        {SLIDE_STRIPS.map((p, i) => (
          <path
            key={i}
            d={p.d}
            stroke={p.stroke}
            strokeWidth={p.strokeWidth}
            fill={p.fill}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}
        {slideTicks.map((x, i) => (
          <line
            key={i}
            x1={x}
            y1={i % 5 === 0 ? 12 : 16}
            x2={x}
            y2={i % 5 === 0 ? 47 : 40}
            stroke="#6e675e"
            strokeWidth={i % 5 === 0 ? 1.2 : 0.8}
          />
        ))}
        <text x="14" y="7" className="ll6-2-slideval">64</text>
        <text x="78" y="7" className="ll6-2-slideval">176</text>
        <text x="182" y="7" className="ll6-2-slideval">4,096</text>
        <text x="294" y="7" className="ll6-2-slideval">14,336</text>
      </svg>
      <svg className="ll6-2-calipers" viewBox="0 0 120 100" aria-hidden="true" focusable="false">
        {CALIPER_PATHS.map((p, i) => (
          <path
            key={i}
            d={p.d}
            stroke={p.stroke}
            strokeWidth={p.strokeWidth}
            fill={p.fill}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}
        <circle cx="16" cy="26" r="5.5" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.5" />
      </svg>
    </>
  );
}

function scaleValueText(key: ScaleKey62, cfg: ScaleCfg): string {
  if (key === "layers") return fmt(cfg.layers);
  if (key === "C") return fmt(cfg.C);
  if (key === "heads") return fmt(cfg.heads);
  if (key === "kvHeads") return fmt(cfg.kvHeads);
  if (key === "hidden") return fmt(cfg.hidden);
  return fmt(cfg.vocab);
}

const CTX_TICKS = CONTEXT_SCALE_62.midMarks.map((m) => ({
  label: fmt(m),
  pct: (m - CONTEXT_SCALE_62.min) / (CONTEXT_SCALE_62.max - CONTEXT_SCALE_62.min),
}));

export default function Ch6_2Scale() {
  const [cfg, setCfg] = useState<ScaleCfg>(INITIAL_8B);
  const [status, setStatus] = useState("");
  const [checkPick, setCheckPick] = useState<"A" | "B" | null>(null);

  const r = useMemo(() => countParams(cfg), [cfg]);
  const activePreset = PRESETS_62.find((p) => sameCfg(p.cfg, cfg)) ?? null;

  const nudge = useMemo(() => {
    if (!r.wholeHeads) return MSG_HEADS;
    if (!r.wholeGroups) return MSG_GROUPS;
    if (r.tinyArch) return MSG_TINY;
    if (r.exact8b) return MSG_EXACT_8B;
    if (r.doubleVocab8b) return MSG_DOUBLE_VOCAB;
    if (r.doubleWidth8b) return MSG_DOUBLE_WIDTH;
    return "";
  }, [r]);

  const prevInvalid = useRef<string>("");
  useEffect(() => {
    const invalidMsg = r.valid ? "" : nudge;
    if (invalidMsg && invalidMsg !== prevInvalid.current) {
      setStatus(invalidMsg);
    }
    prevInvalid.current = invalidMsg;
  }, [r.valid, nudge]);

  const updateField = (key: keyof ScaleCfg, value: number) => {
    setCfg((prev) => ({ ...prev, [key]: value }));
  };

  const applyPreset = (p: Preset62) => {
    setCfg({ ...p.cfg });
    const res = countParams(p.cfg);
    setStatus(`${p.name}: ${fmt(res.total)} parameters.`);
  };

  const pickCheck = (id: "A" | "B") => {
    setCheckPick(id);
    setStatus(id === "B" ? CHECK_B_REVEAL : CHECK_A_NUDGE);
  };

  const dash = "—";
  const scaleNumber = (value: string) => (r.valid ? value : dash);
  const layersLine = r.valid ? `${cfg.layers} × ${fmt(r.layer)}` : dash;
  const layersProduct = r.valid ? fmt(r.layersTotal) : dash;

  return (
    <div className="ll6-ch2">
      <p className="ll6-body">
        Tiny Llama is the same machine at pocket scale. Slide the seven measurements and watch the
        parameter count, the BF16 weight file and the KV cache redraw themselves.
      </p>

      <div className="ll6-2-tagbar" role="group" aria-label="Scale presets">
        {PRESETS_62.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`ll6-2-tag${activePreset?.id === p.id ? " is-active" : ""}`}
            aria-pressed={activePreset?.id === p.id}
            aria-label={p.ariaLabel}
            onClick={() => applyPreset(p)}
          >
            <span className="ll6-2-tag-full">{p.tag}</span>
            <span className="ll6-2-tag-short">{p.shortTag}</span>
          </button>
        ))}
      </div>

      <section className="ll6-2-sheet" aria-label="Drafting sheet: scale study of Llama 3">
        <SheetProps />
        <header className="ll6-2-sheethead">
          <p className="ll6-2-sheettitle">Scale study · Llama 3</p>
          <p className="ll6-2-formula">D = width ÷ Q heads · KV width = KV heads × D</p>
        </header>

        <div className="ll6-2-main">
          <div className="ll6-2-scales">
            {SCALES_62.map((s) => {
              const valueText = scaleValueText(s.key, cfg);
              return (
                <div className="ll6-2-scale" key={s.key}>
                  <LabSlider
                    id={`ll6-scale-${s.key}`}
                    label={s.label}
                    min={s.min}
                    max={s.max}
                    step={s.step}
                    value={cfg[s.key]}
                    onChange={(v) => updateField(s.key, v)}
                    valueText={valueText}
                    ariaValueText={`${s.label} ${valueText}`}
                    minLabel={s.minLabel}
                    maxLabel={s.maxLabel}
                  />
                </div>
              );
            })}
          </div>

          <aside className="ll6-2-titleblock" aria-label="Parameter ledger">
            <p className="ll6-2-tb-head">Llama 3 · scale study</p>
            <dl className="ll6-2-rows">
              <div className="ll6-2-row">
                <dt>emb</dt>
                <dd>{scaleNumber(fmt(r.emb))}</dd>
              </div>
              <div className="ll6-2-row">
                <dt>lm_head</dt>
                <dd>{scaleNumber(fmt(r.lmHead))}</dd>
              </div>
              <div className="ll6-2-row ll6-2-row-layers">
                <dt>layers</dt>
                <dd>
                  <span className="ll6-2-layers-line">{layersLine}</span>
                  <span className="ll6-2-layers-product">{layersProduct}</span>
                </dd>
              </div>
              <div className="ll6-2-row">
                <dt>g_f</dt>
                <dd>{scaleNumber(fmt(r.finalNorm))}</dd>
              </div>
              <div className="ll6-2-row ll6-2-row-total">
                <dt>total</dt>
                <dd>
                  <span className="ll6-2-total-value">{scaleNumber(fmt(r.total))}</span>
                  <span
                    className={`ll6-2-stamp${r.exact8b ? " is-on" : ""}`}
                    aria-hidden="true"
                  >
                    <span className="ll6-2-stamp-main">8B exact</span>
                    <span className="ll6-2-stamp-sub">8,030,261,248</span>
                  </span>
                </dd>
              </div>
              <div className="ll6-2-row ll6-2-row-weights">
                <dt>{r.weightRowLabel}</dt>
                <dd>{r.valid ? r.weightRowValue : dash}</dd>
              </div>
              <div className="ll6-2-row ll6-2-row-kv">
                <dt>KV cache</dt>
                <dd>
                  <span className="ll6-2-kv-value">{r.valid ? r.kvRowValue : dash}</span>
                  <span className="ll6-2-kv-sub">
                    {r.valid
                      ? r.kvSubLine.split(" · ").map((part, i) => (
                          <span key={i} className="ll6-2-kv-seg">
                            {part}
                          </span>
                        ))
                      : dash}
                  </span>
                </dd>
              </div>
            </dl>
          </aside>
        </div>

        <div className="ll6-2-contextscale">
          <LabSlider
            id="ll6-scale-ctx"
            label="context"
            min={CONTEXT_SCALE_62.min}
            max={CONTEXT_SCALE_62.max}
            step={CONTEXT_SCALE_62.step}
            value={cfg.ctx}
            onChange={(v) => updateField("ctx", v)}
            valueText={fmt(cfg.ctx)}
            ariaValueText={`context ${fmt(cfg.ctx)}`}
            minLabel={CONTEXT_SCALE_62.minLabel}
            maxLabel={CONTEXT_SCALE_62.maxLabel}
            ticks={CTX_TICKS}
          />
          <p className="ll6-2-contextnote">KV cache counted at this context.</p>
        </div>
      </section>

      <p className="ll6-2-nudge">{nudge}</p>

      <p className="ll6-body ll6-2-p2">
        No biases, no mean in RMSNorm, and emb and lm_head stay separate: both end tables are counted.
      </p>

      <section className="ll6-2-check" aria-label="Check yourself: which change adds more parameters?">
        <div className="ll6-2-checkhead">
          <p className="ll6-2-checkprompt">{CHECK_PROMPT}</p>
          <span className="ll6-2-checknote">
            <svg viewBox="0 0 54 30" className="ll6-2-checkarrow" aria-hidden="true" focusable="false">
              <path
                d="M4 6 C 18 4, 32 8, 44 22"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
              <path
                d="M36 21 44 22 41 14"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span>{CHECK_NOTE}</span>
          </span>
        </div>

        <div className="ll6-2-slips" role="group" aria-label="Change-order slips">
          <button
            type="button"
            className={`ll6-2-slip${checkPick === "A" ? " is-picked" : ""}`}
            aria-pressed={checkPick === "A"}
            onClick={() => pickCheck("A")}
          >
            <span className="ll6-2-slip-head">A · Double vocab</span>
            <span className="ll6-2-slip-line">128,256 → 256,512 rows</span>
            <span className="ll6-2-slip-line">emb and lm_head each add 128,256 × 4,096</span>
          </button>
          <button
            type="button"
            className={`ll6-2-slip${checkPick === "B" ? " is-picked is-correct" : ""}`}
            aria-pressed={checkPick === "B"}
            onClick={() => pickCheck("B")}
          >
            <span className="ll6-2-slip-head">B · Double d_model</span>
            <span className="ll6-2-slip-line">4,096 → 8,192 wide</span>
            <span className="ll6-2-slip-line">head_dim fixed at 128 → 64 Q heads</span>
            <span className="ll6-2-slip-line">8 KV heads · hidden 14,336 · 32 layers</span>
            {checkPick === "B" && <TickStamp className="ll6-2-sliptick" />}
          </button>
        </div>

        <div className="ll6-2-checkfeedback">
          {checkPick === "B" && (
            <p className="ll6-2-reveal">
              <TickStamp className="ll6-2-reveal-tick" />
              <span>{CHECK_B_REVEAL}</span>
            </p>
          )}
          {checkPick === "A" && <p className="ll6-2-miss">{CHECK_A_NUDGE}</p>}
        </div>
      </section>

      <p className="ll6-body ll6-2-bridge">
        The dials land on 8,030,261,248. Unfold the last sheet and take it with you.
      </p>

      <section className="ll6-code" aria-label="Python: Llama 3 parameter counter">
        <CodeBlock label="scale.py" code={SCALE_CODE} output={SCALE_OUT} highlightLines={[4, 5]} />
        <ul className="ll6-points">
          <li>
            <Py>layer = 2 * C * C + 2 * C * (KV * D) + 3 * C * F + 2 * C</Py> — <Py>wq</Py> and{" "}
            <Py>wo</Py> are both <Py>C×C</Py> (query heads split <Py>C</Py> into <Py>H</Py> slices of{" "}
            <Py>D</Py>, so <Py>wq</Py> is always <Py>C×C</Py>), <Py>wk</Py> and <Py>wv</Py> are each{" "}
            <Py>C × (KV·D)</Py> (8 KV heads × 128 = 1,024 columns for 8B, giving 4,194,304 each), SwiGLU
            is <Py>3 × C × F</Py>, and the two RMSNorm gains are <Py>2C</Py>; no biases and no beta. And{" "}
            <Py>return 2 * vocab * C + L * layer + C</Py> — <Py>emb</Py> and <Py>lm_head</Py> are two
            separate <Py>vocab × C</Py> tables, plus the final norm <Py>g_f</Py>. In the <Py>2x width</Py>{" "}
            call, <Py>2*C</Py> and <Py>2*H</Py> keep <Py>D = (2C)/(2H) = 128</Py> fixed (64 Q heads), while{" "}
            <Py>KV = 8</Py>, <Py>F = 14,336</Py> and <Py>L = 32</Py> stay 8B's. Tiny prints{" "}
            <Py>BF16 0.25 MB</Py> because the snippet always multiplies by 2 bytes; the UI shows Tiny's
            canon float32 489.25 KiB on the tiny preset.
          </li>
        </ul>
      </section>

      <div className="ll6-sr-only" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </div>
    </div>
  );
}
