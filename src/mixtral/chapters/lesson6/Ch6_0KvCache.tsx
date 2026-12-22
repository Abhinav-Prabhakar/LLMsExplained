import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { MIXTRAL_8X7B } from "../../data";
import { MintTick, PencilRing, RoughPaths, cssVars, formatInt } from "./parts";
import "./lesson.css";

type Precision = "bf16" | "int8" | "int4";

const MAX_CTX = MIXTRAL_8X7B.block; // 32,768
const PRECISIONS: readonly Precision[] = ["bf16", "int8", "int4"];
const PRESET_VALUES = [0, 1024, 8192, 32768] as const;
const PRESET_LABELS: Record<number, string> = {
  0: "0",
  1024: "1k",
  8192: "8k",
  32768: "32k",
};

const CHECK_PROMPT = "Does each of Mixtral's 8 experts keep its own KV cache?";
const SUCCESS = "Right — no expert cache.";
const NUDGE =
  "Only attention reads the past; experts edit the current token's row, so they never store K or V.";
const REVEAL =
  "No — attention is shared. The cache lives in the 32 shared attention layers: 128 KiB per token in bf16, 4.0 GiB at 32k context.";

const MEMORY_PY = `params, layers, n_kv, hd, ctx = 46_702_792_704, 32, 8, 128, 32_768
w_bytes = params * 2                                      # bf16: 2 bytes per weight
kv_tok = 2 * layers * n_kv * hd * 2                       # K and V, bf16: 131,072 B
kv_bytes = kv_tok * ctx
print(f"{params / 1e9:.1f}B params")
print(f"weights bf16: {w_bytes / 1e9:.1f} GB")
print(f"KV/token: {kv_tok:,} B = {kv_tok // 1024} KiB; 32k context: {kv_bytes / 1024**3:.1f} GiB")
total = w_bytes + kv_bytes
print(f"total: {total / 1e9:.1f} GB ({total / 1024**3:.1f} GiB)")`;

const MEMORY_OUT = `46.7B params
weights bf16: 93.4 GB
KV/token: 131,072 B = 128 KiB; 32k context: 4.0 GiB
total: 97.7 GB (91.0 GiB)`;

const SPOOL_BENCH = roughRect(3, 3, 190, 310, {
  seed: "mx6-kv-spool",
  stroke: "#6e675e",
  strokeWidth: 1.5,
  roughness: 1.7,
});
const SPOOL_GRAIN = [0, 1, 2, 3, 4].flatMap((i) =>
  roughLine(10, 56 + i * 58, 188, 56 + i * 58, {
    seed: `mx6-kv-spool-grain-${i}`,
    stroke: "rgba(110, 103, 94, 0.34)",
    strokeWidth: 1,
    roughness: 1.3,
  })
);
const TAPE_OUTLINE = roughRect(2, 2, 48, 316, {
  seed: "mx6-kv-tape",
  stroke: "#6e675e",
  strokeWidth: 1.4,
  roughness: 1.5,
});
const GIB_CIRCLE = roughEllipse(50, 25, 88, 36, {
  seed: "mx6-kv-circled",
  stroke: "#2f5d8c",
  strokeWidth: 1.8,
  roughness: 1.8,
});
const BUNDLE_ARROW = roughArrow(3, 20, 35, 8, {
  seed: "mx6-kv-arrow",
  stroke: "#2f5d8c",
  strokeWidth: 2,
});

function bpeFor(precision: Precision): number {
  return precision === "bf16" ? 2 : precision === "int8" ? 1 : 0.5;
}

function kvPerTokenFor(precision: Precision): number {
  const bpe = bpeFor(precision);
  const perLayerPerToken = 2 * MIXTRAL_8X7B.kvHeads * MIXTRAL_8X7B.headDim * bpe;
  return MIXTRAL_8X7B.layers * perLayerPerToken;
}

function ctxName(ctx: number): string {
  if (ctx === 0) return "0 tokens";
  if (ctx === 1024) return "1k";
  if (ctx === 8192) return "8k";
  if (ctx === 32768) return "32k";
  return `${formatInt(ctx)} tokens`;
}

function summaryFor(precision: Precision, ctx: number): string {
  const kv = kvPerTokenFor(precision);
  const total = MIXTRAL_8X7B.params * bpeFor(precision) + kv * ctx;
  const about = precision === "bf16" ? "" : "about ";
  return `${precision}, ${ctxName(ctx)}: ${formatInt(kv)} B per token; total ${about}${(
    total / 1e9
  ).toFixed(1)} GB, ${(total / 1024 ** 3).toFixed(1)} GiB`;
}

function Spool() {
  return (
    <span className="mx6-kv-spool" aria-hidden="true">
      <svg viewBox="0 0 34 30" focusable="false">
        <rect x="5" y="2.4" width="24" height="5" rx="2" fill="#d8b98c" stroke="#23201c" strokeWidth="1.4" />
        <rect x="5" y="22.4" width="24" height="5" rx="2" fill="#d8b98c" stroke="#23201c" strokeWidth="1.4" />
        <rect x="9" y="7.4" width="16" height="15" rx="2" fill="#f7f1e5" stroke="#23201c" strokeWidth="1.3" />
        <path d="M10 11h14M10 14h14M10 17h14M10 20h14" stroke="#2f5d8c" strokeWidth="1.15" opacity="0.85" />
        <circle cx="17" cy="15" r="2.2" fill="#f6d64a" stroke="#23201c" strokeWidth="1" />
      </svg>
    </span>
  );
}

export default function Ch6_0KvCache() {
  const [ctx, setCtx] = useState<number>(MAX_CTX);
  const [precision, setPrecision] = useState<Precision>("bf16");
  const [pick, setPick] = useState<"no" | "yes" | null>(null);
  const [showAnswer, setShowAnswer] = useState(false);
  const [liveMsg, setLiveMsg] = useState(summaryFor("bf16", MAX_CTX));

  const changeCtx = (next: number) => {
    setCtx(next);
    setLiveMsg(summaryFor(precision, next));
  };
  const changePrecision = (next: Precision) => {
    setPrecision(next);
    setLiveMsg(summaryFor(next, ctx));
  };
  const pickTag = (choice: "no" | "yes") => {
    setPick(choice);
    setLiveMsg(choice === "no" ? `${SUCCESS} ${REVEAL}` : NUDGE);
  };
  const revealAnswer = () => {
    setShowAnswer(true);
    setLiveMsg(REVEAL);
  };

  const kvPerToken = kvPerTokenFor(precision);
  const kvBytes = kvPerToken * ctx;
  const weightBytes = MIXTRAL_8X7B.params * bpeFor(precision);
  const totalBytes = weightBytes + kvBytes;
  const approx = precision === "bf16" ? "" : "≈";

  const kvTokMain = `${Math.round(kvPerToken / 1024)} KiB`;
  const kvTokSub = `${formatInt(kvPerToken)} B`;
  const kvTotalMain =
    kvBytes === 0
      ? "0 B"
      : kvBytes >= 1024 ** 3
        ? `${(kvBytes / 1024 ** 3).toFixed(1)} GiB`
        : `${Math.round(kvBytes / 1024 ** 2)} MiB`;
  const kvTotalSub = kvBytes === 0 ? "0 GB" : `${(kvBytes / 1e9).toFixed(3)} GB`;
  const weightMain = `${approx}${(weightBytes / 1e9).toFixed(1)} GB`;
  const weightSub = `${(weightBytes / 1024 ** 3).toFixed(2)} GiB`;
  const totalMain = `${approx}${(totalBytes / 1e9).toFixed(1)} GB`;
  const totalSub = `${(totalBytes / 1024 ** 3).toFixed(1)} GiB`;

  const fillPct = (ctx / MAX_CTX) * 100;
  const kvAtFull = ((kvPerToken * MAX_CTX) / 1024 ** 3).toFixed(1);
  const revealOn = pick === "no" || showAnswer;
  const tapeStyle = cssVars({
    "--mx6-fill": `${fillPct}%`,
  }) as CSSProperties;

  return (
    <div className="mx6-kv">
      <p className="mx6-prose mx6-kv-prose">
        During generation, attention needs every earlier token&apos;s K and V. The cache keeps them, so
        nothing earlier is recomputed; it lives only in the shared attention layers, never in the
        experts.
      </p>

      <section className="mx6-kv-scene" aria-label="Shared K/V spool bench and measuring tape">
        <div className="mx6-kv-bench">
          <div className="mx6-kv-spool-bench">
            <div className="mx6-kv-bracket">
              <span>32 shared attention layers</span>
              <svg viewBox="0 0 200 12" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <path
                  d="M4 2 C 28 10, 172 10, 196 2"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div className="mx6-kv-spools">
              <svg
                className="mx6-kv-plank"
                viewBox="0 0 196 316"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <RoughPaths paths={[...SPOOL_BENCH, ...SPOOL_GRAIN]} />
              </svg>
              <div className="mx6-kv-spool-grid" aria-hidden="true">
                {Array.from({ length: 32 }, (_, i) => (
                  <Spool key={i} />
                ))}
              </div>
            </div>
            <div className="mx6-kv-spool-tags">
              <span className="mx6-kv-spool-tag mx6-kv-spool-tag-a">each spool 4,096 B/token</span>
              <span className="mx6-kv-spool-tag mx6-kv-spool-tag-b">4 KiB × 32 = 128 KiB</span>
            </div>
          </div>

          <div className="mx6-kv-tape-col">
            <svg
              className="mx6-kv-bundle"
              viewBox="0 0 40 28"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths paths={BUNDLE_ARROW} />
            </svg>
            <div className="mx6-kv-tape" style={tapeStyle}>
              <svg
                className="mx6-kv-tape-outline"
                viewBox="0 0 52 320"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <RoughPaths paths={TAPE_OUTLINE} />
              </svg>
              <span className="mx6-kv-tape-fill" aria-hidden="true" />
              <span className="mx6-kv-kv-tick mx6-kv-tick-0">
                <span>0</span>
              </span>
              <span className="mx6-kv-kv-tick mx6-kv-tick-8k">
                <span>8k</span>
              </span>
              <span className="mx6-kv-kv-tick mx6-kv-tick-16k">
                <span>16k</span>
              </span>
              <span className="mx6-kv-kv-tick mx6-kv-tick-24k">
                <span>24k</span>
              </span>
              <span className="mx6-kv-kv-tick mx6-kv-tick-top">
                <span className="mx6-kv-tick-full">32,768 tokens</span>
                <span className="mx6-kv-tick-mid">32,768</span>
                <span className="mx6-kv-tick-short">32k</span>
              </span>
              <span className="mx6-kv-flag">
                <span className="mx6-kv-flag-num">{formatInt(ctx)}</span>{" "}
                <span className="mx6-kv-flag-word">tokens</span>
              </span>
            </div>
            <p className="mx6-kv-tape-foot">at 32,768: {kvAtFull} GiB</p>
          </div>

          <div className="mx6-kv-readout-col">
            <div className="mx6-kv-readouts" role="group" aria-label="Live serving memory readouts">
              <div className="mx6-kv-readout">
                <div className="mx6-kv-readout-head">
                  <span className="mx6-kv-readout-key">KV / token</span>
                  <span className="mx6-kv-readout-val">{kvTokMain}</span>
                </div>
                <span className="mx6-kv-readout-sub">{kvTokSub}</span>
              </div>
              <div className="mx6-kv-readout">
                <div className="mx6-kv-readout-head">
                  <span className="mx6-kv-readout-key">Total KV</span>
                  <span className="mx6-kv-readout-val">{kvTotalMain}</span>
                </div>
                <span className="mx6-kv-readout-sub">{kvTotalSub}</span>
              </div>
              <div className="mx6-kv-readout">
                <div className="mx6-kv-readout-head">
                  <span className="mx6-kv-readout-key">Weights</span>
                  <span className="mx6-kv-readout-val">{weightMain}</span>
                </div>
                <span className="mx6-kv-readout-sub">{weightSub}</span>
              </div>
              <div className="mx6-kv-readout">
                <div className="mx6-kv-readout-head">
                  <span className="mx6-kv-readout-key">Total</span>
                  <span className="mx6-kv-readout-val">{totalMain}</span>
                </div>
                <span className="mx6-kv-readout-sub">{totalSub}</span>
              </div>
            </div>
            <p className="mx6-kv-units">same bytes, two units</p>

            <div className="mx6-kv-arith">
              <span className="mx6-kv-arith-pencil">93.4 GB + 4.3 GB = 97.7 GB</span>
              <span className="mx6-kv-arith-gib">
                <span className="mx6-kv-gib-circled">
                  <svg
                    className="mx6-kv-gib-ring"
                    viewBox="0 0 100 50"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    <RoughPaths paths={GIB_CIRCLE} />
                  </svg>
                  <span>91.0 GiB</span>
                </span>
                <span className="mx6-kv-gib-note">from bytes, never added to GB</span>
              </span>
            </div>
          </div>
        </div>

        <div className="mx6-kv-expert-strip">
          <p className="mx6-kv-expert-line">Experts: 0 extra cache — attention is shared.</p>
          <span className="mx6-kv-stamp">experts: no cache</span>
          <ul className="mx6-kv-expert-list" aria-label="Eight experts, zero extra cache each">
            {Array.from({ length: 8 }, (_, i) => (
              <li key={i} className="mx6-kv-expert-item">
                <svg viewBox="0 0 28 22" aria-hidden="true" focusable="false">
                  <path
                    d="M3 17.5h22M5 17.5v-5h18v5M8 12.5V8.5h12v4M11 8.5V5.5h6v3"
                    fill="none"
                    stroke="#6e675e"
                    strokeWidth="1.3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span>0 B</span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="mx6-kv-check" aria-label="Check yourself">
        <p className="mx6-kv-check-prompt">{CHECK_PROMPT}</p>
        <div className="mx6-kv-tags">
          <button
            type="button"
            className={`mx6-kv-tag${pick === "no" ? " is-correct" : ""}`}
            aria-pressed={pick === "no"}
            onClick={() => pickTag("no")}
          >
            <span className="mx6-kv-tag-text">No — attention is shared</span>
            {pick === "no" && <MintTick className="mx6-kv-tag-tick" />}
          </button>
          <button
            type="button"
            className={`mx6-kv-tag${pick === "yes" ? " is-miss" : ""}`}
            aria-pressed={pick === "yes"}
            onClick={() => pickTag("yes")}
          >
            <span className="mx6-kv-tag-text">Yes — 8 caches</span>
            {pick === "yes" && <PencilRing className="mx6-kv-tag-ring" seed="mx6-kv-tag-ring" />}
          </button>
        </div>
        <div className="mx6-kv-status">
          {pick === "no" && <p className="mx6-kv-success">{SUCCESS}</p>}
          {pick === "yes" && <p className="mx6-kv-nudge">{NUDGE}</p>}
          {revealOn && <p className="mx6-kv-reveal">{REVEAL}</p>}
        </div>
        <button type="button" className="mx6-linkbtn mx6-kv-linkbtn" onClick={revealAnswer}>
          Show answer
        </button>
        <p className="mx6-sr" role="status" aria-live="polite">
          {liveMsg}
        </p>
      </section>

      <section className="mx6-kv-controls" aria-label="Context and precision controls">
        <div className="mx6-kv-ctx">
          <Slider
            id="mx6-kv-ctx"
            label="Context"
            min={0}
            max={MAX_CTX}
            step={256}
            value={ctx}
            onChange={changeCtx}
            minLabel="0"
            maxLabel={formatInt(MAX_CTX)}
            valueText={`${formatInt(ctx)} tokens`}
          />
        </div>

        <div className="mx6-kv-preset-block">
          <div className="mx6-kv-presets" role="group" aria-label="Context presets">
            {PRESET_VALUES.map((v) => (
              <button
                key={v}
                type="button"
                className="mx6-kv-chip"
                aria-pressed={ctx === v}
                onClick={() => changeCtx(v)}
              >
                {PRESET_LABELS[v]}
              </button>
            ))}
          </div>
          <span className="mx6-kv-note">1k = 1,024 tokens</span>
        </div>

        <div className="mx6-kv-precision">
          <span className="mx6-kv-precis-label">Precision</span>
          <div className="mx6-kv-precis-group" role="group" aria-label="Precision">
            {PRECISIONS.map((p) => (
              <button
                key={p}
                type="button"
                className="mx6-kv-chip"
                aria-pressed={precision === p}
                onClick={() => changePrecision(p)}
              >
                {p}
              </button>
            ))}
          </div>
          <span className="mx6-kv-note">
            same precision for weights and KV · approx (ignores scales/activations)
          </span>
        </div>
      </section>

      <p className="mx6-prose mx6-kv-under">
        At bf16, each token adds 4,096 bytes per layer across 32 layers. Slide the context, or change
        precision, and watch the tape pay out.
      </p>

      <div className="mx6-kv-code">
        <CodeBlock code={MEMORY_PY} label="memory.py" output={MEMORY_OUT} />
      </div>

      <p className="mx6-bridge">
        Cache only the shared road. Next: why a batch of tokens keeps every expert bench busy.
      </p>
    </div>
  );
}
