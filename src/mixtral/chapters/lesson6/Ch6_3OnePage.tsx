import { useEffect, useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py, ShapeTag } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { CANONICAL, MIXTRAL_8X7B, ROUTER, TINY } from "../../data";
import { MintTick, RoughPaths, formatInt } from "./parts";
import "./lesson.css";

interface PinDef {
  n: number;
  title: string;
  reminder: string;
}

const PINS: PinDef[] = [
  {
    n: 1,
    title: "tokenizer",
    reminder: "Tokenizer: 32,000 SentencePiece pieces; Tiny lab uses 256 raw bytes.",
  },
  {
    n: 2,
    title: "embedding",
    reminder:
      "Embedding: x = emb[ids]; shared by every token; 16,384 tiny / 131,072,000 real weights.",
  },
  {
    n: 3,
    title: "RMSNorm",
    reminder: "RMSNorm: divide by RMS, keep direction, scale by gain; eps 1e-5.",
  },
  {
    n: 4,
    title: "RoPE",
    reminder: "RoPE: rotate Q and K by seat × 1,000,000 base; relative gaps survive.",
  },
  {
    n: 5,
    title: "GQA",
    reminder: "GQA: 32 queries share 8 KV heads (4 each); Tiny 4 share 2; causal mask.",
  },
  {
    n: 6,
    title: "router",
    reminder: "Router: score 8, keep top 2, softmax only those two; gates sum to 1.",
  },
  {
    n: 7,
    title: "experts",
    reminder: "Experts: 8 SwiGLU benches per layer; 2 chosen; blend g0·E0 + g1·E2.",
  },
  {
    n: 8,
    title: "residual",
    reminder: "Residual: add attention's edit, then the blended expert edit, to the stream.",
  },
  {
    n: 9,
    title: "stack",
    reminder:
      "Stack: 2 tiny layers make a 255,296-param model; 32 real layers make 46.7B installed and 12.9B active.",
  },
  {
    n: 10,
    title: "train",
    reminder:
      "Train: CE 0.816; dlogits = p − onehot; blame only chosen experts and gates; aux loss optional.",
  },
  {
    n: 11,
    title: "serve",
    reminder:
      "Serve: 128 KiB KV/token → 4.0 GiB at 32k; 93.4 GB bf16 weights; total 97.7 GB (91.0 GiB); batching fills queues.",
  },
];

const LABELS = [
  "Shared attention. Sparse experts: 2 of 8.",
  "Top two scores. Softmax those two.",
  "Blend two edits. Add to stream.",
  "RMSNorm keeps direction. RoPE marks seat.",
  "46.7B installed. 12.9B awake.",
  "93.4 GB + 4.3 GB = 97.7 GB.",
];

const CHECKLIST = [
  "tokenized with SentencePiece pieces",
  "explained RMSNorm and RoPE",
  "routed top 2 of 8 experts",
  "wrote moe_layer in NumPy",
  "balanced and trained Tiny Mixtral",
  "scaled to 8x7B numbers",
  "measured KV cache and memory",
];

const NEXT_STEPS =
  "train longer, compare k=1 vs k=3, try your own prompt, read Mixtral paper §5";

const ONE_PAGE_PY = `# one_page.py — Tiny Mixtral in one breath: parameters and shapes
d, L, E, k, h, V, nq, nkv, hd = 64, 2, 8, 2, 64, 256, 4, 2, 16
attn = d * d + 2 * d * nkv * hd + d * d            # Q, K, V, O: 12,288
expert = 3 * d * h                                  # SwiGLU gate, up, down: 12,288
shared = attn + d * E + 2 * d                       # attention + router + 2 norms
total = 2 * V * d + d + L * (shared + E * expert)   # emb + untied head + final norm
active = 2 * V * d + d + L * (shared + k * expert)  # two experts wake per token
print("tiny total / active / share:", total, active, f"{active / total:.1%}")
print("ids (2,5) -> x (2,5,64) -> router logits (2,5,8) -> gates (2,5,2) -> y (2,5,64)")
print("2 layers -> RMSNorm -> untied head -> logits (2,5,256) -> softmax")`;

const ONE_PAGE_OUT = `tiny total / active / share: 255296 107840 42.2%
ids (2,5) -> x (2,5,64) -> router logits (2,5,8) -> gates (2,5,2) -> y (2,5,64)
2 layers -> RMSNorm -> untied head -> logits (2,5,256) -> softmax`;

const TAPE = roughRect(2, 2, 68, 18, {
  seed: "mx6-op-tape",
  stroke: "rgba(110, 103, 94, 0.55)",
  strokeWidth: 1,
  fill: "rgba(246, 214, 74, 0.62)",
  roughness: 1.1,
});
const UNTIED_CROSS = [
  ...roughLine(2, 2, 16, 16, {
    seed: "mx6-op-untied-a",
    stroke: "#6e675e",
    strokeWidth: 1.6,
    roughness: 1.3,
  }),
  ...roughLine(16, 2, 2, 16, {
    seed: "mx6-op-untied-b",
    stroke: "#6e675e",
    strokeWidth: 1.6,
    roughness: 1.3,
  }),
];
const LADDER_RUNGS = [0, 1, 2, 3].flatMap((i) =>
  roughLine(2, 10 + i * 14, 26, 10 + i * 14, {
    seed: `mx6-op-rung-${i}`,
    stroke: "#2f5d8c",
    strokeWidth: 1.4,
    roughness: 1.2,
  })
);
const GIB_RING = roughEllipse(50, 20, 92, 32, {
  seed: "mx6-op-gib-ring",
  stroke: "#2f5d8c",
  strokeWidth: 1.6,
  roughness: 1.8,
});
const EMB_ARROW = roughArrow(2, 9, 28, 9, {
  seed: "mx6-op-emb-arrow",
  stroke: "#2f5d8c",
  strokeWidth: 1.8,
});
const STATIC_SEED = roughLine(0, 0, 1, 1, {
  seed: "mx6-op-static",
  stroke: "#6e675e",
  strokeWidth: 1,
});

const pieces = ["▁the", "▁train", "▁pulled", "▁into", "▁the"];
const tinyEmbWeights = formatInt(TINY.vocab * TINY.dModel);
const realEmbWeights = formatInt(MIXTRAL_8X7B.vocab * MIXTRAL_8X7B.dModel);
const tinyParams = formatInt(TINY.params);
const tinyActive = formatInt(TINY.activeParams);
const realParams = formatInt(MIXTRAL_8X7B.params);
const realActive = formatInt(MIXTRAL_8X7B.activeParams);
const vocabPieces = formatInt(MIXTRAL_8X7B.vocab);
const ropeTheta = formatInt(MIXTRAL_8X7B.ropeTheta);
const epsLabel = MIXTRAL_8X7B.rmsEps.toExponential(0);
const gateA = ROUTER.gates[0].toFixed(3);
const gateB = ROUTER.gates[1].toFixed(3);
const routerLogits = ROUTER.logits.join("  ");
const topA = ROUTER.top[0];
const topB = ROUTER.top[1];
const sleepCount = MIXTRAL_8X7B.experts - ROUTER.top.length;
const dlogits = [CANONICAL.probs[0] - 1, ...CANONICAL.probs.slice(1)];
const dlogitsText = dlogits.map((v) => v.toFixed(3)).join(", ");
const lossLine = `CE ${CANONICAL.loss.toFixed(3)} · ppl ${CANONICAL.perplexity.toFixed(
  2
)} · dlogits = p − onehot(${CANONICAL.target}) = [${dlogitsText}]`;
const expertsShare =
  (
    ((MIXTRAL_8X7B.layers * MIXTRAL_8X7B.experts * 3 * MIXTRAL_8X7B.dModel * MIXTRAL_8X7B.expertHidden) /
      MIXTRAL_8X7B.params) *
    100
  ).toFixed(1) + "%";
const kvKiB = MIXTRAL_8X7B.kvPerTokenBytes / 1024;
const kvGiB = MIXTRAL_8X7B.kvAtContextGib.toFixed(1);
const weightsGb = MIXTRAL_8X7B.weightsGb.toFixed(1);
const totalGb = MIXTRAL_8X7B.totalGb.toFixed(1);
const totalGib = MIXTRAL_8X7B.totalGib.toFixed(1);
const kvGb = ((MIXTRAL_8X7B.kvPerTokenBytes * MIXTRAL_8X7B.block) / 1e9).toFixed(1);
const labelF = `${weightsGb} GB + ${kvGb} GB = ${totalGb} GB`;
const maxProb = Math.max(...CANONICAL.probs);
const tinyTotalPair = `tiny ${tinyParams} total / ${tinyActive} active`;
const realTotalPair = `real ${realParams} total / ${realActive} active`;
const footerLeft = `One job · ${(MIXTRAL_8X7B.params / 1e9).toFixed(1)}B installed · ${(
  MIXTRAL_8X7B.activeParams / 1e9
).toFixed(1)}B awake`;
const footerCaps = `${MIXTRAL_8X7B.layers} layers · ${MIXTRAL_8X7B.experts} experts · top-${MIXTRAL_8X7B.topK} · ${vocabPieces} pieces`;

function ReminderText({ text }: { text: string }) {
  const needle = "x = emb[ids]";
  const at = text.indexOf(needle);
  if (at === -1) return <>{text}</>;
  return (
    <>
      {text.slice(0, at)}
      <Py>{needle}</Py>
      {text.slice(at + needle.length)}
    </>
  );
}

function ReminderNote({ n, text, inline = false }: { n: number; text: string; inline?: boolean }) {
  return (
    <div className={`mx6-op-reminder${inline ? " is-inline" : ""}`} role="status" aria-live="polite">
      <span className="mx6-op-reminder-badge" aria-hidden="true">
        Pin {n}
      </span>
      <span className="mx6-op-reminder-text">
        <ReminderText text={text} />
      </span>
    </div>
  );
}

function PinButton({
  n,
  title,
  active,
  onPick,
}: {
  n: number;
  title: string;
  active: boolean;
  onPick: (n: number) => void;
}) {
  return (
    <button
      type="button"
      className={`mx6-op-pin${active ? " is-active" : ""}`}
      aria-label={`Hotspot ${n}: ${title}`}
      aria-pressed={active}
      onClick={() => onPick(n)}
    >
      <span className="mx6-op-pin-num">{n}</span>
    </button>
  );
}

function Star() {
  return (
    <svg className="mx6-op-star" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path
        d="M12 2.7l2.7 5.8 6.3.8-4.6 4.3 1.2 6.2L12 16.7 6.4 19.8l1.2-6.2L3 9.3l6.3-.8z"
        fill="none"
        stroke="#c8462f"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function Bench({ n, gate }: { n: number; gate?: string }) {
  return (
    <div className={`mx6-op-bench${gate ? " is-lit" : " is-faded"}`}>
      <div className="mx6-op-bench-head">
        <span className="mx6-op-bench-num">{n}</span>
        {gate && <span className="mx6-op-gate-tag">{gate}</span>}
      </div>
      <div className="mx6-op-mill">
        <span className="mx6-op-hop">Wg</span>
        <span className="mx6-op-silu">SiLU</span>
        <span className="mx6-op-hop">Wu</span>
        <span className="mx6-op-trough">⊗</span>
        <span className="mx6-op-millstone">Wd</span>
      </div>
    </div>
  );
}

export default function Ch6_3OnePage() {
  const [activePin, setActivePin] = useState(1);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [narrow, setNarrow] = useState(false);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const measure = (w: number) => setNarrow(w <= 420);
    measure(el.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width ?? el.clientWidth;
      measure(w);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const active = PINS.find((p) => p.n === activePin) ?? PINS[0];
  const cls = (n: number) =>
    `mx6-op-station mx6-op-st${n}${activePin === n ? " is-active" : ""}`;
  const pick = (n: number) => setActivePin(n);
  const inlineReminder = (n: number) =>
    narrow && activePin === n ? (
      <ReminderNote n={n} text={active.reminder} inline />
    ) : null;
  const oddsWidth = (p: number): CSSProperties =>
    ({ "--mx6-w": `${(p / maxProb) * 100}%` }) as CSSProperties;

  return (
    <div className="mx6-op">
      <p className="mx6-prose mx6-op-prose">
        One sheet, the whole mixture. Follow the cord from the prompt ticket to the odds board; tap
        any numbered pin to read what that part does.
      </p>

      <div className="mx6-op-wrap" ref={wrapRef}>
        <article className="mx6-op-poster" aria-label="Fold-out Mixtral field guide">
          {[1, 2, 3, 4].map((i) => (
            <svg
              key={i}
              className={`mx6-op-tape mx6-op-tape-${i}`}
              viewBox="0 0 72 22"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths paths={TAPE} />
            </svg>
          ))}
          <span className="mx6-op-crease mx6-op-crease-v" aria-hidden="true">
            <span>fold here</span>
          </span>
          <span className="mx6-op-crease mx6-op-crease-h" aria-hidden="true">
            <span>fold here</span>
          </span>

          <header className="mx6-op-head">
            <div className="mx6-op-head-main">
              <h2 className="mx6-op-title">Mixtral, on one page</h2>
              <p className="mx6-op-sub">Every lesson, one cord.</p>
            </div>
            <span className="mx6-op-corner-stamp">Course 04 · Lesson 6</span>
            <p className="mx6-op-hint">Tap a numbered pin for the reminder.</p>
          </header>

          <div className="mx6-op-wiring">
            <div className={cls(1)} data-pin={1}>
              <div className="mx6-op-st-row">
                <PinButton n={1} title="tokenizer" active={activePin === 1} onPick={pick} />
                <div className="mx6-op-st-body">
                  <p className="mx6-op-ticket">the train pulled into the</p>
                  <div className="mx6-op-split-pieces">
                    {pieces.map((piece, i) => (
                      <span key={i} className="mx6-op-piece">
                        {piece}
                      </span>
                    ))}
                    <span className="mx6-op-bos">+ &lt;s&gt;</span>
                  </div>
                  <p className="mx6-op-caption">
                    {vocabPieces} SentencePiece pieces · Tiny lab: {TINY.vocab} bytes
                  </p>
                </div>
              </div>
              {inlineReminder(1)}
            </div>

            <div className={cls(2)} data-pin={2}>
              <div className="mx6-op-st-row">
                <PinButton n={2} title="embedding" active={activePin === 2} onPick={pick} />
                <div className="mx6-op-st-body">
                  <div className="mx6-op-emb-row">
                    <div className="mx6-op-emb-arrow">
                      <svg viewBox="0 0 32 18" aria-hidden="true" focusable="false">
                        <RoughPaths paths={EMB_ARROW} />
                      </svg>
                      <span>emb[ids]</span>
                    </div>
                    <div className="mx6-op-emb-table">
                      <span className="mx6-op-emb-label">
                        emb {formatInt(MIXTRAL_8X7B.vocab)} × {formatInt(MIXTRAL_8X7B.dModel)}
                      </span>
                      <span className="mx6-op-emb-stack" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                        <i />
                      </span>
                    </div>
                    <ShapeTag>ids (T,)</ShapeTag>
                  </div>
                  <div className="mx6-op-vectors" aria-hidden="true">
                    {[0, 1, 2, 3, 4].map((i) => (
                      <span key={i} className="mx6-op-vector" />
                    ))}
                  </div>
                  <p className="mx6-op-caption">
                    x (T, 64) tiny · (T, 4,096) real · e{" "}
                    <span className="mx6-op-inline-note">same table for every token</span>
                  </p>
                  <p className="mx6-op-micro">
                    {tinyEmbWeights} tiny / {realEmbWeights} real
                  </p>
                </div>
              </div>
              {inlineReminder(2)}
            </div>

            <div className="mx6-op-shared-road">
              <div className={cls(3)} data-pin={3}>
                <div className="mx6-op-st-row">
                  <PinButton n={3} title="RMSNorm" active={activePin === 3} onPick={pick} />
                  <div className="mx6-op-st-body">
                    <div className="mx6-op-gate-visual">
                      <span className="mx6-op-gate-name">RMSNorm</span>
                      <span className="mx6-op-gate-mark">÷√RMS</span>
                      <span className="mx6-op-gain-tag">γ</span>
                      <span className="mx6-op-eps-tag">eps {epsLabel}</span>
                    </div>
                  </div>
                </div>
                {inlineReminder(3)}
              </div>

              <div className={cls(4)} data-pin={4}>
                <div className="mx6-op-st-row">
                  <PinButton n={4} title="RoPE" active={activePin === 4} onPick={pick} />
                  <div className="mx6-op-st-body">
                    <div className="mx6-op-rope-row">
                      <svg
                        className="mx6-op-compass"
                        viewBox="0 0 64 46"
                        aria-hidden="true"
                        focusable="false"
                      >
                        <path
                          d="M6 38 A 28 28 0 0 1 58 38"
                          fill="none"
                          stroke="#23201c"
                          strokeWidth="1.7"
                          strokeLinecap="round"
                        />
                        <path
                          d="M32 38 L14 16 M32 38 L50 16"
                          stroke="#2f5d8c"
                          strokeWidth="1.8"
                          strokeLinecap="round"
                        />
                        <circle cx="32" cy="38" r="3.4" fill="#d8b98c" stroke="#23201c" strokeWidth="1.3" />
                      </svg>
                      <div>
                        <p className="mx6-op-formula">
                          RoPE · Q, K only · θ = pos × {ropeTheta}^(−2p/d)
                        </p>
                        <p className="mx6-op-micro">relative gaps survive</p>
                      </div>
                    </div>
                    <p className="mx6-op-hand mx6-op-label mx6-op-label-d">{LABELS[3]}</p>
                  </div>
                </div>
                {inlineReminder(4)}
              </div>

              <div className={cls(5)} data-pin={5}>
                <div className="mx6-op-st-row">
                  <PinButton n={5} title="GQA" active={activePin === 5} onPick={pick} />
                  <div className="mx6-op-st-body">
                    <div className="mx6-op-gqa">
                      <div className="mx6-op-gqa-prongs" aria-hidden="true">
                        {Array.from({ length: 32 }, (_, i) => (
                          <span key={i} className="mx6-op-prong" />
                        ))}
                      </div>
                      <div className="mx6-op-gqa-coils" aria-label="Eight shared KV heads">
                        {Array.from({ length: 8 }, (_, i) => (
                          <span key={i} className="mx6-op-coil">
                            KV {i}
                          </span>
                        ))}
                      </div>
                      <div className="mx6-op-gqa-note">
                        <span>32 queries → 8 KV heads · 4 each</span>
                        <span className="mx6-op-micro">tiny: 4 Q → 2 KV</span>
                      </div>
                      <div className="mx6-op-causal">
                        <svg viewBox="0 0 54 42" aria-hidden="true" focusable="false">
                          <path
                            d="M4 4 L4 38 L50 38 Z"
                            fill="rgba(246, 214, 74, 0.3)"
                            stroke="#23201c"
                            strokeWidth="1.4"
                            strokeLinejoin="round"
                          />
                          <path
                            d="M4 38 L50 4"
                            stroke="#6e675e"
                            strokeWidth="1.2"
                            strokeDasharray="3 3"
                          />
                          <path d="M30 8 L48 26 M48 8 L30 26" stroke="#c8462f" strokeWidth="1.2" />
                        </svg>
                        <span className="mx6-op-formula">
                          softmax(QKᵀ/√{MIXTRAL_8X7B.headDim}) · causal
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
                {inlineReminder(5)}
              </div>
            </div>

            <div className={cls(6)} data-pin={6}>
              <div className="mx6-op-st-row">
                <PinButton n={6} title="router" active={activePin === 6} onPick={pick} />
                <div className="mx6-op-st-body">
                  <p className="mx6-op-hand mx6-op-label mx6-op-label-a">{LABELS[0]}</p>
                  <div className="mx6-op-fork">
                    <span className="mx6-op-fork-label">router · 8 scores</span>
                    <div className="mx6-op-terminals">
                      {ROUTER.logits.map((logit, i) => {
                        const chosen = i === topA || i === topB;
                        return (
                          <div
                            key={i}
                            className={`mx6-op-terminal${chosen ? " is-chosen" : ""}`}
                          >
                            <span className="mx6-op-term-idx">{i}</span>
                            <span className="mx6-op-term-val">{String(logit)}</span>
                            {chosen ? (
                              <span className="mx6-op-term-cord" aria-hidden="true" />
                            ) : (
                              <span className="mx6-op-stub">not chosen</span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                    <p className="mx6-op-logits-line">{routerLogits}</p>
                    <div className="mx6-op-splitter-wrap">
                      <div className="mx6-op-splitter">
                        <span>{gateA}</span>
                        <span className="mx6-op-splitter-sep">|</span>
                        <span>{gateB}</span>
                      </div>
                      <span className="mx6-op-micro">gates sum to 1</span>
                      <p className="mx6-op-hand mx6-op-label mx6-op-label-b">{LABELS[1]}</p>
                    </div>
                  </div>
                </div>
              </div>
              {inlineReminder(6)}
            </div>

            <div className={cls(7)} data-pin={7}>
              <div className="mx6-op-st-row">
                <PinButton n={7} title="experts" active={activePin === 7} onPick={pick} />
                <div className="mx6-op-st-body">
                  <p className="mx6-op-caption">SwiGLU · {formatInt(MIXTRAL_8X7B.expertHidden)} hidden</p>
                  <div className="mx6-op-benches-lit">
                    <Bench n={topA} gate={gateA} />
                    <Bench n={topB} gate={gateB} />
                  </div>
                  <div className="mx6-op-sleepers-row">
                    <span className="mx6-op-sleep-tag">{sleepCount} asleep</span>
                    <div className="mx6-op-sleepers">
                      {[1, 3, 4, 5, 6, 7].map((n) => (
                        <span key={n} className="mx6-op-sleeper">
                          {n}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="mx6-op-jug-wrap">
                    <span className="mx6-op-jug">g0·E0 + g1·E2</span>
                    <p className="mx6-op-hand mx6-op-label mx6-op-label-c">{LABELS[2]}</p>
                  </div>
                </div>
              </div>
              {inlineReminder(7)}
            </div>

            <div className={cls(8)} data-pin={8}>
              <div className="mx6-op-st-row">
                <PinButton n={8} title="residual" active={activePin === 8} onPick={pick} />
                <div className="mx6-op-st-body">
                  <div className="mx6-op-residual">
                    <span className="mx6-op-plus-junction">+</span>
                    <span className="mx6-op-res-label">+ add to stream</span>
                    <span className="mx6-op-micro">attention edit + blended expert edit</span>
                  </div>
                </div>
              </div>
              {inlineReminder(8)}
            </div>

            <div className={cls(9)} data-pin={9}>
              <div className="mx6-op-st-row">
                <PinButton n={9} title="stack" active={activePin === 9} onPick={pick} />
                <div className="mx6-op-st-body">
                  <div className="mx6-op-ladder-wrap">
                    <svg
                      className="mx6-op-ladder"
                      viewBox="0 0 28 60"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      <RoughPaths paths={LADDER_RUNGS} />
                      <path d="M3 4V56M25 4V56" stroke="#2f5d8c" strokeWidth="1.7" />
                    </svg>
                    <div className="mx6-op-rungs">
                      <span>layer 1</span>
                      <span>layer 2</span>
                      <span>…</span>
                      <span>layer 32</span>
                    </div>
                    <span className="mx6-op-bracket-note">×2 tiny · ×32 real</span>
                    <p className="mx6-op-hand mx6-op-label mx6-op-label-e">{LABELS[4]}</p>
                  </div>
                </div>
              </div>
              {inlineReminder(9)}
            </div>

            <div className="mx6-op-final-head">
              <div className="mx6-op-final-row">
                <span className="mx6-op-final-chip">final RMSNorm</span>
                <span className="mx6-op-arrow" aria-hidden="true">
                  →
                </span>
                <span className="mx6-op-head-block">
                  lm_head · {formatInt(MIXTRAL_8X7B.vocab)} × {formatInt(MIXTRAL_8X7B.dModel)}
                </span>
                <ShapeTag tone="blue">logits (T, 32,000)</ShapeTag>
              </div>
              <div className="mx6-op-untied-row">
                <svg
                  className="mx6-op-untied-cross"
                  viewBox="0 0 18 18"
                  aria-hidden="true"
                  focusable="false"
                >
                  <RoughPaths paths={UNTIED_CROSS} />
                </svg>
                <span>untied — no shared rows</span>
              </div>
            </div>

            <div className="mx6-op-odds" aria-label="Next-station odds">
              <p className="mx6-op-odds-head">next-station odds · T = 1</p>
              <p className="mx6-op-odds-prompt">prompt: "{CANONICAL.prompt}"</p>
              <div className="mx6-op-odds-rows">
                {CANONICAL.tokens.map((token, i) => (
                  <div
                    key={token}
                    className={`mx6-op-odds-row${i === 0 ? " is-target" : ""}`}
                  >
                    <span className="mx6-op-odds-token">
                      {i === 0 && <Star />}
                      <span className="mx6-op-quoted">"{token}"</span>
                    </span>
                    <span className="mx6-op-odds-track" aria-hidden="true">
                      <span
                        className="mx6-op-odds-fill"
                        style={oddsWidth(CANONICAL.probs[i])}
                      />
                    </span>
                    <span className="mx6-op-odds-p">{CANONICAL.probs[i].toFixed(3)}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className={cls(10)} data-pin={10}>
              <div className="mx6-op-st-row">
                <PinButton n={10} title="train" active={activePin === 10} onPick={pick} />
                <div className="mx6-op-st-body">
                  <div className="mx6-op-train">
                    <p className="mx6-op-loss-tag">{lossLine}</p>
                    <div className="mx6-op-blame-wire" aria-hidden="true" />
                    <div className="mx6-op-branches">
                      <span>E{topA} {gateA}</span>
                      <span>E{topB} {gateB}</span>
                      <span>unchosen 0.000</span>
                    </div>
                    <p className="mx6-op-aux-note">aux loss optional — paper doesn't say</p>
                  </div>
                </div>
              </div>
              {inlineReminder(10)}
            </div>
          </div>

          <div className="mx6-op-foldrow" aria-hidden="true">
            <span>fold here</span>
          </div>

          <aside className="mx6-op-margin" aria-label="Margin notes and checklist">
            {!narrow && <ReminderNote n={active.n} text={active.reminder} />}

            <section className="mx6-op-margin-nums" aria-label="Real serving numbers">
              <p className="mx6-op-margin-head">margin · real numbers</p>
              <div className="mx6-op-st-row mx6-op-serve-row">
                <PinButton n={11} title="serve" active={activePin === 11} onPick={pick} />
                <div className="mx6-op-st-body">
                  <div className="mx6-op-mini-sketches" aria-hidden="true">
                    <span className="mx6-op-mini-spools">
                      {Array.from({ length: 8 }, (_, i) => (
                        <i key={i} />
                      ))}
                    </span>
                    <span className="mx6-op-mini-lanes">
                      {Array.from({ length: 8 }, (_, i) => (
                        <i key={i} />
                      ))}
                    </span>
                  </div>
                  <ul className="mx6-op-margin-lines">
                    <li>{kvKiB} KiB KV/token → {kvGiB} GiB at 32k</li>
                    <li>{weightsGb} GB bf16 weights</li>
                    <li>total {totalGb} GB ({totalGib} GiB)</li>
                    <li>batching fills queues</li>
                    <li>experts {expertsShare}</li>
                    <li>{tinyTotalPair}</li>
                    <li>{realTotalPair}</li>
                  </ul>
                  <div className="mx6-op-circled-wrap">
                    <span className="mx6-op-hand mx6-op-label-f">{labelF}</span>
                    <span className="mx6-op-circled">
                      <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                        <RoughPaths paths={GIB_RING} />
                      </svg>
                      <span>{totalGib} GiB</span>
                    </span>
                  </div>
                </div>
              </div>
              {inlineReminder(11)}
            </section>

            <section className="mx6-op-checklist" aria-label="You built it">
              <span className="mx6-op-built-stamp" aria-hidden="true">
                you built it
              </span>
              <h3 className="mx6-op-sec-head">You built it</h3>
              <ul>
                {CHECKLIST.map((item) => (
                  <li key={item}>
                    <MintTick className="mx6-op-tick" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </section>

            <section className="mx6-op-next" aria-label="Next steps">
              <h3 className="mx6-op-sec-head">Next steps</h3>
              <p>{NEXT_STEPS}</p>
            </section>
          </aside>

          <footer className="mx6-op-foot">
            <span>{footerLeft}</span>
            <span>Building LLM · Course 04 · Re-building Mixtral from scratch</span>
            <span className="mx6-op-foot-caps">{footerCaps}</span>
          </footer>
          <svg className="mx6-op-static-seed" viewBox="0 0 2 2" aria-hidden="true" focusable="false">
            <RoughPaths paths={STATIC_SEED} />
          </svg>
        </article>
      </div>

      <p className="mx6-bridge mx6-op-bridge">
        That's the whole switchboard. The ten-line recap below is the same machine in NumPy.
      </p>

      <div className="mx6-op-code">
        <CodeBlock code={ONE_PAGE_PY} label="one_page.py" output={ONE_PAGE_OUT} bare />
      </div>
    </div>
  );
}
