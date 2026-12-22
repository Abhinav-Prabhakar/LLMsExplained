import { useState, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse } from "../../../lib/rough";
import { TINY, fmt } from "../../data";
import { Live, RoughG, TapeNote, Tick, useSay } from "./parts";
import "./lesson.css";

const PY_COUNT = `d, h, L, V, nq, nkv, hd = 64, 176, 2, 256, 4, 2, 16
qkv = d * (nq * hd) + (nq * hd)                   # Q matrix + Q bias
kv = 2 * (d * (nkv * hd) + (nkv * hd))            # K and V, each with a bias
o = d * d                                         # output projection, no bias
mlp = 3 * d * h                                   # SwiGLU gate, up, down
layer = qkv + kv + o + mlp + 2 * d                # + two RMSNorm gains
total = 2 * V * d + d + L * layer                 # emb + untied head + final norm
bias = L * (nq * hd + 2 * nkv * hd)
print("per layer:", layer, "| biases:", bias)
print("Tiny Qwen:", total, "| Tiny Llama:", total - bias, "| +", bias)`;

const OUT_COUNT = `per layer: 46336 | biases: 256
Tiny Qwen: 125504 | Tiny Llama: 125248 | + 256`;

type StockId = "emb" | "head" | "attn" | "ffn" | "norms";
type AnswerId = "output" | "qkv" | "norm";

interface StockDef {
  id: StockId;
  name: string;
  count: number;
  sub: string;
}

const ATTN_NO_BIAS_LAYER = TINY.layerAttn - TINY.biasLayer;
const ATTN_NO_BIAS = ATTN_NO_BIAS_LAYER * TINY.layers;
const SWIGLU_TOTAL = TINY.layerSwiGLU * TINY.layers;
const NORMS_TOTAL = TINY.layerNorms * TINY.layers + TINY.finalNorm;
const TINY_LLAMA = TINY.params - TINY.biasTotal;

const STOCK: StockDef[] = [
  { id: "emb", name: "embedding", count: TINY.emb, sub: `${TINY.vocab} × ${TINY.dModel}` },
  { id: "head", name: "untied head", count: TINY.lmHead, sub: `${TINY.vocab} × ${TINY.dModel}` },
  {
    id: "attn",
    name: "attention",
    count: ATTN_NO_BIAS,
    sub: `${TINY.layers} × ${fmt(ATTN_NO_BIAS_LAYER)}`,
  },
  { id: "ffn", name: "SwiGLU", count: SWIGLU_TOTAL, sub: `${TINY.layers} × ${fmt(TINY.layerSwiGLU)}` },
  {
    id: "norms",
    name: "norms",
    count: NORMS_TOTAL,
    sub: `${TINY.layers} × ${fmt(TINY.layerNorms)} + ${TINY.finalNorm}`,
  },
];

const ANSWERS: { id: AnswerId; label: string }[] = [
  { id: "output", label: "output bias" },
  { id: "qkv", label: "Q/K/V biases" },
  { id: "norm", label: "final norm" },
];

const NUDGE_PLAIN: Record<"output" | "norm", string> = {
  output: "Qwen puts biases only on Q, K and V; the untied exit head has none.",
  norm: "The final norm gain is 64 numbers, present in both Tiny Qwen and Tiny Llama.",
};

const NUDGE_NODE: Record<"output" | "norm", ReactNode> = {
  output: <>Qwen puts biases only on Q, K and V; the untied exit head has none.</>,
  norm: <>The final norm gain is 64 numbers, present in both Tiny Qwen and Tiny Llama.</>,
};

const REVEAL_PLAIN = `Q/K/V biases: ${TINY.biasQ} + ${TINY.biasK} + ${TINY.biasV} = ${TINY.biasLayer} per layer, ${TINY.biasTotal} across two layers. Tiny Llama ${fmt(TINY_LLAMA)} → Tiny Qwen ${fmt(TINY.params)}.`;

const REVEAL_NODE = (
  <>
    Q/K/V biases: 64 + 32 + 32 = 128 per layer, 256 across two layers. Tiny Llama 125,248 → Tiny Qwen
    125,504.
  </>
);

const STOCK_ART: Record<StockId, ReturnType<typeof roughEllipse>> = {
  emb: roughEllipse(32, 37, 46, 52, { seed: "qw1-13-stock-emb", stroke: "currentColor", strokeWidth: 1.8, roughness: 1.4 }),
  head: roughEllipse(32, 37, 46, 52, { seed: "qw1-13-stock-head", stroke: "currentColor", strokeWidth: 1.8, roughness: 1.4 }),
  attn: roughEllipse(32, 37, 46, 52, { seed: "qw1-13-stock-attn", stroke: "currentColor", strokeWidth: 1.8, roughness: 1.4 }),
  ffn: roughEllipse(32, 37, 46, 52, { seed: "qw1-13-stock-ffn", stroke: "currentColor", strokeWidth: 1.8, roughness: 1.4 }),
  norms: roughEllipse(32, 37, 46, 52, { seed: "qw1-13-stock-norms", stroke: "currentColor", strokeWidth: 1.8, roughness: 1.4 }),
};

const ANSWER_ART: Record<AnswerId, ReturnType<typeof roughEllipse>> = {
  output: roughEllipse(28, 28, 40, 42, { seed: "qw1-13-answer-output", stroke: "currentColor", strokeWidth: 1.7, roughness: 1.4 }),
  qkv: roughEllipse(28, 28, 40, 42, { seed: "qw1-13-answer-qkv", stroke: "currentColor", strokeWidth: 1.7, roughness: 1.4 }),
  norm: roughEllipse(28, 28, 40, 42, { seed: "qw1-13-answer-norm", stroke: "currentColor", strokeWidth: 1.7, roughness: 1.4 }),
};

export default function Ch1_3Inventory() {
  const [lit, setLit] = useState<Set<StockId>>(() => new Set());
  const [biases, setBiases] = useState(false);
  const [picked, setPicked] = useState<AnswerId | null>(null);
  const [solved, setSolved] = useState(false);
  const [msg, say] = useSay();

  const litSum = STOCK.reduce((acc, s) => acc + (lit.has(s.id) ? s.count : 0), 0);
  const total = litSum + (biases ? TINY.biasTotal : 0);

  const toggleStock = (s: StockDef) => {
    const on = !lit.has(s.id);
    setLit((prev) => {
      const next = new Set(prev);
      if (on) next.add(s.id);
      else next.delete(s.id);
      return next;
    });
    const newSum = litSum + (on ? s.count : -s.count);
    const newTotal = newSum + (biases ? TINY.biasTotal : 0);
    say(`${s.name} ${on ? `lit: +${fmt(s.count)}` : `unlit: −${fmt(s.count)}`}. Running total ${fmt(newTotal)}.`);
  };

  const toggleBiases = (v: boolean) => {
    setBiases(v);
    const newTotal = litSum + (v ? TINY.biasTotal : 0);
    say(
      v
        ? `Biases on: +${TINY.biasTotal} in red. Running total ${fmt(newTotal)}.`
        : `Biases off. Running total ${fmt(newTotal)}.`
    );
  };

  const clearTally = () => {
    setLit(new Set());
    setBiases(false);
    say("Tally cleared: 0.");
  };

  const tapAnswer = (id: AnswerId) => {
    if (solved) {
      say(`Mint tick. ${REVEAL_PLAIN}`);
      return;
    }
    setPicked(id);
    if (id === "qkv") {
      setSolved(true);
      say(`Mint tick. ${REVEAL_PLAIN}`);
    } else {
      say(NUDGE_PLAIN[id]);
    }
  };

  const feedback: ReactNode = solved ? (
    <>
      <Tick className="qw1-13-feedback-tick" />
      <span>{REVEAL_NODE}</span>
    </>
  ) : picked === "output" || picked === "norm" ? (
    <span>{NUDGE_NODE[picked]}</span>
  ) : null;

  const clean = lit.size === 0 && !biases;

  return (
    <div className="qw1-ch qw1-13">
      <p className="qw1-handline">Light each group; watch the chalk total.</p>

      <div className="qw1-13-rail">
        <span className="qw1-13-railbar" aria-hidden="true" />
        <div className="qw1-13-stock">
          <span className="qw1-13-railbar qw1-13-railbar-b" aria-hidden="true" />
          {STOCK.map((s) => {
            const on = lit.has(s.id);
            return (
              <button
                key={s.id}
                type="button"
                className={`qw1-13-lantern${on ? " qw1-is-lit" : ""}`}
                aria-pressed={on}
                aria-label={`${s.name}, ${fmt(s.count)} numbers, ${s.sub}, ${on ? "lit" : "unlit"}`}
                onClick={() => toggleStock(s)}
              >
                <span className="qw1-13-cord" aria-hidden="true" />
                <span className="qw1-13-lart" aria-hidden="true">
                  <svg viewBox="0 0 64 76" focusable="false">
                    <defs>
                      <pattern
                        id={`qw1-13-hatch-${s.id}`}
                        width="7"
                        height="7"
                        patternUnits="userSpaceOnUse"
                        patternTransform="rotate(45)"
                      >
                        <line x1="0" y1="0" x2="0" y2="7" stroke="#b8ac97" strokeWidth="1.4" />
                      </pattern>
                    </defs>
                    <ellipse cx="32" cy="37" rx="23" ry="26" fill={on ? "#f8dd8a" : "#fbf1dc"} />
                    {!on && <ellipse cx="32" cy="37" rx="23" ry="26" fill={`url(#qw1-13-hatch-${s.id})`} />}
                    <g className="qw1-13-lstrokes">
                      <RoughG paths={STOCK_ART[s.id]} />
                      <ellipse cx="32" cy="37" rx="10" ry="26" fill="none" stroke="#8a733f" strokeWidth="1.1" />
                      <line x1="32" y1="11" x2="32" y2="63" stroke="#8a733f" strokeWidth="1" />
                      <rect x="25" y="7" width="14" height="6" rx="1.6" fill="#3a2e22" />
                      <rect x="26" y="62" width="12" height="5" rx="1.6" fill="#3a2e22" />
                    </g>
                    {on && (
                      <path
                        className="qw1-13-lflame"
                        d="M32 45 C 26.5 39.5, 34 34, 29.5 27 C 39 31.5, 39.5 41, 32 45 Z"
                        fill="#e8912e"
                        stroke="#23201c"
                        strokeWidth="1.3"
                        strokeLinejoin="round"
                      />
                    )}
                  </svg>
                </span>
                <span className="qw1-13-lname">
                  {s.name}
                  {on && (
                    <span className="qw1-13-litmark">
                      <Tick className="qw1-13-littick" />
                      lit
                    </span>
                  )}
                </span>
                <span className="qw1-13-lcount">{fmt(s.count)}</span>
                <span className="qw1-13-lsub">{s.sub}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="qw1-13-counter">
        <div className="qw1-13-slate">
          <span className="qw1-13-boardhead">running total</span>
          <span className="qw1-13-boardtotal">
            {biases ? (
              <>
                <span className="qw1-13-eqleft">{fmt(litSum)}</span>{" "}
                <span className="qw1-13-redadd">+ {TINY.biasTotal}</span>{" "}
                <span className="qw1-13-eqsign">=</span>{" "}
                <span className="qw1-13-eqtotal">{fmt(total)}</span>
              </>
            ) : (
              <span className="qw1-13-eqtotal">{fmt(total)}</span>
            )}
          </span>
          {biases && (
            <span className="qw1-13-redtag">
              <svg viewBox="0 0 26 22" aria-hidden="true" focusable="false">
                <path
                  d="M3 5 C 10 7, 15 11, 20 18 M 12 16 L 21 19 L 21 9"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              biases on
            </span>
          )}
          {total === 0 && <span className="qw1-13-boardhint">tap lanterns to tally</span>}
          <span className="qw1-13-footnote">
            per layer {fmt(TINY.layer)} = attention {fmt(TINY.layerAttn)} + SwiGLU {fmt(TINY.layerSwiGLU)} +
            norms {fmt(TINY.layerNorms)}
          </span>
          <span className="qw1-13-chalktray" aria-hidden="true">
            <span className="qw1-13-chalkstub" />
            <span className="qw1-13-chalkstub qw1-13-chalkstub2" />
          </span>
        </div>

        <div className="qw1-13-side">
          <div className="qw1-13-togglewrap">
            <span className="qw1-13-togglelbl">biases</span>
            <Toggle
              id="qw1-13-biases"
              label="biases"
              checked={biases}
              onChange={toggleBiases}
              offText="off"
              onText={`+ ${TINY.biasTotal}`}
            />
            <span className="qw1-13-rednote">
              <MarginNote tone="red">
                Q/K/V only: {TINY.biasLayer} × {TINY.layers} layers
              </MarginNote>
            </span>
          </div>
          <button type="button" className="qw1-btn qw1-13-clear" onClick={clearTally} disabled={clean}>
            Clear tally
          </button>
        </div>
      </div>

      <div className="qw1-13-apron">
        <p className="qw1-13-prompt">
          Tap the lantern that is 0 on Tiny Llama but 256 on Tiny Qwen.
        </p>
        <div className="qw1-13-answers" role="group" aria-label="Answer lanterns">
          {ANSWERS.map((a) => {
            const on = picked === a.id;
            const hit = a.id === "qkv" && solved;
            return (
              <button
                key={a.id}
                type="button"
                className={`qw1-13-answer${on ? " qw1-is-lit" : ""}${hit ? " qw1-is-hit" : ""}`}
                aria-pressed={on}
                onClick={() => tapAnswer(a.id)}
              >
                <span className="qw1-13-answercord" aria-hidden="true" />
                <span className="qw1-13-answerart" aria-hidden="true">
                  <svg viewBox="0 0 56 60" focusable="false">
                    <ellipse className="qw1-13-answerfill" cx="28" cy="30" rx="19" ry="21" />
                    <g className="qw1-13-answerstrokes">
                      <RoughG paths={ANSWER_ART[a.id]} />
                      <ellipse cx="28" cy="30" rx="8" ry="21" fill="none" stroke="#8a733f" strokeWidth="1" />
                      <rect x="22" y="6" width="12" height="5" rx="1.5" fill="#3a2e22" />
                      <rect x="23" y="50" width="10" height="4" rx="1.5" fill="#3a2e22" />
                    </g>
                    {on && (
                      <path
                        className="qw1-13-lflame"
                        d="M28 36 C 23.5 31.5, 30 27, 26 21.5 C 34.5 25, 35 33, 28 36 Z"
                        fill="#e8912e"
                        stroke="#23201c"
                        strokeWidth="1.2"
                        strokeLinejoin="round"
                      />
                    )}
                  </svg>
                </span>
                <span className="qw1-13-answername">{a.label}</span>
                {on && (
                  <svg className="qw1-13-answerring" viewBox="0 0 120 84" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <ellipse cx="60" cy="42" rx="56" ry="38" fill="none" stroke="#2f5d8c" strokeWidth="1.8" strokeDasharray="5 4" vectorEffect="non-scaling-stroke" />
                  </svg>
                )}
                {hit && <Tick className="qw1-13-answertick" />}
                <span className="qw1-13-answertassel" aria-hidden="true" />
              </button>
            );
          })}
        </div>
        <p className="qw1-13-feedback">{feedback}</p>
      </div>

      <div className="qw1-13-tapeslip">
        <span className="qw1-13-tapetab" aria-hidden="true" />
        fp32 {fmt(TINY.fp32Bytes)} B = {TINY.fp32KiB} KiB
      </div>

      <Live id="qw1-13-status" msg={msg} />

      <div className="qw1-prose">
        <p className="qw1-para">
          Count every number installed. Two layers carry attention matrices, a SwiGLU and two RMSNorm gains
          each; embedding and the untied head hold 256 × 64 apiece.
        </p>
        <p className="qw1-para">
          Bias-free, the five groups total 125,248. Switch <Py>biases</Py> on and Q, K and V add 128 per layer
          — 256 more, for 125,504.
        </p>
      </div>

      <TapeNote>Per layer 46,336; fp32 502,016 B = 490.25 KiB.</TapeNote>

      <div className="qw1-code-wrap">
        <CodeBlock label="1.3_count_tiny.py" code={PY_COUNT} output={OUT_COUNT} highlightLines={[8, 9]} />
      </div>

      <p className="qw1-bridge">Next: one token id lights a row from the embedding table.</p>
    </div>
  );
}
