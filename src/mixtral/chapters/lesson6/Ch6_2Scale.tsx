import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { MIXTRAL_8X7B, TINY } from "../../data";
import { MintTick, PencilRing, TallyGlyph, formatInt } from "./parts";
import "./lesson.css";

type Mode = "real" | "tiny";
type K = 1 | 2 | 3 | 4;
type SlipId = "stay" | "both" | "active";

interface Parts {
  hd: number;
  attn: number;
  shared: number;
  expert: number;
  nonExpert: number;
  expertsTotal: number;
  perExpertStack: number;
  sharedTotal: number;
  emb: number;
  head: number;
  finalNorm: number;
  total: number;
}

function partsFor(d: number, h: number, L: number, V: number, nq: number, nkv: number, E = 8): Parts {
  const hd = d / nq;
  const attn = d * d + 2 * d * nkv * hd + d * d;
  const shared = attn + d * E + 2 * d;
  const expert = 3 * d * h;
  const sharedTotal = L * shared;
  const nonExpert = 2 * V * d + d + sharedTotal;
  const expertsTotal = L * E * expert;
  const perExpertStack = L * expert;
  const total = nonExpert + expertsTotal;
  return {
    hd,
    attn,
    shared,
    expert,
    nonExpert,
    expertsTotal,
    perExpertStack,
    sharedTotal,
    emb: V * d,
    head: V * d,
    finalNorm: d,
    total,
  };
}

const TINY_PARTS = partsFor(
  TINY.dModel,
  TINY.expertHidden,
  TINY.layers,
  TINY.vocab,
  TINY.heads,
  TINY.kvHeads,
  TINY.experts
);
const REAL_PARTS = partsFor(
  MIXTRAL_8X7B.dModel,
  MIXTRAL_8X7B.expertHidden,
  MIXTRAL_8X7B.layers,
  MIXTRAL_8X7B.vocab,
  MIXTRAL_8X7B.heads,
  MIXTRAL_8X7B.kvHeads,
  MIXTRAL_8X7B.experts
);

const CHECK_PROMPT = "Raise top-k from 2 to 3. What happens to total and active parameters?";
const SUCCESS = "Right — one more expert stack wakes per layer.";
const NUDGE_BOTH =
  "Installed weights don't change when top-k changes; only more of them wake.";
const NUDGE_ACTIVE =
  "Active is what one token touches — choosing 3 experts touches one more expert per layer.";
const REVEAL =
  "Total stays 46,702,792,704; active rises by 32 × 176,160,768 = 5,637,144,576 to 18,517,069,824 (k=3).";

const MOE_PARAMS_PY = `def moe_params(d, h, L, V, E=8, k=2, nq=32, nkv=8):
    hd = d // nq
    attn = d * d + 2 * d * nkv * hd + d * d           # Q, K, V, O (no bias)
    shared = attn + d * E + 2 * d                     # attention + router + 2 norms
    expert = 3 * d * h                                # SwiGLU gate, up, down
    total = 2 * V * d + d + L * (shared + E * expert) # emb + untied head + final norm
    active = 2 * V * d + d + L * (shared + k * expert)
    return total, active

t_tot, t_act = moe_params(64, 64, 2, 256, nq=4, nkv=2)
r_tot, r_act = moe_params(4096, 14336, 32, 32000)
print("tiny:", t_tot, t_act, "| ratio", round(t_tot / t_act, 2))
print("8x7B:", r_tot, r_act, "| ratio", round(r_tot / r_act, 2))
print("k=3 active:", r_act + 32 * 3 * 4096 * 14336, "(+5.64B), total unchanged")`;

const MOE_PARAMS_OUT = `tiny: 255296 107840 | ratio 2.37
8x7B: 46702792704 12879925248 | ratio 3.63
k=3 active: 18517069824 (+5.64B), total unchanged`;

function summaryFor(mode: Mode, k: K): string {
  const p = mode === "real" ? REAL_PARTS : TINY_PARTS;
  const active = p.nonExpert + k * p.perExpertStack;
  const ratio = (p.total / active).toFixed(2) + "×";
  const name = mode === "real" ? "Mixtral 8x7B" : "Tiny Mixtral";
  const match = mode === "real" && k === 2 ? " Match: Mixtral 8x7B." : "";
  return `${name}, top-${k}: total ${formatInt(p.total)}; active ${formatInt(
    active
  )}; ratio ${ratio}.${match}`;
}

const SLIPS: ReadonlyArray<{ id: SlipId; label: string }> = [
  { id: "stay", label: "Total stays; active rises 5.64B" },
  { id: "both", label: "Both rise 5.64B" },
  { id: "active", label: "Active stays; total rises" },
];

export default function Ch6_2Scale() {
  const [mode, setMode] = useState<Mode>("real");
  const [realK, setRealK] = useState<K>(2);
  const [slipPick, setSlipPick] = useState<SlipId | null>(null);
  const [showAnswer, setShowAnswer] = useState(false);
  const [liveMsg, setLiveMsg] = useState(summaryFor("real", 2));

  const k: K = mode === "real" ? realK : 2;
  const p = mode === "real" ? REAL_PARTS : TINY_PARTS;
  const active = p.nonExpert + k * p.perExpertStack;
  const ratio = (p.total / active).toFixed(2) + "×";
  const activeShare = ((active / p.total) * 100).toFixed(1) + "%";
  const expertShare = ((p.expertsTotal / p.total) * 100).toFixed(1) + "%";

  const changeMode = (next: Mode) => {
    setMode(next);
    const nextK: K = next === "real" ? realK : 2;
    setLiveMsg(summaryFor(next, nextK));
  };
  const changeK = (next: number) => {
    if (mode !== "real") return;
    const clamped = Math.max(1, Math.min(4, next)) as K;
    setRealK(clamped);
    setLiveMsg(summaryFor("real", clamped));
  };
  const pickSlip = (id: SlipId) => {
    setSlipPick(id);
    if (id === "stay") setLiveMsg(`${SUCCESS} ${REVEAL}`);
    else if (id === "both") setLiveMsg(NUDGE_BOTH);
    else setLiveMsg(NUDGE_ACTIVE);
  };
  const revealAnswer = () => {
    setShowAnswer(true);
    setLiveMsg(REVEAL);
  };

  const layerWord = mode === "real" ? "32" : "2";
  const rows = [
    { name: "embedding table", total: p.emb, active: p.emb, sub: "" },
    { name: "untied head", total: p.head, active: p.head, sub: "" },
    { name: "final norm", total: p.finalNorm, active: p.finalNorm, sub: "" },
    {
      name: `shared layers × ${layerWord}`,
      total: p.sharedTotal,
      active: p.sharedTotal,
      sub:
        mode === "real"
          ? `${formatInt(REAL_PARTS.shared)} × ${MIXTRAL_8X7B.layers}`
          : `${formatInt(TINY_PARTS.shared)} × ${TINY.layers}`,
    },
    {
      name: `experts × ${layerWord}`,
      total: p.expertsTotal,
      active: k * p.perExpertStack,
      sub:
        mode === "real"
          ? `${MIXTRAL_8X7B.experts} × ${MIXTRAL_8X7B.layers} × ${formatInt(REAL_PARTS.expert)}`
          : `${TINY.experts} × ${TINY.layers} × ${formatInt(TINY_PARTS.expert)}`,
    },
  ];

  const isMatch = mode === "real" && k === 2;
  const bookmarkStyle = {
    "--mx6-book-x": `${(k / 8) * 100}%`,
  } as CSSProperties;
  const revealOn = slipPick === "stay" || showAnswer;

  return (
    <div className="mx6-sc">
      <p className="mx6-prose mx6-sc-prose">
        Tiny Mixtral and Mixtral 8x7B share one blueprint. The tally sheet counts every weight
        installed, then the smaller column a single token actually touches.
      </p>

      <div className="mx6-sc-grid">
        <section className="mx6-sc-sheet-wrap" aria-label="Two-column tally sheet with k bookmark">
          <div className="mx6-sc-sheet">
            <div className="mx6-sc-colhead">
              <span className="mx6-sc-colhead-spacer" />
              <div className="mx6-sc-colhead-cell">
                <span className="mx6-sc-colhead-label">TOTAL</span>
                <span className="mx6-sc-colhead-sub">every installed weight</span>
              </div>
              <div className="mx6-sc-colhead-cell">
                <span className="mx6-sc-colhead-label">ACTIVE</span>
                <span className="mx6-sc-colhead-sub">one token touches</span>
              </div>
            </div>

            <div className="mx6-sc-rows">
              {rows.map((row) => (
                <div key={row.name} className="mx6-sc-row">
                  <div className="mx6-sc-row-label">
                    <TallyGlyph className="mx6-sc-glyph" />
                    <span className="mx6-sc-row-name">{row.name}</span>
                    {row.sub && <span className="mx6-sc-row-sub">{row.sub}</span>}
                  </div>
                  <div className="mx6-sc-val mx6-sc-val-total">
                    <span className="mx6-sc-val-prefix">total </span>
                    <span className="mx6-sc-int">{formatInt(row.total)}</span>
                  </div>
                  <div className="mx6-sc-val mx6-sc-val-active">
                    <span className="mx6-sc-val-prefix">active </span>
                    <span className="mx6-sc-int">{formatInt(row.active)}</span>
                    {row.name.startsWith("experts") && (
                      <span className="mx6-sc-val-sub">
                        {k} × {formatInt(p.perExpertStack)}
                      </span>
                    )}
                  </div>
                </div>
              ))}
              <div className="mx6-sc-row mx6-sc-sumrow">
                <div className="mx6-sc-row-label">
                  <span className="mx6-sc-row-name">TOTAL / ACTIVE</span>
                </div>
                <div className="mx6-sc-val mx6-sc-val-total">
                  <span className="mx6-sc-val-prefix">total </span>
                  <span className="mx6-sc-int">{formatInt(p.total)}</span>
                </div>
                <div className="mx6-sc-val mx6-sc-val-active">
                  <span className="mx6-sc-val-prefix">active </span>
                  <span className="mx6-sc-int">{formatInt(active)}</span>
                </div>
              </div>
            </div>

            <div className="mx6-sc-band">
              <div className="mx6-sc-band-head">
                <span className="mx6-sc-band-title">8 expert stacks</span>
                <span className="mx6-sc-band-sub">
                  {mode === "real" ? `${MIXTRAL_8X7B.layers} layers each` : `${TINY.layers} layers each`}
                </span>
              </div>
              <div className="mx6-sc-band-body">
                <div className="mx6-sc-slots">
                  {Array.from({ length: 8 }, (_, i) => {
                    const awake = i < k;
                    return (
                      <div
                        key={i}
                        className={`mx6-sc-slot${awake ? " is-awake" : " is-asleep"}`}
                      >
                        <span className="mx6-sc-slot-idx">
                          <span className="mx6-sc-slot-e">E</span>
                          {i}
                        </span>
                        <span className="mx6-sc-slot-half mx6-sc-slot-tot">
                          <TallyGlyph className="mx6-sc-slot-glyph" />
                          <span className="mx6-sc-slot-status">installed</span>
                        </span>
                        <span className="mx6-sc-slot-half mx6-sc-slot-act">
                          <TallyGlyph className="mx6-sc-slot-glyph" />
                          <span className="mx6-sc-slot-status">{awake ? "awake" : "asleep"}</span>
                        </span>
                        <span className="mx6-sc-slot-stamp">
                          {mode === "real" ? "5.64B" : formatInt(TINY_PARTS.perExpertStack)}
                        </span>
                        {mode === "real" && (
                          <span className="mx6-sc-slot-sub">
                            {formatInt(REAL_PARTS.perExpertStack)}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
                <div className="mx6-sc-bookmark" style={bookmarkStyle} aria-hidden="true">
                  <span className="mx6-sc-bookmark-ribbon" />
                  <span className="mx6-sc-bookmark-label">k = {k}</span>
                </div>
              </div>
              <p className="mx6-sc-bandnote">
                k = {k} → first {k} {k === 1 ? "stack" : "stacks"} awake
              </p>
            </div>

            <div className={`mx6-sc-stamp${isMatch ? " is-on" : ""}`} aria-hidden={!isMatch}>
              match: Mixtral 8x7B
            </div>
          </div>
        </section>

        <aside className="mx6-sc-side" aria-label="Scale readouts and controls">
          <div className="mx6-sc-readouts" role="group" aria-label="Live scale readouts">
            <div className="mx6-sc-readout mx6-sc-readout-ratio">
              <span className="mx6-sc-readout-key">ratio</span>
              <span className="mx6-sc-ratio-line">
                <svg
                  className="mx6-sc-ratio-star"
                  viewBox="0 0 24 24"
                  aria-hidden="true"
                  focusable="false"
                >
                  <path
                    d="M12 2.6l2.8 5.9 6.4.8-4.7 4.4 1.2 6.3L12 17l-5.7 3 1.2-6.3L2.8 9.3l6.4-.8z"
                    fill="none"
                    stroke="#c8462f"
                    strokeWidth="1.7"
                    strokeLinejoin="round"
                  />
                </svg>
                <span className="mx6-sc-readout-val">{ratio}</span>
              </span>
            </div>
            <div className="mx6-sc-readout">
              <span className="mx6-sc-readout-key">active share</span>
              <span className="mx6-sc-readout-val">{activeShare}</span>
            </div>
            <div className="mx6-sc-readout">
              <span className="mx6-sc-readout-key">expert share</span>
              <span className="mx6-sc-readout-val">{expertShare}</span>
            </div>
          </div>
          <p className="mx6-sc-readout-expert">
            experts hold {formatInt(p.expertsTotal)} of all weights
          </p>
          <p className="mx6-sc-pencil-note">name says 8×7B; paper rounds 47B / 13B</p>

          <div className="mx6-sc-controls">
            <div className="mx6-sc-toggle">
              <Toggle
                id="mx6-scale-mode"
                label="Model"
                checked={mode === "real"}
                onChange={(on) => changeMode(on ? "real" : "tiny")}
                offText="Tiny Mixtral"
                onText="Mixtral 8x7B"
              />
            </div>
            <div className="mx6-sc-topk">
              {mode === "real" ? (
                <Slider
                  id="mx6-sc-topk"
                  label="top-k"
                  min={1}
                  max={4}
                  step={1}
                  value={realK}
                  onChange={changeK}
                  minLabel="1"
                  maxLabel="4"
                  valueText={`${realK}`}
                />
              ) : (
                <div className="mx6-sc-topk-disabled">
                  <div className="mx6-sc-topk-head">
                    <label htmlFor="mx6-sc-topk" className="font-hand text-xl">
                      top-k
                    </label>
                    <output htmlFor="mx6-sc-topk" className="font-hand text-xl tabular-nums text-pen-blue">
                      2
                    </output>
                  </div>
                  <input
                    id="mx6-sc-topk"
                    type="range"
                    min={1}
                    max={4}
                    step={1}
                    value={2}
                    disabled
                    aria-disabled="true"
                    aria-valuetext="top-2"
                    className="mx6-sc-topk-range h-8 w-full"
                    onChange={() => undefined}
                  />
                  <div className="mx6-sc-topk-ends">
                    <span>1</span>
                    <span>4</span>
                  </div>
                </div>
              )}
              <div className="mx6-sc-topk-row">
                <button
                  type="button"
                  className="mx6-step-btn mx6-sc-stepbtn"
                  aria-label="Decrease top-k"
                  disabled={mode === "tiny" || realK <= 1}
                  onClick={() => changeK(realK - 1)}
                >
                  −
                </button>
                <button
                  type="button"
                  className="mx6-step-btn mx6-sc-stepbtn"
                  aria-label="Increase top-k"
                  disabled={mode === "tiny" || realK >= 4}
                  onClick={() => changeK(realK + 1)}
                >
                  +
                </button>
                {mode === "tiny" && <span className="mx6-sc-disable-note">Tiny uses top-2</span>}
              </div>
            </div>
          </div>
        </aside>
      </div>

      <p className="mx6-prose mx6-sc-under">
        Total never moves when top-k changes: every expert stays installed. Active follows the
        bookmark — each extra expert adds its 32-layer stack.
      </p>

      <section className="mx6-sc-slips" aria-label="Check yourself">
        <p className="mx6-sc-slips-head">Tally slips · Mixtral 8x7B</p>
        <p className="mx6-sc-slips-prompt">{CHECK_PROMPT}</p>
        <div className="mx6-sc-sliprow">
          {SLIPS.map((slip) => {
            const picked = slipPick === slip.id;
            const correct = picked && slip.id === "stay";
            const miss = picked && slip.id !== "stay";
            return (
              <button
                key={slip.id}
                type="button"
                className={`mx6-sc-slip${correct ? " is-correct" : ""}${miss ? " is-miss" : ""}`}
                aria-pressed={picked}
                onClick={() => pickSlip(slip.id)}
              >
                <span>{slip.label}</span>
                {correct && <MintTick className="mx6-sc-slip-tick" />}
                {miss && <PencilRing className="mx6-sc-slip-ring" seed={`mx6-sc-slip-${slip.id}`} />}
              </button>
            );
          })}
        </div>
        <div className="mx6-sc-status">
          {slipPick === "stay" && <p className="mx6-sc-success">{SUCCESS}</p>}
          {slipPick === "both" && <p className="mx6-sc-nudge">{NUDGE_BOTH}</p>}
          {slipPick === "active" && <p className="mx6-sc-nudge">{NUDGE_ACTIVE}</p>}
          {revealOn && <p className="mx6-sc-reveal">{REVEAL}</p>}
        </div>
        <button type="button" className="mx6-linkbtn mx6-sc-linkbtn" onClick={revealAnswer}>
          Show answer
        </button>
        <p className="mx6-sr" role="status" aria-live="polite">
          {liveMsg}
        </p>
      </section>

      <div className="mx6-sc-code">
        <CodeBlock code={MOE_PARAMS_PY} label="moe_params.py" output={MOE_PARAMS_OUT} />
      </div>

      <p className="mx6-bridge">Total stays fixed, active follows k. Next: fold the whole machine onto one page.</p>
    </div>
  );
}
