import { useState, type CSSProperties } from "react";
import { GEMMA2_2B, TINY, fmt, softcap } from "../../data";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse } from "../../../lib/rough";
import {
  CAP_42,
  CHECK_RAW_42,
  PAD_KEYS_42,
  REVEAL_42,
  SOLVED_ANN_42,
  appendEntry,
  judge42,
  sanitizeEntry,
  RoughPaths,
  Tick,
  type Judgement,
  type Live,
} from "./parts";
import "./lesson.css";

const S4_2 = `import numpy as np

V, C = 256, 64
rng = np.random.default_rng(0)
emb = rng.normal(scale=0.05, size=(V, C))              # tied catalog (256, 64)
x = rng.normal(size=(1, 5, C))
logits = x @ emb.T                                    # (1, 5, 256): raw emb, not *8
capped = 30 * np.tanh(logits / 30)                    # final logit softcap
print(logits.shape, capped.shape, bool((np.abs(capped) < 30).all()))
print("45 ->", f"{float(30 * np.tanh(45.0 / 30)):.2f}")
print("tied saves tiny", V * C, "2B", 256000 * 2304)
print("2B total tied", 2614341888, "untied", 2614341888 + 256000 * 2304)`;

const OUT_42 = `(1, 5, 256) (1, 5, 256) True
45 -> 27.15
tied saves tiny 16384 2B 589824000
2B total tied 2614341888 untied 3204165888`;

const EMBT_RING = roughEllipse(23, 11, 44, 18, {
  seed: "gm4-02-embt",
  stroke: "#C8462F",
  strokeWidth: 1.8,
  roughness: 1.4,
});

const GAUGE_TICKS = [
  { a: -60, label: "−30" },
  { a: -30, label: "−15" },
  { a: 0, label: "0" },
  { a: 30, label: "15" },
  { a: 60, label: "30" },
].map((t) => {
  const rad = (t.a * Math.PI) / 180;
  return {
    label: t.label,
    x1: 120 + Math.sin(rad) * 80,
    y1: 146 - Math.cos(rad) * 80,
    x2: 120 + Math.sin(rad) * 91,
    y2: 146 - Math.cos(rad) * 91,
    lx: ((120 + Math.sin(rad) * 109) / 240) * 100,
    ly: ((146 - Math.cos(rad) * 109) / 170) * 100,
  };
});

/* Catalog slats seen through the round door: 8 striped glass columns. */
const SLATS = [0, 1, 2, 3, 4, 5, 6, 7];

export default function Ch4_2TiedHead() {
  const [model, setModel] = useState<"tiny" | "2b">("tiny");
  const [tied, setTied] = useState(true);
  const [raw, setRaw] = useState(CHECK_RAW_42);
  const [entry, setEntry] = useState("");
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState<Judgement | null>(null);
  const [scene, setScene] = useState<Live>({
    text: "Tiny Gemma, tied head: raw 45 gives capped 27.15.",
    seq: 0,
  });
  const [check, setCheck] = useState<Live>({ text: "", seq: 0 });

  const cfg = model === "tiny" ? TINY : GEMMA2_2B;
  const modelName = model === "tiny" ? "Tiny Gemma" : "Gemma 2 2B";
  const emb = fmt(cfg.emb);
  const extra = fmt(cfg.untiedExtra);
  const tiedTotal = fmt(cfg.params);
  const untiedTotal = fmt(cfg.untiedParams);
  const total = tied ? tiedTotal : untiedTotal;
  const capped = softcap(raw, CAP_42);
  const angle = (60 * capped) / CAP_42;

  const say = (text: string) => setScene((s) => ({ text, seq: s.seq + 1 }));
  const sayCheck = (text: string) => setCheck((c) => ({ text, seq: c.seq + 1 }));

  const pickModel = (m: "tiny" | "2b") => {
    const c = m === "tiny" ? TINY : GEMMA2_2B;
    setModel(m);
    say(
      `${m === "tiny" ? "Tiny Gemma" : "Gemma 2 2B"}: emb ${fmt(c.emb)} parameters. Tied total ${fmt(c.params)}; untied would be ${fmt(c.untiedParams)}.`
    );
  };

  const onTied = (v: boolean) => {
    setTied(v);
    if (v) {
      say(
        `Tied head: the exit door opens back to the same emb catalog. No separate lm_head. ${modelName} total ${tiedTotal} parameters.`
      );
    } else {
      say(
        `Untied counterfactual: a phantom lm_head adds ${extra} parameters. ${modelName} total ${untiedTotal} parameters.`
      );
    }
  };

  const onRaw = (v: number) => {
    setRaw(v);
    say(`Raw logit ${v}: capped ${softcap(v, CAP_42).toFixed(2)}.`);
  };

  const pressKey = (k: string) => {
    if (k === "del") setEntry((e) => e.slice(0, -1));
    else setEntry((e) => appendEntry(e, k));
  };

  const submit = () => {
    if (solved) {
      setFeedback({ kind: "reveal", text: REVEAL_42 });
      sayCheck(SOLVED_ANN_42);
      return;
    }
    const j = judge42(entry);
    setFeedback(j);
    if (j.kind === "reveal") {
      setSolved(true);
      sayCheck(SOLVED_ANN_42);
    } else {
      sayCheck(j.text);
    }
  };

  const showReveal = solved || feedback?.kind === "reveal";

  return (
    <div className="gm4-scene gm4-2">
      <p className="gm4-handline">The exit reuses the entry catalog.</p>

      <div className="gm4-2-grid">
        <div className="gm4-2-doorcol">
          <div className="gm4-2-chalk">
            <span className="gm4-2-chalkline">
              <span className="gm4-2-eq">
                logits = x @{" "}
                <span className="gm4-2-embt">
                  emb.T
                  <RoughPaths paths={EMBT_RING} viewBox="0 0 46 22" className="gm4-2-embt-ring" />
                </span>
              </span>
              <span className="gm4-2-mono-note">(raw emb, not ×8)</span>
            </span>
            <span className="gm4-2-chalkline gm4-2-eq">logits = 30 * tanh(logits / 30)</span>
          </div>

          <figure className="gm4-2-doorfig">
            <div className="gm4-2-stage">
              <svg className="gm4-2-doorsvg" viewBox="0 0 300 250" aria-hidden="true" focusable="false">
                <defs>
                  <clipPath id="gm4-2-window">
                    <circle cx="134" cy="120" r="80" />
                  </clipPath>
                </defs>
                <ellipse cx="140" cy="236" rx="128" ry="8" fill="rgba(35,32,28,0.09)" />
                {/* brick arch */}
                <circle cx="134" cy="120" r="94" fill="#b98c6a" stroke="#6b4f37" strokeWidth="2" />
                {Array.from({ length: 24 }, (_, i) => {
                  const rad = (i * Math.PI) / 12;
                  return (
                    <line
                      key={i}
                      x1={134 + Math.sin(rad) * 80}
                      y1={120 - Math.cos(rad) * 80}
                      x2={134 + Math.sin(rad) * 108}
                      y2={120 - Math.cos(rad) * 108}
                      stroke="#7a5a3e"
                      strokeWidth="1.1"
                    />
                  );
                })}
                <rect x="26" y="120" width="28" height="106" fill="#b98c6a" stroke="#6b4f37" strokeWidth="1.6" />
                <rect x="214" y="120" width="28" height="106" fill="#b98c6a" stroke="#6b4f37" strokeWidth="1.6" />
                {[138, 156, 174, 192, 210].map((y) => (
                  <line key={`jl${y}`} x1="26" y1={y} x2="54" y2={y} stroke="#8a6544" strokeWidth="1" />
                ))}
                {[138, 156, 174, 192, 210].map((y) => (
                  <line key={`jr${y}`} x1="214" y1={y} x2="242" y2={y} stroke="#8a6544" strokeWidth="1" />
                ))}
                {/* the round opening */}
                <circle cx="134" cy="120" r="80" fill="#2b2620" stroke="#6b4f37" strokeWidth="2.4" />

                {/* the raw emb catalog behind the door */}
                <g clipPath="url(#gm4-2-window)">
                  <circle cx="134" cy="120" r="80" fill="#d9efe9" opacity="0.4" />
                  {SLATS.map((i) => (
                    <g key={i}>
                      <rect
                        x={88 + i * 11}
                        y={62 + (i % 3) * 5}
                        width="8.4"
                        height={122 - (i % 3) * 8}
                        rx="2"
                        fill={i % 2 === 0 ? "#cfe6e2" : "#bfe3c6"}
                        stroke="#4e7f79"
                        strokeWidth="0.9"
                      />
                      <line
                        x1={90.4 + i * 11}
                        y1={70 + (i % 3) * 5}
                        x2={90.4 + i * 11}
                        y2={176 - (i % 3) * 8}
                        stroke="#ffffff"
                        strokeWidth="1.2"
                        opacity="0.75"
                      />
                    </g>
                  ))}
                  <line x1="80" y1="62" x2="188" y2="62" stroke="#5c4316" strokeWidth="2.4" />
                  <line x1="80" y1="188" x2="188" y2="188" stroke="#5c4316" strokeWidth="2.4" />
                </g>

                {/* the glass door leaf, hinged at its left edge (54,120) */}
                <g className="gm4-2-doorleaf" data-tied={tied}>
                  <circle cx="134" cy="120" r="81" fill="#d9efe9" fillOpacity="0.9" stroke="#cfa64f" strokeWidth="7.5" />
                  <circle cx="134" cy="120" r="70" fill="none" stroke="#f1dc9a" strokeWidth="1.8" strokeDasharray="8 6" />
                  <path d="M78 96 C92 68 118 54 146 56" fill="none" stroke="#ffffff" strokeWidth="3" strokeLinecap="round" opacity="0.7" />
                  <rect x="196" y="112" width="14" height="9" rx="4" fill="#b98c44" stroke="#5c4316" strokeWidth="1.4" />
                  <circle cx="209" cy="116.5" r="4.4" fill="#d8b25c" stroke="#5c4316" strokeWidth="1.4" />
                </g>
                {/* hinge blocks */}
                <rect x="46" y="96" width="12" height="16" rx="2" fill="#d8b25c" stroke="#5c4316" strokeWidth="1.5" />
                <rect x="46" y="128" width="12" height="16" rx="2" fill="#d8b25c" stroke="#5c4316" strokeWidth="1.5" />
                <circle cx="52" cy="104" r="1.7" fill="#5c4316" />
                <circle cx="52" cy="136" r="1.7" fill="#5c4316" />

                {/* threshold step + floor */}
                <rect x="20" y="224" width="264" height="10" rx="3" fill="#c79a4b" stroke="#5c4316" strokeWidth="1.6" />
                <line x1="20" y1="229" x2="284" y2="229" stroke="#8a6544" strokeWidth="1" />

                {/* pen-blue loop from threshold into the door, touching the catalog, back to the logits strip */}
                {tied && (
                  <g className="gm4-2-loop">
                    <path
                      d="M134 204 C134 182 104 176 104 142 C104 104 116 84 140 84 C166 84 172 108 172 138 C172 172 196 188 222 196"
                      fill="none"
                      stroke="#2f5d8c"
                      strokeWidth="2.6"
                      strokeLinecap="round"
                    />
                    <path d="M212 188 L225 197 L213 204" fill="none" stroke="#2f5d8c" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                  </g>
                )}
              </svg>

              <span className="gm4-2-threshold">after final_norm x (1, 5, 64)</span>
              <span className="gm4-2-logitsstrip">logits (1, 5, 256)</span>
              <span className="gm4-2-tiedtag gm4-hand">
                {tied ? "same table at both ends · tied" : "second table · untied"}
              </span>
              <span className="gm4-2-rawnote gm4-hand">raw emb · not ×8</span>
              {tied ? null : (
                <div className="gm4-2-phantom">
                  <span className="gm4-2-phantom-lbl">phantom lm_head (256, 64)</span>
                  <span className="gm4-2-slats" aria-hidden="true">
                    {SLATS.slice(0, 6).map((i) => (
                      <i key={i} />
                    ))}
                  </span>
                  <span className="gm4-2-cost" key={extra}>+ {extra}</span>
                  <svg className="gm4-2-phantom-arrow" viewBox="0 0 60 34" aria-hidden="true" focusable="false">
                    <path d="M6 4 C22 8 36 17 50 28" fill="none" stroke="#2f5d8c" strokeWidth="2.2" strokeLinecap="round" />
                    <path d="M40 27 L52 29 L47 17" fill="none" stroke="#2f5d8c" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </div>
              )}
            </div>
            <span className="gm4-2-door-margin gm4-hand">tied: one table, two jobs</span>
            <figcaption className="gm4-2-rackrow">
              <span className="gm4-2-racklbl">emb (256, 64) · raw rows</span>
              <span className="gm4-2-catalogslip" key={`${model}-${emb}`}>
                {model === "tiny" ? "Tiny" : "2B"} {emb}
              </span>
              {tied && <span className="gm4-2-lmnote gm4-hand">no separate lm_head · tied</span>}
              <span className="gm4-2-totalplate" key={total}>
                total {total}
              </span>
            </figcaption>
          </figure>
        </div>

        <div className="gm4-2-rightcol">
          <p className="gm4-2-gchalk">logits (1, 5, 256) → 30·tanh(x/30)</p>

          <div className="gm4-2-gaugewrap">
            <div className="gm4-2-gauge">
              <svg className="gm4-2-gauge-svg" viewBox="0 0 240 170" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <defs>
                  <linearGradient id="gm4-2-brass" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stopColor="#e7c878" />
                    <stop offset="0.55" stopColor="#cfa64f" />
                    <stop offset="1" stopColor="#a9823a" />
                  </linearGradient>
                </defs>
                <rect x="6" y="6" width="228" height="158" rx="14" fill="url(#gm4-2-brass)" stroke="#5c4316" strokeWidth="2.4" />
                <rect x="13" y="13" width="214" height="144" rx="10" fill="none" stroke="#f1dc9a" strokeWidth="1.2" opacity="0.7" />
                <circle cx="20" cy="20" r="2.2" fill="#5c4316" />
                <circle cx="220" cy="20" r="2.2" fill="#5c4316" />
                <circle cx="20" cy="150" r="2.2" fill="#5c4316" />
                <circle cx="220" cy="150" r="2.2" fill="#5c4316" />
                <path d="M43.8 102 A88 88 0 0 1 196.2 102" fill="none" stroke="#5c4316" strokeWidth="2" />
                {GAUGE_TICKS.map((t) => (
                  <g key={t.label}>
                    <line x1={t.x1.toFixed(2)} y1={t.y1.toFixed(2)} x2={t.x2.toFixed(2)} y2={t.y2.toFixed(2)} stroke="#3a2f24" strokeWidth="2.2" strokeLinecap="round" />
                  </g>
                ))}
                <rect x="52" y="120" width="136" height="18" rx="3" fill="#e9d391" stroke="#5c4316" strokeWidth="1.4" />
                <g
                  className="gm4-2-needle"
                  style={{ transform: `rotate(${angle.toFixed(2)}deg)` } as CSSProperties}
                >
                  <line x1="120" y1="146" x2="120" y2="64" stroke="#2b2620" strokeWidth="3.6" strokeLinecap="round" />
                  <path d="M120 58 L125 76 L115 76 Z" fill="#2b2620" />
                </g>
                <circle cx="120" cy="146" r="7" fill="#5c4316" stroke="#2b2114" strokeWidth="1.6" />
                <circle cx="120" cy="146" r="2.6" fill="#e7c878" />
              </svg>
              {GAUGE_TICKS.map((t) => (
                <span
                  key={t.label}
                  className="gm4-2-gtick"
                  style={{ left: `${t.lx.toFixed(2)}%`, top: `${t.ly.toFixed(2)}%` }}
                  aria-hidden="true"
                >
                  {t.label}
                </span>
              ))}
              <span className="gm4-2-clamp" aria-hidden="true">
                30·tanh(x/30)
              </span>
              <span className="gm4-2-chalkmark" aria-hidden="true">
                45 → 27.15
              </span>
              {solved && <Tick className="gm4-2-gaugetick" />}
            </div>
            <p className="gm4-2-readout">
              <span>
                raw {raw} → capped {capped.toFixed(2)}
              </span>
              <MarginNote tone="pencil" className="gm4-2-inside">
                stays inside ±30
              </MarginNote>
            </p>
          </div>

          <div className="gm4-2-controls">
            <div className="gm4-2-models" role="group" aria-label="Model">
              <button
                type="button"
                className="gm4-2-model"
                aria-pressed={model === "tiny"}
                onClick={() => pickModel("tiny")}
              >
                Tiny Gemma
              </button>
              <button type="button" className="gm4-2-model" aria-pressed={model === "2b"} onClick={() => pickModel("2b")}>
                Gemma 2 2B
              </button>
            </div>

            <div className="gm4-toggle gm4-2-toggle">
              <Toggle
                id="gm4-02-tied"
                label="Output head"
                checked={tied}
                onChange={onTied}
                offText="untied · phantom head"
                onText="tied · door open to emb"
              />
            </div>

            <div className="gm4-2-slider">
              <Slider
                id="gm4-02-raw"
                label="Raw logit"
                min={-90}
                max={90}
                step={1}
                value={raw}
                onChange={onRaw}
                minLabel="−90"
                maxLabel="90"
                valueText={`raw logit ${raw}`}
              />
              <div className="gm4-2-sticks" aria-hidden="true">
                <span>−90</span>
                <span>−45</span>
                <span>0</span>
                <span>45</span>
                <span>90</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <section className="gm4-2-check" aria-label="Check yourself: capped logit">
        <p className="gm4-2-prompt">The tied head gives raw logit 45. Enter its capped logit to one decimal.</p>

        <div className="gm4-2-pad">
          <input
            className="gm4-2-entry"
            type="text"
            inputMode="decimal"
            aria-label="Capped logit"
            maxLength={6}
            value={entry}
            onChange={(e) => setEntry(sanitizeEntry(e.target.value))}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                submit();
              }
            }}
            autoComplete="off"
            spellCheck={false}
          />
          <div className="gm4-2-keys">
            {PAD_KEYS_42.map((k) => (
              <button
                key={k}
                type="button"
                className="gm4-2-key"
                aria-label={k === "del" ? "Delete last digit" : undefined}
                onClick={() => pressKey(k)}
              >
                {k}
              </button>
            ))}
          </div>
          <button type="button" className="gm4-2-checkbtn" onClick={submit}>
            Check
          </button>
        </div>

        <div className="gm4-2-feedback">
          {showReveal ? (
            <p className="gm4-2-reveal">
              <strong>27.2</strong>
              {REVEAL_42.slice(4)}
            </p>
          ) : feedback?.kind === "nudge" ? (
            <p className="gm4-2-nudge gm4-hand">{feedback.text}</p>
          ) : null}
          <div className="gm4-sr" aria-live="polite" aria-atomic="true">
            <span key={check.seq}>{check.text}</span>
          </div>
        </div>
      </section>

      <div className="gm4-sr" aria-live="polite" aria-atomic="true">
        <span key={scene.seq}>{scene.text}</span>
      </div>

      <p className="gm4-prose">
        Gemma 2 has no separate output matrix. After <Py>final_norm</Py>, the row multiplies the raw <Py>emb</Py> table —
        not the ×8 lookup copy — to give one logit per catalog piece: <Py>(1, 5, 256)</Py> in Tiny Gemma.
      </p>
      <p className="gm4-prose">
        A 30·tanh cap squeezes every logit inside ±30 before softmax. At raw 45 the capped logit is 27.15. Tying saves
        16,384 numbers in Tiny and 589,824,000 in 2B.
      </p>

      <CodeBlock code={S4_2} label="tied_head.py" output={OUT_42} className="gm4-code" />
      <p className="gm4-codenote">
        <Py>logits = x @ emb.T                                    # (1, 5, 256): raw emb, not *8</Py> — the output head
        reuses the raw embedding table; there is no second matrix.{" "}
        <Py>capped = 30 * np.tanh(logits / 30)                    # final logit softcap</Py> — every logit is squeezed
        strictly inside ±30 before softmax; <Py>45 -&gt; 27.15</Py>.
      </p>
      <p className="gm4-bridge">The head is tied. Next: one 26-byte prompt takes the whole trip.</p>
    </div>
  );
}
