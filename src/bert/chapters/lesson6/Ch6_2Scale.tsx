import { useEffect, useMemo, useRef, useState } from "react";
import { Slider } from "../../../components/Slider";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { BERT_BASE, fmt } from "../../data";
import {
  PRESETS_62,
  RoughPaths,
  SCALES_62,
  SCALE_OUT,
  SCALE_PY,
  TINY_CFG_62,
  countParts,
  type Config62,
  type Parts62,
} from "./parts";
import "./lesson.css";

type Pick62 = "emb" | "layers" | null;

interface LedgerNums {
  emb: number;
  enc: number;
  pooler: number;
  mlm: number;
  nsp: number;
  total: number;
}

function numsOf(p: Parts62): LedgerNums {
  return { emb: p.emb, enc: p.enc, pooler: p.pooler, mlm: p.mlm, nsp: p.nsp, total: p.total };
}

const EMB_BASE = fmt(BERT_BASE.embeddings);
const ENC_BASE = fmt(BERT_BASE.layers * BERT_BASE.layer);
const LAYER_BASE = fmt(BERT_BASE.layer);

const NUDGE_62 = `Embeddings hold ${EMB_BASE} numbers — a lot, but 12 layers each hold ${LAYER_BASE}: 12 × ${LAYER_BASE} = ${ENC_BASE}.`;
const CORRECT_62 = `Yes — 12 × ${LAYER_BASE} = ${ENC_BASE}, more than three times the ${EMB_BASE} embeddings.`;
const REVEAL_62 = `Encoder layers dominate: ${ENC_BASE} vs ${EMB_BASE} embeddings at BERT-base. Heads split the width; they don't change the count.`;

const TINY_TOTAL_LINE = `total = emb + L·layer + pooler + mlm + nsp`;

export default function Ch6_2Scale() {
  const [cfg, setCfg] = useState<Config62>(TINY_CFG_62);
  const [anim, setAnim] = useState<LedgerNums | null>(null);
  const [pick, setPick] = useState<Pick62>(null);
  const reduced = usePrefersReducedMotion();
  const rafRef = useRef<number | null>(null);

  const parts = countParts(cfg);
  const nums = numsOf(parts);
  const shown = anim ?? nums;
  const shownRef = useRef<LedgerNums>(shown);
  shownRef.current = shown;

  const cancelAnim = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  };

  useEffect(
    () => () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    },
    []
  );

  useEffect(() => {
    if (!reduced) return;
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setAnim(null);
  }, [reduced]);

  const applyPreset = (nextCfg: Config62) => {
    cancelAnim();
    if (reduced) {
      setAnim(null);
      setCfg(nextCfg);
      return;
    }
    const from = shownRef.current;
    const target = numsOf(countParts(nextCfg));
    setCfg(nextCfg);
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / 160);
      const ease = 1 - (1 - t) * (1 - t);
      setAnim({
        emb: Math.round(from.emb + (target.emb - from.emb) * ease),
        enc: Math.round(from.enc + (target.enc - from.enc) * ease),
        pooler: Math.round(from.pooler + (target.pooler - from.pooler) * ease),
        mlm: Math.round(from.mlm + (target.mlm - from.mlm) * ease),
        nsp: Math.round(from.nsp + (target.nsp - from.nsp) * ease),
        total: Math.round(from.total + (target.total - from.total) * ease),
      });
      if (t < 1) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
        setAnim(null);
      }
    };
    rafRef.current = requestAnimationFrame(tick);
  };

  const update = (key: keyof Config62, value: number) => {
    cancelAnim();
    setAnim(null);
    setCfg((prev) => ({ ...prev, [key]: value }));
  };

  const cabinetArt = useMemo(() => {
    const rects: ReturnType<typeof roughRect> = [];
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 3; c++) {
        rects.push(
          ...roughRect(68 + c * 94, 46 + r * 56, 82, 42, {
            seed: `b6-comp-${r}-${c}`,
            stroke: "#6E675E",
            strokeWidth: 1,
            roughness: 1.3,
          })
        );
      }
    }
    return {
      frame: roughRect(5, 5, 346, 444, {
        seed: "b6-cabinet-frame",
        stroke: "#23201C",
        strokeWidth: 2,
        roughness: 1.4,
      }),
      shelf: roughLine(14, 430, 342, 430, {
        seed: "b6-cabinet-shelf",
        stroke: "#6E675E",
        strokeWidth: 1.2,
        roughness: 1,
      }),
      compartments: rects,
    };
  }, []);

  const pickCorrect = pick === "layers";
  const feedback = pick === null ? null : pick === "layers" ? CORRECT_62 : NUDGE_62;
  const statusText =
    pick === null ? "" : pick === "layers" ? `${CORRECT_62} ${REVEAL_62}` : NUDGE_62;

  const partRows = [
    { key: "emb", label: "embeddings", value: shown.emb, formula: "emb = V·C + P·C + 2C + 2C", extra: null },
    {
      key: "enc",
      label: "encoder layers",
      value: shown.enc,
      formula: "layer = 4(C² + C) + 4C + (C·I + I) + (I·C + C)",
      extra: "encoder layers = L · layer",
    },
    { key: "pooler", label: "pooler", value: shown.pooler, formula: "pooler = C² + C", extra: null },
    { key: "mlm", label: "MLM head", value: shown.mlm, formula: "mlm = C² + C + 2C + V", extra: null },
    { key: "nsp", label: "NSP head", value: shown.nsp, formula: "nsp = 2C + 2", extra: null },
  ];

  return (
    <div className="b6-ch2">
      <p className="b6-sr" role="status" aria-live="polite" aria-atomic="true">
        {statusText}
      </p>

      <div className="b6-ch2-presets" role="group" aria-label="Model presets">
        {PRESETS_62.map((preset) => {
          const active = parts.activePreset === preset.key;
          return (
            <button
              key={preset.key}
              type="button"
              className={`b6-ch2-preset${active ? " is-on" : ""}`}
              aria-pressed={active}
              onClick={() => applyPreset(preset.cfg)}
            >
              {preset.label}
            </button>
          );
        })}
      </div>

      <div className="b6-ch2-stage">
        <div className="b6-ch2-wallcol">
          <div className="b6-ch2-cabinet">
            <svg
              className="b6-ch2-cabinet-art"
              viewBox="0 0 356 454"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths paths={cabinetArt.frame} />
              <g opacity="0.32">
                <RoughPaths paths={cabinetArt.compartments} />
              </g>
              <RoughPaths paths={cabinetArt.shelf} />
            </svg>

            <div className="b6-ch2-cases">
              {SCALES_62.map((scale) => {
                const id = `b6-scale-${scale.key.toLowerCase()}`;
                const value = cfg[scale.key];
                return (
                  <div key={scale.key} className="b6-ch2-case">
                    <div className="b6-ch2-case-head">
                      <label htmlFor={id} className="b6-ch2-case-label">
                        {scale.label}
                      </label>
                      <output htmlFor={id} className="b6-ch2-case-tag">
                        {fmt(value)}
                      </output>
                    </div>
                    <div className="b6-ch2-round">
                      <Slider
                        id={id}
                        label={scale.label}
                        min={scale.min}
                        max={scale.max}
                        step={scale.step}
                        value={value}
                        onChange={(v) => update(scale.key, v)}
                        minLabel={scale.endLabels[0]}
                        maxLabel={scale.endLabels[1]}
                        valueText={scale.valueText(value)}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
          <p className="b6-ch2-wallnote">heads split C; they don't add parameters</p>
        </div>

        <div className="b6-ch2-ledger-wrap">
          <svg className="b6-ch2-hang" viewBox="0 0 228 44" aria-hidden="true" focusable="false">
            <path d="M40 42 L109 12 M188 42 L119 12" fill="none" stroke="#6E675E" strokeWidth="1.4" />
            <circle cx="114" cy="10" r="6" fill="#D9B466" stroke="#23201C" strokeWidth="1.6" />
            <circle cx="112" cy="8" r="1.6" fill="#F6E2AF" />
          </svg>

          <div className={`b6-ch2-ledger${parts.exactBase ? " has-stamp" : ""}`}>
            <h3 className="b6-ch2-ledger-title">type ledger</h3>
            <dl className="b6-ch2-ledger-list">
              {partRows.map((row) => (
                <div key={row.key} className="b6-ch2-lrow">
                  <dt className="b6-ch2-lpart">{row.label}</dt>
                  <dd className="b6-ch2-lval">{fmt(row.value)}</dd>
                  <dd className="b6-ch2-lformula">
                    {row.formula}
                    {row.extra && <span className="b6-ch2-lformula2">{row.extra}</span>}
                  </dd>
                </div>
              ))}

              <div className="b6-ch2-lrow b6-ch2-ltotal">
                <dt className="b6-ch2-lpart">total</dt>
                <dd className="b6-ch2-lval b6-ch2-ltotal-val">{fmt(shown.total)}</dd>
                <dd className="b6-ch2-lformula">{TINY_TOTAL_LINE}</dd>
                {parts.exactLarge && (
                  <dd className="b6-ch2-largenote">paper rounds to 340M</dd>
                )}
              </div>

              <div className="b6-ch2-lrow b6-ch2-lsmall">
                <dt className="b6-ch2-lpart">fp32</dt>
                <dd className="b6-ch2-lval">{parts.mibLabel}</dd>
              </div>

              <div className="b6-ch2-lrow b6-ch2-lsmall">
                <dt className="b6-ch2-lpart">head_dim</dt>
                <dd className="b6-ch2-lval b6-ch2-lhead">
                  <span>{parts.headDim}</span>
                  {!parts.whole && <span className="b6-ch2-notwhole">· not whole</span>}
                </dd>
                <dd className="b6-ch2-lformula">
                  C / H = {fmt(cfg.C)} / {cfg.H}
                </dd>
              </div>
            </dl>

            {parts.exactLarge && (
              <p className="b6-ch2-largearrow">
                <svg viewBox="0 0 30 14" aria-hidden="true" focusable="false">
                  <path
                    d="M2 11 C 9 3, 18 4, 26 8 M20 2 L27 8 L19 11"
                    fill="none"
                    stroke="#6E675E"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span>paper rounds 336,226,108 to 340M</span>
              </p>
            )}

            <p className="b6-ch2-ledger-foot">1 MiB = 1,048,576 bytes</p>

            {parts.exactBase && (
              <div className="b6-ch2-stamp" key="exact-base">
                exact BERT-base
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="b6-ch2-check">
        <p className="b6-ch2-prompt">
          At BERT-base, which adds more numbers: embeddings or the 12 encoder layers?
        </p>
        <div className="b6-ch2-slips" role="group" aria-label="Which adds more numbers at BERT-base">
          <button
            type="button"
            className={`b6-ch2-slip${pick === "emb" ? " is-on" : ""}`}
            aria-pressed={pick === "emb"}
            onClick={() => setPick("emb")}
          >
            <span className="b6-ch2-eyelet" aria-hidden="true" />
            <span>
              Embeddings · {EMB_BASE}
            </span>
          </button>
          <button
            type="button"
            className={`b6-ch2-slip${pick === "layers" ? " is-on" : ""}`}
            aria-pressed={pick === "layers"}
            onClick={() => setPick("layers")}
          >
            <span className="b6-ch2-eyelet" aria-hidden="true" />
            <span>
              12 encoder layers · {ENC_BASE}
            </span>
            {pick === "layers" && (
              <svg className="b6-ch2-tick" viewBox="0 0 34 34" aria-hidden="true" focusable="false">
                <path
                  d="M17 3 C 26 2.6, 31 8, 31 17 C 31 26, 25 31, 16 31 C 8 31, 3 25, 3 16 C 3 8, 8 3, 17 3 Z"
                  fill="#BFE3C6"
                  stroke="#23201C"
                  strokeWidth="1.8"
                />
                <path
                  d="M10 18 L15 23 L25 11"
                  fill="none"
                  stroke="#23201C"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </button>
        </div>

        {feedback !== null && (
          <div className={`b6-ch2-feedback${pickCorrect ? " is-good" : " is-nudge"}`}>
            {!pickCorrect && (
              <svg className="b6-nudge-arrow" viewBox="0 0 26 16" aria-hidden="true" focusable="false">
                <path
                  d="M2 12 C 8 3, 15 4, 22 8 M17 3 L23 8 L16 11"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
            <p>{feedback}</p>
          </div>
        )}
        {pickCorrect && (
          <p className="b6-ch2-reveal">
            Encoder layers dominate: 85,054,464 vs 23,837,184 embeddings at BERT-base. Heads split
            the width; they don't change the count.
          </p>
        )}
      </div>

      <p className="b6-body">
        Six dials turn Tiny BERT into a real one. Turn the layers, width, heads, feed-forward size,
        vocabulary and context length. The ledger recalculates on every click: embeddings, layers,
        pooler, MLM head, NSP head. Match the BERT-base preset and the stamp lands at 110,106,428
        numbers — 420.0 MiB in float32. Keep going to BERT-large: 336,226,108.
      </p>

      <p className="b6-code-note">
        Point at{" "}
        <code className="b6-inline">
          layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
        </code>{" "}
        — four attention matrices with their biases (4 × (C² + C)), two LayerNorm pairs (4C), the
        widening FFN with bias (C·I + I) and the narrowing FFN with bias (I·C + C); no{" "}
        <code className="b6-inline">H</code> appears because heads split{" "}
        <code className="b6-inline">C</code> instead of adding parameters. And{" "}
        <code className="b6-inline">round(total * 4 / 1024**2, 1)</code> — float32 weights in MiB
        (420.0 at base; <code className="b6-inline">1024**2 = 1,048,576</code> bytes, never
        1,000,000). The <code className="b6-inline">P=512</code> argument is the max-position count,
        not the position-embedding table <code className="b6-inline">P</code> from 2.0.
      </p>
      <CodeBlock
        code={SCALE_PY}
        label="scale.py"
        className="b6-code"
        highlightLines={[3, 14]}
        output={SCALE_OUT}
      />
    </div>
  );
}
