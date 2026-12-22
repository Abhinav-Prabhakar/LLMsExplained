import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { BERT_BASE, TINY, fmt } from "../../data";
import type { CheckOption, PartId, PresetId, ScaleKey } from "./parts";
import {
  CHECK_OPTIONS,
  PART_IDS,
  PRESETS,
  PRETRAINING_CORRECT,
  PRETRAINING_REVEAL,
  SCALES,
  evaluatePretrainingCheck,
  formulaFor,
  matchesPreset,
  partLabel,
  partValue,
} from "./parts";
import "./lesson.css";

const COUNT_BERT_CODE = `def count_bert(V, C, L, I, P=512):
    emb = V * C + P * C + 2 * C + 2 * C          # tokens + positions + segments + LN
    layer = 4 * (C * C + C) + 4 * C + (C * I + I) + (I * C + C)
    backbone = emb + L * layer
    pooler = C * C + C
    mlm = C * C + C + 2 * C + V                 # dense + bias + LN + tied-decoder bias
    nsp = C * 2 + 2
    return emb, layer, backbone, pooler, mlm, nsp, backbone + pooler + mlm + nsp

e, l, bb, pool, mlm, nsp, total = count_bert(260, 64, 2, 256, 64)
print("embeddings", e, "| per layer", l, "| backbone", bb)
print("pooler", pool, "| MLM extra", mlm, "| NSP", nsp, "| Tiny", total)
print("BERT-base", count_bert(30522, 768, 12, 3072)[-1])`;

const COUNT_BERT_OUT = `embeddings 20992 | per layer 49984 | backbone 120960
pooler 4160 | MLM extra 4548 | NSP 130 | Tiny 129798
BERT-base 110106428`;

const CAB_WALLS = [
  ...roughLine(40, 62, 40, 216, {
    seed: "b1-13-cabinet",
    stroke: "#6E675E",
    strokeWidth: 1.8,
  }),
  ...roughLine(320, 62, 320, 216, {
    seed: "b1-13-cabinet-r",
    stroke: "#6E675E",
    strokeWidth: 1.8,
  }),
];
const CAB_DECK = [
  ...roughLine(38, 62, 322, 62, {
    seed: "b1-13-deck",
    stroke: "#23201C",
    strokeWidth: 2.2,
  }),
  ...roughLine(36, 216, 324, 216, {
    seed: "b1-13-floor",
    stroke: "#23201C",
    strokeWidth: 2.4,
  }),
];
const CAB_BASE = roughRect(48, 176, 264, 36, {
  seed: "b1-13-base",
  stroke: "#6E675E",
  strokeWidth: 1.5,
  roughness: 1.2,
});
const TINY_SHELVES = [
  roughLine(50, 106, 310, 106, {
    seed: "b1-13-shelf-1",
    stroke: "#6E675E",
    strokeWidth: 1.7,
  }),
  roughLine(50, 140, 310, 140, {
    seed: "b1-13-shelf-2",
    stroke: "#6E675E",
    strokeWidth: 1.7,
  }),
];
const BASE_SHELVES = Array.from({ length: BERT_BASE.layers }, (_, i) =>
  roughLine(52, 72 + i * 8.6, 308, 72 + i * 8.6, {
    seed: `b1-13-shelf-${i + 1}`,
    stroke: "#6E675E",
    strokeWidth: 1.2,
    roughness: 1.1,
  })
);
const CAB_LASSO = roughEllipse(244, 30, 228, 60, {
  seed: "b1-13-lasso",
  stroke: "#6E675E",
  strokeWidth: 1.5,
  roughness: 1.2,
});
const PLATES_LASSO = roughEllipse(110, 58, 214, 108, {
  seed: "b1-13-lasso-plates",
  stroke: "#6E675E",
  strokeWidth: 1.5,
  roughness: 1.2,
});
const CAB_BRACKET = [
  ...roughLine(24, 12, 24, 214, {
    seed: "b1-13-bracket",
    stroke: "#6E675E",
    strokeWidth: 1.6,
  }),
  ...roughLine(24, 12, 36, 12, {
    seed: "b1-13-bracket-top",
    stroke: "#6E675E",
    strokeWidth: 1.6,
  }),
  ...roughLine(24, 214, 36, 214, {
    seed: "b1-13-bracket-bot",
    stroke: "#6E675E",
    strokeWidth: 1.6,
  }),
];
const NSP_NOTE_ARROW = roughArrow(6, 20, 28, 4, {
  seed: "b1-13-nsp-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});
const NUDGE_ARROW = roughArrow(6, 18, 26, 4, {
  seed: "b1-13-nudge-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});

function PencilPaths({
  paths,
  className,
}: {
  paths: ReturnType<typeof roughLine>;
  className?: string;
}) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
          className={className}
        />
      ))}
    </>
  );
}

function withTokens(text: string) {
  const parts = text.split("[CLS]");
  if (parts.length === 1) return text;
  return parts.flatMap((part, i) => (i === 0 ? [part] : [<Py key={i}>[CLS]</Py>, part]));
}

export default function Ch1_3Blueprint() {
  const reduced = usePrefersReducedMotion();

  const [scale, setScale] = useState<ScaleKey>("tiny");
  const [onParts, setOnParts] = useState<PartId[]>([...PART_IDS]);
  const [formulaPart, setFormulaPart] = useState<PartId>("embeddings");
  const [displayTotal, setDisplayTotal] = useState<number>(TINY.params);
  const rafRef = useRef<number | null>(null);
  const displayRef = useRef<number>(TINY.params);
  displayRef.current = displayTotal;

  const [picked, setPicked] = useState<PartId[]>([]);
  const [feedback, setFeedback] = useState("");
  const [solved, setSolved] = useState(false);
  const [problemTarget, setProblemTarget] = useState<PartId | null>(null);
  const [announceKey, setAnnounceKey] = useState(0);

  const info = SCALES[scale];
  const total = onParts.reduce((sum, id) => sum + partValue(scale, id), 0);
  const effectivePreset: PresetId | null = matchesPreset(scale, onParts);
  const isOn = (id: PartId) => onParts.includes(id);

  useEffect(() => {
    if (reduced || displayRef.current === total) {
      setDisplayTotal(total);
      return;
    }
    const from = displayRef.current;
    const start = performance.now();
    const duration = 220;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplayTotal(Math.round(from + (total - from) * eased));
      if (t < 1) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [total, reduced]);

  const applyPreset = (id: PresetId) => {
    const preset = PRESETS.find((p) => p.id === id);
    if (!preset) return;
    setScale(preset.scale);
    setOnParts([...preset.parts]);
  };

  const togglePart = (id: PartId) => {
    setOnParts((prev) => {
      const next = prev.includes(id) ? prev.filter((p) => p !== id) : [...prev, id];
      return PART_IDS.filter((p) => next.includes(p));
    });
  };

  const toggleOption = (id: PartId) => {
    setPicked((prev) => (prev.includes(id) ? prev.filter((p) => p !== id) : [...prev, id]));
    setFeedback("");
    setSolved(false);
    setProblemTarget(null);
  };

  const runCheck = () => {
    const result = evaluatePretrainingCheck(picked);
    if (result.kind === "correct") {
      setFeedback(`${PRETRAINING_CORRECT} ${PRETRAINING_REVEAL}`);
      setSolved(true);
      setProblemTarget(null);
    } else {
      setFeedback(result.text);
      setSolved(false);
      setProblemTarget(result.target);
    }
    setAnnounceKey((k) => k + 1);
  };

  const activeFormula = formulaFor(scale, formulaPart);
  const onLabels = PART_IDS.filter((id) => isOn(id));
  const offLabels = PART_IDS.filter((id) => !isOn(id));
  const modelLabel = `${info.title} cutaway: ${
    onLabels.length ? `${onLabels.map((id) => partLabel(scale, id)).join(", ")} on` : "all parts off"
  }${offLabels.length ? `; ${offLabels.map((id) => partLabel(scale, id)).join(", ")} off` : ""}; ${
    fmt(total)
  } numbers`;

  const offTag = <span className="b1-13-off">off</span>;

  const renderPlate = (id: PartId) => {
    const on = isOn(id);
    return (
      <div className={`b1-13-plate is-${id}${on ? "" : " is-off"}`}>
        <span className="b1-13-plate-name">{partLabel(scale, id)}</span>
        <span className="b1-13-plate-count">{fmt(partValue(scale, id))}</span>
        {!on && offTag}
      </div>
    );
  };

  return (
    <section className={`b1-13${reduced ? " b1-13-reduced" : ""}`} aria-label="Blueprint">
      <div className="b1-13-top">
        <div className="b1-13-model">
          <div className="b1-13-model-art" role="img" aria-label={modelLabel}>
            <div className="b1-13-cabinet" aria-hidden="true">
              <svg
                className="b1-13-cab-svg"
                viewBox="0 0 360 230"
                preserveAspectRatio="none"
                focusable="false"
              >
                <rect x="32" y="58" width="12" height="160" rx="3" fill="#ECE3D0" stroke="#6E675E" strokeWidth="1.2" />
                <rect x="316" y="58" width="12" height="160" rx="3" fill="#ECE3D0" stroke="#6E675E" strokeWidth="1.2" />
                <rect x="32" y="58" width="296" height="8" rx="2" fill="#ECE3D0" stroke="#6E675E" strokeWidth="1.2" />
                <PencilPaths paths={CAB_WALLS} />
                <PencilPaths paths={CAB_DECK} />
                <PencilPaths paths={CAB_BRACKET} />
                <g className={`b1-13-svg-part${isOn("embeddings") ? "" : " is-off"}`}>
                  <PencilPaths paths={CAB_BASE} />
                </g>
                <g className={`b1-13-svg-part${isOn("layers") ? "" : " is-off"}`}>
                  {scale === "tiny"
                    ? TINY_SHELVES.map((paths, i) => (
                        <g key={i}>
                          <PencilPaths paths={paths} />
                        </g>
                      ))
                    : BASE_SHELVES.map((paths, i) => (
                        <g key={i}>
                          <PencilPaths paths={paths} />
                        </g>
                      ))}
                </g>
                <PencilPaths paths={CAB_LASSO} />
              </svg>

              <span className={`b1-13-mpart is-pooler${isOn("pooler") ? "" : " is-off"}`}>
                <span className="b1-13-micon is-pooler" aria-hidden="true" />
                <span className="b1-13-mname">Pooler</span>
                <span key={`${scale}-pooler`} className="b1-13-mcount">
                  {fmt(partValue(scale, "pooler"))}
                </span>
                {!isOn("pooler") && offTag}
              </span>
              <span className={`b1-13-mpart is-mlm${isOn("mlm") ? "" : " is-off"}`}>
                <span className="b1-13-micon is-mlm" aria-hidden="true" />
                <span className="b1-13-mname">MLM head</span>
                <span key={`${scale}-mlm`} className="b1-13-mcount">
                  {fmt(partValue(scale, "mlm"))}
                </span>
                {!isOn("mlm") && offTag}
              </span>
              <span className={`b1-13-mpart is-nsp${isOn("nsp") ? "" : " is-off"}`}>
                <span className="b1-13-micon is-nsp" aria-hidden="true">
                  A/B
                </span>
                <span className="b1-13-mname">NSP head</span>
                <span key={`${scale}-nsp`} className="b1-13-mcount">
                  {fmt(partValue(scale, "nsp"))}
                </span>
                {!isOn("nsp") && offTag}
              </span>

              <span className={`b1-13-mpart is-layers${isOn("layers") ? "" : " is-off"}`}>
                <span className="b1-13-mname">{partLabel(scale, "layers")}</span>
                <span key={`${scale}-layers`} className="b1-13-mcount">
                  {fmt(partValue(scale, "layers"))}
                </span>
                {!isOn("layers") && offTag}
              </span>
              <span className={`b1-13-mpart is-embeddings${isOn("embeddings") ? "" : " is-off"}`}>
                <span className="b1-13-mname">Embeddings</span>
                <span key={`${scale}-emb`} className="b1-13-mcount">
                  {fmt(partValue(scale, "embeddings"))}
                </span>
                {!isOn("embeddings") && offTag}
              </span>

              {scale === "tiny" && (
                <>
                  <span className="b1-13-ltag is-l1" aria-hidden="true">
                    L1
                  </span>
                  <span className="b1-13-ltag is-l2" aria-hidden="true">
                    L2
                  </span>
                </>
              )}
            </div>

            <div className="b1-13-plates" aria-hidden="true">
              <div className="b1-13-plates-heads">
                <svg
                  className="b1-13-plates-lasso"
                  viewBox="0 0 220 116"
                  preserveAspectRatio="none"
                  focusable="false"
                >
                  <PencilPaths paths={PLATES_LASSO} />
                </svg>
                {renderPlate("nsp")}
                {renderPlate("mlm")}
              </div>
              {renderPlate("pooler")}
              {renderPlate("layers")}
              {renderPlate("embeddings")}
            </div>
          </div>

          <div className="b1-13-model-notes">
            <MarginNote tone="pencil" className="b1-13-bracket-note">
              backbone + pooler = {fmt(info.withPooler)}
            </MarginNote>
            <span className="b1-13-nsp-note">
              <svg className="b1-13-nsp-arrow" viewBox="0 0 36 24" aria-hidden="true" focusable="false">
                <PencilPaths paths={NSP_NOTE_ARROW} />
              </svg>
              <MarginNote tone="pencil">lab: NSP counted, not trained</MarginNote>
            </span>
          </div>
        </div>

        <div className="b1-13-counter" role="group" aria-label={`numbers on the bench: ${fmt(total)}`}>
          <span className="b1-13-counter-label" aria-hidden="true">
            numbers on the bench
          </span>
          <div className="b1-13-digits" aria-hidden="true">
            {fmt(displayTotal)
              .split("")
              .map((ch, i) => (
                <span key={i} className={`b1-13-cell${ch === "," ? " is-comma" : ""}`}>
                  {ch}
                </span>
              ))}
          </div>
        </div>
      </div>

      <div className="b1-13-presets">
        {PRESETS.map((p) => (
          <div key={p.id} className={`b1-13-preset-cell${p.id === "base" ? " is-base" : ""}`}>
            <button
              type="button"
              className="b1-13-preset"
              aria-pressed={effectivePreset === p.id}
              onClick={() => applyPreset(p.id)}
            >
              {p.label}
            </button>
            {p.id === "base" && (
              <span className="b1-13-taped" aria-hidden="true">
                {BERT_BASE.layers} × {fmt(BERT_BASE.layer)}
              </span>
            )}
          </div>
        ))}
      </div>

      <div className="b1-13-tray">
        {PART_IDS.map((id) => {
          const on = isOn(id);
          const label = partLabel(scale, id);
          return (
            <div key={id} className={`b1-13-slot${on ? "" : " is-off"}`}>
              <button
                type="button"
                className="b1-13-toggle"
                aria-pressed={on}
                aria-label={`${label}: ${on ? "on" : "off"}`}
                onClick={() => togglePart(id)}
              >
                <span className="b1-13-knob" aria-hidden="true" />
                <span className="b1-13-togtext">{on ? "on" : "off"}</span>
              </button>
              <button
                type="button"
                className="b1-13-name"
                aria-expanded={formulaPart === id}
                aria-controls="b1-13-formula"
                onClick={() => setFormulaPart(id)}
              >
                <span className="b1-13-name-label">{label}</span>
                <span key={`${scale}-name-${id}`} className="b1-13-name-count">
                  {fmt(partValue(scale, id))}
                </span>
              </button>
              {!on && offTag}
            </div>
          );
        })}
      </div>

      <div id="b1-13-formula" className="b1-13-formula">
        <div key={`${scale}-${formulaPart}`} className="b1-13-formula-inner">
          <p className="b1-13-formula-head">{activeFormula.heading}</p>
          <p className="b1-13-formula-body">{activeFormula.formula}</p>
        </div>
      </div>

      <div className="b1-13-check">
        <p className="b1-13-prompt">Which two parts are used for pretraining only?</p>
        <div className="b1-13-tagline">
          <div className="b1-13-tags">
            {CHECK_OPTIONS.map((opt: CheckOption) => (
              <button
                key={opt.id}
                type="button"
                className={`b1-13-tag${problemTarget === opt.id ? " is-problem" : ""}`}
                aria-pressed={picked.includes(opt.id)}
                onClick={() => toggleOption(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
          {solved && (
            <span className="b1-13-mintmark" aria-hidden="true">
              <svg viewBox="0 0 44 44" focusable="false">
                <path
                  d="M22 5 C 33 5 39 13 38 23 C 37 34 28 40 18 38 C 8 36 4 27 6 18 C 8 9 16 5 24 5"
                  fill="none"
                  stroke="#275A3A"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <path
                  d="M13 23 L19.5 29.5 L31.5 15"
                  fill="none"
                  stroke="#275A3A"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
          )}
        </div>
        <button type="button" className="b1-13-checkbtn" onClick={runCheck}>
          Check
        </button>
        <div className="b1-13-feedback" role="status" aria-live="polite" aria-atomic="true">
          {feedback !== "" && (
            <p key={announceKey} className={`b1-13-fb-msg${solved ? " is-good" : " is-nudge"}`}>
              {solved ? (
                <>
                  <span>{PRETRAINING_CORRECT}</span>{" "}
                  <span className="b1-13-reveal">{PRETRAINING_REVEAL}</span>
                </>
              ) : (
                <>
                  <svg className="b1-13-fb-arrow" viewBox="0 0 36 22" aria-hidden="true" focusable="false">
                    <PencilPaths paths={NUDGE_ARROW} />
                  </svg>
                  <span>{withTokens(feedback)}</span>
                </>
              )}
            </p>
          )}
        </div>
      </div>

      <p className="b1-13-copy">
        Here is Tiny BERT taken apart: {fmt(TINY.params)} numbers in five parts. The encoder layers
        do the reading; the pooler and two pretraining heads sit on top. Remove a part and the
        counter tells you what is left. Switch the bench to BERT-base and the same five parts hold{" "}
        {fmt(BERT_BASE.params)} numbers.
      </p>

      <div className="b1-code-wrap">
        <CodeBlock label="count_bert.py" code={COUNT_BERT_CODE} output={COUNT_BERT_OUT} />
      </div>
    </section>
  );
}
