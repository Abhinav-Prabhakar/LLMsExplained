import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { LLAMA3_8B, TINY, fmt } from "../../data";
import {
  CONFIG_CODE,
  CONFIG_OUTPUT,
  PARTS,
  RoughPaths,
  TickMark,
  panStatus,
  panTilt,
  partById,
  partCount,
  type Part,
  type PartId,
  type PartMode,
} from "./parts";
import "./lesson.css";

const BEAM_PATHS = [
  ...roughRect(2, 3, 296, 8, {
    seed: "ll13-beam",
    fill: "#e2c171",
    stroke: "#8f6f31",
    strokeWidth: 1.7,
    roughness: 1.1,
  }),
  ...roughLine(150, 1, 150, 13, {
    seed: "ll13-beam-pin",
    stroke: "#6e675e",
    strokeWidth: 1.6,
    roughness: 1.1,
  }),
  ...roughRect(136, 1, 28, 12, {
    seed: "ll13-beam-pin-box",
    stroke: "#8f6f31",
    strokeWidth: 1.4,
    roughness: 1.2,
  }),
];

const POST_PATHS = [
  ...roughRect(27, 14, 10, 178, {
    seed: "ll13-post",
    fill: "#e2c171",
    stroke: "#8f6f31",
    strokeWidth: 1.7,
    roughness: 1.2,
  }),
  ...roughRect(6, 190, 52, 12, {
    seed: "ll13-post-foot",
    fill: "#d6ad59",
    stroke: "#8f6f31",
    strokeWidth: 1.7,
    roughness: 1.2,
  }),
  ...roughEllipse(32, 15, 18, 18, {
    seed: "ll13-post-pivot",
    fill: "#f6d64a",
    stroke: "#6e675e",
    strokeWidth: 1.5,
    roughness: 1.1,
  }),
];

const SIL_A_PATHS = roughRect(4, 12, 168, 34, {
  seed: "ll13-sil-a",
  fill: "#e9dcc3",
  stroke: "#23201c",
  strokeWidth: 1.8,
  roughness: 1.3,
});

const SIL_B_PATHS = [
  ...roughRect(10, 3, 158, 12, {
    seed: "ll13-sil-b1",
    fill: "#e9dcc3",
    stroke: "#23201c",
    strokeWidth: 1.7,
    roughness: 1.3,
  }),
  ...roughRect(10, 19, 158, 12, {
    seed: "ll13-sil-b2",
    fill: "#e9dcc3",
    stroke: "#23201c",
    strokeWidth: 1.7,
    roughness: 1.3,
  }),
  ...roughRect(10, 35, 158, 12, {
    seed: "ll13-sil-b3",
    fill: "#e9dcc3",
    stroke: "#23201c",
    strokeWidth: 1.7,
    roughness: 1.3,
  }),
];

const INITIAL_STATUS = "Pan A: emb, 16,384. Pan B: layer attn, 12,288. Pan A is heavier.";

const CHECK_A_NUDGE = `Three ${TINY.dModel}×${TINY.hidden} slabs total ${fmt(TINY.layerFfn)} — more than emb's ${fmt(TINY.emb)}.`;

const CHECK_REVEAL = `B. At Tiny size the trio weighs ${fmt(TINY.layerFfn)} against emb's ${fmt(TINY.emb)}. Flip to 8B and it reverses: emb ${fmt(LLAMA3_8B.emb)} outweighs one layer's SwiGLU trio ${fmt(LLAMA3_8B.layerFfn)}.`;

const MODE_LABEL: Record<PartMode, string> = { tiny: "Tiny", big: "Llama 3 8B" };

function modeLedger(mode: PartMode) {
  if (mode === "tiny") {
    return {
      layers: TINY.layers,
      layer: TINY.layer,
      layersTotal: TINY.layersTotal,
      attn: TINY.layerAttn,
      ffn: TINY.layerFfn,
      norms: TINY.layerNorms,
      emb: TINY.emb,
      lmHead: TINY.lmHead,
      finalNorm: TINY.finalNorm,
      params: TINY.params,
      mem: `float32: ${((TINY.params * 4) / 1024).toFixed(2)} KiB`,
    };
  }
  return {
    layers: LLAMA3_8B.layers,
    layer: LLAMA3_8B.layer,
    layersTotal: LLAMA3_8B.layersTotal,
    attn: LLAMA3_8B.layerAttn,
    ffn: LLAMA3_8B.layerFfn,
    norms: LLAMA3_8B.layerNorms,
    emb: LLAMA3_8B.emb,
    lmHead: LLAMA3_8B.lmHead,
    finalNorm: LLAMA3_8B.finalNorm,
    params: LLAMA3_8B.params,
    mem: `BF16: ${LLAMA3_8B.bf16GB.toFixed(2)} GB`,
  };
}

function tagFor(part: Part, mode: PartMode): string | undefined {
  if (mode === "big") return part.bigTag ?? part.tinyTag;
  return part.tinyTag;
}

function PanBowl({ loaded }: { loaded: Part | null }) {
  return (
    <div className="ll1-13-pan">
      <svg
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 132 46"
        preserveAspectRatio="none"
        className="ll1-13-pan-art"
      >
        <path
          d="M5 11 Q 12 43 66 43 Q 120 43 127 11 Z"
          fill="#f6f0e3"
          stroke="#6e675e"
          strokeWidth="1.8"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
        <ellipse
          cx="66"
          cy="11"
          rx="61"
          ry="7"
          fill="#fbf7ee"
          stroke="#6e675e"
          strokeWidth="1.6"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      {loaded && (
        <span key={loaded.id} className="ll1-13-pan-slab">
          {loaded.name}
        </span>
      )}
    </div>
  );
}

function PanSide({
  side,
  partId,
  mode,
  onRemove,
}: {
  side: "A" | "B";
  partId: PartId | null;
  mode: PartMode;
  onRemove: () => void;
}) {
  const part = partId ? partById(partId) : null;
  const count = part ? partCount(mode, part.id) : 0;
  return (
    <div className={`ll1-13-pan-side ll1-13-pan-side-${side.toLowerCase()}`}>
      <svg
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 132 20"
        preserveAspectRatio="none"
        className="ll1-13-strings"
      >
        <path
          d="M66 0 L8 20 M66 0 L124 20"
          fill="none"
          stroke="#6e675e"
          strokeWidth="1.6"
          vectorEffect="non-scaling-stroke"
        />
      </svg>

      {part ? (
        <button
          type="button"
          className="ll1-13-pan-tag ll1-is-loaded"
          aria-label={`Take ${part.name} off pan ${side}`}
          onClick={onRemove}
        >
          <span key={`${mode}-${part.id}`} className="ll1-13-fade">
            {part.name} · {fmt(count)}
          </span>
        </button>
      ) : (
        <span className="ll1-13-pan-tag ll1-is-empty">empty</span>
      )}

      <PanBowl loaded={part} />
      <span className="ll1-13-pan-caption">pan {side}</span>
    </div>
  );
}

export default function Ch1_3Blueprint() {
  const reduce = usePrefersReducedMotion();
  const [mode, setMode] = useState<PartMode>("tiny");
  const [panA, setPanA] = useState<PartId | null>("emb");
  const [panB, setPanB] = useState<PartId | null>("attn");
  const [activePan, setActivePan] = useState<"A" | "B">("A");
  const [sceneStatus, setSceneStatus] = useState(INITIAL_STATUS);

  const [checkPick, setCheckPick] = useState<"A" | "B" | null>(null);
  const [solved, setSolved] = useState(false);
  const [checkTick, setCheckTick] = useState(0);

  const tilt = panTilt(mode, panA, panB);
  const ledger = modeLedger(mode);
  const onPan = (id: PartId) => panA === id || panB === id;
  const loadedInLayer = (id: PartId) => panA === id || panB === id;

  const tapPart = (id: PartId) => {
    let nextA = panA;
    let nextB = panB;
    if (panA === id) nextA = null;
    if (panB === id) nextB = null;
    const wasOnPan = nextA !== panA || nextB !== panB;
    if (!wasOnPan) {
      if (activePan === "A") {
        nextA = id;
        setActivePan("B");
      } else {
        nextB = id;
        setActivePan("A");
      }
    }
    setPanA(nextA);
    setPanB(nextB);
    setSceneStatus(panStatus(mode, nextA, nextB));
  };

  const removePan = (side: "A" | "B") => {
    const nextA = side === "A" ? null : panA;
    const nextB = side === "B" ? null : panB;
    setPanA(nextA);
    setPanB(nextB);
    setSceneStatus(panStatus(mode, nextA, nextB));
  };

  const selectPan = (side: "A" | "B") => {
    setActivePan(side);
    setSceneStatus(`Pan ${side} selected. Tap a part to load it.`);
  };

  const clearPans = () => {
    setPanA(null);
    setPanB(null);
    setSceneStatus("Both pans empty. Balanced.");
  };

  const chooseMode = (next: PartMode) => {
    setMode(next);
    setSceneStatus(
      `${MODE_LABEL[next]} mode: ${fmt(next === "tiny" ? TINY.params : LLAMA3_8B.params)} parameters. ${panStatus(
        next,
        panA,
        panB
      )}`
    );
  };

  const tapCheck = (pick: "A" | "B") => {
    setCheckPick(pick);
    if (pick === "B") setSolved(true);
    setCheckTick((n) => n + 1);
  };

  const checkAnnouncement = solved
    ? CHECK_REVEAL
    : checkPick === "A"
      ? CHECK_A_NUDGE
      : "";
  const wrongPickA = !solved && checkPick === "A";

  const tiltClass = tilt < 0 ? "ll1-is-tilt-left" : tilt > 0 ? "ll1-is-tilt-right" : "ll1-is-tilt-level";
  const pointerClass = tilt < 0 ? "ll1-is-left" : tilt > 0 ? "ll1-is-right" : "ll1-is-level";

  return (
    <div className={`ll1-root ll1-c13${reduce ? " ll1-13-no-motion" : ""}`}>
      <p className="ll1-hand-line">Load two parts, watch the beam tip.</p>

      <section className="ll1-13-scale" aria-label="Brass balance scale">
        <RoughPaths
          paths={POST_PATHS}
          viewBox="0 0 64 212"
          preserveAspectRatio="none"
          nonScaling
          className="ll1-13-post"
        />
        <div
          className="ll1-13-beam"
          style={{ "--ll1-tilt": `${tilt}deg` } as CSSProperties}
          aria-hidden="true"
        >
          <RoughPaths
            paths={BEAM_PATHS}
            viewBox="0 0 300 14"
            preserveAspectRatio="none"
            nonScaling
            className="ll1-13-beam-art"
          />
        </div>

        <div className={`ll1-13-pans ${tiltClass}`}>
          <PanSide side="A" partId={panA} mode={mode} onRemove={() => removePan("A")} />
          <PanSide side="B" partId={panB} mode={mode} onRemove={() => removePan("B")} />
        </div>

        <div className={`ll1-13-pointer ${pointerClass}`} aria-hidden="true">
          <svg focusable="false" viewBox="0 0 44 22" className="ll1-13-pointer-arrow">
            {pointerClass === "ll1-is-left" && (
              <>
                <path d="M40 11 H6" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
                <path d="M14 4 5 11 14 18" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </>
            )}
            {pointerClass === "ll1-is-right" && (
              <>
                <path d="M4 11 H38" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
                <path d="M30 4 39 11 30 18" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </>
            )}
            {pointerClass === "ll1-is-level" && (
              <>
                <path d="M22 20 V4" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" />
                <path d="M15 12 22 3 29 12" fill="none" stroke="#6e675e" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </>
            )}
          </svg>
          <span className="ll1-13-pointer-label">{tilt === 0 ? "level" : "heavier"}</span>
        </div>
      </section>

      <div className="ll1-13-controls">
        <div className="ll1-13-pan-select" role="group" aria-label="Active pan for loading">
          <button
            type="button"
            className={`ll1-13-pan-btn${activePan === "A" ? " ll1-is-active" : ""}`}
            aria-pressed={activePan === "A"}
            onClick={() => selectPan("A")}
          >
            pan A
            {activePan === "A" && (
              <span className="ll1-13-loading-tag" aria-hidden="true">
                loading →
              </span>
            )}
          </button>
          <button
            type="button"
            className={`ll1-13-pan-btn${activePan === "B" ? " ll1-is-active" : ""}`}
            aria-pressed={activePan === "B"}
            onClick={() => selectPan("B")}
          >
            pan B
            {activePan === "B" && (
              <span className="ll1-13-loading-tag" aria-hidden="true">
                loading →
              </span>
            )}
          </button>
        </div>

        <button type="button" className="ll1-13-clear" onClick={clearPans}>
          clear pans
        </button>

        <div className="ll1-13-mode" role="group" aria-label="Model size">
          <button
            type="button"
            className={`ll1-13-mode-btn${mode === "tiny" ? " ll1-is-active" : ""}`}
            aria-pressed={mode === "tiny"}
            onClick={() => chooseMode("tiny")}
          >
            Tiny
          </button>
          <button
            type="button"
            className={`ll1-13-mode-btn${mode === "big" ? " ll1-is-active" : ""}`}
            aria-pressed={mode === "big"}
            onClick={() => chooseMode("big")}
          >
            Llama 3 8B
          </button>
        </div>
      </div>

      <p className="ll1-sr-only" aria-live="polite">
        {sceneStatus}
      </p>

      <div className="ll1-13-work">
        <section className="ll1-13-tray" aria-label="Wooden parts tray">
          <div className="ll1-13-tray-head">
            <span className="ll1-13-tray-label">parts tray</span>
            <span className="ll1-13-tray-mode">{MODE_LABEL[mode]} numbers</span>
          </div>
          <div className="ll1-13-parts">
            {PARTS.map((p) => {
              const seated = onPan(p.id);
              const cur = p[mode];
              const tag = tagFor(p, mode);
              return (
                <button
                  key={p.id}
                  type="button"
                  className={`ll1-13-part${seated ? " ll1-is-on-pan" : ""}`}
                  aria-pressed={seated}
                  onClick={() => tapPart(p.id)}
                >
                  <span className="ll1-13-part-head">
                    <span className="ll1-13-part-num" aria-hidden="true">
                      {p.num}
                    </span>
                    <span className="ll1-13-part-name">{p.name}</span>
                    {seated && (
                      <span className="ll1-13-onpan" aria-hidden="true">
                        on pan
                      </span>
                    )}
                  </span>
                  <span key={mode} className="ll1-13-part-arith ll1-13-fade">
                    {cur.arith}
                  </span>
                  {tag && <span className="ll1-13-part-tag">{tag}</span>}
                </button>
              );
            })}
          </div>
        </section>

        <aside className="ll1-13-ledger" aria-label="Parts ledger">
          <div className="ll1-13-ledger-head">
            <span className="ll1-13-ledger-title">parts ledger</span>
            <span className="ll1-13-ledger-rule">layer = attn + SwiGLU + norms</span>
          </div>

          <div key={mode} className="ll1-13-ledger-body ll1-13-fade">
            <p className={`ll1-13-ledger-line${loadedInLayer("emb") ? " ll1-is-loaded" : ""}`}>
              <span className="ll1-13-ledger-key">emb</span>
              <span className="ll1-13-ledger-val">{fmt(ledger.emb)}</span>
            </p>
            <p className={`ll1-13-ledger-line${loadedInLayer("lm_head") ? " ll1-is-loaded" : ""}`}>
              <span className="ll1-13-ledger-key">lm_head</span>
              <span className="ll1-13-ledger-val">{fmt(ledger.lmHead)}</span>
            </p>
            <div
              className={`ll1-13-ledger-layer${
                loadedInLayer("attn") || loadedInLayer("swiglu") || loadedInLayer("norms")
                  ? " ll1-is-loaded"
                  : ""
              }`}
            >
              <p className="ll1-13-ledger-line">
                <span className="ll1-13-ledger-key">
                  {ledger.layers} × layer
                </span>
                <span className="ll1-13-ledger-val">{fmt(ledger.layersTotal)}</span>
              </p>
              <p className="ll1-13-ledger-sub">
                one layer:{" "}
                <span className={loadedInLayer("attn") ? "ll1-13-hl" : undefined}>
                  attn {fmt(ledger.attn)}
                </span>{" "}
                +{" "}
                <span className={loadedInLayer("swiglu") ? "ll1-13-hl" : undefined}>
                  SwiGLU {fmt(ledger.ffn)}
                </span>{" "}
                +{" "}
                <span className={loadedInLayer("norms") ? "ll1-13-hl" : undefined}>
                  norms {fmt(ledger.norms)}
                </span>{" "}
                = {fmt(ledger.layer)}
              </p>
            </div>
            <p className={`ll1-13-ledger-line${loadedInLayer("g_f") ? " ll1-is-loaded" : ""}`}>
              <span className="ll1-13-ledger-key">g_f</span>
              <span className="ll1-13-ledger-val">{fmt(ledger.finalNorm)}</span>
            </p>

            <div className="ll1-13-total-wrap">
              <p className="ll1-13-total">
                TOTAL {fmt(ledger.params)} PARAMETERS
              </p>
              <svg
                aria-hidden="true"
                focusable="false"
                viewBox="0 0 240 14"
                preserveAspectRatio="none"
                className="ll1-13-total-underline"
              >
                <path
                  d="M4 4 C 60 3, 150 5, 236 4"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.8"
                  vectorEffect="non-scaling-stroke"
                  strokeLinecap="round"
                />
                <path
                  d="M10 10 C 70 9, 160 11, 232 10"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.6"
                  vectorEffect="non-scaling-stroke"
                  strokeLinecap="round"
                />
              </svg>
            </div>

            <div className="ll1-13-ledger-notes">
              <span className="ll1-13-margin-red">no biases anywhere</span>
              <span className="ll1-13-margin-red">untied head: two tables</span>
              <span className="ll1-13-margin-pencil">{ledger.mem}</span>
            </div>
          </div>
        </aside>
      </div>

      <section className="ll1-13-check" aria-label="Check yourself: heavier Tiny Llama silhouette">
        <p className="ll1-13-check-prompt">Tiny Llama: tap the heavier silhouette.</p>

        <div className="ll1-13-sils">
          <button
            type="button"
            className={`ll1-13-sil${checkPick === "A" ? " ll1-is-picked" : ""}${
              wrongPickA ? " ll1-is-nudged" : ""
            }`}
            aria-pressed={checkPick === "A"}
            aria-label={`Silhouette A: emb, ${TINY.vocab} × ${TINY.dModel} = ${fmt(TINY.emb)}`}
            onClick={() => tapCheck("A")}
          >
            <span className="ll1-13-sil-art" aria-hidden="true">
              <RoughPaths
                paths={SIL_A_PATHS}
                viewBox="0 0 176 58"
                preserveAspectRatio="xMidYMid meet"
                className="ll1-13-sil-svg"
              />
            </span>
            <span className="ll1-13-sil-name">emb</span>
            <span className="ll1-13-sil-arith">
              {fmt(TINY.vocab)} × {fmt(TINY.dModel)} = {fmt(TINY.emb)}
            </span>
          </button>

          <button
            type="button"
            className={`ll1-13-sil${checkPick === "B" ? " ll1-is-picked" : ""}${
              solved ? " ll1-is-correct" : ""
            }`}
            aria-pressed={checkPick === "B"}
            aria-label={`Silhouette B: one layer's SwiGLU trio, 3 × ${TINY.dModel} × ${TINY.hidden} = ${fmt(TINY.layerFfn)}`}
            onClick={() => tapCheck("B")}
          >
            <span className="ll1-13-sil-art" aria-hidden="true">
              <RoughPaths
                paths={SIL_B_PATHS}
                viewBox="0 0 176 58"
                preserveAspectRatio="xMidYMid meet"
                className="ll1-13-sil-svg"
              />
              {solved && (
                <span className="ll1-13-sil-stamp">
                  <TickMark />
                </span>
              )}
            </span>
            <span className="ll1-13-sil-name">one layer&apos;s SwiGLU trio</span>
            <span className="ll1-13-sil-arith">
              3 × {fmt(TINY.dModel)} × {fmt(TINY.hidden)} = {fmt(TINY.layerFfn)}
            </span>
          </button>
        </div>

        {wrongPickA && (
          <div className="ll1-13-nudge">
            <svg
              aria-hidden="true"
              focusable="false"
              viewBox="0 0 38 28"
              className="ll1-13-nudge-arrow"
            >
              <path
                d="M4 24 C 10 15, 20 11, 33 7"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.9"
                strokeLinecap="round"
              />
              <path
                d="M25 4 34 7 29 14"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <span className="ll1-13-nudge-text">{CHECK_A_NUDGE}</span>
          </div>
        )}

        {solved && (
          <p className="ll1-13-reveal">
            <TickMark />
            <span>
              B. At Tiny size the trio weighs {fmt(TINY.layerFfn)} against emb&apos;s{" "}
              {fmt(TINY.emb)}. Flip to 8B and it reverses: emb {fmt(LLAMA3_8B.emb)} outweighs one
              layer&apos;s SwiGLU trio {fmt(LLAMA3_8B.layerFfn)}.
            </span>
          </p>
        )}

        <div className="ll1-sr-only" aria-live="polite">
          <span key={checkTick}>{checkAnnouncement}</span>
        </div>
      </section>

      <div className="ll1-prose">
        <p>
          Tiny Llama uses the same parts list as Llama 3, shrunk to fit a laptop: raw bytes, two
          layers, no biases, untied head.
        </p>
        <p>
          Weigh anything against anything. At Tiny size one SwiGLU trio outweighs the embedding
          table; at 8B, embeddings win.
        </p>
        <p className="ll1-bridge">
          Next, Lesson 2 opens part 1: each token id pulls one {TINY.dModel}-number row from emb.
        </p>
      </div>

      <section className="ll1-code" aria-label="Python: count_params for Tiny Llama and Llama 3 8B">
        <CodeBlock label="config.py" code={CONFIG_CODE} output={CONFIG_OUTPUT} highlightLines={[4, 7]} />
        <ul className="ll1-points">
          <li>
            <Py>emb = lm_head = vocab * C</Py> — untied head: two separate tables, both counted.
          </li>
          <li>
            <Py>layer = attn + ffn + 2 * C</Py> — norms are single vectors <code>g1</code> and{" "}
            <code>g2</code>, and Llama 3 has no biases.
          </li>
        </ul>
      </section>
    </div>
  );
}
