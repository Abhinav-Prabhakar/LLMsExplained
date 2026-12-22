import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { TINY, QWEN25_7B, fmt } from "../../data";
import { Live, RoughPaths, Tick } from "./parts";
import "./lesson.css";

type Preset = "Tiny" | "7B" | "custom";
type TagKey = "v" | "emb" | "tied";

const V_MIN = TINY.vocab;
const V_MAX = QWEN25_7B.vocab;
const D_MIN = TINY.dModel;
const D_MAX = QWEN25_7B.dModel;

const CHECK_TAGS: { key: TagKey; label: string }[] = [
  { key: "v", label: fmt(QWEN25_7B.vocab) },
  { key: "emb", label: fmt(QWEN25_7B.lmHead) },
  { key: "tied", label: fmt(QWEN25_7B.tiedParams) },
];

const NUDGE: Record<Exclude<TagKey, "emb">, string> = {
  v: "That's the vocabulary, rows only. Multiply by 3,584.",
  tied: "That's the whole 7B total when the signs are tied.",
};
const REVEAL = `Untied, lm_head is its own ${fmt(QWEN25_7B.vocab)} × ${fmt(
  QWEN25_7B.dModel
)} table: ${fmt(QWEN25_7B.lmHead)} numbers. Tying would save that much.`;
const LIVE_HIT = `Exit tag ${fmt(QWEN25_7B.lmHead)}: untied, lm_head is its own ${fmt(
  QWEN25_7B.vocab
)} × ${fmt(QWEN25_7B.dModel)} table; tying would save that much.`;

const COUNT_PY = `V, d, L, nq, nkv, hd, h = 152064, 3584, 28, 28, 4, 128, 18944
emb = V * d
head = V * d                                       # untied lm_head
attn = d * nq * hd + nq * hd + 2 * (d * nkv * hd + nkv * hd) + d * d
layer = attn + 3 * d * h + 2 * d
total = emb + head + d + L * layer
print("emb:", emb, "| head:", head, "| layer:", layer)
print("total:", total)
print("if tied:", total - head, "| saved:", head)
print("bf16 bytes:", total * 2, "=", round(total * 2 / 1e9, 2), "GB")`;

const COUNT_OUT = `emb: 544997376 | head: 544997376 | layer: 233057792
total: 7615616512
if tied: 7070619136 | saved: 544997376
bf16 bytes: 15231233024 = 15.23 GB`;

const archFrame = (seed: string) => [
  ...roughRect(14, 22, 12, 194, {
    seed: `${seed}-pole-l`,
    stroke: "#9b7a45",
    strokeWidth: 3.4,
    roughness: 1.4,
    fill: "#d8bf8a",
  }),
  ...roughRect(164, 22, 12, 194, {
    seed: `${seed}-pole-r`,
    stroke: "#9b7a45",
    strokeWidth: 3.4,
    roughness: 1.4,
    fill: "#d8bf8a",
  }),
  ...roughRect(4, 13, 182, 13, {
    seed: `${seed}-beam`,
    stroke: "#9b7a45",
    strokeWidth: 3,
    roughness: 1.4,
    fill: "#d8bf8a",
  }),
  ...roughLine(16, 30, 36, 22, {
    seed: `${seed}-lash-1`,
    stroke: "#6b4f2a",
    strokeWidth: 1.6,
    roughness: 1.4,
  }),
  ...roughLine(154, 22, 174, 30, {
    seed: `${seed}-lash-2`,
    stroke: "#6b4f2a",
    strokeWidth: 1.6,
    roughness: 1.4,
  }),
];
const ARCH_L = archFrame("qw4-2-arch-l");
const ARCH_R = archFrame("qw4-2-arch-r");
const EXIT_RING = roughEllipse(90, 30, 174, 52, {
  seed: "qw4-2-ring",
  stroke: "#c8462f",
  strokeWidth: 2.1,
  roughness: 1.6,
});
const SAVED_RING = roughEllipse(75, 12, 142, 20, {
  seed: "qw4-2-savedring",
  stroke: "#c8462f",
  strokeWidth: 1.9,
  roughness: 1.6,
});
const TAG_LOOP = roughEllipse(14, 8, 22, 12, {
  seed: "qw4-2-tagloop",
  stroke: "#6e675e",
  strokeWidth: 1.5,
  roughness: 1.2,
});
const SAVED_ARROW = roughLine(3, 20, 27, 4, {
  seed: "qw4-2-savedarrow",
  stroke: "#6e675e",
  strokeWidth: 1.7,
  roughness: 1.4,
});

export default function Ch4_2Head() {
  const [tied, setTied] = useState<boolean>(false);
  const [vocab, setVocab] = useState<number>(QWEN25_7B.vocab);
  const [d, setD] = useState<number>(QWEN25_7B.dModel);
  const [preset, setPreset] = useState<Preset>("7B");
  const [checkPick, setCheckPick] = useState<TagKey | null>(null);
  const [solved, setSolved] = useState(false);
  const [live, setLive] = useState({ text: "", seq: 0 });
  const revealRef = useRef<HTMLParagraphElement>(null);

  const tableCount = vocab * d;

  const presetData =
    preset === "7B"
      ? {
          layer: QWEN25_7B.layer,
          untied: QWEN25_7B.params,
          tied: QWEN25_7B.tiedParams,
          saved: QWEN25_7B.untiedExtra,
          bf16Bytes: QWEN25_7B.bf16Bytes as number | null,
          bf16GB: QWEN25_7B.bf16GB as number | null,
        }
      : preset === "Tiny"
        ? {
            layer: TINY.layer,
            untied: TINY.params,
            tied: TINY.tiedParams,
            saved: TINY.untiedExtra,
            bf16Bytes: null as number | null,
            bf16GB: null as number | null,
          }
        : null;

  useEffect(() => {
    if (solved && checkPick === "emb") {
      revealRef.current?.focus({ preventScroll: true });
    }
  }, [solved, checkPick]);

  const announce = (text: string) => setLive((p) => ({ text, seq: p.seq + 1 }));

  const onTie = (next: boolean) => {
    setTied(next);
    announce(
      next
        ? `Signs tied: lm_head reuses embedding; ${fmt(tableCount)} numbers saved.`
        : `Signs untied: lm_head keeps its own ${fmt(tableCount)} numbers.`
    );
  };

  const onVocab = (next: number) => {
    setVocab(next);
    setPreset("custom");
    announce(`vocab ${fmt(next)}, d ${fmt(d)}: each table ${fmt(next * d)} numbers.`);
  };

  const onD = (next: number) => {
    setD(next);
    setPreset("custom");
    announce(`vocab ${fmt(vocab)}, d ${fmt(next)}: each table ${fmt(vocab * next)} numbers.`);
  };

  const choosePreset = (p: "Tiny" | "7B") => {
    const v = p === "Tiny" ? TINY.vocab : QWEN25_7B.vocab;
    const dm = p === "Tiny" ? TINY.dModel : QWEN25_7B.dModel;
    const total = p === "Tiny" ? TINY.params : QWEN25_7B.params;
    setVocab(v);
    setD(dm);
    setPreset(p);
    announce(`Preset ${p}: ${fmt(v)} × ${fmt(dm)}, untied total ${fmt(total)}.`);
  };

  const reset = () => {
    setTied(false);
    setVocab(QWEN25_7B.vocab);
    setD(QWEN25_7B.dModel);
    setPreset("7B");
    announce("Signs untied: lm_head keeps its own 544,997,376 numbers.");
  };

  const onTag = (key: TagKey) => {
    setCheckPick(key);
    if (key === "emb") {
      setSolved(true);
      announce(LIVE_HIT);
      return;
    }
    const label = key === "v" ? fmt(QWEN25_7B.vocab) : fmt(QWEN25_7B.tiedParams);
    announce(`Exit tag ${label}: ${NUDGE[key]}`);
  };

  const fbText =
    checkPick === null ? "" : checkPick === "emb" ? REVEAL : NUDGE[checkPick];
  const fbClass =
    checkPick === null ? "" : checkPick === "emb" ? " qw4-fb-good" : " qw4-fb-nudge";

  const dimLine = `${fmt(vocab)} × ${fmt(d)}`;

  return (
    <section className="qw4-scene qw4-2" aria-label="The untied exit head">
      <p className="qw4-prose">
        At the lane&apos;s entrance hangs the embedding table; at the exit hangs <Py>lm_head</Py>.
        Qwen2.5-7B keeps the two untied: two 152,064 × 3,584 cloths, 544,997,376 numbers each.
        Tie the signs and the exit reuses the entrance table, saving one table. Untied, the 7B
        frame holds 7,615,616,512 numbers; tied, 7,070,619,136. In bf16, 15.23 GB.
      </p>

      <div className={`qw4-2-stage${tied ? " is-tied" : ""}`}>
        <div className="qw4-2-lane">
          <div className="qw4-2-arch qw4-2-arch-l">
            <svg
              className="qw4-2-archsvg"
              viewBox="0 0 190 225"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {ARCH_L.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill={p.fill}
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            <span className="qw4-2-archlantern" aria-hidden="true">
              <i />
            </span>
            <div className="qw4-2-board qw4-2-board-l">
              <span className="qw4-2-name">embedding</span>
              <span className="qw4-2-dim">{dimLine}</span>
              <span className="qw4-2-count">{fmt(tableCount)}</span>
            </div>
          </div>

          <div className="qw4-2-mid">
            <svg
              className="qw4-2-ropesvg"
              viewBox="0 0 140 130"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <path
                className="qw4-2-rope qw4-2-rope-slack"
                d="M 2 44 C 30 92, 110 92, 138 44"
                fill="none"
                stroke="#b08955"
                strokeWidth="6"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
              <path
                className="qw4-2-rope qw4-2-rope-slack qw4-2-rope-fiber"
                d="M 2 50 C 30 98, 110 98, 138 50"
                fill="none"
                stroke="#8a6a3e"
                strokeWidth="2"
                strokeLinecap="round"
                strokeDasharray="7 6"
                vectorEffect="non-scaling-stroke"
              />
              <path
                className="qw4-2-rope qw4-2-rope-taut"
                d="M 2 52 C 38 58, 102 58, 138 52"
                fill="none"
                stroke="#b08955"
                strokeWidth="6"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
              <path
                className="qw4-2-rope qw4-2-rope-taut qw4-2-rope-fiber"
                d="M 2 58 C 38 64, 102 64, 138 58"
                fill="none"
                stroke="#8a6a3e"
                strokeWidth="2"
                strokeLinecap="round"
                strokeDasharray="7 6"
                vectorEffect="non-scaling-stroke"
              />
              <path
                className="qw4-2-linkdash"
                d="M 2 78 C 36 108, 104 108, 138 78"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeDasharray="5 6"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
            <div className="qw4-2-tie">
              <span className="qw4-2-tietitle">tie the signs</span>
              <Toggle
                id="qw4-2-tie"
                label="tie the signs"
                checked={tied}
                onChange={onTie}
                offText="untied"
                onText="tied"
              />
            </div>
            {tied && <span className="qw4-2-bracket">same table</span>}
          </div>

          <div className="qw4-2-arch qw4-2-arch-r">
            <svg
              className="qw4-2-archsvg"
              viewBox="0 0 190 225"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              {ARCH_R.map((p, i) => (
                <path
                  key={i}
                  d={p.d}
                  fill={p.fill}
                  stroke={p.stroke}
                  strokeWidth={p.strokeWidth}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
            <span className="qw4-2-archlantern" aria-hidden="true">
              <i />
            </span>
            <div className="qw4-2-board qw4-2-board-r">
              <span className="qw4-2-name">lm_head</span>
              {tied && <span className="qw4-2-reuses">tied · reuses embedding</span>}
              <span className="qw4-2-dim">{dimLine}</span>
              {tied ? (
                <span className="qw4-2-sametable">same table</span>
              ) : (
                <span className="qw4-2-countwrap">
                  <span className="qw4-2-count">{fmt(tableCount)}</span>
                  <svg
                    className="qw4-2-ring"
                    viewBox="0 0 180 60"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    {EXIT_RING.map((p, i) => (
                      <path
                        key={i}
                        d={p.d}
                        fill="none"
                        stroke={p.stroke}
                        strokeWidth={p.strokeWidth}
                        strokeLinecap="round"
                        vectorEffect="non-scaling-stroke"
                      />
                    ))}
                  </svg>
                </span>
              )}
              <span className="qw4-2-pintag">{tied ? "same table" : "second table"}</span>
            </div>
          </div>
        </div>

        <div className="qw4-2-formula">
          <span className="qw4-2-formula-text">
            {fmt(vocab)} <span className="qw4-2-hl">× {fmt(d)}</span> = {fmt(tableCount)}
          </span>
        </div>

        <div className="qw4-2-rail">
          <div className="qw4-2-sliders">
            <Slider
              id="qw4-2-vocab"
              label="vocab"
              min={V_MIN}
              max={V_MAX}
              step={256}
              value={vocab}
              onChange={onVocab}
              minLabel={fmt(V_MIN)}
              maxLabel={fmt(V_MAX)}
              valueText={`vocab ${fmt(vocab)}`}
            />
            <Slider
              id="qw4-2-d"
              label="d"
              min={D_MIN}
              max={D_MAX}
              step={64}
              value={d}
              onChange={onD}
              minLabel={fmt(D_MIN)}
              maxLabel={fmt(D_MAX)}
              valueText={`d ${fmt(d)}`}
            />
          </div>

          <div className="qw4-2-presets" role="group" aria-label="Presets">
            <button
              type="button"
              className={`qw4-2-preset${preset === "Tiny" ? " is-active" : ""}`}
              aria-pressed={preset === "Tiny"}
              onClick={() => choosePreset("Tiny")}
            >
              Tiny
            </button>
            <button
              type="button"
              className={`qw4-2-preset${preset === "7B" ? " is-active" : ""}`}
              aria-pressed={preset === "7B"}
              onClick={() => choosePreset("7B")}
            >
              7B
            </button>
            <button type="button" className="qw4-btn qw4-2-reset" onClick={reset}>
              Reset
            </button>
          </div>

          <div className="qw4-2-tariff">
            <span className="qw4-2-tariff-clip" aria-hidden="true" />
            <span className="qw4-2-tariff-head">
              {preset === "custom" ? "custom shape" : `${preset} active`}
            </span>
            {presetData ? (
              <ul className="qw4-2-tariff-rows">
                <li>
                  <span>layer</span>
                  <b>{fmt(presetData.layer)}</b>
                </li>
                <li className={!tied ? "is-active" : ""}>
                  <span>untied total</span>
                  <b>{fmt(presetData.untied)}</b>
                </li>
                <li className={tied ? "is-active" : ""}>
                  <span>tied</span>
                  <b>{fmt(presetData.tied)}</b>
                </li>
                <li className={tied ? "is-ringed" : ""}>
                  <span>saved</span>
                  <b className="qw4-2-savedval">
                    {fmt(presetData.saved)}
                    {tied && (
                      <svg
                        className="qw4-2-savedring"
                        viewBox="0 0 150 24"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                        focusable="false"
                      >
                        {SAVED_RING.map((p, i) => (
                          <path
                            key={i}
                            d={p.d}
                            fill="none"
                            stroke={p.stroke}
                            strokeWidth={p.strokeWidth}
                            strokeLinecap="round"
                            vectorEffect="non-scaling-stroke"
                          />
                        ))}
                      </svg>
                    )}
                  </b>
                  <svg
                    className="qw4-2-savedarrow"
                    viewBox="0 0 30 24"
                    aria-hidden="true"
                    focusable="false"
                  >
                    {SAVED_ARROW.map((p, i) => (
                      <path
                        key={i}
                        d={p.d}
                        fill="none"
                        stroke={p.stroke}
                        strokeWidth={p.strokeWidth}
                        strokeLinecap="round"
                      />
                    ))}
                    <path
                      d="M 21 2 L 28 4 L 23 10"
                      fill="none"
                      stroke="#6e675e"
                      strokeWidth="1.7"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </li>
                {presetData.bf16Bytes !== null && presetData.bf16GB !== null && (
                  <li>
                    <span>bf16</span>
                    <b>
                      {fmt(presetData.bf16Bytes)} B = {presetData.bf16GB.toFixed(2)} GB
                    </b>
                  </li>
                )}
              </ul>
            ) : (
              <ul className="qw4-2-tariff-rows">
                <li>
                  <span>each table</span>
                  <b>{fmt(tableCount)}</b>
                </li>
                <li>
                  <span>2 ×</span>
                  <b>= {fmt(2 * tableCount)}</b>
                </li>
              </ul>
            )}
            <MarginNote tone="pencil" className="qw4-2-tariffnote">
              tied saves one table
            </MarginNote>
          </div>
        </div>
      </div>

      <div className="qw4-2-check">
        <p className="qw4-check-prompt">On 7B, untied, tap the exit sign&apos;s count.</p>
        <div className="qw4-2-tagcol" role="group" aria-label="Exit count tags">
          {CHECK_TAGS.map((t) => {
            const hit = solved && t.key === "emb";
            return (
              <button
                key={t.key}
                type="button"
                className={`qw4-2-tag${hit ? " is-solved" : ""}${
                  checkPick === t.key && !hit ? " is-picked" : ""
                }`}
                aria-pressed={hit ? true : undefined}
                onClick={() => onTag(t.key)}
              >
                <svg
                  className="qw4-2-tagloop"
                  viewBox="0 0 28 16"
                  aria-hidden="true"
                  focusable="false"
                >
                  <RoughPaths paths={TAG_LOOP} viewBox="0 0 28 16" />
                </svg>
                <span className="qw4-2-taglabel">{t.label}</span>
                {hit && <Tick className="qw4-2-tagtick" />}
              </button>
            );
          })}
        </div>
        <p ref={revealRef} tabIndex={-1} className={`qw4-fb qw4-2-fb${fbClass}`}>
          {fbText}
        </p>
        <Live text={live.text} seq={live.seq} />
      </div>

      <CodeBlock
        code={COUNT_PY}
        label="4.2_count_7b.py"
        output={COUNT_OUT}
        className="qw4-code"
      />
    </section>
  );
}
