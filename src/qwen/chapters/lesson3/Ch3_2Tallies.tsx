import { useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughLine, roughRect } from "../../../lib/rough";
import { QWEN25_7B, TINY, fmt } from "../../data";
import {
  BIAS7B_SHARE,
  MintTick,
  NUDGES_32,
  PRESET_7B_ANNOUNCE,
  PRESET_TINY_ANNOUNCE,
  REVEAL_32,
  RoughPaths,
  TINY_SHARE,
} from "./parts";
import "./lesson.css";

const S32_CODE = `import numpy as np

L, V, d, nq, nkv, hd, h = 28, 152064, 3584, 28, 4, 128, 18944
bq, bk, bv = d, nkv * hd, nkv * hd                 # 3,584 + 512 + 512
per_layer = bq + bk + bv                           # bias numbers in one layer
attn = d * nq * hd + bq + 2 * (d * nkv * hd + bk) + d * d
layer = attn + 3 * d * h + 2 * d
total = 2 * V * d + d + L * layer
print("per layer:", [bq, bk, bv], "=", per_layer)
print("all 28 layers:", L * per_layer, "| share:", f"{L * per_layer / total:.4%}")
print("total:", total, "| tied:", total - V * d)`;

const S32_OUTPUT = `per layer: [3584, 512, 512] = 4608
all 28 layers: 129024 | share: 0.0017%
total: 7615616512 | tied: 7070619136`;

type Preset = "tiny" | "7b";

interface Rod {
  key: string;
  label: string;
  count: number;
  beads: number;
}

const RODS_7B: Rod[] = [
  { key: "bq", label: "Q", count: QWEN25_7B.biasQ, beads: 10 },
  { key: "bk", label: "K", count: QWEN25_7B.biasK, beads: 2 },
  { key: "bv", label: "V", count: QWEN25_7B.biasV, beads: 2 },
];

const RODS_TINY: Rod[] = [
  { key: "bq", label: "Q", count: TINY.biasQ, beads: 10 },
  { key: "bk", label: "K", count: TINY.biasK, beads: 5 },
  { key: "bv", label: "V", count: TINY.biasV, beads: 5 },
];

const KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "Clear", "0", "Enter"] as const;

function presetData(p: Preset) {
  if (p === "7b") {
    return {
      rods: RODS_7B,
      share: BIAS7B_SHARE,
      line1: `per layer: ${fmt(QWEN25_7B.biasQ)} + ${fmt(QWEN25_7B.biasK)} + ${fmt(QWEN25_7B.biasV)} = ${fmt(QWEN25_7B.biasLayer)}`,
      line2: `× ${QWEN25_7B.layers} layers = ${fmt(QWEN25_7B.biasTotal)}`,
      line3: `share: ${BIAS7B_SHARE} of ${fmt(QWEN25_7B.params)}`,
      line4: `tied: ${fmt(QWEN25_7B.tiedParams)} · saves ${fmt(QWEN25_7B.untiedExtra)}`,
    };
  }
  return {
    rods: RODS_TINY,
    share: TINY_SHARE,
    line1: `per layer: ${TINY.biasQ} + ${TINY.biasK} + ${TINY.biasV} = ${TINY.biasLayer}`,
    line2: `× ${TINY.layers} layers = ${TINY.biasTotal}`,
    line3: `share: ${TINY_SHARE} of ${fmt(TINY.params)}`,
    line4: `tied: ${fmt(TINY.tiedParams)} · saves ${fmt(TINY.untiedExtra)}`,
  };
}

function nudgeFor(v: number): string {
  if (v === 4608) return NUDGES_32.oneLayer;
  if (v === 128 || v === 256) return NUDGES_32.tiny;
  if (v === 3584 || v === 512 || v === 1024 || v === 4096) return NUDGES_32.part;
  return NUDGES_32.other;
}

export default function Ch3_2Tallies() {
  const [preset, setPreset] = useState<Preset>("7b");
  const [typed, setTyped] = useState("");
  const [solved, setSolved] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [live, setLive] = useState(PRESET_7B_ANNOUNCE);
  const revealRef = useRef<HTMLDivElement>(null);

  const data = presetData(preset);
  const display = solved && typed !== "" ? fmt(Number(typed)) : typed || "—";

  const paths = useMemo(
    () => ({
      abacus: roughRect(3, 3, 294, 176, {
        seed: "qw3-32-abacus",
        stroke: "#7a5a2a",
        strokeWidth: 3.2,
        roughness: 1.5,
      }),
      slate: roughRect(2, 2, 236, 150, {
        seed: "qw3-32-slate",
        stroke: "#cfc8b8",
        strokeWidth: 1.5,
        roughness: 1.6,
      }),
      keypad: roughLine(4, 4, 560, 5, {
        seed: "qw3-32-keypad",
        stroke: "#8a6a2f",
        strokeWidth: 2,
        roughness: 1.4,
      }),
    }),
    []
  );

  const choosePreset = (p: Preset) => {
    setPreset(p);
    setLive(p === "7b" ? PRESET_7B_ANNOUNCE : PRESET_TINY_ANNOUNCE);
  };

  const pressKey = (k: string) => {
    if (k === "Clear") {
      setTyped("");
      setSolved(false);
      setFeedback("");
      setLive("");
      return;
    }
    if (k === "Enter") {
      if (typed === "") {
        setSolved(false);
        setFeedback(NUDGES_32.empty);
        setLive(NUDGES_32.empty);
        return;
      }
      if (Number(typed) === QWEN25_7B.biasTotal) {
        setSolved(true);
        setFeedback(REVEAL_32);
        setLive(REVEAL_32);
        window.requestAnimationFrame(() => revealRef.current?.focus());
      } else {
        setSolved(false);
        const msg = nudgeFor(Number(typed));
        setFeedback(msg);
        setLive(msg);
      }
      return;
    }
    setLive("");
    setFeedback("");
    if (solved) {
      setSolved(false);
      setTyped(k);
      return;
    }
    setTyped((t) => (t.length >= 9 ? t : t + k));
  };

  return (
    <div className="qw3-32-wrap">
      <div className="qw3-32">
        <p className="qw3-hand qw3-32-handline">Three rods count the bias numbers.</p>

        <div className="qw3-32-top">
          <div className="qw3-32-preset" role="group" aria-label="Model preset">
            <button
              type="button"
              className={`qw3-32-plate${preset === "tiny" ? " is-on" : ""}`}
              aria-pressed={preset === "tiny"}
              onClick={() => choosePreset("tiny")}
            >
              <span className="qw3-32-platetext">Tiny</span>
              <span className="qw3-32-platestripe" aria-hidden="true" />
            </button>
            <button
              type="button"
              className={`qw3-32-plate${preset === "7b" ? " is-on" : ""}`}
              aria-pressed={preset === "7b"}
              onClick={() => choosePreset("7b")}
            >
              <span className="qw3-32-platetext">7B</span>
              <span className="qw3-32-platestripe" aria-hidden="true" />
            </button>
          </div>

          <div className="qw3-32-abacus">
            <div className="qw3-32-sign">Bias abacus</div>
            <div className="qw3-32-frame">
              <svg className="qw3-32-framesvg" viewBox="0 0 300 182" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                <RoughPaths paths={paths.abacus} />
              </svg>
              <div className="qw3-32-bracket">
                <span className="qw3-32-bracketlabel">one bias vector each</span>
              </div>
              <div className="qw3-32-rods">
                {data.rods.map((rod) => (
                  <div key={rod.key} className="qw3-32-rod">
                    <span className="qw3-32-rodname">{rod.key}</span>
                    <span className="qw3-32-rodcount">{fmt(rod.count)}</span>
                    <div className="qw3-32-rodstick" aria-hidden="true">
                      <span className="qw3-32-rodline" />
                      <div key={`${preset}-${rod.key}`} className="qw3-32-beads">
                        {Array.from({ length: rod.beads }, (_, i) => (
                          <span key={i} className="qw3-32-bead" />
                        ))}
                      </div>
                    </div>
                    <span className="qw3-32-rodlabel">{rod.label}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <p className="qw3-body qw3-32-body">
          Each rod holds one bias vector: <Py>bq</Py>, <Py>bk</Py>, <Py>bv</Py>. The Tiny preset sets
          64, 32, 32 — 128 per layer, 256 over two layers. The 7B preset sets 3,584, 512, 512 — 4,608
          per layer.
        </p>

        <div className="qw3-32-lower">
          <div className="qw3-32-slate">
            <svg className="qw3-32-slatesvg" viewBox="0 0 240 154" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughPaths paths={paths.slate} />
            </svg>
            <div className="qw3-32-slines">
              <span className="qw3-32-sline qw3-32-sline1">{data.line1}</span>
              <span className="qw3-32-sarrow" aria-hidden="true">
                <svg viewBox="0 0 44 16" focusable="false">
                  <path d="M2 3 C 12 3, 25 5, 36 11" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                  <path d="M28 11.6 L37 11.7 L33 5.4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </span>
              <span className="qw3-32-sline qw3-32-sline2">{data.line2}</span>
              <div className="qw3-32-srow3">
                <span className="qw3-32-sline qw3-32-sline3">{data.line3}</span>
                <span className="qw3-32-stamp" aria-hidden="true">{data.share}</span>
              </div>
              <span className="qw3-32-sline qw3-32-sline4">{data.line4}</span>
            </div>
          </div>

          <div className="qw3-32-keypad">
            <p className="qw3-32-prompt">
              Key in the total bias numbers across all 28 layers of 7B.
            </p>
            <div className="qw3-32-keyswrap">
              <div className={`qw3-32-display${solved ? " is-solved" : ""}`}>
                <span className="qw3-32-dlabel">Keyed total</span>
                <output className="qw3-32-dval" aria-live="off" aria-label="Keyed total">
                  {display}
                </output>
                {solved ? <MintTick className="qw3-32-dtick" /> : null}
              </div>
              <div className="qw3-32-keys" role="group" aria-label="Brass keypad">
                {KEYS.map((k) => (
                  <button
                    key={k}
                    type="button"
                    className={`qw3-32-key${k === "Enter" ? " is-enter" : ""}${
                      k === "Clear" ? " is-clear" : ""
                    }`}
                    onClick={() => pressKey(k)}
                  >
                    {k}
                  </button>
                ))}
              </div>
            </div>
            <div
              className={`qw3-32-feedback${solved ? " is-hit" : feedback ? " is-miss" : ""}`}
              ref={revealRef}
              tabIndex={-1}
            >
              {feedback ? (
                <>
                  {solved ? <MintTick className="qw3-feedback-tick" /> : null}
                  <span>{feedback}</span>
                </>
              ) : null}
            </div>
          </div>
        </div>

        <div className="qw3-32-shelf" aria-hidden="true">
          <svg viewBox="0 0 568 10" preserveAspectRatio="none" focusable="false">
            <RoughPaths paths={paths.keypad} />
          </svg>
        </div>

        <p className="qw3-body qw3-32-body">
          Over 28 layers that is 129,024 numbers: 0.0017% of 7B&apos;s 7,615,616,512 parameters. Small
          enough to miss, and trained on every layer.
        </p>

        <div className="qw3-32-code">
          <CodeBlock code={S32_CODE} label="3.2_bias_count.py" output={S32_OUTPUT} />
        </div>

        <p className="qw3-bridge">Next: walk one whole block, line by line.</p>

        <p className="qw3-sr" aria-live="polite">{live}</p>
      </div>
    </div>
  );
}
