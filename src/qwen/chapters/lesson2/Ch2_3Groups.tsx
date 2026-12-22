import { useRef, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { KV, QWEN25_7B, TINY, fmt } from "../../data";
import { SketchArrow, TickStamp } from "./parts";
import "./lesson.css";

type Mode = "tiny" | "7b";

const CFG: Record<
  Mode,
  { nq: number; nkv: number; g: number; headDim: number; pitch: string }
> = {
  tiny: { nq: TINY.heads, nkv: TINY.kvHeads, g: TINY.group, headDim: TINY.headDim, pitch: "94px" },
  "7b": {
    nq: QWEN25_7B.heads,
    nkv: QWEN25_7B.kvHeads,
    g: QWEN25_7B.group,
    headDim: QWEN25_7B.headDim,
    pitch: "80px",
  },
};

const BYTES_TEXT = fmt(KV.bytesPerToken7B);

const CODE = `import numpy as np

T, nq, nkv, hd = 2, 28, 4, 128
rng = np.random.default_rng(0)
q = rng.normal(size=(T, nq, hd))                    # (2, 28, 128)
k = rng.normal(size=(T, nkv, hd))                   # (2, 4, 128)
v = rng.normal(size=(T, nkv, hd))
k = np.repeat(k, nq // nkv, axis=1)                 # each KV head serves 7 queries
v = np.repeat(v, nq // nkv, axis=1)
s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)   # (28, 2, 2)
w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
out = np.einsum("hts,shd->thd", w, v)               # (2, 28, 128)
print(q.shape, k.shape, s.shape, out.shape)
print("repeat factor:", nq // nkv, "| 7B KV bytes/token:", 2 * 28 * nkv * hd * 2)`;

const OUT = `(2, 28, 128) (2, 28, 128) (28, 2, 2) (2, 28, 128)
repeat factor: 7 | 7B KV bytes/token: 57344`;

const CHECK_PROMPT = "Which KV wick feeds query head Q10 on Qwen2.5-7B?";

const CHECK_OPTIONS = [
  { label: "KV 0", nudge: "KV 0 feeds Q0–Q6; Q10 sits later." },
  { label: "KV 1", nudge: "" },
  { label: "KV 2", nudge: "KV 2 starts at Q14. Try one group earlier." },
  { label: "KV 3", nudge: "KV 3 starts at Q21. Q10 sits earlier." },
] as const;

const CORRECT_INDEX = 1;
const REVEAL = "Seven heads per wick: Q7–Q13 share KV 1.";

export default function Ch2_3Groups() {
  const [mode, setMode] = useState<Mode>("7b");
  const [selected, setSelected] = useState<number | null>(null);

  const [pick, setPick] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "idle" | "miss" | "hit"; text: string }>({
    kind: "idle",
    text: "",
  });
  const feedbackRef = useRef<HTMLParagraphElement>(null);

  const cfg = CFG[mode];
  const groups = Array.from({ length: cfg.nkv }, (_, k) =>
    Array.from({ length: cfg.g }, (_, i) => k * cfg.g + i)
  );
  const selectedGroup =
    selected !== null ? Math.floor(selected / cfg.g) : null;

  const readoutMain =
    selected === null
      ? "Tap a lantern"
      : mode === "7b"
        ? `Q${selected} ← KV ${selectedGroup} · group ${cfg.g} · ${BYTES_TEXT} B/token`
        : `Q${selected} ← KV ${selectedGroup} · group ${cfg.g}`;

  const shapeQ =
    mode === "7b"
      ? `q (2, ${cfg.nq}, ${cfg.headDim})`
      : `q (T, ${cfg.nq}, ${cfg.headDim})`;
  const shapeK =
    mode === "7b"
      ? `k (2, ${cfg.nkv}, ${cfg.headDim}) ×${cfg.g}`
      : `k (T, ${cfg.nkv}, ${cfg.headDim}) ×${cfg.g}`;

  const canopyStyle = {
    "--qw2-3-nkv": cfg.nkv,
    "--qw2-3-pitch": cfg.pitch,
  } as CSSProperties;

  const changeMode = (on: boolean) => {
    setMode(on ? "7b" : "tiny");
    setSelected(null);
  };

  const attempt = (index: number) => {
    setPick(index);
    if (index === CORRECT_INDEX) {
      setFeedback({ kind: "hit", text: REVEAL });
      feedbackRef.current?.focus();
    } else {
      setFeedback({ kind: "miss", text: CHECK_OPTIONS[index].nudge });
    }
  };

  const hit = feedback.kind === "hit";

  return (
    <div className="qw2-3">
      <p className="qw2-prose">
        Grouped attention saves memory without shrinking heads. Tiny Qwen keeps four query heads
        and two key/value heads, two queries per wick. Qwen2.5-7B scales up: {QWEN25_7B.heads}{" "}
        query heads and {QWEN25_7B.kvHeads} KV heads, seven queries per KV head. Before attention,
        each KV head is copied across its group. Fewer KV heads mean a smaller KV cache.
      </p>

      <section className="qw2-3-scene" aria-label="Grouped-query attention canopy">
        <div
          className={`qw2-3-canopy${mode === "tiny" ? " is-tiny" : ""}`}
          style={canopyStyle}
        >
          <span className="qw2-3-upright qw2-3-upl" aria-hidden="true" />
          <span className="qw2-3-upright qw2-3-upr" aria-hidden="true" />
          <span className="qw2-3-eave" aria-hidden="true" />

          {mode === "tiny" && (
            <p className="qw2-3-tinynote">Tiny: 2 queries per wick</p>
          )}

          <div className="qw2-3-tagrow" aria-hidden="true">
            {groups.map((_, k) => (
              <span
                key={k}
                className={`qw2-3-eavetag${
                  selected !== null && selectedGroup === k ? " is-lit" : ""
                }`}
              >
                KV {k}
              </span>
            ))}
          </div>

          <div className="qw2-3-cords">
            {groups.map((qs, k) => {
              const isGroupSelected = selected !== null && selectedGroup === k;
              const groupStyle = {
                "--qw2-3-tagx": `${((k + 0.5) / cfg.nkv) * 100}%`,
              } as CSSProperties;
              return (
                <div
                  key={k}
                  className={`qw2-3-group${isGroupSelected ? " is-lit" : ""}`}
                  style={groupStyle}
                >
                  <span
                    className="qw2-3-cord"
                    aria-hidden="true"
                    style={{
                      height: `calc(64px + ${k} * var(--qw2-3-pitch))`,
                    }}
                  />
                  <div className="qw2-3-toprow">
                    <span
                      className={`qw2-3-blocktag${
                        isGroupSelected ? " is-lit" : ""
                      }`}
                    >
                      KV {k}
                    </span>
                    {k === 0 && mode === "7b" && (
                      <span className="qw2-3-wicknote" aria-hidden="true">
                        <SketchArrow className="qw2-3-wickarrow" />
                        <span>one wick feeds seven lanterns</span>
                      </span>
                    )}
                    {mode === "7b" && (
                      <span className="qw2-3-groupnote" aria-hidden="true">
                        7 queries, 1 KV head
                      </span>
                    )}
                  </div>
                  <div className="qw2-3-bracket">
                    <svg
                      className="qw2-3-pencil"
                      viewBox="0 0 100 20"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                    >
                      <path
                        d="M4 1 C 2 6 3 14 1 19 M96 1 C 98 6 97 14 99 19 M4 2 C 30 0.5 60 2 96 1 M3 18 C 34 19.5 64 18 97 19"
                        fill="none"
                        stroke="#2f5d8c"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        vectorEffect="non-scaling-stroke"
                      />
                    </svg>
                    <div className="qw2-3-lanterns">
                      {qs.map((q) => (
                        <button
                          key={q}
                          type="button"
                          className={`qw2-3-lantern${
                            selected === q ? " is-sel" : ""
                          }`}
                          aria-pressed={selected === q}
                          aria-label={`Q${q} on KV ${k}`}
                          onClick={() => setSelected(q)}
                        >
                          <span className="qw2-3-pod" aria-hidden="true">
                            <span className="qw2-3-q">{`Q${q}`}</span>
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="qw2-3-rail">
          <div className="qw2-3-modelctl">
            <span className="qw2-3-ctl-label">model</span>
            <div className="qw2-3-toggle">
              <Toggle
                id="qw2-3-model"
                label="model"
                checked={mode === "7b"}
                onChange={changeMode}
                offText="Tiny · 4 Q / 2 KV"
                onText="7B · 28 Q / 4 KV"
              />
            </div>
          </div>

          <div className="qw2-3-readwrap">
            <div
              className="qw2-3-readoutstrip"
              role="group"
              aria-label="Selected query head readout"
            >
              <p className="qw2-3-readmain">{readoutMain}</p>
              {selected !== null && (
                <p className="qw2-3-shapes">
                  <ShapeTag tone="blue">{shapeQ}</ShapeTag>
                  <ShapeTag tone="red">{shapeK}</ShapeTag>
                </p>
              )}
            </div>
            {mode === "7b" && (
              <span className="qw2-3-readnote">{BYTES_TEXT} bytes per token</span>
            )}
          </div>

          <button
            type="button"
            className="doodle-btn qw2-3-clear"
            onClick={() => setSelected(null)}
          >
            Clear
          </button>
        </div>

        <div className="qw2-3-check">
          <div className="qw2-3-checkhead">
            <p className="qw2-3-check-prompt">{CHECK_PROMPT}</p>
            <span className="qw2-3-helper">heads numbered 0–27</span>
          </div>
          <div className="qw2-3-pulltags" role="group" aria-label="Choose a KV wick">
            {CHECK_OPTIONS.map((opt, i) => {
              const isPicked = pick === i;
              const isHit = hit && pick === i;
              return (
                <button
                  key={opt.label}
                  type="button"
                  className={`qw2-3-pulltag${isPicked ? " is-picked" : ""}${
                    isHit ? " is-correct" : ""
                  }`}
                  aria-pressed={isPicked}
                  onClick={() => attempt(i)}
                >
                  <span className="qw2-3-stub" aria-hidden="true" />
                  <span className="qw2-3-tagbody">
                    <span>{opt.label}</span>
                    {isHit && <TickStamp className="qw2-3-pullstamp" />}
                  </span>
                </button>
              );
            })}
          </div>
          <p
            ref={feedbackRef}
            tabIndex={-1}
            aria-live="polite"
            className={`qw2-3-feedback${
              feedback.kind === "miss"
                ? " is-miss"
                : feedback.kind === "hit"
                  ? " is-hit"
                  : ""
            }`}
          >
            {feedback.text}
          </p>
        </div>
      </section>

      <section className="qw2-code" aria-label="Python: grouped-query attention">
        <CodeBlock label="2.3_gqa7.py" code={CODE} output={OUT} />
      </section>
    </div>
  );
}
