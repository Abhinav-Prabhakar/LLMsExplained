import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { TINY } from "../../data";
import { CodeBlock } from "../../kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import "./lesson.css";

const B = 2;
const T = 5;
const C = TINY.embd; // 64
const VOCAB = TINY.vocab; // 256

const IDS: number[][] = [
  [116, 104, 101, 32, 99],
  [99, 97, 116, 32, 115],
];
const LETTERS: string[][] = [
  ["t", "h", "e", "␣", "c"],
  ["c", "a", "t", "␣", "s"],
];

type StationId = "ids" | "lookup" | "matmul" | "softmax";

interface Station {
  id: StationId;
  name: string;
  shape: string;
  stamp: string;
  job: string;
  code: string[];
  note: string;
  live: string;
}

const STATIONS: Station[] = [
  {
    id: "ids",
    name: "IDs",
    shape: `(${B}, ${T})`,
    stamp: `(B, T) = (${B}, ${T})`,
    job: "Two prompts, five integer tags each.",
    code: ["ids = np.array([[116, 104, 101, 32, 99], [99, 97, 116, 32, 115]])"],
    note: "Plain integers: row numbers in the vocabulary. No meaning yet.",
    live: "Station 1, IDs: shape (2, 5). Five plain integers per prompt — addresses, not meaning yet.",
  },
  {
    id: "lookup",
    name: "Lookup",
    shape: `(${B}, ${T}, ${C})`,
    stamp: `(B, T, C) = (${B}, ${T}, ${C})`,
    job: "Each ID picks one 64-number row.",
    code: ["x = wte[ids]"],
    note: "Each of the ten IDs swaps for one row of `wte`, the embedding table.",
    live: "Station 2, Lookup: shape (2, 5, 64). Each ID picks one 64-number row.",
  },
  {
    id: "matmul",
    name: "Matmul",
    shape: `(${B}, ${T}, ${VOCAB})`,
    stamp: `(B, T, vocab) = (${B}, ${T}, ${VOCAB})`,
    job: "Every row is scored 256 ways.",
    code: ["logits = x @ wte.T"],
    note: "Each 64-number row is dotted with all 256 rows of `wte` — one raw score per possible next byte. In the full machine, two blocks rewrite the row before this stop; the shape is still `(B, T, 64)`. No bias on the tied head.",
    live: "Station 3, Matmul: shape (2, 5, 256). Every row is scored 256 ways.",
  },
  {
    id: "softmax",
    name: "Softmax",
    shape: `(${B}, ${T}, ${VOCAB})`,
    stamp: `(B, T, vocab) = (${B}, ${T}, ${VOCAB})`,
    job: "Scores become chances that add to one.",
    code: [
      "e = np.exp(logits - logits.max(-1, keepdims=True))",
      "probs = e / e.sum(-1, keepdims=True)",
    ],
    note: "Same shape, new meaning: every row of 256 is non-negative and sums to 1. Untrained, every slot sits near 1/256 ≈ 0.004; training is what makes one slot light up.",
    live: "Station 4, Softmax: shape (2, 5, 256). Scores become chances that add to one.",
  },
];

const RIBBON = [
  { code: "ids", shape: "(B, T)" },
  { code: "x", shape: "(B, T, C)" },
  { code: "logits", shape: "(B, T, vocab)" },
  { code: "probs", shape: "(B, T, vocab)" },
];

const STAMP_OPTIONS = [
  {
    label: "(1, 8, 64)",
    correct: false,
    feedback:
      "That's the parcel arriving. Matmul scores each 64-number row against 256 vocabulary rows.",
  },
  { label: "(1, 8, 256)", correct: true, feedback: "" },
  {
    label: "(8, 64)",
    correct: false,
    feedback: "You dropped the batch slot — one prompt still keeps its leading 1: `(1, …)`.",
  },
  {
    label: "(1, 256)",
    correct: false,
    feedback: "That squeezed out the 8 positions. Every position gets its own 256 scores.",
  },
];
const STAMP_RIGHT =
  "Stamped: `(B, T, vocab) = (1, 8, 256)`. Matmul adds a 256-score row per position; softmax keeps that shape.";

const PY_SHAPES = `import numpy as np

B, T, C, vocab = 2, 5, 64, 256
rng = np.random.default_rng(0)
wte = rng.normal(0, 0.02, (vocab, C))           # the embedding table (256, 64)
ids = np.array([[116, 104, 101, 32, 99],        # bytes for "the c"   (2, 5)
                [ 99,  97, 116, 32, 115]])      # bytes for "cat s"
x      = wte[ids]                               # (2, 5, 64)   lookup
logits = x @ wte.T                              # (2, 5, 256)  matmul
e      = np.exp(logits - logits.max(-1, keepdims=True))
probs  = e / e.sum(-1, keepdims=True)           # (2, 5, 256)  softmax
print(ids.shape, x.shape, logits.shape, probs.shape)
print(np.round(probs.sum(-1), 6).tolist())      # every row sums to 1
print(round(float(probs.max()), 4), "vs 1/256 =", round(1/256, 4))`;

const OUT_SHAPES = `(2, 5) (2, 5, 64) (2, 5, 256) (2, 5, 256)
[[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
0.004 vs 1/256 = 0.0039`;

function renderInline(text: string) {
  return text.split("`").map((part, i) =>
    i % 2 === 1 ? (
      <code className="l1-code-inline" key={i}>
        {part}
      </code>
    ) : (
      <span key={i}>{part}</span>
    )
  );
}

function StationDoodle({ id }: { id: StationId }) {
  if (id === "ids") {
    return (
      <div className="l1-doodle">
        <svg viewBox="0 0 100 72" aria-hidden="true" focusable="false">
          <path
            d="M20 68 V34 L50 16 L80 34 V68 Z"
            fill="#F4EEE0"
            stroke="#23201C"
            strokeWidth="2"
            strokeLinejoin="round"
          />
          <path
            d="M14 35 L50 13 L86 35"
            fill="none"
            stroke="#23201C"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <rect
            x="34"
            y="40"
            width="32"
            height="20"
            rx="4"
            fill="#2F5D8C"
            opacity="0.16"
            stroke="#2F5D8C"
            strokeWidth="1.8"
          />
          <rect x="42" y="47" width="16" height="19" rx="2" fill="#FFFDF7" stroke="#23201C" strokeWidth="1.5" />
          <line x1="60" y1="58" x2="68" y2="58" stroke="#C8462F" strokeWidth="1.8" strokeLinecap="round" />
          <text x="50" y="10" textAnchor="middle" className="l1-svg-hand" fontSize="12" fill="#6E675E">
            ticket window
          </text>
        </svg>
      </div>
    );
  }
  if (id === "lookup") {
    const cells = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 5; c++) {
        cells.push(
          <rect
            key={`${r}-${c}`}
            x={24 + c * 11}
            y={16 + r * 11}
            width="9"
            height="9"
            rx="1.2"
            fill={c === 2 ? "#BFE3C6" : "#FFFDF7"}
            stroke="#23201C"
            strokeWidth="1.1"
          />
        );
      }
    }
    return (
      <div className="l1-doodle">
        <svg viewBox="0 0 100 72" aria-hidden="true" focusable="false">
          <rect x="20" y="12" width="58" height="48" rx="3" fill="#E7D3AC" stroke="#23201C" strokeWidth="2" />
          {cells}
        </svg>
        <span className="l1-plaque">256 × 64</span>
      </div>
    );
  }
  if (id === "matmul") {
    return (
      <div className="l1-doodle">
        <svg viewBox="0 0 100 72" aria-hidden="true" focusable="false">
          <rect x="18" y="46" width="64" height="15" rx="3" fill="#E7D3AC" stroke="#23201C" strokeWidth="2" />
          <rect x="32" y="24" width="36" height="22" rx="3" fill="#C9A24B" stroke="#23201C" strokeWidth="2" />
          <rect x="42" y="10" width="16" height="14" rx="3" fill="#E7D3AC" stroke="#23201C" strokeWidth="1.8" />
          <line x1="26" y1="53.5" x2="74" y2="53.5" stroke="#6E675E" strokeWidth="1.4" strokeDasharray="3 3" />
          <line x1="26" y1="18" x2="36" y2="18" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
          <line x1="24" y1="24" x2="32" y2="24" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
        </svg>
        <span className="l1-gauge-label">64 → 256</span>
      </div>
    );
  }
  const envs = [];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 8; c++) {
      envs.push(
        <g key={`${r}-${c}`}>
          <rect
            x={22 + c * 7}
            y={16 + r * 10}
            width="5.4"
            height="7.6"
            rx="0.8"
            fill="#FFFDF7"
            stroke="#6E675E"
            strokeWidth="0.9"
          />
          <path
            d={`M${22 + c * 7} ${16 + r * 10} L${24.7 + c * 7} ${20 + r * 10} L${27.4 + c * 7} ${16 + r * 10}`}
            fill="none"
            stroke="#6E675E"
            strokeWidth="0.7"
          />
        </g>
      );
    }
  }
  return (
    <div className="l1-doodle">
      <svg viewBox="0 0 100 72" aria-hidden="true" focusable="false">
        <rect x="17" y="11" width="66" height="50" rx="3" fill="#F4EEE0" stroke="#23201C" strokeWidth="2" />
        {envs}
      </svg>
      <span className="l1-plaque l1-plaque-soft">256 envelopes</span>
    </div>
  );
}

function Ticks({ n, width = 120, height = 12 }: { n: number; width?: number; height?: number }) {
  const gap = width / n;
  const dense = n > 100;
  return (
    <svg
      className="l1-ticks"
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      aria-hidden="true"
      focusable="false"
    >
      {Array.from({ length: n }, (_, i) => (
        <line
          key={i}
          x1={((i + 0.5) * gap).toFixed(2)}
          y1={1}
          x2={((i + 0.5) * gap).toFixed(2)}
          y2={height - 1}
          stroke={dense ? "#2F5D8C" : "#6E675E"}
          strokeWidth={dense ? 0.42 : 0.8}
        />
      ))}
    </svg>
  );
}

function TagContents({ id }: { id: StationId }) {
  if (id === "ids") {
    return (
      <div className="l1-contents l1-contents-ids">
        <div className="l1-ids-grid">
          {IDS.map((row, r) => (
            <div className="l1-ids-row" key={r}>
              {row.map((value, c) => (
                <div className="l1-byte-cell" key={c}>
                  <span className="l1-byte-tag">
                    <span className="l1-hole-sm" aria-hidden="true" />
                    {value}
                  </span>
                  <span className={`l1-byte-letter${value === 32 ? " is-space" : ""}`}>
                    {LETTERS[r][c]}
                  </span>
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>
    );
  }
  if (id === "lookup") {
    return (
      <div className="l1-contents l1-contents-lookup">
        <div className="l1-lookup-rows" aria-hidden="true">
          {IDS[0].map((value, i) => (
            <div className="l1-lookup-row" key={i}>
              <span className="l1-mini-id">{value}</span>
              <svg className="l1-mini-arrow" viewBox="0 0 16 8" aria-hidden="true" focusable="false">
                <path
                  d="M1 4 H14 M10 1 L14 4 L10 7"
                  fill="none"
                  stroke="#2F5D8C"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <Ticks n={C} width={124} height={11} />
            </div>
          ))}
        </div>
        <p className="l1-diagram-label">each ID → one row of 64 numbers</p>
      </div>
    );
  }
  if (id === "matmul") {
    return (
      <div className="l1-contents l1-contents-matmul">
        <div className="l1-matmul-row" aria-hidden="true">
          <Ticks n={C} width={58} height={14} />
          <svg className="l1-mini-arrow" viewBox="0 0 16 8" aria-hidden="true" focusable="false">
            <path
              d="M1 4 H14 M10 1 L14 4 L10 7"
              fill="none"
              stroke="#2F5D8C"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="l1-gauge-pill">64 → 256</span>
          <svg className="l1-mini-arrow" viewBox="0 0 16 8" aria-hidden="true" focusable="false">
            <path
              d="M1 4 H14 M10 1 L14 4 L10 7"
              fill="none"
              stroke="#2F5D8C"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <Ticks n={VOCAB} width={98} height={14} />
        </div>
        <p className="l1-diagram-label">64 numbers scored against 256 rows</p>
      </div>
    );
  }
  return (
    <div className="l1-contents l1-contents-softmax">
      <div className="l1-softmax-top">
        <div className="l1-envelopes" aria-hidden="true">
          {Array.from({ length: VOCAB }, (_, i) => (
            <span className="l1-env" key={i} />
          ))}
        </div>
        <div className="l1-softmax-stamps">
          <span className="l1-seal-stamp">row sum = 1.000000</span>
          <span className="l1-oval-stamp">same shape, sharper numbers</span>
        </div>
      </div>
      <p className="l1-diagram-label l1-diagram-pencil">untrained: every slot ≈ 0.004</p>
    </div>
  );
}

export default function Ch1_2Tensors() {
  const reduced = usePrefersReducedMotion();
  const [station, setStation] = useState(0);
  const [stamped, setStamped] = useState(false);
  const [wrong, setWrong] = useState(false);
  const [impression, setImpression] = useState<string | null>(null);
  const [stampN, setStampN] = useState(0);
  const [stampMsg, setStampMsg] = useState("");
  const [stampKind, setStampKind] = useState<"idle" | "good" | "nudge">("idle");
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const timer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    []
  );

  const cur = STATIONS[station];

  const select = (i: number, focus = false) => {
    setStation(i);
    if (focus) tabRefs.current[i]?.focus();
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % STATIONS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp")
      next = (i - 1 + STATIONS.length) % STATIONS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = STATIONS.length - 1;
    if (next !== null) {
      e.preventDefault();
      select(next, true);
    }
  };

  const goNext = () => select(station === STATIONS.length - 1 ? 0 : station + 1);

  const pressStamp = (opt: (typeof STAMP_OPTIONS)[number]) => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
    setStampN((n) => n + 1);
    if (opt.correct) {
      setStamped(true);
      setWrong(false);
      setImpression(opt.label);
      setStampMsg(STAMP_RIGHT);
      setStampKind("good");
      return;
    }
    setStamped(false);
    setWrong(true);
    setStampMsg(opt.feedback);
    setStampKind("nudge");
    if (reduced) {
      setImpression(null);
    } else {
      setImpression(opt.label);
      timer.current = window.setTimeout(() => {
        setImpression((curLabel) => (curLabel === opt.label ? null : curLabel));
        timer.current = null;
      }, 850);
    }
  };

  return (
    <div className="l1-ch l1-tens">
      <p className="l1-handline l1-handline-top">Follow the parcel down the belt.</p>
      <p className="l1-gloss">tensor (n.): an array with a shape</p>

      <div className="l1-run">
        <div className="l1-rig">
          {/* station illustrations (wide only) */}
          <div className="l1-illus-row" aria-hidden="true">
            <div className="l1-illus l1-illus-lead" />
            {STATIONS.map((s, i) => (
              <div
                key={s.id}
                className={`l1-illus l1-illus-${s.id}${station === i ? " is-active" : ""}`}
              >
                <StationDoodle id={s.id} />
              </div>
            ))}
          </div>

          {/* belt band with station tabs */}
          <div className="l1-belt-band">
            <div className="l1-lead" aria-hidden="true">
              <svg className="l1-suitcases" viewBox="0 0 80 48">
                <g transform="translate(4, 9) rotate(-4 18 16)">
                  <rect x="4" y="6" width="30" height="26" rx="4" fill="#E7D3AC" stroke="#23201C" strokeWidth="2" />
                  <path d="M12 6 V2 h14 v4" fill="none" stroke="#23201C" strokeWidth="2" />
                  <line x1="4" y1="20" x2="34" y2="20" stroke="#C8462F" strokeWidth="2.4" />
                </g>
                <g transform="translate(34, 3) rotate(3 18 16)">
                  <rect x="4" y="6" width="30" height="26" rx="4" fill="#D9C49A" stroke="#23201C" strokeWidth="2" />
                  <path d="M12 6 V2 h14 v4" fill="none" stroke="#23201C" strokeWidth="2" />
                  <line x1="4" y1="20" x2="34" y2="20" stroke="#2F5D8C" strokeWidth="2.4" />
                </g>
              </svg>
            </div>

            <div role="tablist" aria-label="Belt stations" className="l1-tabs">
              {STATIONS.map((s, i) => (
                <button
                  key={s.id}
                  ref={(el) => {
                    tabRefs.current[i] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`l1-tab-${s.id}`}
                  aria-selected={station === i}
                  aria-controls="l1-tag-panel"
                  tabIndex={station === i ? 0 : -1}
                  className="l1-tab"
                  onClick={() => select(i)}
                  onKeyDown={(e) => onTabKey(e, i)}
                >
                  <span className="l1-here" aria-hidden="true">
                    ▲ you are here
                  </span>
                  <span className="l1-tab-name">{s.name}</span>
                  <span className="l1-tab-shape">{s.shape}</span>
                  <span className="l1-parcel" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>

          {/* dotted leaders + margin notes */}
          <div className="l1-leaders">
            <span className="l1-leader l1-leader-b">B = parcels</span>
            <span className="l1-leader l1-leader-t">T = tags per parcel</span>
            <span className="l1-two-blocks">
              <span className="l1-two-blocks-tape" aria-hidden="true" />
              two blocks sit between Lookup and Matmul — shape stays (B, T, 64)
            </span>
          </div>
        </div>

        {/* hanging manila tag */}
        <div className="l1-tag-zone">
          <div className="l1-tag-string" aria-hidden="true">
            <svg viewBox="0 0 64 36">
              <path
                d="M32 35 C 28 22, 20 10, 12 2 M32 35 C 36 22, 44 10, 52 2"
                fill="none"
                stroke="#6E675E"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div
            key={station}
            id="l1-tag-panel"
            role="tabpanel"
            aria-labelledby={`l1-tab-${cur.id}`}
            className="l1-tag"
          >
            <span className="l1-tag-hole" aria-hidden="true" />
            <span className="l1-tag-stamp">{cur.stamp}</span>
            <p className="l1-tag-job">{cur.job}</p>
            <div className="l1-tag-code">
              <span className="l1-tag-code-tape" aria-hidden="true" />
              <pre>
                <code>{cur.code.join("\n")}</code>
              </pre>
            </div>
            <TagContents id={cur.id} />
            <p className="l1-tag-note">{renderInline(cur.note)}</p>
          </div>
        </div>

        <div className="l1-next-row">
          <button type="button" className="doodle-btn l1-next-btn" onClick={goNext}>
            {station === STATIONS.length - 1 ? "Back to IDs" : "Next station →"}
          </button>
        </div>

        <p className="l1-sr" role="status" aria-live="polite">
          {cur.live}
        </p>
      </div>

      <div className="l1-prose">
        <p className="l1-para">
          Every stop changes values or shape, never secretly. Three shapes carry the whole course.
        </p>
        <div className="l1-ribbon" aria-label="Shape ribbon">
          {RIBBON.map((r, i) => (
            <span className="l1-ribbon-piece" key={r.code}>
              <span className={`l1-ribbon-item${station === i ? " is-active" : ""}`}>
                <code>{r.code}</code> <span className="l1-ribbon-shape">{r.shape}</span>
              </span>
              {i < RIBBON.length - 1 && (
                <span className="l1-ribbon-arrow" aria-hidden="true">
                  →
                </span>
              )}
            </span>
          ))}
        </div>
        <p className="l1-para">
          <code className="l1-code-inline">B</code> prompts ride together; each has{" "}
          <code className="l1-code-inline">T</code> positions. So{" "}
          <code className="l1-code-inline">(B, T, vocab)</code> holds one row of 256 next-token
          odds per position, per prompt.
        </p>
      </div>

      {/* say-the-shape stamp tray */}
      <div className="l1-check-stamp">
        <p className="l1-check-micro">Say the shape.</p>
        <p className="l1-check-prompt">
          One prompt of 8 tokens, 64-wide. Leaving Matmul: stamp its shape.
        </p>
        <div className="l1-stamp-layout">
          <div className={`l1-blank-tag${stamped ? " is-correct" : ""}`}>
            <span className="l1-tag-hole" aria-hidden="true" />
            <div className="l1-dotted-box">
              {impression ? (
                <span
                  key={stampN}
                  className={`l1-ink${stamped ? " is-correct" : " is-wrong"}`}
                >
                  {impression}
                </span>
              ) : (
                <span className="l1-blank-hint">( ___ )</span>
              )}
            </div>
            {wrong && !stamped && <span className="l1-try-again">try again</span>}
          </div>

          <div className="l1-stamp-tray" role="group" aria-label="Rubber stamps">
            {STAMP_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                className="l1-stamp-btn"
                aria-label={`Stamp ${opt.label}`}
                onClick={() => pressStamp(opt)}
              >
                <span className="l1-stamp-handle" aria-hidden="true" />
                <span className="l1-stamp-base">{opt.label}</span>
              </button>
            ))}
          </div>
        </div>
        <p
          className={`l1-feedback g-feedback${
            stampKind === "good"
              ? " g-feedback-good"
              : stampKind === "nudge"
                ? " g-feedback-nudge"
                : ""
          }`}
          role="status"
          aria-live="polite"
        >
          {renderInline(stampMsg)}
        </p>
      </div>

      <div className="l1-code-wrap">
        <CodeBlock
          label="gpt2/shapes.py"
          code={PY_SHAPES}
          output={OUT_SHAPES}
          highlightLines={[8, 9]}
        />
        <ul className="l1-code-notes">
          <li>
            <span className="l1-code-ref">line 8</span>
            <code className="l1-code-inline">x = wte[ids]</code>
            <span className="l1-note-hand">fancy indexing: every ID swaps for one row</span>
          </li>
          <li>
            <span className="l1-code-ref">line 9</span>
            <code className="l1-code-inline">logits = x @ wte.T</code>
            <span className="l1-note-hand">
              last axis 64 meets 64; out comes a new last axis of 256
            </span>
          </li>
        </ul>
      </div>

      <p className="l1-bridge">
        <svg viewBox="0 0 36 16" aria-hidden="true" focusable="false">
          <path
            d="M2 9 C 10 7, 20 9, 32 8 M 26 3 L 33 8 L 26 13"
            fill="none"
            stroke="#2F5D8C"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        That is the shape journey, minus two blocks in the middle. Time to meet the machine.
      </p>
    </div>
  );
}
