import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { GPT2_SMALL, TINY } from "../../data";
import { CodeBlock } from "../../kit/CodeBlock";
import { Py } from "../../kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import "./lesson.css";

/* ------------------------------------------------------------------ */
/* Numbers, all derived from TINY / GPT2_SMALL                         */
/* ------------------------------------------------------------------ */

const V = TINY.vocab;
const CTX = TINY.block;
const C = TINY.embd;
const H = TINY.mlp;
const LAYERS = TINY.layers;

const LN = 2 * C; // 128
const C_ATTN = 3 * C * C + 3 * C; // 12,480
const C_PROJ = C * C + C; // 4,160
const C_FC = C * H + H; // 16,640
const MLP_PROJ = H * C + C; // 16,448
const BLOCK_ONE = 2 * LN + C_ATTN + C_PROJ + C_FC + MLP_PROJ; // 49,984
const BLOCKS = LAYERS * BLOCK_ONE; // 99,968
const WTE = V * C; // 16,384
const WPE = CTX * C; // 4,096
const TOTAL = WTE + WPE + BLOCKS + LN; // 120,576
const KIB = Math.round((TOTAL * 4) / 1024); // 471
const RATIO = Math.round(GPT2_SMALL.params / TOTAL); // 1,032

const fmt = (n: number) => n.toLocaleString("en-US");

/* ------------------------------------------------------------------ */
/* Parts data                                                          */
/* ------------------------------------------------------------------ */

type PartId = "wte" | "wpe" | "block" | "lnf" | "head";
type LedgerKey = "wte" | "wpe" | "block" | "lnf";

export interface LessonPart {
  id: PartId;
  name: string;
  shape: string;
  arithmetic: string;
  countLabel?: string;
  countSpoken: string;
  jobHand: string;
  jobBody: string;
  lessonBadge: string;
  ledgerKey?: LedgerKey;
  blueprintShape: string;
}

export const LESSON_PARTS: LessonPart[] = [
  {
    id: "wte",
    name: "wte",
    shape: "(256, 64)",
    arithmetic: `256 × 64 = ${fmt(WTE)}`,
    countLabel: `${fmt(WTE)} parameters`,
    countSpoken: `${fmt(WTE)} parameters`,
    jobHand: "One 64-number row per byte.",
    jobBody: "The embedding table. Row `id` holds the 64 numbers that stand for byte `id`.",
    lessonBadge: "Built in Lesson 2",
    ledgerKey: "wte",
    blueprintShape: `256 × 64 = ${fmt(WTE)}`,
  },
  {
    id: "wpe",
    name: "wpe",
    shape: "(64, 64)",
    arithmetic: `64 × 64 = ${fmt(WPE)}`,
    countLabel: `${fmt(WPE)} parameters`,
    countSpoken: `${fmt(WPE)} parameters`,
    jobHand: "One 64-number row per seat.",
    jobBody:
      "Position embeddings. Row `t` is added to the token at position `t` so word order matters.",
    lessonBadge: "Built in Lesson 2",
    ledgerKey: "wpe",
    blueprintShape: `64 × 64 = ${fmt(WPE)}`,
  },
  {
    id: "block",
    name: "2 × block",
    shape: "(B, T, 64) → (B, T, 64)",
    arithmetic: `one block ${fmt(BLOCK_ONE)}, two ${fmt(BLOCKS)}`,
    countLabel: `${fmt(BLOCKS)} parameters`,
    countSpoken: `${fmt(BLOCKS)} parameters`,
    jobHand: "Attention reads; MLP thinks; both add back.",
    jobBody: `Two identical-shaped blocks. Each has its own weights. Sub-rows: \`ln_1\` 128 · \`c_attn\` 64×192+192 = ${fmt(C_ATTN)} · \`c_proj\` 64×64+64 = ${fmt(C_PROJ)} · \`ln_2\` 128 · \`c_fc\` 64×256+256 = ${fmt(C_FC)} · \`mlp.c_proj\` 256×64+64 = ${fmt(MLP_PROJ)}. Total per block ${fmt(BLOCK_ONE)}.`,
    lessonBadge: "Built in Lessons 3–4",
    ledgerKey: "block",
    blueprintShape: `2 × ${fmt(BLOCK_ONE)} = ${fmt(BLOCKS)}`,
  },
  {
    id: "lnf",
    name: "ln_f",
    shape: "gamma (64,) + beta (64,)",
    arithmetic: `64 + 64 = ${fmt(LN)}`,
    countLabel: `${fmt(LN)} parameters`,
    countSpoken: `${fmt(LN)} parameters`,
    jobHand: "Final centring and scaling.",
    jobBody:
      "Final LayerNorm before the last read-out: one learned shift and scale per 64-wide feature.",
    lessonBadge: "Built in Lesson 4",
    ledgerKey: "lnf",
    blueprintShape: `${fmt(LN)}`,
  },
  {
    id: "head",
    name: "tied head",
    shape: "(64, 256) = wte.T",
    arithmetic: "+0 parameters",
    countSpoken: "+0 parameters",
    jobHand: "Scores every byte. Reuses wte.",
    jobBody:
      "No new matrix and no bias: the final 64-number row is dotted with all 256 rows of `wte`, giving `logits (B, T, 256)` for softmax.",
    lessonBadge: "Built in Lesson 4; scaled up in Lesson 6",
    blueprintShape: "+0",
  },
];

const PART_BY_ID: Record<PartId, LessonPart> = Object.fromEntries(
  LESSON_PARTS.map((p) => [p.id, p])
) as Record<PartId, LessonPart>;

export const LESSON_ROUTE = [
  { n: "01", lesson: 1, text: "01 Next token · the one job" },
  { n: "02", lesson: 2, text: "02 Vectors · rows, seats, LayerNorm, residual adds" },
  { n: "03", lesson: 3, text: "03 Attention · who looks at whom" },
  { n: "04", lesson: 4, text: "04 Block · read, think, add, tie the head" },
  { n: "05", lesson: 5, text: "05 Training · loss, backprop, AdamW, real run" },
  { n: "06", lesson: 6, text: "06 Generate · sampling, KV cache, dial up to GPT-2 124M" },
];

const DEFAULT_TRAY = `Whole machine — ${fmt(TOTAL)} parameters · 0 trained`;

function partAria(p: LessonPart): string {
  const badge = p.lessonBadge.charAt(0).toLowerCase() + p.lessonBadge.slice(1);
  return `${p.name}, ${p.countSpoken}, ${badge}`;
}

/* ------------------------------------------------------------------ */
/* Python snippet                                                      */
/* ------------------------------------------------------------------ */

const PY_CONFIG = `def count_params(cfg):
    V, T, C, H, L = (cfg[k] for k in ("vocab", "ctx", "embd", "mlp", "layers"))
    ln = 2 * C                                   # gamma + beta per LayerNorm
    block = 2 * ln + (C * 3*C + 3*C) + (C * C + C) + (C * H + H) + (H * C + C)
    parts = {"wte": V*C, "wpe": T*C, "blocks": L*block, "ln_f": ln}
    return parts, sum(parts.values())

tiny = dict(vocab=256, ctx=64, embd=64, mlp=256, layers=2)
gpt2 = dict(vocab=50257, ctx=1024, embd=768, mlp=3072, layers=12)
parts, total = count_params(tiny)
per_block = parts["blocks"] // tiny["layers"]
print(parts, "per block:", per_block)   # wte 16384, wpe 4096, blocks 99968, ln_f 128
print("Tiny GPT-2:", total)             # 120576
print("GPT-2 small:", count_params(gpt2)[1])  # 124439808 (tied head adds 0)`;

const OUT_CONFIG = `{'wte': 16384, 'wpe': 4096, 'blocks': 99968, 'ln_f': 128} per block: 49984
Tiny GPT-2: 120576
GPT-2 small: 124439808`;

/* ------------------------------------------------------------------ */
/* Small render helpers                                                */
/* ------------------------------------------------------------------ */

function Rich({ text }: { text: string }) {
  return (
    <>
      {text.split("`").map((part, i) =>
        i % 2 === 1 ? (
          <code className="l1-code-inline" key={i}>
            {part}
          </code>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </>
  );
}

function RedTick() {
  return (
    <svg
      className="l1-red-tick"
      viewBox="0 0 14 12"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M1.5 6.5 L5 10 L12.5 1.5"
        fill="none"
        stroke="#C8462F"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function TotalPlate({ visited }: { visited: Set<LedgerKey> }) {
  const term = (key: LedgerKey, text: string) => (
    <span className={`l1-ledger-term${visited.has(key) ? " is-ticked" : ""}`}>
      <span className="l1-tick-slot" aria-hidden="true">
        {visited.has(key) && <RedTick />}
      </span>
      <span>{text}</span>
    </span>
  );
  return (
    <aside className="l1-total-plate" aria-label="Parameter total">
      <p className="l1-total-title">
        TOTAL <strong>{fmt(TOTAL)}</strong> PARAMETERS
      </p>
      <p className="l1-ledger" aria-label="Parameter ledger">
        {term("wte", `wte ${fmt(WTE)}`)} <span className="l1-ledger-op">+</span>{" "}
        {term("wpe", `wpe ${fmt(WPE)}`)} <span className="l1-ledger-op">+</span>{" "}
        {term("block", `2 × ${fmt(BLOCK_ONE)}`)} <span className="l1-ledger-op">+</span>{" "}
        {term("lnf", `ln_f ${fmt(LN)}`)} <span className="l1-ledger-op">=</span>{" "}
        <strong className="l1-ledger-total">{fmt(TOTAL)}</strong>
      </p>
      <p className="l1-total-check">
        {fmt(WTE)} + {fmt(WPE)} + {fmt(BLOCKS)} + {fmt(LN)} = {fmt(TOTAL)}
      </p>
      <p className="l1-total-compare">
        GPT-2 small: {fmt(GPT2_SMALL.params)} — about {fmt(RATIO)}× bigger
      </p>
      <p className="l1-total-kib">{KIB} KiB in float32</p>
    </aside>
  );
}

/* ------------------------------------------------------------------ */
/* Wide SVG blueprint (608 × 480)                                      */
/* ------------------------------------------------------------------ */

function WideBlueprint({ activeId }: { activeId: PartId | null }) {
  const cls = (id: PartId) => `l1-bp-part${activeId === id ? " is-active" : ""}`;

  const drawers = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 4; c++) {
      const x = 33 + c * 16.5;
      const y = 75 + r * 19;
      drawers.push(
        <g key={`${r}-${c}`}>
          <rect
            x={x}
            y={y}
            width="14"
            height="15"
            rx="1.2"
            fill={r % 2 === 0 ? "#F4EEE0" : "#EAF0F3"}
            stroke="#2F5D8C"
            strokeWidth="0.9"
          />
          <circle cx={x + 7} cy={y + 10} r="1.3" fill="#6E675E" />
        </g>
      );
    }
  }

  const seats = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const n = r * 8 + c;
      const x = 128 + c * 9;
      const y = 74 + r * 18.5;
      seats.push(
        <g key={n}>
          <rect
            x={x}
            y={y}
            width="7.4"
            height="14.5"
            rx="1"
            fill={n % 9 === 0 ? "#F6E7B8" : "#FBF7EE"}
            stroke="#2F5D8C"
            strokeWidth="0.8"
          />
          {(c === 0 || c === 7) && (
            <text
              x={x + 3.7}
              y={y + 9.5}
              textAnchor="middle"
              fontSize="4.7"
              fontFamily="ui-monospace, monospace"
              fill="#6E675E"
            >
              {n}
            </text>
          )}
        </g>
      );
    }
  }

  const blockRows = ["ln_1", "c_attn", "c_proj", "ln_2", "c_fc", "mlp.c_proj"];

  return (
    <>
      {/* dotted assembly line + snap notches */}
      <line
        x1="8"
        y1="168"
        x2="600"
        y2="168"
        stroke="#2F5D8C"
        strokeWidth="1.2"
        strokeDasharray="3 5"
        opacity="0.6"
      />
      {[110, 212, 348, 450].map((x) => (
        <g key={x} stroke="#6E675E" strokeWidth="1.3" fill="none">
          <path d={`M ${x - 4} 168 L ${x} 164 L ${x + 4} 168 L ${x} 172 Z`} />
          <line x1={x} y1="154" x2={x} y2="160" />
          <line x1={x} y1="176" x2={x} y2="182" />
        </g>
      ))}

      {/* 1 — wte drawer cabinet */}
      <g className={cls("wte")}>
        <ellipse className="l1-bp-halo" cx="64" cy="150" rx="52" ry="104" />
        <text x="64" y="52" textAnchor="middle" className="l1-svg-name">
          wte
        </text>
        <rect
          x="28"
          y="68"
          width="72"
          height="160"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {drawers}
        <text x="64" y="254" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          {PART_BY_ID.wte.blueprintShape}
        </text>
        <text x="64" y="274" textAnchor="middle" className="l1-svg-hand" fontSize="13.2" fill="#6E675E">
          one row per byte
        </text>
      </g>

      {/* 2 — wpe numbered seat stamps */}
      <g className={cls("wpe")}>
        <ellipse className="l1-bp-halo" cx="162" cy="150" rx="52" ry="104" />
        <text x="162" y="52" textAnchor="middle" className="l1-svg-name">
          wpe
        </text>
        <rect
          x="122"
          y="68"
          width="80"
          height="160"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {seats}
        <text x="162" y="254" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          {PART_BY_ID.wpe.blueprintShape}
        </text>
        <text x="162" y="274" textAnchor="middle" className="l1-svg-hand" fontSize="13.2" fill="#6E675E">
          one row per seat
        </text>
      </g>

      {/* 3 — 2 × block cutaway */}
      <g className={cls("block")}>
        <ellipse className="l1-bp-halo" cx="280" cy="154" rx="72" ry="108" />
        <text x="278" y="52" textAnchor="middle" className="l1-svg-name">
          2 × block
        </text>
        <rect
          x="238"
          y="82"
          width="98"
          height="152"
          rx="4"
          fill="#ECE8DC"
          stroke="#2F5D8C"
          strokeWidth="1.4"
          strokeDasharray="4 3"
        />
        <rect
          x="224"
          y="68"
          width="100"
          height="152"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {blockRows.map((label, i) => {
          const y = 73 + i * 23;
          return (
            <g key={label}>
              <rect
                x="230"
                y={y}
                width="88"
                height="19"
                rx="2"
                fill={i % 2 === 0 ? "#F4EEE0" : "#EAF0F3"}
                stroke="#2F5D8C"
                strokeWidth="1"
              />
              <text
                x="274"
                y={y + 12}
                textAnchor="middle"
                className="l1-svg-mono"
                fontSize="8.6"
                fill="#23201C"
              >
                {label}
              </text>
            </g>
          );
        })}
        <text
          x="340"
          y="88"
          className="l1-svg-hand"
          fontSize="15"
          fill="#C8462F"
          transform="rotate(6 340 88)"
        >
          ×2
        </text>
        <text x="278" y="254" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          {PART_BY_ID.block.blueprintShape}
        </text>
      </g>

      {/* 4 — ln_f ruler plate */}
      <g className={cls("lnf")}>
        <ellipse className="l1-bp-halo" cx="406" cy="150" rx="42" ry="102" />
        <text x="406" y="52" textAnchor="middle" className="l1-svg-name">
          ln_f
        </text>
        <rect
          x="374"
          y="68"
          width="64"
          height="160"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        <rect
          x="382"
          y="78"
          width="48"
          height="140"
          rx="2"
          fill="#F4EEE0"
          stroke="#2F5D8C"
          strokeWidth="1"
        />
        {Array.from({ length: 19 }, (_, i) => {
          const y = 82 + i * 7.4;
          return (
            <g key={i} stroke="#2F5D8C" strokeWidth="1">
              <line x1="376" y1={y} x2={i % 2 === 0 ? 384 : 381} y2={y} />
              <line x1="436" y1={y} x2={i % 2 === 0 ? 428 : 431} y2={y} />
            </g>
          );
        })}
        <line
          x1="406"
          y1="84"
          x2="406"
          y2="212"
          stroke="#6E675E"
          strokeWidth="1"
          strokeDasharray="2 3"
        />
        <text x="394" y="158" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          γ
        </text>
        <text x="418" y="158" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          β
        </text>
        <text x="406" y="254" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          {PART_BY_ID.lnf.blueprintShape}
        </text>
      </g>

      {/* 5 — tied head ghost + output */}
      <g className={cls("head")}>
        <ellipse className="l1-bp-halo" cx="512" cy="160" rx="82" ry="106" />
        <text x="493" y="20" textAnchor="middle" className="l1-svg-hand" fontSize="13.2" fill="#2F5D8C">
          <tspan x="493" dy="0">
            same table,
          </tspan>
          <tspan x="493" dy="15">
            read backwards
          </tspan>
        </text>
        <text x="493" y="54" textAnchor="middle" className="l1-svg-name">
          tied head
        </text>
        <rect
          x="464"
          y="68"
          width="58"
          height="160"
          rx="4"
          fill="rgba(251,247,238,0.55)"
          stroke="#2F5D8C"
          strokeWidth="1.8"
          strokeDasharray="5 4"
        />
        {Array.from({ length: 7 }, (_, r) => (
          <line
            key={r}
            x1="472"
            y1={82 + r * 20}
            x2="514"
            y2={82 + r * 20}
            stroke="#2F5D8C"
            strokeWidth="1.1"
            strokeDasharray="3 4"
            opacity="0.7"
          />
        ))}
        <circle
          cx="493"
          cy="250"
          r="15"
          fill="none"
          stroke="#C8462F"
          strokeWidth="1.6"
          transform="rotate(-7 493 250)"
        />
        <text x="493" y="256" textAnchor="middle" className="l1-svg-hand" fontSize="17" fill="#A43B27">
          +0
        </text>

        <rect
          x="528"
          y="102"
          width="72"
          height="58"
          rx="3"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="1.4"
        />
        <text x="564" y="118" textAnchor="middle" className="l1-svg-mono" fontSize="8" fill="#23201C">
          logits
        </text>
        <text x="564" y="131" textAnchor="middle" className="l1-svg-mono" fontSize="7.8" fill="#23201C">
          (B, T, 256)
        </text>
        <text x="564" y="147" textAnchor="middle" className="l1-svg-hand" fontSize="11.5" fill="#2F5D8C">
          → softmax
        </text>
        <path
          d="M 546 102 C 546 78, 524 62, 500 66"
          fill="none"
          stroke="#2F5D8C"
          strokeWidth="1.7"
          strokeLinecap="round"
          markerEnd="url(#l1-bp-arrow)"
        />
      </g>

      {/* ghost outline of the assembled machine, bottom left */}
      <g
        className="l1-bp-ghost"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="1.3"
        strokeDasharray="4 4"
        opacity="0.72"
      >
        <rect x="18" y="374" width="40" height="78" rx="3" />
        {Array.from({ length: 4 }, (_, r) => (
          <line key={r} x1="24" y1={384 + r * 17} x2="52" y2={384 + r * 17} />
        ))}
        <rect x="76" y="374" width="42" height="78" rx="3" />
        <line x1="76" y1="400" x2="118" y2="400" />
        <line x1="76" y1="426" x2="118" y2="426" />
        <rect x="134" y="374" width="14" height="78" rx="2" />
        <rect x="164" y="374" width="36" height="78" rx="3" />
        <path d="M 60 410 H 72 M 68 406 L 72 410 L 68 414" strokeDasharray="none" />
        <path d="M 120 410 H 132 M 128 406 L 132 410 L 128 414" strokeDasharray="none" />
        <path d="M 150 410 H 162 M 158 406 L 162 410 L 158 414" strokeDasharray="none" />
        <path d="M 214 402 C 238 396, 238 368, 202 374" strokeDasharray="3 4" />
        <path d="M 203 370 L 198 374 L 204 377" strokeDasharray="none" />
      </g>
    </>
  );
}

/* ------------------------------------------------------------------ */
/* Mid SVG blueprint (320 × 340)                                       */
/* ------------------------------------------------------------------ */

function MidBlueprint({ activeId }: { activeId: PartId | null }) {
  const cls = (id: PartId) => `l1-bp-part${activeId === id ? " is-active" : ""}`;
  const blockRows = ["ln_1", "c_attn", "c_proj", "ln_2", "c_fc", "mlp.c_proj"];

  const drawers = [];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 9; c++) {
      const x = 23 + c * 13.5;
      const y = 33 + r * 15;
      drawers.push(
        <rect
          key={`${r}-${c}`}
          x={x}
          y={y}
          width="11.5"
          height="12"
          rx="1"
          fill={r % 2 === 0 ? "#F4EEE0" : "#EAF0F3"}
          stroke="#2F5D8C"
          strokeWidth="0.8"
        />
      );
    }
  }

  const seats = [];
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 10; c++) {
      seats.push(
        <rect
          key={`${r}-${c}`}
          x={177 + c * 12}
          y={33 + r * 12.4}
          width="10"
          height="10"
          rx="1"
          fill={(r + c) % 7 === 0 ? "#F6E7B8" : "#FBF7EE"}
          stroke="#2F5D8C"
          strokeWidth="0.75"
        />
      );
    }
  }

  return (
    <>
      <line
        x1="160"
        y1="10"
        x2="160"
        y2="332"
        stroke="#2F5D8C"
        strokeWidth="1.1"
        strokeDasharray="3 5"
        opacity="0.5"
      />
      <path
        d="M 156 118 L 160 122 L 164 118 M 156 208 L 160 212 L 164 208 M 156 260 L 160 264 L 164 260"
        fill="none"
        stroke="#2F5D8C"
        strokeWidth="1.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* wte */}
      <g className={cls("wte")}>
        <ellipse className="l1-bp-halo" cx="83" cy="66" rx="72" ry="44" />
        <rect
          x="18"
          y="28"
          width="130"
          height="68"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {drawers}
        <text x="83" y="113" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          wte · {fmt(WTE)}
        </text>
      </g>

      {/* wpe */}
      <g className={cls("wpe")}>
        <ellipse className="l1-bp-halo" cx="237" cy="66" rx="72" ry="44" />
        <rect
          x="172"
          y="28"
          width="130"
          height="68"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {seats}
        <text x="237" y="113" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          wpe · {fmt(WPE)}
        </text>
      </g>

      {/* 2 × block */}
      <g className={cls("block")}>
        <ellipse className="l1-bp-halo" cx="160" cy="166" rx="112" ry="50" />
        <rect
          x="66"
          y="136"
          width="190"
          height="62"
          rx="4"
          fill="#ECE8DC"
          stroke="#2F5D8C"
          strokeWidth="1.2"
          strokeDasharray="4 3"
        />
        <rect
          x="56"
          y="128"
          width="190"
          height="62"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {blockRows.map((label, i) => {
          const col = i % 2;
          const row = Math.floor(i / 2);
          return (
            <g key={label}>
              <rect
                x={61 + col * 91}
                y={133 + row * 17.5}
                width="85"
                height="15"
                rx="2"
                fill={i % 2 === 0 ? "#F4EEE0" : "#EAF0F3"}
                stroke="#2F5D8C"
                strokeWidth="0.9"
              />
              <text
                x={103.5 + col * 91}
                y={144 + row * 17.5}
                textAnchor="middle"
                className="l1-svg-mono"
                fontSize="8.3"
                fill="#23201C"
              >
                {label}
              </text>
            </g>
          );
        })}
        <text x="253" y="128" className="l1-svg-hand" fontSize="14" fill="#C8462F">
          ×2
        </text>
        <text x="160" y="212" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          2 × block · {fmt(BLOCKS)}
        </text>
      </g>

      {/* ln_f */}
      <g className={cls("lnf")}>
        <ellipse className="l1-bp-halo" cx="160" cy="240" rx="96" ry="22" />
        <rect
          x="72"
          y="224"
          width="176"
          height="32"
          rx="4"
          fill="#FBF7EE"
          stroke="#2F5D8C"
          strokeWidth="2"
        />
        {Array.from({ length: 13 }, (_, i) => {
          const x = 80 + i * 13;
          return (
            <g key={i} stroke="#2F5D8C" strokeWidth="1">
              <line x1={x} y1="225" x2={x} y2={i % 2 === 0 ? 232 : 229} />
              <line x1={x} y1="255" x2={x} y2={i % 2 === 0 ? 248 : 251} />
            </g>
          );
        })}
        <text x="160" y="242" textAnchor="middle" className="l1-svg-hand" fontSize="15" fill="#23201C">
          ln_f · {fmt(LN)}
        </text>
      </g>

      {/* tied head */}
      <g className={cls("head")}>
        <ellipse className="l1-bp-halo" cx="176" cy="298" rx="96" ry="34" />
        <rect
          x="90"
          y="270"
          width="50"
          height="58"
          rx="4"
          fill="rgba(251,247,238,0.55)"
          stroke="#2F5D8C"
          strokeWidth="1.7"
          strokeDasharray="5 4"
        />
        {Array.from({ length: 3 }, (_, r) => (
          <line
            key={r}
            x1="97"
            y1={282 + r * 17}
            x2="133"
            y2={282 + r * 17}
            stroke="#2F5D8C"
            strokeWidth="1"
            strokeDasharray="3 4"
          />
        ))}
        <text x="156" y="288" className="l1-svg-hand" fontSize="15" fill="#23201C">
          tied head · +0
        </text>
        <text x="156" y="305" className="l1-svg-mono" fontSize="8.8" fill="#2F5D8C">
          logits → softmax
        </text>
        <path
          d="M 156 312 C 146 305, 136 292, 132 276"
          fill="none"
          stroke="#2F5D8C"
          strokeWidth="1.5"
          markerEnd="url(#l1-bp-arrow-mid)"
        />
      </g>
    </>
  );
}

/* ------------------------------------------------------------------ */
/* OrderSlips — drag / tap-swap / keyboard assembly check              */
/* ------------------------------------------------------------------ */

const SLIPS = [
  { id: "A", short: "wte + wpe", text: "wte[ids] + wpe — pull rows, add seat stamps" },
  { id: "B", short: "2 × block", text: "2 × block — attention + MLP, twice" },
  { id: "C", short: "ln_f", text: "ln_f — final LayerNorm" },
  { id: "D", short: "tied head", text: "h @ wte.T — tied head scores all 256 bytes" },
  { id: "E", short: "softmax", text: "softmax — 256 odds that sum to 1" },
] as const;

type SlipId = (typeof SLIPS)[number]["id"];

const SLIP_BY_ID: Record<SlipId, (typeof SLIPS)[number]> = Object.fromEntries(
  SLIPS.map((s) => [s.id, s])
) as Record<SlipId, (typeof SLIPS)[number]>;

const CORRECT_ORDER: SlipId[] = ["A", "B", "C", "D", "E"];
const INITIAL_ORDER: SlipId[] = ["D", "A", "E", "B", "C"];

const NUDGES = {
  dBeforeB: "The blocks rewrite the 64-number row before the tied head scores it.",
  cBeforeB: "`ln_f` is the final coat: it runs once, after both blocks.",
  eBeforeD: "Softmax turns scores into odds — the tied head makes the scores first.",
  aAfterB: "Seat stamps are added on the way in, before any block reads the row.",
  generic:
    "Check the blueprint assembly line: rows and seat stamps first, then blocks, then `ln_f`, then scores, then odds.",
} as const;

const ASSEMBLED_TEXT =
  "Assembled. That is the whole forward pass: Lessons 2 to 4 build each slip, Lesson 5 trains them, Lesson 6 turns odds into text.";

function nudgesFor(order: SlipId[]): Partial<Record<SlipId, string>> {
  const pos = (id: SlipId) => order.indexOf(id);
  const out: Partial<Record<SlipId, string>> = {};
  if (pos("D") < pos("B")) out.D = NUDGES.dBeforeB;
  if (pos("C") < pos("B")) out.C = NUDGES.cBeforeB;
  if (pos("E") < pos("D")) out.E = NUDGES.eBeforeD;
  if (pos("A") > pos("B")) out.A = NUDGES.aAfterB;
  const misplaced = order.filter((id, i) => CORRECT_ORDER[i] !== id);
  const genericId = misplaced.find((id) => !out[id]);
  if (genericId) out[genericId] = NUDGES.generic;
  return out;
}

interface DragState {
  id: SlipId;
  pointerId: number;
  startX: number;
  startY: number;
  active: boolean;
  centers: { x: number; y: number }[];
  originIdx: number;
  target: number;
}

function OrderSlips() {
  const [order, setOrder] = useState<SlipId[]>(INITIAL_ORDER);
  const [picked, setPicked] = useState<SlipId | null>(null);
  const [hasMoved, setHasMoved] = useState(false);
  const [announce, setAnnounce] = useState("");
  const [checkAnnounce, setCheckAnnounce] = useState("");
  const [dragVisual, setDragVisual] = useState<{
    id: SlipId;
    dx: number;
    dy: number;
    target: number;
  } | null>(null);

  const originRef = useRef<{ order: SlipId[]; index: number } | null>(null);
  const slipRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const focusAfterRef = useRef<SlipId | null>(null);
  const suppressClickRef = useRef(false);
  const dragRef = useRef<DragState | null>(null);

  const nudges = useMemo(() => nudgesFor(order), [order]);
  const correct = order.every((id, i) => id === CORRECT_ORDER[i]);

  useEffect(() => {
    const id = focusAfterRef.current;
    if (!id) return;
    focusAfterRef.current = null;
    slipRefs.current[id]?.focus({ preventScroll: true });
  }, [order]);

  const commitOrder = (next: SlipId[], message: string) => {
    setOrder(next);
    setHasMoved(true);
    setAnnounce(message);
    if (next.every((id, i) => id === CORRECT_ORDER[i])) {
      setCheckAnnounce(ASSEMBLED_TEXT);
    } else {
      const nextNudges = nudgesFor(next);
      const firstNudge = next.map((id) => nextNudges[id]).find(Boolean) ?? "";
      setCheckAnnounce(firstNudge);
    }
  };

  const pickSlip = (id: SlipId) => {
    const idx = order.indexOf(id);
    originRef.current = { order: [...order], index: idx };
    setPicked(id);
    setAnnounce(`pickup: ${SLIP_BY_ID[id].short}, position ${idx + 1} of 5`);
  };

  const dropSlip = (id: SlipId) => {
    const idx = order.indexOf(id);
    originRef.current = null;
    setPicked(null);
    setAnnounce(`dropped: ${SLIP_BY_ID[id].short}, position ${idx + 1} of 5`);
  };

  const swapSlips = (pickedId: SlipId, otherId: SlipId) => {
    const a = order.indexOf(pickedId);
    const b = order.indexOf(otherId);
    if (a === b) return;
    const next = [...order];
    next[a] = otherId;
    next[b] = pickedId;
    originRef.current = null;
    setPicked(null);
    focusAfterRef.current = pickedId;
    commitOrder(next, `swapped: ${SLIP_BY_ID[pickedId].short}, position ${b + 1} of 5`);
  };

  const onClickSlip = (id: SlipId) => {
    if (suppressClickRef.current) {
      suppressClickRef.current = false;
      return;
    }
    if (picked === null) {
      pickSlip(id);
    } else if (picked === id) {
      dropSlip(id);
    } else {
      swapSlips(picked, id);
    }
  };

  const moveByKey = (id: SlipId, idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= order.length) return;
    const next = [...order];
    next[idx] = order[target];
    next[target] = id;
    focusAfterRef.current = id;
    commitOrder(next, `moved to position ${target + 1}`);
  };

  const onSlipKey = (e: KeyboardEvent<HTMLButtonElement>, id: SlipId, idx: number) => {
    if (picked !== null && e.key === "Escape") {
      e.preventDefault();
      const origin = originRef.current;
      const next = origin ? [...origin.order] : [...order];
      const short = SLIP_BY_ID[id].short;
      const originIdx = next.indexOf(id);
      originRef.current = null;
      setPicked(null);
      if (next.join("") !== order.join("")) {
        focusAfterRef.current = id;
        commitOrder(next, `cancelled: ${short} back at position ${originIdx + 1} of 5`);
      } else {
        setAnnounce(`cancelled: ${short} back at position ${originIdx + 1} of 5`);
      }
      return;
    }
    if (picked === id) {
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        moveByKey(id, idx, -1);
      } else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        e.preventDefault();
        moveByKey(id, idx, 1);
      }
    }
  };

  const onSlipPointerDown = (e: ReactPointerEvent<HTMLButtonElement>, id: SlipId) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const idx = order.indexOf(id);
    const centers = order.map((sid) => {
      const el = slipRefs.current[sid];
      if (!el) return { x: 0, y: 0 };
      const rect = el.getBoundingClientRect();
      return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    });
    dragRef.current = {
      id,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      active: false,
      centers,
      originIdx: idx,
      target: idx,
    };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      /* pointer capture is a progressive enhancement */
    }
  };

  const onSlipPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d || d.pointerId !== e.pointerId) return;
    const rawDx = e.clientX - d.startX;
    const rawDy = e.clientY - d.startY;
    if (!d.active) {
      if (Math.hypot(rawDx, rawDy) < 6) return;
      d.active = true;
      originRef.current = null;
      setPicked(null);
      setAnnounce(
        `pickup: ${SLIP_BY_ID[d.id].short}, position ${d.originIdx + 1} of 5`
      );
    }
    e.preventDefault();
    const base = d.centers[d.originIdx] ?? d.centers[0];
    const cx = base.x + rawDx;
    const cy = base.y + rawDy;
    let best = d.originIdx;
    let bestDist = Infinity;
    d.centers.forEach((pt, i) => {
      const dist = (pt.x - cx) * (pt.x - cx) + (pt.y - cy) * (pt.y - cy);
      if (dist < bestDist) {
        bestDist = dist;
        best = i;
      }
    });
    d.target = best;
    setDragVisual({ id: d.id, dx: rawDx, dy: rawDy, target: best });
  };

  const onSlipPointerUp = (e: ReactPointerEvent<HTMLButtonElement>, id: SlipId) => {
    const d = dragRef.current;
    if (!d || d.pointerId !== e.pointerId || d.id !== id) return;
    dragRef.current = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      /* ignore */
    }
    if (!d.active) {
      setDragVisual(null);
      return;
    }
    suppressClickRef.current = true;
    window.setTimeout(() => {
      suppressClickRef.current = false;
    }, 90);
    setDragVisual(null);
    const short = SLIP_BY_ID[id].short;
    if (d.target !== d.originIdx) {
      const next = [...order];
      const [moved] = next.splice(d.originIdx, 1);
      next.splice(d.target, 0, moved);
      focusAfterRef.current = id;
      commitOrder(next, `moved to position ${d.target + 1}`);
    } else {
      setAnnounce(`dropped: ${short}, position ${d.originIdx + 1} of 5`);
    }
  };

  const onSlipPointerCancel = (e: ReactPointerEvent<HTMLButtonElement>, id: SlipId) => {
    const d = dragRef.current;
    if (!d || d.pointerId !== e.pointerId) return;
    dragRef.current = null;
    setDragVisual(null);
    if (d.active) {
      suppressClickRef.current = true;
      window.setTimeout(() => {
        suppressClickRef.current = false;
      }, 90);
      setAnnounce(`cancelled: ${SLIP_BY_ID[id].short} back at position ${d.originIdx + 1} of 5`);
    }
  };

  return (
    <div className="l1-order">
      <p className="l1-check-micro">Put it back in order.</p>
      <p className="l1-order-prompt">
        Five slips fell out of the blueprint. Put a token's journey in assembly order.
      </p>

      <div className="l1-slips" role="group" aria-label="Assembly slips">
        {order.map((id, idx) => {
          const slip = SLIP_BY_ID[id];
          const isPicked = picked === id;
          const isDragging = dragVisual?.id === id;
          const isTarget =
            dragVisual !== null && dragVisual.id !== id && dragVisual.target === idx;
          const showNudge = hasMoved && !correct && Boolean(nudges[id]);
          const style: CSSProperties | undefined = isDragging
            ? {
                transform: `translate(${dragVisual.dx}px, ${dragVisual.dy}px) rotate(-1.4deg)`,
                zIndex: 8,
              }
            : undefined;
          return (
            <div
              className={`l1-slot${isTarget ? " is-target" : ""}`}
              key={id}
            >
              <span className="l1-slot-num" aria-hidden="true">
                {idx + 1}
              </span>
              <button
                ref={(el) => {
                  slipRefs.current[id] = el;
                }}
                type="button"
                className={`l1-slip${isPicked ? " is-picked" : ""}${
                  isDragging ? " is-dragging" : ""
                }${isTarget ? " is-target" : ""}`}
                aria-pressed={isPicked}
                aria-describedby={showNudge ? `l1-nudge-${id}` : undefined}
                style={style}
                onClick={() => onClickSlip(id)}
                onKeyDown={(e) => onSlipKey(e, id, idx)}
                onPointerDown={(e) => onSlipPointerDown(e, id)}
                onPointerMove={onSlipPointerMove}
                onPointerUp={(e) => onSlipPointerUp(e, id)}
                onPointerCancel={(e) => onSlipPointerCancel(e, id)}
              >
                <span className="l1-slip-letter" aria-hidden="true">
                  {id}
                </span>
                <span className="l1-slip-text">{slip.text}</span>
              </button>
              {showNudge && (
                <p id={`l1-nudge-${id}`} className="l1-slip-nudge">
                  <Rich text={nudges[id] ?? ""} />
                </p>
              )}
            </div>
          );
        })}
      </div>

      <p className="l1-sr" role="status" aria-live="polite">
        {announce}
      </p>
      <p className="l1-sr" role="status" aria-live="polite">
        {checkAnnounce}
      </p>

      {correct && (
        <div className="l1-assembled">
          <svg viewBox="0 0 48 46" aria-hidden="true" focusable="false">
            <circle cx="24" cy="23" r="20" fill="#BFE3C6" stroke="#275A3A" strokeWidth="2.2" />
            <path
              d="M12 24 L21 33 L37 13"
              fill="none"
              stroke="#275A3A"
              strokeWidth="3.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <p>{ASSEMBLED_TEXT}</p>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Main chapter                                                        */
/* ------------------------------------------------------------------ */

type HotspotLayout = "wide" | "mid" | "tiny";

export default function Ch1_3Blueprint() {
  const reduced = usePrefersReducedMotion();
  const [activeId, setActiveId] = useState<PartId | null>(null);
  const [roving, setRoving] = useState(0);
  const [visited, setVisited] = useState<Set<LedgerKey>>(() => new Set());
  const [announce, setAnnounce] = useState(DEFAULT_TRAY);
  const [stampKey, setStampKey] = useState(0);
  const hasSelectedRef = useRef(false);
  const hotspotRefs = useRef<Record<HotspotLayout, Array<HTMLButtonElement | null>>>({
    wide: [],
    mid: [],
    tiny: [],
  });

  const selected = activeId ? PART_BY_ID[activeId] : null;

  const selectPart = (index: number) => {
    const part = LESSON_PARTS[index];
    setRoving(index);
    if (activeId === part.id) {
      setActiveId(null);
      setAnnounce(DEFAULT_TRAY);
      return;
    }
    setActiveId(part.id);
    if (!hasSelectedRef.current) {
      hasSelectedRef.current = true;
      setStampKey((k) => k + 1);
    }
    if (part.ledgerKey) {
      const key = part.ledgerKey;
      setVisited((prev) => {
        if (prev.has(key)) return prev;
        const next = new Set(prev);
        next.add(key);
        return next;
      });
    }
    setAnnounce(partAria(part));
  };

  const backToWhole = () => {
    setActiveId(null);
    setAnnounce(DEFAULT_TRAY);
  };

  const onHotspotKey = (
    e: KeyboardEvent<HTMLButtonElement>,
    index: number,
    layout: HotspotLayout
  ) => {
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown")
      next = (index + 1) % LESSON_PARTS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp")
      next = (index - 1 + LESSON_PARTS.length) % LESSON_PARTS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = LESSON_PARTS.length - 1;
    if (next !== null) {
      e.preventDefault();
      setRoving(next);
      hotspotRefs.current[layout][next]?.focus();
    }
  };

  const hotspotButton = (
    part: LessonPart,
    i: number,
    layout: HotspotLayout,
    style?: CSSProperties,
    extraClass = ""
  ) => (
    <button
      key={`${layout}-${part.id}`}
      ref={(el) => {
        hotspotRefs.current[layout][i] = el;
      }}
      type="button"
      className={`l1-hotspot l1-hotspot-${layout}${extraClass}${
        activeId === part.id ? " is-active" : ""
      }`}
      style={style}
      aria-label={partAria(part)}
      aria-pressed={activeId === part.id}
      tabIndex={roving === i ? 0 : -1}
      onClick={() => selectPart(i)}
      onKeyDown={(e) => onHotspotKey(e, i, layout)}
    >
      {layout === "tiny" && (
        <>
          <span className="l1-hotspot-name">{part.name}</span>
          <span className="l1-hotspot-count">
            {part.countLabel ? fmt(Number(part.countLabel.replace(/[^0-9]/g, ""))) : "+0"}
          </span>
        </>
      )}
    </button>
  );

  return (
    <div className="l1-ch l1-blueprint">
      <p className="l1-handline l1-handline-top">Tap any part to read its job.</p>

      <div className={`l1-bp${activeId ? " has-active" : ""}`}>
        {/* ---------- wide blueprint: 608 / 540+ ---------- */}
        <div className="l1-bp-wide">
          <div className="l1-bp-canvas">
            <svg
              className="l1-bp-svg"
              viewBox="0 0 608 480"
              role="img"
              aria-label="Exploded Tiny GPT-2 blueprint: wte, wpe, two blocks, ln_f, and the tied head"
              focusable="false"
            >
              <defs>
                <marker
                  id="l1-bp-arrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="7"
                  markerHeight="7"
                  orient="auto-start-reverse"
                >
                  <path
                    d="M1 1 L9 5 L1 9"
                    fill="none"
                    stroke="#2F5D8C"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </marker>
              </defs>
              <WideBlueprint activeId={activeId} />
            </svg>

            {LESSON_PARTS.map((part, i) =>
              hotspotButton(part, i, "wide", {
                left:
                  part.id === "wte"
                    ? "3.3%"
                    : part.id === "wpe"
                      ? "18.4%"
                      : part.id === "block"
                        ? "35.5%"
                        : part.id === "lnf"
                          ? "60.2%"
                          : "74.3%",
                top: part.id === "head" ? "2%" : "8%",
                width:
                  part.id === "wte"
                    ? "14.6%"
                    : part.id === "wpe"
                      ? "17%"
                      : part.id === "block"
                        ? "21.8%"
                        : part.id === "lnf"
                          ? "12.8%"
                          : "24.8%",
                height: part.id === "head" ? "59.5%" : "54%",
              })
            )}

            <TotalPlate visited={visited} />

            <svg
              className="l1-bp-leader"
              viewBox="0 0 54 44"
              aria-hidden="true"
              focusable="false"
            >
              <path
                className="l1-bp-leader-path"
                pathLength={1}
                d="M 43 4 C 40 19, 29 29, 14 35"
                fill="none"
                stroke="#C8462F"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                className="l1-bp-leader-head"
                pathLength={1}
                d="M 22 27 L 13 36 L 24 39"
                fill="none"
                stroke="#C8462F"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>

        {/* ---------- mid blueprint: 330–539 / 350 & 480 ---------- */}
        <div className="l1-bp-mid">
          <div className="l1-bp-mid-stage">
            <svg
              className="l1-bp-svg"
              viewBox="0 0 320 340"
              role="img"
              aria-label="Stacked Tiny GPT-2 blueprint: wte and wpe, two blocks, ln_f, and the tied head"
              focusable="false"
            >
              <defs>
                <marker
                  id="l1-bp-arrow-mid"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="7"
                  markerHeight="7"
                  orient="auto-start-reverse"
                >
                  <path
                    d="M1 1 L9 5 L1 9"
                    fill="none"
                    stroke="#2F5D8C"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </marker>
              </defs>
              <MidBlueprint activeId={activeId} />
            </svg>

            {LESSON_PARTS.map((part, i) => {
              const pos: Record<PartId, CSSProperties> = {
                wte: { left: "3.7%", top: "4.7%", width: "45%", height: "30.6%" },
                wpe: { left: "51.9%", top: "4.7%", width: "45%", height: "30.6%" },
                block: { left: "13.8%", top: "35.3%", width: "68.7%", height: "28.5%" },
                lnf: { left: "18.8%", top: "63.8%", width: "62.5%", height: "15.3%" },
                head: { left: "22%", top: "79.1%", width: "68%", height: "19.7%" },
              };
              return hotspotButton(part, i, "mid", pos[part.id]);
            })}

            <svg
              className="l1-bp-leader"
              viewBox="0 0 54 44"
              aria-hidden="true"
              focusable="false"
            >
              <path
                className="l1-bp-leader-path"
                pathLength={1}
                d="M 43 4 C 40 19, 29 29, 14 35"
                fill="none"
                stroke="#C8462F"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                className="l1-bp-leader-head"
                pathLength={1}
                d="M 22 27 L 13 36 L 24 39"
                fill="none"
                stroke="#C8462F"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          <TotalPlate visited={visited} />
        </div>

        {/* ---------- tiny list fallback: 280 / ≤329 ---------- */}
        <div className="l1-bp-tiny">
          <TotalPlate visited={visited} />
          <div className="l1-bp-list" role="group" aria-label="Blueprint parts">
            {LESSON_PARTS.map((part, i) => hotspotButton(part, i, "tiny"))}
          </div>
        </div>
      </div>

      {/* parts tray */}
      <section className="l1-tray" aria-label="Parts tray">
        <div className="l1-tray-grid">
          <div className="l1-tray-left">
            {selected ? (
              <>
                <div className="l1-tray-head">
                  <h3 className="l1-tray-name">{selected.name}</h3>
                  <button
                    type="button"
                    className="l1-tray-close"
                    aria-label="Back to whole machine"
                    onClick={backToWhole}
                  >
                    ×
                  </button>
                </div>
                <p className="l1-tray-shape">
                  <span className="l1-tray-k">shape</span>
                  <code>{selected.shape}</code>
                </p>
                <p className="l1-tray-math">{selected.arithmetic}</p>
                {selected.countLabel && (
                  <p className="l1-tray-count">{selected.countLabel}</p>
                )}
                <p className="l1-tray-body">
                  <Rich text={selected.jobBody} />
                </p>
                {selected.id === "block" && (
                  <p className="l1-block-tick">Biggest single matrix: c_fc, 16,640</p>
                )}
                <p className="l1-tray-badge">{selected.lessonBadge}</p>
              </>
            ) : (
              <div className="l1-tray-head l1-tray-head-default">
                <h3 className="l1-tray-whole">{DEFAULT_TRAY}</h3>
              </div>
            )}
          </div>

          <div className="l1-tray-right">
            {selected && <p className="l1-tray-job">{selected.jobHand}</p>}
            <div className="l1-tray-stamp-wrap">
              <div
                key={stampKey}
                className={`l1-stamp-rubber${stampKey > 0 ? " is-thud" : ""}${
                  reduced ? " is-static" : ""
                }`}
              >
                <span className="l1-stamp-main">WHAT WE'LL TRAIN</span>
                <span className="l1-stamp-sub">every one of these numbers starts as noise</span>
              </div>
              <svg
                className="l1-ink-pad"
                viewBox="0 0 76 44"
                aria-hidden="true"
                focusable="false"
              >
                <rect
                  x="6"
                  y="18"
                  width="64"
                  height="20"
                  rx="5"
                  fill="#3A3632"
                  stroke="#23201C"
                  strokeWidth="1.8"
                />
                <rect
                  x="12"
                  y="10"
                  width="52"
                  height="16"
                  rx="4"
                  fill="#E8D5AD"
                  stroke="#23201C"
                  strokeWidth="1.8"
                />
                <rect
                  x="17"
                  y="21"
                  width="42"
                  height="12"
                  rx="3"
                  fill="#C8462F"
                  opacity="0.85"
                />
                <path
                  d="M 18 34 C 30 38, 46 38, 58 34"
                  fill="none"
                  stroke="#6E675E"
                  strokeWidth="1.2"
                  strokeDasharray="2 3"
                />
              </svg>
            </div>
          </div>
        </div>
        <p className="l1-sr" role="status" aria-live="polite">
          {announce}
        </p>
      </section>

      {/* check yourself: assembly slips */}
      <OrderSlips />

      {/* six-lesson route */}
      <section className="l1-route" aria-label="Six-lesson route">
        <h3 className="l1-route-head">the route</h3>
        <ol className="l1-route-list">
          {LESSON_ROUTE.map((r) => (
            <li key={r.n}>
              <a
                href={`#gpt2/${r.lesson}/0`}
                className={`l1-route-stub${r.lesson === 1 ? " is-current" : ""}`}
                aria-current={r.lesson === 1 ? "page" : undefined}
              >
                <span className="l1-route-text">{r.text}</span>
                {r.lesson === 1 && (
                  <span className="l1-pennant">you are here</span>
                )}
              </a>
            </li>
          ))}
        </ol>
      </section>

      <p className="l1-para l1-bp-copy">
        Same architecture as GPT-2 small, shrunk until training fits on a laptop. Nothing is
        hand-set: every number starts as noise and is nudged by training.
      </p>

      <div className="l1-code-wrap">
        <CodeBlock
          label="gpt2/config.py"
          code={PY_CONFIG}
          output={OUT_CONFIG}
          highlightLines={[4, 14]}
        />
        <ul className="l1-code-notes">
          <li>
            <span className="l1-code-ref">line 4</span>
            <Py>block = 2 * ln + (C * 3*C + 3*C) + ...</Py>
            <span className="l1-note-hand">
              each bias adds the width it feeds (GPT-2 has biases)
            </span>
          </li>
          <li>
            <span className="l1-code-ref">line 14</span>
            <span className="l1-code-inline">tied head adds 0</span>
            <span className="l1-note-hand">
              the LM head reuses <Py>wte</Py>, so it costs nothing extra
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
        Next, Lesson 2 opens the leftmost part: <Py>wte</Py>, where a row of 64 numbers learns
        to mean something.
      </p>
    </div>
  );
}
