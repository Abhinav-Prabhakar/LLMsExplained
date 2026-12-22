import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughLine, roughRect } from "../../../lib/rough";
import { MIXTRAL_8X7B, TINY } from "../../data";
import { RoughPaths, Tick, withCommas } from "./parts";
import "./lesson.css";

type NodeId = "norm1" | "attn" | "add1" | "norm2" | "experts" | "add2";
type CheckPick = "two" | "one" | "eight";
type FloorId = "ground" | "first";

interface NodeSpec {
  id: NodeId;
  num: number;
  label: string;
  floor: FloorId;
  prefix?: string;
  job: string;
  shape: string;
}

const NODES: readonly NodeSpec[] = [
  {
    id: "norm1",
    num: 1,
    label: "RMSNorm",
    floor: "ground",
    prefix: "before attention:",
    job: "divide each row by its RMS, keep direction, scale by gain.",
    shape: "(B, T, d) → (B, T, d)",
  },
  {
    id: "attn",
    num: 2,
    label: "GQA attention",
    floor: "ground",
    job: "shared causal GQA: 4 query heads read 2 KV heads (2 queries each).",
    shape: "(B, T, d) → (B, T, d)",
  },
  {
    id: "add1",
    num: 3,
    label: "Add",
    floor: "ground",
    job: "residual add: attention's edit lands on the untouched stream.",
    shape: "(B, T, d) + (B, T, d) → (B, T, d)",
  },
  {
    id: "norm2",
    num: 4,
    label: "RMSNorm",
    floor: "first",
    prefix: "before experts:",
    job: "divide each row by its RMS, keep direction, scale by gain.",
    shape: "(B, T, d) → (B, T, d)",
  },
  {
    id: "experts",
    num: 5,
    label: "Router + 2 experts",
    floor: "first",
    job: "router scores 8, keeps top 2, softmaxes them; 2 of 8 SwiGLU experts edit each row.",
    shape: "(B, T, d) → (B, T, d)",
  },
  {
    id: "add2",
    num: 6,
    label: "Add",
    floor: "first",
    job: "residual add: the weighted expert edit lands on the stream.",
    shape: "(B, T, d) + (B, T, d) → (B, T, d)",
  },
];

const CHECK_OPTIONS: readonly { id: CheckPick; label: string }[] = [
  { id: "two", label: "2 per layer (+ 1 final)" },
  { id: "one", label: "1 per layer" },
  { id: "eight", label: "8 per layer" },
];

const NUDGE_ONE = "One guards attention and one guards the expert block.";
const NUDGE_EIGHT = "The 8 experts share the sublayer's norm; they don't each get one.";
const REVEAL =
  "2 per layer — one before GQA attention, one before the routed expert block — plus 1 final norm before the untied head.";

/* ---------- Ledger (mirrors S4.2 stack.py) ---------- */

interface Parts {
  shared: number;
  experts: number;
  layer: number;
  layersTotal: number;
  embHeadNorm: number;
  total: number;
}

function parts(d: number, h: number, L: number, V: number, nq: number, nkv: number): Parts {
  const headDim = d / nq;
  const attn = d * d + 2 * d * nkv * headDim + d * d; // Q, K, V, O (no bias)
  const shared = attn + d * 8 + 2 * d; // attention + router + 2 norms
  const experts = 8 * 3 * d * h; // 8 SwiGLU experts, per layer
  const layer = shared + experts;
  const embHeadNorm = 2 * V * d + d; // emb + untied head + final norm
  return {
    shared,
    experts,
    layer,
    layersTotal: L * layer,
    embHeadNorm,
    total: embHeadNorm + L * layer,
  };
}

const TINY_PARTS = parts(
  TINY.dModel,
  TINY.expertHidden,
  TINY.layers,
  TINY.vocab,
  TINY.heads,
  TINY.kvHeads
);
const REAL_PARTS = parts(
  MIXTRAL_8X7B.dModel,
  MIXTRAL_8X7B.expertHidden,
  MIXTRAL_8X7B.layers,
  MIXTRAL_8X7B.vocab,
  MIXTRAL_8X7B.heads,
  MIXTRAL_8X7B.kvHeads
);

const LEDGER_ROWS: readonly {
  key: string;
  label: string;
  sub?: string;
  tiny: number;
  real: number;
  strong?: boolean;
}[] = [
  {
    key: "shared",
    label: "shared / layer",
    sub: "attention + router + 2 norms",
    tiny: TINY_PARTS.shared,
    real: REAL_PARTS.shared,
  },
  {
    key: "experts",
    label: "experts / layer",
    sub: "8 × SwiGLU",
    tiny: TINY_PARTS.experts,
    real: REAL_PARTS.experts,
  },
  {
    key: "layer",
    label: "layer total",
    tiny: TINY_PARTS.layer,
    real: REAL_PARTS.layer,
    strong: true,
  },
  {
    key: "layers",
    label: "layers",
    tiny: TINY_PARTS.layersTotal,
    real: REAL_PARTS.layersTotal,
  },
  {
    key: "base",
    label: "emb + untied head + final norm",
    tiny: TINY_PARTS.embHeadNorm,
    real: REAL_PARTS.embHeadNorm,
  },
  {
    key: "total",
    label: "model total",
    tiny: TINY_PARTS.total,
    real: REAL_PARTS.total,
    strong: true,
  },
];

/* ---------- Dimension swaps ---------- */

interface DimInfo {
  d: string;
  gqaJob: string;
  gqaTag: string;
  routerTag: string;
  headsTag: string;
}

const DIMS: Record<"tiny" | "real", DimInfo> = {
  tiny: {
    d: withCommas(TINY.dModel),
    gqaJob: `shared causal GQA: ${TINY.heads} query heads read ${TINY.kvHeads} KV heads (${TINY.group} queries each).`,
    gqaTag: `${TINY.heads} Q / ${TINY.kvHeads} KV / head_dim ${TINY.headDim}`,
    routerTag: `router ${withCommas(TINY.dModel)}×8`,
    headsTag: `${TINY.heads} Q / ${TINY.kvHeads} KV`,
  },
  real: {
    d: withCommas(MIXTRAL_8X7B.dModel),
    gqaJob: `shared causal GQA: ${MIXTRAL_8X7B.heads} query heads read ${MIXTRAL_8X7B.kvHeads} KV heads (${MIXTRAL_8X7B.group} queries each).`,
    gqaTag: `${MIXTRAL_8X7B.heads} Q / ${MIXTRAL_8X7B.kvHeads} KV / head_dim ${MIXTRAL_8X7B.headDim}`,
    routerTag: `router ${withCommas(MIXTRAL_8X7B.dModel)}×8`,
    headsTag: `${MIXTRAL_8X7B.heads} Q / ${MIXTRAL_8X7B.kvHeads} KV`,
  },
};

function nodeSpec(id: NodeId): NodeSpec {
  return NODES.find((n) => n.id === id) ?? NODES[0];
}

function nodeJob(n: NodeSpec, dims: DimInfo): string {
  return n.id === "attn" ? dims.gqaJob : n.job;
}

function noteText(id: NodeId, dims: DimInfo): string {
  const n = nodeSpec(id);
  const prefix = n.prefix ? `${n.prefix} ` : "";
  return `${prefix}${n.label}: ${nodeJob(n, dims)} ${n.shape}.`;
}

function announceNode(id: NodeId, dims: DimInfo): string {
  const n = nodeSpec(id);
  const prefix = n.prefix ? `${n.prefix} ` : "";
  return `Node ${n.num}, ${n.label}: ${prefix}${nodeJob(n, dims)} Shape ${n.shape}.`;
}

function dimTagsFor(id: NodeId, dims: DimInfo): string[] {
  if (id === "attn") return [`d = ${dims.d}`, dims.gqaTag];
  if (id === "experts") return [`d = ${dims.d}`, dims.routerTag];
  return [`d = ${dims.d}`];
}

/* ---------- Rough drawings ---------- */

const HOUSE_LINES = [
  ...roughRect(16, 38, 288, 320, {
    seed: "mx4-2-house",
    stroke: "#8A7D6B",
    strokeWidth: 1.6,
    roughness: 1.5,
  }),
  ...roughLine(8, 38, 160, 5, {
    seed: "mx4-2-house-roof-a",
    stroke: "#23201C",
    strokeWidth: 2.2,
    roughness: 1.4,
  }),
  ...roughLine(160, 5, 312, 38, {
    seed: "mx4-2-house-roof-b",
    stroke: "#23201C",
    strokeWidth: 2.2,
    roughness: 1.4,
  }),
  ...roughArrow(8, 354, 8, 24, {
    seed: "mx4-2-house-stream",
    stroke: "#2F5D8C",
    strokeWidth: 2.2,
  }),
  ...roughArrow(296, 194, 296, 92, {
    seed: "mx4-2-arrow-1",
    stroke: "#2F5D8C",
    strokeWidth: 2.1,
  }),
  ...roughArrow(296, 352, 296, 252, {
    seed: "mx4-2-arrow-2",
    stroke: "#2F5D8C",
    strokeWidth: 2.1,
  }),
  ...roughLine(314, 92, 314, 352, {
    seed: "mx4-2-bracket",
    stroke: "#6E675E",
    strokeWidth: 1.5,
    roughness: 1.4,
  }),
  ...roughLine(308, 92, 320, 92, {
    seed: "mx4-2-bracket-top",
    stroke: "#6E675E",
    strokeWidth: 1.5,
  }),
  ...roughLine(308, 352, 320, 352, {
    seed: "mx4-2-bracket-bot",
    stroke: "#6E675E",
    strokeWidth: 1.5,
  }),
];
const SLIP_RULE = roughLine(2, 3, 520, 4, {
  seed: "mx4-2-slip",
  stroke: "#8A7D6B",
  strokeWidth: 1.4,
  roughness: 1.6,
});

const STACK_PY = `def parts(d, h, L, V, nq, nkv):
    attn = d * d + 2 * d * nkv * (d // nq) + d * d   # Q, K, V, O (no bias)
    shared = attn + d * 8 + 2 * d                    # attention + router + 2 norms
    experts = 8 * 3 * d * h                          # 8 SwiGLU experts, per layer
    layer = shared + experts
    return shared, experts, layer, 2 * V * d + d + L * layer

tiny = parts(64, 64, 2, 256, 4, 2)
real = parts(4096, 14336, 32, 32000, 32, 8)
print("tiny shared/expert/layer/total:", tiny)
print("real per-layer shared:", real[0])
print("real experts total (32 layers):", real[1] * 32)
print("real layer total:", real[2], "| real model total:", real[3])`;

const STACK_OUT = `tiny shared/expert/layer/total: (12928, 98304, 111232, 255296)
real per-layer shared: 41984000
real experts total (32 layers): 45097156608
real layer total: 1451270144 | real model total: 46702792704`;

export default function Ch4_2Stack() {
  const [activeNode, setActiveNode] = useState<NodeId>("norm1");
  const [real, setReal] = useState(false);
  const [checkPick, setCheckPick] = useState<CheckPick | null>(null);
  const [checkSolved, setCheckSolved] = useState(false);
  const [liveMsg, setLiveMsg] = useState("");

  const dims = DIMS[real ? "real" : "tiny"];
  const note = noteText(activeNode, dims);
  const tags = dimTagsFor(activeNode, dims);
  const stamp = real ? "×32" : "×2";
  const blankText = checkSolved
    ? "2 per layer (+ 1 final)"
    : checkPick === null
      ? "____"
      : CHECK_OPTIONS.find((o) => o.id === checkPick)?.label ?? "____";

  const selectNode = (id: NodeId) => {
    setActiveNode(id);
    setLiveMsg(announceNode(id, dims));
  };

  const toggleReal = (next: boolean) => {
    setReal(next);
    const p = next ? REAL_PARTS : TINY_PARTS;
    const base = next ? "Real Mixtral" : "Tiny Mixtral";
    const lg = next ? "32" : "2";
    setLiveMsg(
      `${base}: shared ${withCommas(p.shared)} and experts ${withCommas(
        p.experts
      )} per layer; layer ${withCommas(p.layer)}; ×${lg} = ${withCommas(
        p.layersTotal
      )}; total ${withCommas(p.total)}.`
    );
  };

  const pickOption = (id: CheckPick) => {
    setCheckPick(id);
    if (id === "two") {
      setCheckSolved(true);
      setLiveMsg(REVEAL);
      return;
    }
    if (checkSolved) {
      setLiveMsg(REVEAL);
      return;
    }
    setLiveMsg(id === "one" ? NUDGE_ONE : NUDGE_EIGHT);
  };

  const renderNode = (n: NodeSpec) => {
    const active = activeNode === n.id;
    return (
      <button
        key={n.id}
        type="button"
        className={`mx4-2-node mx4-2-node-${n.id}${active ? " mx4-active" : ""}`}
        aria-pressed={active}
        onClick={() => selectNode(n.id)}
      >
        <span className="mx4-2-node-top">
          <span className="mx4-2-node-num">{n.num}</span>
          <span className="mx4-2-node-label">{n.label}</span>
        </span>
        {n.id === "experts" && (
          <span className="mx4-2-cutaway" aria-hidden="true">
            <span className="mx4-2-doors">
              {[0, 1, 2, 3, 4, 5, 6, 7].map((door) => (
                <span
                  key={door}
                  className={`mx4-2-door${door === 0 || door === 2 ? " mx4-open" : ""}`}
                >
                  {door}
                </span>
              ))}
            </span>
            <span className="mx4-2-expert-tag">2 of 8 SwiGLU experts</span>
          </span>
        )}
      </button>
    );
  };

  return (
    <div className="mx4-scene mx4-2">
      <p className="mx4-prose mx4-2-p1">
        Every layer runs the same two stops: a shared attention room on the ground floor, a routed
        expert room above it. Each stop reads a normalised copy, writes an edit, and adds that edit
        back to the stream.
      </p>

      <div className="mx4-2-layout">
        <div className="mx4-2-left">
          <div className="mx4-2-house">
            <RoughPaths
              className="mx4-2-house-bg"
              paths={HOUSE_LINES}
              viewBox="0 0 324 380"
              preserveAspectRatio="none"
            />
            <div className="mx4-2-roof">
              <span className="mx4-2-roofhatch" aria-hidden="true" />
              <span key={stamp} className="mx4-2-stamp mx4-2-stamp-roof">
                {stamp}
              </span>
              <span className="mx4-2-outlabel">x out (B, T, d) → next layer</span>
            </div>

            <div className="mx4-2-floor mx4-2-ground">
              <div className="mx4-2-floorsign">ground floor · shared</div>
              <div className="mx4-2-chain">
                {NODES.filter((n) => n.floor === "ground").map(renderNode)}
              </div>
              <div className="mx4-2-addlabel">
                <span className="mx4-2-addtick" aria-hidden="true" />
                <MarginNote tone="blue" className="mx4-2-addnote">
                  add to stream
                </MarginNote>
              </div>
            </div>

            <div className="mx4-2-floor mx4-2-first">
              <div className="mx4-2-floorsign">first floor · routed</div>
              <div className="mx4-2-chain">
                {NODES.filter((n) => n.floor === "first").map(renderNode)}
              </div>
              <div className="mx4-2-addlabel">
                <span className="mx4-2-addtick" aria-hidden="true" />
                <MarginNote tone="blue" className="mx4-2-addnote">
                  add to stream
                </MarginNote>
              </div>
            </div>

            <div className="mx4-2-footrow">
              <span className="mx4-2-inlabel">x in (B, T, d)</span>
              <div className="mx4-2-bracketlabel">2 residual adds per layer</div>
            </div>
          </div>

          <div className="mx4-2-note">
            <p className="mx4-2-note-text">{note}</p>
            <div className="mx4-2-dimtags">
              {tags.map((tag) => (
                <ShapeTag key={tag} tone="blue">
                  {tag}
                </ShapeTag>
              ))}
            </div>
          </div>
        </div>

        <div className="mx4-2-right">
          <div className="mx4-2-ledger-top">
            <Toggle
              id="mx4-real"
              label="Model scale"
              checked={real}
              onChange={toggleReal}
              offText="Tiny (2 layers)"
              onText="Real (32 layers)"
            />
          </div>

          <div className="mx4-2-ledgerwrap">
            <table className="mx4-2-ledger" aria-label="Parameter ledger">
              <thead>
                <tr>
                  <th scope="col" className="mx4-2-rowhead">
                    row
                  </th>
                  <th
                    scope="col"
                    className={`mx4-2-col mx4-2-col-tiny${!real ? " mx4-active" : " mx4-inactive"}`}
                  >
                    Tiny (2 layers)
                  </th>
                  <th
                    scope="col"
                    className={`mx4-2-col mx4-2-col-real${real ? " mx4-active" : " mx4-inactive"}`}
                  >
                    Real (32 layers)
                  </th>
                </tr>
              </thead>
              <tbody>
                {LEDGER_ROWS.map((row) => (
                  <tr
                    key={row.key}
                    data-row={row.key}
                    className={row.strong ? "mx4-strong" : ""}
                  >
                    <th scope="row">
                      <span className="mx4-2-rowlabel">{row.label}</span>
                      {row.sub && <span className="mx4-2-rowsub">{row.sub}</span>}
                      {row.key === "layers" && (
                        <span key={stamp} className="mx4-2-stamp mx4-2-stamp-row">
                          {stamp}
                        </span>
                      )}
                    </th>
                    <td
                      className={`mx4-2-col mx4-2-col-tiny${!real ? " mx4-active" : " mx4-inactive"}`}
                    >
                      {withCommas(row.tiny)}
                    </td>
                    <td
                      className={`mx4-2-col mx4-2-col-real${real ? " mx4-active" : " mx4-inactive"}`}
                    >
                      {withCommas(row.real)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mx4-2-ledgercap">
              attention, embeddings, norms shared · no biases · pre-norm
            </p>
          </div>

          <p className="mx4-prose mx4-2-p2">
            Attention, embeddings and norms stay shared; the eight experts hold 96.6% of the real
            weights. Tiny stacks 2 layers; Mixtral 8x7B stacks 32.
          </p>
        </div>
      </div>

      <section className="mx4-2-slip" aria-label="Check yourself: RMSNorms per layer">
        <p className="mx4-2-prompt-hand">How many RMSNorms sit inside one Mixtral layer?</p>
        <div className="mx4-2-inspection">
          <svg
            className="mx4-2-sliprule"
            viewBox="0 0 540 8"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            {SLIP_RULE.map((p, i) => (
              <path
                key={i}
                d={p.d}
                fill="none"
                stroke={p.stroke}
                strokeWidth={p.strokeWidth}
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </svg>
          <p className="mx4-2-blankline">
            <span className="mx4-2-blankkey">RMSNorms per layer:</span>{" "}
            <span className="mx4-2-blank">{blankText}</span>
            {checkSolved && <Tick className="mx4-2-blanktick" />}
          </p>
          <div className="mx4-2-options" role="group" aria-label="RMSNorm options">
            {CHECK_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`mx4-2-option${checkPick === opt.id ? " mx4-picked" : ""}${
                  checkSolved && opt.id === "two" ? " mx4-correct" : ""
                }`}
                aria-pressed={checkPick === opt.id}
                onClick={() => pickOption(opt.id)}
              >
                <span>{opt.label}</span>
                {checkSolved && opt.id === "two" && <Tick className="mx4-2-optiontick" />}
              </button>
            ))}
          </div>
          <div className="mx4-live" aria-live="polite" aria-atomic="true">
            {liveMsg}
          </div>
        </div>
      </section>

      <CodeBlock
        code={STACK_PY}
        label="stack.py"
        output={STACK_OUT}
        className="mx4-code"
      />
      <p className="mx4-code-note">
        <Py>attn = d * d + 2 * d * nkv * (d // nq) + d * d</Py> counts Q and O as d×d and K and V
        as d×(nkv·head_dim), with no biases.{" "}
        <Py>shared = attn + d * 8 + 2 * d</Py> adds the router and two RMSNorm gains.{" "}
        <Py>experts = 8 * 3 * d * h</Py> counts 8 SwiGLU experts × gate, up, down.{" "}
        <Py>2 * V * d + d + L * layer</Py> adds embeddings, untied head, one final norm, and the
        stack.
      </p>
      <p className="mx4-bridge">Next: walk a prompt up both floors.</p>
    </div>
  );
}
