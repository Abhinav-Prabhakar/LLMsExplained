import { useMemo, useRef, useState, type KeyboardEvent } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { NORMS } from "./l4data";
import { Rough, useWidth } from "./parts";
import "./lesson.css";

const BLOCK_CODE = `# block.py — one pre-LN block: read, think, add.  x: (T, 64)
import numpy as np

def ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def attn(v, p):                              # one 64-wide causal head (4 heads in 4.3)
    q, k, val = v @ p['wq'], v @ p['wk'], v @ p['wv']
    s = q @ k.T / 8 + np.triu(np.full((len(v), len(v)), -1e10), 1)
    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    return (w @ val) @ p['wo']

def block(x, p):                             # pre-LN: norm, workshop, add (x2)
    x = x + attn(ln(x, p['g1'], p['b1']), p)                       # read  -> add
    hid = gelu(ln(x, p['g2'], p['b2']) @ p['c_fc'] + p['b_fc'])    # think -> 256
    return x + hid @ p['c_proj'] + p['b_proj']                     # add   -> (T, 64)

rng = np.random.default_rng(0)
shapes = {'wq': (64, 64), 'wk': (64, 64), 'wv': (64, 64), 'wo': (64, 64),
          'c_fc': (64, 256), 'c_proj': (256, 64)}
p = {k: rng.standard_normal(s) * 0.02 for k, s in shapes.items()}
p.update({'b_fc': np.zeros(256), 'b_proj': np.zeros(64),
          'g1': np.ones(64), 'b1': np.zeros(64), 'g2': np.ones(64), 'b2': np.zeros(64)})
x = rng.standard_normal((5, 64))
y = block(x, p)
print(y.shape, round(float(np.linalg.norm(x, axis=-1).mean()), 3),
      round(float(np.linalg.norm(y, axis=-1).mean()), 3))`;

const BLOCK_OUT = `(5, 64) 7.733 7.743`;

type ModeKey = "pre_on" | "pre_off" | "post_on" | "post_off";
const MODE_LABEL: Record<ModeKey, string> = {
  pre_on: "pre-LN, belts on",
  pre_off: "pre-LN, belts cut",
  post_on: "post-LN, belts on",
  post_off: "post-LN, belts cut",
};
const FEEDBACK: Record<ModeKey, string> = {
  pre_on:
    "Belts on: each workshop adds an edit to the same postcard. Norm holds near 7.44 across twelve blocks.",
  pre_off:
    "Belts cut: the first workshop throws the postcard away and leaves a 0.215 draft. Every later block replaces that too — 41× smaller at the top.",
  post_on:
    "Ruler at the exit: after every add, norm snaps back to 8.000. GPT-2 keeps the ruler at the entrance instead.",
  post_off:
    "The exit ruler re-inflates each replacement to about 7.93, so the norm looks healthy. The original postcard is still gone.",
};
const CALLOUT: Record<ModeKey, string> = {
  pre_on: "7.437 → 7.487",
  pre_off: "0.215 — 35× smaller at block 1",
  post_on: "pinned at 8.000",
  post_off: "7.921 — but nothing kept",
};

const TICKET_A_BACK =
  "Correct. Pre-LN: the ruler reads the postcard before the workshop, then the add happens. GPT-2's order.";
const TICKET_B_BACK =
  "That is post-LN, the 2017 Transformer's order. GPT-2 moved the ruler to the entrance. Try the other ticket.";

const D3 = (n: number) => n.toFixed(3);

/* ------------------------------------------------------------------ */
/* Wide conveyor (608px): postcard, two sheds, sliding gates, bypasses */
/* ------------------------------------------------------------------ */
const W = {
  belt: roughLine(8, 134, 590, 134, { seed: "l4-1-belt", stroke: "#2F5D8C", strokeWidth: 3.8, roughness: 0.8 }),
  postcard: roughRect(4, 114, 112, 40, { seed: "l4-1-postcard", stroke: "#23201C", strokeWidth: 1.6, roughness: 1.1 }),
  roof1a: roughLine(142, 112, 190, 95, { seed: "l4-1-shed1", stroke: "#23201C", strokeWidth: 2.2 }),
  roof1b: roughLine(190, 95, 238, 112, { seed: "l4-1-shed1b", stroke: "#23201C", strokeWidth: 2.2 }),
  post1a: roughLine(148, 112, 148, 166, { seed: "l4-1-shed1c", stroke: "#23201C", strokeWidth: 2 }),
  post1b: roughLine(232, 112, 232, 166, { seed: "l4-1-shed1d", stroke: "#23201C", strokeWidth: 2 }),
  roof2a: roughLine(320, 112, 376, 95, { seed: "l4-1-shed2", stroke: "#23201C", strokeWidth: 2.2 }),
  roof2b: roughLine(376, 95, 432, 112, { seed: "l4-1-shed2b", stroke: "#23201C", strokeWidth: 2.2 }),
  post2a: roughLine(328, 112, 328, 166, { seed: "l4-1-shed2c", stroke: "#23201C", strokeWidth: 2 }),
  post2b: roughLine(424, 112, 424, 166, { seed: "l4-1-shed2d", stroke: "#23201C", strokeWidth: 2 }),
  gate1: roughRect(124, 104, 16, 58, { seed: "l4-1-gate1", stroke: "#8A6A24", strokeWidth: 1.6, roughness: 0.8 }),
  gate2: roughRect(300, 104, 16, 58, { seed: "l4-1-gate2", stroke: "#8A6A24", strokeWidth: 1.6, roughness: 0.8 }),
  j1: roughEllipse(256, 134, 26, 26, { seed: "l4-1-j1", stroke: "#23201C", strokeWidth: 1.9 }),
  j2: roughEllipse(460, 134, 26, 26, { seed: "l4-1-j2", stroke: "#23201C", strokeWidth: 1.9 }),
  slip1: roughRect(0, 0, 17, 17, { seed: "l4-1-slip1", stroke: "#23201C", strokeWidth: 1.2, roughness: 1 }),
  slip2: roughRect(0, 0, 17, 17, { seed: "l4-1-slip2", stroke: "#23201C", strokeWidth: 1.2, roughness: 1 }),
};

const ARCH1 =
  "M121,134 C121,74 136,50 190,50 C244,50 254,74 254,122";
const ARCH2 =
  "M296,134 C298,76 312,50 376,50 C440,50 460,76 460,122";

function Gate({ which, post, dx }: { which: 1 | 2; post: boolean; dx: number }) {
  const x = which === 1 ? 124 : 300;
  const cx = x + 8;
  return (
    <g className="l4-gate" style={{ transform: `translateX(${post ? dx : 0}px)` }}>
      <rect x={x} y={104} width={16} height={58} rx={2} fill="#F1E3B8" />
      <Rough paths={which === 1 ? W.gate1 : W.gate2} />
      {[0, 1, 2, 3, 4, 5, 6, 7].map((t) => (
        <line key={t} x1={x + 3} y1={112 + t * 7} x2={x + (t % 2 === 0 ? 10 : 7)} y2={112 + t * 7} stroke="#6B5218" strokeWidth={1} />
      ))}
      <text className="l4-svg-hand l4-gate-name" x={cx} y={97} textAnchor="middle">
        {which === 1 ? "ln_1" : "ln_2"}
      </text>
      {post && (
        <text className="l4-svg-pencil l4-gate-postnote" x={cx} y={196} textAnchor="middle">
          add, then norm
        </text>
      )}
    </g>
  );
}

function Bypass({ d, labelX, dx, belts }: { d: string; labelX: number; dx: number; belts: boolean }) {
  const arrowX = dx;
  return (
    <g className={`l4-bypass${belts ? "" : " is-cut"}`}>
      <path className="l4-arch-line" d={d} fill="none" stroke="#2F5D8C" strokeWidth={3.2} pathLength={1} strokeLinecap="round" />
      <g className="l4-arch-tick" stroke="#2F5D8C" strokeWidth={2} strokeLinecap="round">
        {[0, 1, 2, 3, 4].map((i) => (
          <line key={i} x1={labelX - 34 + i * 17} y1={46} x2={labelX - 34 + i * 17} y2={54} />
        ))}
        <line x1={arrowX - 2} y1={130} x2={arrowX - 12} y2={123} />
        <line x1={arrowX - 2} y1={130} x2={arrowX - 1} y2={118} />
      </g>
      <text className="l4-svg-hand l4-arch-label" x={labelX} y={42} textAnchor="middle">
        bypass belt: original
      </text>
    </g>
  );
}

function WideConveyor({ belts, preLN }: { belts: boolean; preLN: boolean }) {
  const modeCls = `l4-conv-wide${preLN ? "" : " is-post"}${belts ? "" : " is-cut"}`;
  const postcardTicks = useMemo(
    () =>
      Array.from({ length: 64 }, (_, i) => {
        const h = 5 + 6 * Math.abs(Math.sin(i * 0.91 + 0.4));
        return { x: 11 + (i / 63) * 98, y1: 134 - h / 2, y2: 134 + h / 2 };
      }),
    []
  );
  return (
    <svg className={modeCls} viewBox="0 0 608 212" role="img" aria-label={`Conveyor diagram: ${MODE_LABEL[preLN ? (belts ? "pre_on" : "pre_off") : belts ? "post_on" : "post_off"]}.`}>
      {/* bypass arches (behind everything) */}
      <Bypass d={ARCH1} labelX={188} dx={254} belts={belts} />
      <Bypass d={ARCH2} labelX={378} dx={460} belts={belts} />

      {/* cut marks at branch points */}
      <g className={`l4-snips${belts ? "" : " is-shown"}`} stroke="#6E675E" strokeWidth={1.6} strokeDasharray="3 3" strokeLinecap="round">
        <line x1={121} y1={112} x2={121} y2={128} />
        <line x1={296} y1={112} x2={296} y2={128} />
        <line x1={254} y1={104} x2={254} y2={114} />
        <line x1={460} y1={104} x2={460} y2={114} />
      </g>

      {/* main belt + rollers + exit arrow */}
      <Rough paths={W.belt} />
      {Array.from({ length: 35 }, (_, i) => {
        const x = 16 + i * 16.5;
        return <line key={i} x1={x} y1={138} x2={x} y2={144} stroke="#2F5D8C" strokeWidth={1.8} strokeLinecap="round" />;
      })}
      <path d="M588,124 L602,134 L588,144" fill="none" stroke="#2F5D8C" strokeWidth={3.8} strokeLinecap="round" strokeLinejoin="round" />
      <text className="l4-svg-hand l4-svg-sm" x={6} y={125}>in</text>

      {/* postcard */}
      <rect x={4} y={114} width={112} height={40} fill="#FFFBF0" />
      <Rough paths={W.postcard} />
      {postcardTicks.map((t, i) => (
        <line key={i} x1={t.x} y1={t.y1} x2={t.x} y2={t.y2} stroke="#23201C" strokeWidth={0.9} opacity={0.8} />
      ))}
      <text className="l4-svg-pencil" x={60} y={178} textAnchor="middle">postcard x (4, 64)</text>

      {/* workshop 1 */}
      <Rough paths={[...W.roof1a, ...W.roof1b, ...W.post1a, ...W.post1b]} />
      <text className="l4-svg-hand l4-svg-sign" x={190} y={87} textAnchor="middle">1 · Attention: read</text>
      {/* reading lamp glyph */}
      <g aria-hidden="true">
        <path d="M165,137 L179,137 L175,128 L169,128 Z" fill="#F6D64A" stroke="#23201C" strokeWidth={1.3} strokeLinejoin="round" />
        <line x1={172} y1={126.5} x2={172} y2={122} stroke="#23201C" strokeWidth={1.4} />
        <line x1={165} y1={145} x2={169} y2={140} stroke="#23201C" strokeWidth={1.2} />
        <line x1={172} y1={147} x2={172} y2={141} stroke="#23201C" strokeWidth={1.2} />
        <line x1={179} y1={145} x2={175} y2={140} stroke="#23201C" strokeWidth={1.2} />
      </g>
      {/* folded screen glyph */}
      <g aria-hidden="true">
        <path d="M198,135 L204,138 L204,149 L198,146 Z" fill="#FBF7EE" stroke="#23201C" strokeWidth={1.3} strokeLinejoin="round" />
        <path d="M204,138 L213,134 L213,145 L204,149 Z" fill="#F4EEE0" stroke="#23201C" strokeWidth={1.3} strokeLinejoin="round" />
      </g>

      {/* workshop 2 */}
      <Rough paths={[...W.roof2a, ...W.roof2b, ...W.post2a, ...W.post2b]} />
      <text className="l4-svg-hand l4-svg-sign" x={376} y={87} textAnchor="middle">2 · MLP: think</text>
      {/* dimmer-rack glyph: four tiny pipes */}
      <g aria-hidden="true">
        {[14, 23, 17, 27].map((h, i) => (
          <rect key={i} x={353 + i * 12} y={152 - h} width={8} height={h} rx={2.5} fill={i === 3 ? "#F6D64A" : "#F4EEE0"} stroke="#23201C" strokeWidth={1.3} />
        ))}
      </g>

      {/* edit slips */}
      <g transform="rotate(-8 241 134)">
        <rect x={0} y={0} width={17} height={17} fill="#FBF7EE" />
        <Rough paths={W.slip1} />
        <line x1={0.8} y1={1} x2={0.8} y2={16} stroke="#C8462F" strokeWidth={2.6} />
      </g>
      <text className="l4-svg-hand l4-svg-edit" x={247} y={118} textAnchor="middle">edit</text>
      <g transform="rotate(-8 437 134)">
        <rect x={0} y={0} width={17} height={17} fill="#FBF7EE" />
        <Rough paths={W.slip2} />
        <line x1={0.8} y1={1} x2={0.8} y2={16} stroke="#C8462F" strokeWidth={2.6} />
      </g>
      <text className="l4-svg-hand l4-svg-edit" x={440} y={118} textAnchor="middle">edit</text>

      {/* junctions: + when belts on, → when cut */}
      {belts ? (
        <>
          <Rough paths={W.j1} />
          <path d="M250,134 H262 M256,128 V140" stroke="#23201C" strokeWidth={2.4} strokeLinecap="round" />
          <text className="l4-svg-hand l4-svg-sm" x={246} y={181} textAnchor="middle">+ add back</text>
          <Rough paths={W.j2} />
          <path d="M454,134 H466 M460,128 V140" stroke="#23201C" strokeWidth={2.4} strokeLinecap="round" />
          <text className="l4-svg-hand l4-svg-sm" x={450} y={181} textAnchor="middle">+ add back</text>
        </>
      ) : (
        <>
          <path d="M245,134 H267 M259,127 L267,134 L259,141" fill="none" stroke="#23201C" strokeWidth={2.4} strokeLinecap="round" strokeLinejoin="round" />
          <path d="M449,134 H471 M463,127 L471,134 L463,141" fill="none" stroke="#23201C" strokeWidth={2.4} strokeLinecap="round" strokeLinejoin="round" />
        </>
      )}

      {/* sliding brass ruler gates */}
      <Gate which={1} post={!preLN} dx={148} />
      <Gate which={2} post={!preLN} dx={176} />

      {/* exit labels */}
      <text className="l4-svg-hand l4-svg-sm" x={534} y={120} textAnchor="middle">out → next block</text>
      <text className="l4-svg-pencil" x={534} y={178} textAnchor="middle">or ln_f after block 12</text>
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/* Stacked conveyor for 350 / 480 and the compact 280 layout           */
/* ------------------------------------------------------------------ */
function MiniGlyph({ kind }: { kind: "lamp" | "pipes" }) {
  if (kind === "lamp") {
    return (
      <svg className="l4-mini-glyph" viewBox="0 0 26 20" aria-hidden="true">
        <path d="M6,9 L20,9 L16,2 L10,2 Z" fill="#F6D64A" stroke="#23201C" strokeWidth={1.4} strokeLinejoin="round" />
        <line x1={6} y1={16} x2={9} y2={12} stroke="#23201C" strokeWidth={1.3} />
        <line x1={13} y1={18} x2={13} y2={13} stroke="#23201C" strokeWidth={1.3} />
        <line x1={20} y1={16} x2={17} y2={12} stroke="#23201C" strokeWidth={1.3} />
      </svg>
    );
  }
  return (
    <svg className="l4-mini-glyph" viewBox="0 0 26 20" aria-hidden="true">
      {[11, 17, 13, 19].map((h, i) => (
        <rect key={i} x={2 + i * 6} y={19 - h} width={4} height={h} rx={1.4} fill={i === 3 ? "#F6D64A" : "#F4EEE0"} stroke="#23201C" strokeWidth={1.2} />
      ))}
    </svg>
  );
}

function GateChip({ id }: { id: "ln_1" | "ln_2" }) {
  return (
    <span className="l4-vgate">
      <span className="l4-vgate-bar" aria-hidden="true">
        {[0, 1, 2, 3, 4, 5].map((k) => (
          <i key={k} />
        ))}
      </span>
      <span className="l4-vgate-lbl">{id}</span>
    </span>
  );
}

function StackFlow({ belts, preLN }: { belts: boolean; preLN: boolean }) {
  const card = (
    <div className="l4-s-item l4-s-card" key="card">
      <span className="l4-s-in">in</span>
      <span className="l4-mini-card" aria-hidden="true">
        {Array.from({ length: 14 }, (_, i) => (
          <i key={i} />
        ))}
      </span>
      <span className="l4-s-lbl">postcard x (4, 64)</span>
    </div>
  );
  const gate = (n: 1 | 2) => (
    <div className="l4-s-item l4-s-gate" key={`gate${n}`}>
      <GateChip id={n === 1 ? "ln_1" : "ln_2"} />
      {!preLN && <span className="l4-s-posttag">add, then norm</span>}
    </div>
  );
  const workshop = (n: 1 | 2) => (
    <div className="l4-s-item l4-s-ws" key={`ws${n}`}>
      {!belts && <span className="l4-snipmark" aria-hidden="true" />}
      <div className="l4-s-shed">
        <span className="l4-s-signtext">{n === 1 ? "1 · Attention: read" : "2 · MLP: think"}</span>
        <MiniGlyph kind={n === 1 ? "lamp" : "pipes"} />
        <span className="l4-edit-chip">edit</span>
      </div>
      {belts && <span className="l4-s-arc" aria-hidden="true" />}
    </div>
  );
  const join = (n: 1 | 2) => (
    <div className="l4-s-item l4-s-join" key={`join${n}`}>
      {belts ? (
        <>
          <span className="l4-plus-circ" aria-hidden="true">+</span>
          <span className="l4-s-pluslbl">+ add back</span>
        </>
      ) : (
        <span className="l4-arrow" aria-hidden="true">→</span>
      )}
    </div>
  );
  const out = (
    <div className="l4-s-item l4-s-out" key="out">
      <span className="l4-s-lbl">out → next block</span>
      <span className="l4-s-tag">or ln_f after block 12</span>
    </div>
  );
  const seq = preLN
    ? [card, gate(1), workshop(1), join(1), gate(2), workshop(2), join(2), out]
    : [card, workshop(1), join(1), gate(1), workshop(2), join(2), gate(2), out];

  return (
    <div className={`l4-conv-stack${belts ? "" : " is-nobelts"}`}>
      {belts && <p className="l4-stack-rail-label">bypass belt: original</p>}
      <div className="l4-stack-flow">{seq}</div>
    </div>
  );
}

function CompactConveyor({ belts, preLN }: { belts: boolean; preLN: boolean }) {
  const rows = [1, 2].map((n) => {
    const gate = (
      <span className="l4-c-gatecell" key="gate">
        <GateChip id={n === 1 ? "ln_1" : "ln_2"} />
        {!preLN && <span className="l4-s-posttag">add, then norm</span>}
      </span>
    );
    const shop = (
      <span className="l4-c-shop" key="shop">
        <span className="l4-s-signtext">{n === 1 ? "1 · Attention: read" : "2 · MLP: think"}</span>
        <span className="l4-edit-chip">edit</span>
      </span>
    );
    const join = (
      <span className="l4-c-join" key="join">
        {belts ? <span className="l4-plus-circ" aria-hidden="true">+</span> : <span className="l4-arrow" aria-hidden="true">→</span>}
      </span>
    );
    return (
      <div className="l4-c-row" key={n}>
        {preLN ? [gate, shop, join] : [shop, join, gate]}
      </div>
    );
  });
  return (
    <div className={`l4-conv-compact${belts ? "" : " is-nobelts"}`}>
      <p className="l4-c-top"><span className="l4-mini-card" aria-hidden="true">{Array.from({ length: 10 }, (_, i) => <i key={i} />)}</span> postcard x (4, 64)</p>
      <div className="l4-c-rows">
        {belts && <span className="l4-c-rail" aria-hidden="true" />}
        {belts && <span className="l4-c-rail-lbl">bypass ×2</span>}
        {rows}
      </div>
      <p className="l4-c-out">out → next block</p>
      <p className="l4-hint">or ln_f after block 12</p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Order tickets                                                       */
/* ------------------------------------------------------------------ */
function Ticket({
  id,
  front,
  back,
  stamp,
  flipped,
  onFlip,
}: {
  id: "A" | "B";
  front: string;
  back: string;
  stamp?: string;
  flipped: boolean;
  onFlip: () => void;
}) {
  return (
    <button
      type="button"
      className={`l4-ticket${flipped ? " is-flipped" : ""}${stamp ? " is-right" : ""}`}
      aria-pressed={flipped}
      aria-label={`Ticket ${id}: ${flipped ? `back — ${stamp ? stamp + ". " : ""}${back}` : front}`}
      onClick={onFlip}
    >
      <span className="l4-ticket-inner">
        <span className="l4-ticket-face l4-ticket-front" aria-hidden="true">
          <span className="l4-ticket-k">Ticket {id}</span>
          <span className="l4-ticket-order">{front}</span>
          <span className="l4-ticket-hole" />
        </span>
        <span className="l4-ticket-face l4-ticket-back" aria-hidden="true">
          {stamp && <span className="l4-stamp">{stamp}</span>}
          <span className="l4-ticket-backtext">{back}</span>
        </span>
      </span>
    </button>
  );
}

/* ------------------------------------------------------------------ */
/* Chapter                                                             */
/* ------------------------------------------------------------------ */
export default function Ch4_1Block() {
  const [rootRef, width] = useWidth<HTMLDivElement>();
  const [belts, setBelts] = useState(true);
  const [preLN, setPreLN] = useState(true);
  const [block, setBlock] = useState(0);
  const [tickets, setTickets] = useState({ A: false, B: false });
  const [lastFlip, setLastFlip] = useState<"A" | "B" | null>(null);
  const postRef = useRef<HTMLButtonElement>(null);
  const preRef = useRef<HTMLButtonElement>(null);

  const compact = width <= 300;
  const wideConv = width >= 600;
  const modeKey: ModeKey = `${preLN ? "pre" : "post"}_${belts ? "on" : "off"}`;
  const curve = NORMS[modeKey];

  // chart frame
  const cvw = compact ? 280 : width >= 600 ? 608 : Math.min(520, Math.max(320, Math.round(width)));
  const cvh = compact ? 156 : 178;
  const L = 30;
  const R = 14;
  const T = 30;
  const B = compact ? 34 : 34;
  const plotW = cvw - L - R;
  const plotH = cvh - T - B;
  const cx = (k: number) => L + (k / 12) * plotW;
  const cy = (v: number) => T + (1 - v / 9) * plotH;
  const pts = (arr: readonly number[]) => arr.map((v, k) => `${cx(k).toFixed(1)},${cy(v).toFixed(1)}`).join(" ");
  const xTicks = width <= 400 ? [0, 6, 12] : [0, 3, 6, 9, 12];

  const minRest = Math.min(...curve.slice(1));
  const maxRest = Math.max(...curve.slice(1));
  const chartAria = `${MODE_LABEL[modeKey]}: signal norm starts ${D3(curve[0])}, ends ${D3(curve[12])}, range ${D3(minRest)} to ${D3(maxRest)} across blocks 1–12.${
    modeKey === "pre_off" ? " It collapses at block 1 to 0.215." : ""
  } Block ${block}: norm ${D3(curve[block])}. Use left and right arrows to scrub.`;

  const onChartKey = (e: KeyboardEvent<SVGSVGElement>) => {
    let next: number | null = null;
    if (e.key === "ArrowLeft") next = Math.max(0, block - 1);
    else if (e.key === "ArrowRight") next = Math.min(12, block + 1);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 12;
    if (next !== null) {
      e.preventDefault();
      setBlock(next);
    }
  };

  const onRulerKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    const next = e.key === "ArrowLeft" || e.key === "ArrowUp";
    setPreLN(next);
    (next ? preRef : postRef).current?.focus();
  };

  const flip = (id: "A" | "B") => {
    setLastFlip(id);
    setTickets((t) => ({ ...t, [id]: !t[id] }));
  };
  const liveTicket =
    lastFlip === "A" && tickets.A
      ? `Ticket A: ${TICKET_A_BACK}`
      : lastFlip === "B" && tickets.B
        ? `Ticket B: ${TICKET_B_BACK}`
        : "";

  return (
    <div ref={rootRef} className={`l4-root l4-block l4-block-${wideConv ? "wide" : compact ? "narrow" : "stack"}`}>
      <h3 className="l4-hand-heading">Read, think, add.</h3>
      <p className="l4-body l4-block-p1">
        The postcard is one token&apos;s row. Attention reads the sentence and writes an edit on a slip; the MLP
        thinks and writes another. The bypass belts add the original postcard back after each stop.
      </p>

      <div className="l4-conv">
        {wideConv ? (
          <WideConveyor belts={belts} preLN={preLN} />
        ) : compact ? (
          <CompactConveyor belts={belts} preLN={preLN} />
        ) : (
          <StackFlow belts={belts} preLN={preLN} />
        )}
      </div>

      <div className="l4-levers">
        <div className="l4-lever">
          <span className="l4-lever-name">Bypass belts</span>
          <button
            type="button"
            role="switch"
            aria-checked={belts}
            aria-label={`Bypass belts: ${belts ? "on" : "cut"}`}
            className={`l4-belt-switch${belts ? " is-on" : ""}`}
            onClick={() => setBelts((v) => !v)}
          >
            <span className={belts ? "is-active" : ""}>on</span>
            <span className="l4-switch-track" aria-hidden="true">
              <span className="l4-switch-knob" />
            </span>
            <span className={!belts ? "is-active" : ""}>cut</span>
          </button>
        </div>
        <div className="l4-lever l4-lever-ruler">
          <span className="l4-lever-name">Ruler</span>
          <div className="l4-ruler-group" role="radiogroup" aria-label="Ruler order" onKeyDown={onRulerKey}>
            <button
              ref={preRef}
              type="button"
              role="radio"
              aria-checked={preLN}
              tabIndex={preLN ? 0 : -1}
              className={preLN ? "is-on" : ""}
              onClick={() => setPreLN(true)}
            >
              pre-LN
            </button>
            <button
              ref={postRef}
              type="button"
              role="radio"
              aria-checked={!preLN}
              tabIndex={preLN ? -1 : 0}
              className={!preLN ? "is-on" : ""}
              onClick={() => setPreLN(false)}
            >
              post-LN
            </button>
          </div>
          <span className="l4-lever-note">GPT-2 puts the ruler first.</span>
        </div>
      </div>
      <p className="l4-feedback l4-block-feedback" aria-live="polite">
        {FEEDBACK[modeKey]}
      </p>

      <p className="l4-body l4-block-p2">
        With the belts on, the page keeps its size across twelve blocks. Cut them and the first workshop replaces
        it — thirty-five times smaller, and every later block overwrites that too.
      </p>

      <div className="l4-chart-band">
        <div className="l4-chart-head">
          <span className="l4-chart-title">signal size per token · mean L2 norm</span>
          <span className="l4-chart-readout" aria-live="polite">
            Block {block} · norm {D3(curve[block])}
          </span>
        </div>
        <svg
          className="l4-chart-svg"
          viewBox={`0 0 ${cvw} ${cvh}`}
          tabIndex={0}
          role="img"
          aria-label={chartAria}
          onKeyDown={onChartKey}
        >
          {/* hand-ruled grid */}
          <g className="l4-chart-grid" aria-hidden="true">
            {[0, 2, 4, 6, 8].map((v) => (
              <line key={v} x1={L} y1={cy(v)} x2={cvw - R} y2={cy(v)} />
            ))}
            {Array.from({ length: 13 }, (_, k) => (
              <line key={k} x1={cx(k)} y1={T} x2={cx(k)} y2={cy(0)} />
            ))}
          </g>
          {/* axes */}
          <line x1={L} y1={T} x2={L} y2={cy(0)} stroke="#6E675E" strokeWidth={1.4} />
          <line x1={L} y1={cy(0)} x2={cvw - R} y2={cy(0)} stroke="#6E675E" strokeWidth={1.4} />
          <g className="l4-axis-text" aria-hidden="true">
            {[0, 4, 8].map((v) => (
              <text key={v} x={L - 6} y={cy(v) + 4} textAnchor="end">
                {v}
              </text>
            ))}
            {Array.from({ length: 13 }, (_, k) => (
              <line key={k} x1={cx(k)} y1={cy(0)} x2={cx(k)} y2={cy(0) + 4} stroke="#6E675E" strokeWidth={1.2} />
            ))}
            {xTicks.map((k) => (
              <text key={k} x={cx(k)} y={cy(0) + 16} textAnchor="middle">
                {k}
              </text>
            ))}
            <text x={cvw - R} y={cy(0) + 28} textAnchor="end" className="l4-axis-word">
              block
            </text>
          </g>

          {/* faint pre_on reference when another mode is active */}
          {modeKey !== "pre_on" && (
            <polyline className="l4-curve-ref" points={pts(NORMS.pre_on)} fill="none" stroke="#6E675E" strokeWidth={1.6} strokeDasharray="1.5 4.5" />
          )}

          {/* active curve */}
          <g key={modeKey} className={`l4-curve l4-curve-${modeKey}`}>
            <polyline
              points={pts(curve)}
              fill="none"
              stroke={modeKey === "pre_off" ? "#C8462F" : modeKey.startsWith("post") ? "#2F5D8C" : "#23201C"}
              strokeWidth={3}
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeDasharray={modeKey === "post_off" ? "6 4.5" : undefined}
            />
            {curve.map((v, k) =>
              modeKey === "post_off" ? (
                <line key={k} x1={cx(k)} y1={cy(v) - 4.5} x2={cx(k)} y2={cy(v) + 4.5} stroke="#C8462F" strokeWidth={2.2} strokeLinecap="round" />
              ) : (
                <circle key={k} cx={cx(k)} cy={cy(v)} r={3.8} fill="#F6D64A" stroke="#23201C" strokeWidth={1.3} />
              )
            )}
          </g>

          {/* callouts */}
          {modeKey === "pre_on" && (
            <text className="l4-chart-tag" x={cvw - R} y={17} textAnchor="end">
              {CALLOUT.pre_on}
            </text>
          )}
          {modeKey === "post_on" && (
            <text className="l4-chart-tag" x={cvw - R} y={17} textAnchor="end">
              {CALLOUT.post_on}
            </text>
          )}
          {modeKey === "post_off" && (
            <text className="l4-chart-tag l4-chart-tag-blue" x={cvw - R} y={17} textAnchor="end">
              {CALLOUT.post_off}
            </text>
          )}
          {modeKey === "pre_off" && (
            <>
              <text className="l4-chart-tag l4-chart-tag-red" x={cx(1) + 8} y={cy(0.215) - 12}>
                {CALLOUT.pre_off}
              </text>
              <text className="l4-chart-tag l4-chart-tag-red" x={cvw - R} y={cy(0.182) - 10} textAnchor="end">
                0.182
              </text>
            </>
          )}

          {/* scrub line + active ring */}
          <line x1={cx(block)} y1={T - 2} x2={cx(block)} y2={cy(0)} stroke="#6E675E" strokeWidth={1.3} strokeDasharray="3 3" />
          <circle cx={cx(block)} cy={cy(curve[block])} r={6} fill="none" stroke="#23201C" strokeWidth={2} />
          <circle cx={cx(block)} cy={cy(curve[block])} r={2} fill="#23201C" />

          {/* 44px tap targets at every checkpoint (the native range replaces them at 280) */}
          {!compact &&
            curve.map((v, k) => (
              <circle
                key={k}
                cx={cx(k)}
                cy={cy(v)}
                r={22}
                fill="transparent"
                style={{ cursor: "pointer" }}
                onPointerEnter={() => setBlock(k)}
                onClick={() => setBlock(k)}
              />
            ))}
        </svg>
        {compact && (
          <input
            className="l4-chart-range"
            type="range"
            min={0}
            max={12}
            step={1}
            value={block}
            aria-label={`Block ${block} · norm ${D3(curve[block])}`}
            onChange={(e) => setBlock(Number(e.target.value))}
          />
        )}
      </div>

      {/* Check: order tickets */}
      <div className="l4-check l4-ticket-check">
        <p className="l4-prompt-hand">Pre-LN: which order?</p>
        <div className="l4-tickets">
          <Ticket id="A" front="norm → add" back={TICKET_A_BACK} stamp="pre-LN · GPT-2" flipped={tickets.A} onFlip={() => flip("A")} />
          <Ticket id="B" front="add → norm" back={TICKET_B_BACK} flipped={tickets.B} onFlip={() => flip("B")} />
        </div>
        <span className="l4-sr" aria-live="polite">
          {liveTicket}
        </span>
      </div>

      <p className="l4-bridge">Stack the block, polish the last page once, and ask the dictionary what comes next.</p>

      <p className="l4-code-note">
        Point at the two residual adds (<code>x = x + …</code> and <code>return x + …</code>) and{" "}
        <code>ln(x, p[&apos;g1&apos;], p[&apos;b1&apos;])</code> inside the attention call: the ruler reads before
        the workshop.
      </p>
      <CodeBlock code={BLOCK_CODE} label="lesson4/block.py" highlightLines={[18, 20]} output={BLOCK_OUT} />
    </div>
  );
}
