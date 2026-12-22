import { useState, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { TINY } from "../../data";
import { Live, Mono, RoughG, TapeNote, Tick, useSay } from "./parts";
import "./lesson.css";

const PY_SHAPES = `import numpy as np

B, T, d, nq, nkv, hd = 2, 5, 64, 4, 2, 16
rng = np.random.default_rng(0)
x = rng.normal(size=(B, T, d))                     # (2, 5, 64)
Wq, Wk, Wv = (rng.normal(scale=0.1, size=s) for s in
              ((d, nq * hd), (d, nkv * hd), (d, nkv * hd)))
q = (x @ Wq).reshape(B, T, nq, hd)                 # (2, 5, 4, 16)
k = (x @ Wk).reshape(B, T, nkv, hd)                # (2, 5, 2, 16)
v = (x @ Wv).reshape(B, T, nkv, hd)
print(x.shape, q.shape, k.shape, v.shape)
print("query heads per kv head:", nq // nkv)
print("7B group:", 28 // 4)`;

const OUT_SHAPES = `(2, 5, 64) (2, 5, 4, 16) (2, 5, 2, 16) (2, 5, 2, 16)
query heads per kv head: 2
7B group: 7`;

type StageId = "ids" | "x" | "q" | "kv" | "logits";
type MissId = StageId | "guard";

interface Stage {
  id: StageId;
  name: string;
  back: string;
  shape: (b: number, t: number) => string;
}

const STAGES: Stage[] = [
  { id: "ids", name: "ids", back: "token ids, before the table", shape: (b, t) => `(${b}, ${t})` },
  {
    id: "x",
    name: "x",
    back: `one ${TINY.dModel}-number row per token`,
    shape: (b, t) => `(${b}, ${t}, ${TINY.dModel})`,
  },
  {
    id: "q",
    name: "q",
    back: `${TINY.heads} query heads of ${TINY.headDim}`,
    shape: (b, t) => `(${b}, ${t}, ${TINY.heads}, ${TINY.headDim})`,
  },
  {
    id: "kv",
    name: "k, v",
    back: `${TINY.kvHeads} shared KV heads of ${TINY.headDim}`,
    shape: (b, t) => `(${b}, ${t}, ${TINY.kvHeads}, ${TINY.headDim})`,
  },
  {
    id: "logits",
    name: "logits",
    back: `${TINY.vocab} next-token scores per slot`,
    shape: (b, t) => `(${b}, ${t}, ${TINY.vocab})`,
  },
];

const B_DEF = 2;
const T_DEF = 5;
const B_MAX = 4;
const T_MAX = 8;

function chainSay(b: number, t: number): string {
  return `B ${b}, T ${t}. ${STAGES.map((s) => `${s.name} ${s.shape(b, t)}`).join(", ")}.`;
}

const NUDGE_PLAIN: Record<MissId, string> = {
  x: "That is x: one 64-number row per token. The query splits 64 into 4 heads of 16.",
  kv: "Keys and values keep only 2 KV heads. Queries have 4 heads of 16.",
  ids: "That is the token-id grid, (B, T); no head axis yet.",
  logits: "That is the exit: 256 next-token scores per slot.",
  guard: "Set B = 2 and T = 5 first; the tags follow the cart.",
  q: "",
};

const NUDGE_NODE: Record<MissId, ReactNode> = {
  x: (
    <>
      That is <Mono>x</Mono>: one 64-number row per token. The query splits 64 into 4 heads of 16.
    </>
  ),
  kv: <>Keys and values keep only 2 KV heads. Queries have 4 heads of 16.</>,
  ids: (
    <>
      That is the token-id grid, <Mono>(B, T)</Mono>; no head axis yet.
    </>
  ),
  logits: <>That is the exit: 256 next-token scores per slot.</>,
  guard: (
    <>
      Set <Mono>B = 2</Mono> and <Mono>T = 5</Mono> first; the tags follow the cart.
    </>
  ),
  q: <></>,
};

const REVEAL_PLAIN =
  "Queries: q = (x @ Wq).reshape(B, T, 4, 16) gives (2, 5, 4, 16). Keys and values keep 2 KV heads, (2, 5, 2, 16).";

const REVEAL_NODE = (
  <>
    Queries: <Mono>q = (x @ Wq).reshape(B, T, 4, 16)</Mono> gives <Mono>(2, 5, 4, 16)</Mono>. Keys and values
    keep 2 KV heads, <Mono>(2, 5, 2, 16)</Mono>.
  </>
);

const WHEEL_L = roughEllipse(30, 30, 50, 50, {
  seed: "qw1-12-cart-wheel-l",
  stroke: "#23201c",
  strokeWidth: 2.2,
  roughness: 1.3,
});
const WHEEL_R = roughEllipse(30, 30, 50, 50, {
  seed: "qw1-12-cart-wheel-r",
  stroke: "#23201c",
  strokeWidth: 2.2,
  roughness: 1.3,
});
const WHEEL_HUBS = roughEllipse(30, 30, 15, 15, {
  seed: "qw1-12-cart-hub",
  stroke: "#23201c",
  strokeWidth: 1.6,
  roughness: 1.2,
  fill: "#c9a24b",
});
const SPOKES = [0, 1, 2, 3, 4, 5].flatMap((i) => {
  const a = (Math.PI * i) / 6;
  return roughLine(30 - 24 * Math.cos(a), 30 - 24 * Math.sin(a), 30 + 24 * Math.cos(a), 30 + 24 * Math.sin(a), {
    seed: `qw1-12-spoke-${i}`,
    stroke: "#23201c",
    strokeWidth: 1.1,
    roughness: 1.2,
  });
});
const HANDLE_1 = roughLine(4, 12, 34, 26, {
  seed: "qw1-12-cart-handle-1",
  stroke: "#6b5326",
  strokeWidth: 4,
  roughness: 1.5,
});
const HANDLE_2 = roughLine(4, 24, 34, 34, {
  seed: "qw1-12-cart-handle-2",
  stroke: "#6b5326",
  strokeWidth: 4,
  roughness: 1.5,
});

function Wheel({ paths }: { paths: typeof WHEEL_L }) {
  return (
    <svg viewBox="0 0 60 60" aria-hidden="true" focusable="false">
      <RoughG paths={paths} />
      <RoughG paths={SPOKES} />
      <RoughG paths={WHEEL_HUBS} />
    </svg>
  );
}

export default function Ch1_2Shapes() {
  const [b, setB] = useState(B_DEF);
  const [t, setT] = useState(T_DEF);
  const [flipped, setFlipped] = useState<Set<StageId>>(() => new Set());
  const [lastFlipped, setLastFlipped] = useState<StageId | null>(null);
  const [miss, setMiss] = useState<MissId | null>(null);
  const [solved, setSolved] = useState(false);
  const [msg, say] = useSay();

  const stepB = (d: number) => {
    const next = Math.min(B_MAX, Math.max(1, b + d));
    if (next === b) return;
    setB(next);
    if (!solved) setMiss(null);
    say(chainSay(next, t));
  };

  const stepT = (d: number) => {
    const next = Math.min(T_MAX, Math.max(1, t + d));
    if (next === t) return;
    setT(next);
    if (!solved) setMiss(null);
    say(chainSay(b, next));
  };

  const tapBasket = (stage: Stage) => {
    const willFlip = !flipped.has(stage.id);
    setFlipped((prev) => {
      const next = new Set(prev);
      if (willFlip) next.add(stage.id);
      else next.delete(stage.id);
      return next;
    });
    setLastFlipped(stage.id);
    const anchor = b === B_DEF && t === T_DEF;
    if (anchor) {
      if (stage.id === "q") {
        setSolved(true);
        setMiss(null);
        say(`Mint tick. ${REVEAL_PLAIN}`);
      } else if (solved) {
        say(`Mint tick. ${REVEAL_PLAIN}`);
      } else {
        setMiss(stage.id);
        say(NUDGE_PLAIN[stage.id]);
      }
      return;
    }
    if (solved) {
      say(
        willFlip
          ? `${stage.name} tag flipped: ${stage.back}.`
          : `${stage.name} tag back: ${stage.shape(b, t)}.`
      );
    } else {
      setMiss("guard");
      say(NUDGE_PLAIN.guard);
    }
  };

  const resetBT = () => {
    setB(B_DEF);
    setT(T_DEF);
    setFlipped(new Set());
    setLastFlipped(null);
    if (!solved) setMiss(null);
    say("Cart reset: B 2, T 5, tags folded back.");
  };

  const atDefault = b === B_DEF && t === T_DEF && flipped.size === 0;
  const feedback: ReactNode = solved ? (
    <>
      <Tick className="qw1-12-feedback-tick" />
      <span>{REVEAL_NODE}</span>
    </>
  ) : miss ? (
    <span>{NUDGE_NODE[miss]}</span>
  ) : null;

  return (
    <div className="qw1-ch qw1-12">
      <p className="qw1-handline">Five baskets, five shapes, one cart.</p>

      <div className="qw1-12-stage">
        <div className="qw1-12-steps">
          <div className="qw1-12-step">
            <span className="qw1-12-steplbl">B</span>
            <button
              type="button"
              className="qw1-12-stepbtn"
              aria-label="Decrease B"
              onClick={() => stepB(-1)}
              disabled={b <= 1}
            >
              −
            </button>
            <span className="qw1-12-stepval">{b}</span>
            <button
              type="button"
              className="qw1-12-stepbtn"
              aria-label="Increase B"
              onClick={() => stepB(1)}
              disabled={b >= B_MAX}
            >
              +
            </button>
          </div>
          <div className="qw1-12-step">
            <span className="qw1-12-steplbl">T</span>
            <button
              type="button"
              className="qw1-12-stepbtn"
              aria-label="Decrease T"
              onClick={() => stepT(-1)}
              disabled={t <= 1}
            >
              −
            </button>
            <span className="qw1-12-stepval">{t}</span>
            <button
              type="button"
              className="qw1-12-stepbtn"
              aria-label="Increase T"
              onClick={() => stepT(1)}
              disabled={t >= T_MAX}
            >
              +
            </button>
          </div>
        </div>

        <button type="button" className="qw1-btn qw1-12-reset" onClick={resetBT} disabled={atDefault}>
          Reset B, T
        </button>

        <div className="qw1-12-flag">
          <div className="qw1-12-pennant">
            <svg viewBox="0 0 100 62" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <path
                d="M2 3 C 26 2, 60 3, 97 31 C 60 59, 26 60, 2 59 Z"
                fill="#fbf2da"
                stroke="#23201c"
                strokeWidth="1.7"
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
              <path
                d="M8 8 C 28 8, 56 12, 82 31 M 8 54 C 28 54, 56 50, 82 31"
                fill="none"
                stroke="#c8462f"
                strokeWidth="1.1"
                strokeDasharray="4 3"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
            <span className="qw1-12-pennant-text">
              <span className="qw1-12-pennant-main">
                <span>4 Q</span>
                <span className="qw1-12-pdot"> · </span>
                <span>2 KV</span>
              </span>
              <span className="qw1-12-pennant-sub">2 each</span>
            </span>
          </div>
          <svg className="qw1-12-bracket" viewBox="0 0 96 42" aria-hidden="true" focusable="false">
            {[12, 34, 58, 80].map((x, i) => (
              <g key={x}>
                <path
                  d={`M${x} 15 L${x} 24 C${x} 28, ${i < 2 ? 30 : 66} 28, ${i < 2 ? 30 : 66} 28`}
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="1.5"
                />
                <circle cx={x} cy="9" r="5.4" fill="#fbf7ee" stroke="#2f5d8c" strokeWidth="1.5" />
                <text x={x} y="12" textAnchor="middle" fontSize="7.4" fontFamily="ui-monospace, Menlo, monospace" fill="#2f5d8c">
                  Q
                </text>
              </g>
            ))}
            {[30, 66].map((x) => (
              <g key={x}>
                <circle cx={x} cy="32" r="6.4" fill="#e2ecf6" stroke="#2f5d8c" strokeWidth="1.5" />
                <text x={x} y="34.6" textAnchor="middle" fontSize="6" fontFamily="ui-monospace, Menlo, monospace" fill="#2f5d8c">
                  KV
                </text>
              </g>
            ))}
          </svg>
          <div className="qw1-12-polnote">
            <span className="qw1-12-poltie" aria-hidden="true" />
            7B: 28 Q / 4 KV → 7 each
          </div>
        </div>

        <div className="qw1-12-cart">
          <div className="qw1-12-baskets">
            {STAGES.map((stage) => {
              const isFlipped = flipped.has(stage.id);
              const shape = stage.shape(b, t);
              const isLast = lastFlipped === stage.id;
              return (
                <button
                  key={stage.id}
                  type="button"
                  className={`qw1-12-basket${isFlipped ? " qw1-is-flip" : ""}${isLast ? " qw1-is-last" : ""}`}
                  aria-pressed={isFlipped}
                  onClick={() => tapBasket(stage)}
                >
                  <span className="qw1-12-btop">
                    <span className="qw1-12-brim">{stage.name}</span>
                    <span className="qw1-12-bbowl" aria-hidden="true" />
                  </span>
                  <span className={`qw1-12-tag${isFlipped ? " qw1-is-back" : ""}`}>
                    <span key={isFlipped ? "back" : "shape"} className="qw1-12-tagtext">
                      {isFlipped ? stage.back : shape}
                    </span>
                    {stage.id === "q" && solved && <Tick className="qw1-12-tagtick" />}
                  </span>
                </button>
              );
            })}
          </div>
          <div className="qw1-12-cartbed" aria-hidden="true">
            <span className="qw1-12-plank" />
            <span className="qw1-12-handles">
              <svg viewBox="0 0 40 40" focusable="false">
                <RoughG paths={HANDLE_1} />
                <RoughG paths={HANDLE_2} />
              </svg>
            </span>
            <span className="qw1-12-wheel qw1-12-wheel-l">
              <Wheel paths={WHEEL_L} />
            </span>
            <span className="qw1-12-wheel qw1-12-wheel-r">
              <Wheel paths={WHEEL_R} />
            </span>
          </div>
        </div>

        <div className="qw1-12-chalk">
          <span className="qw1-12-smudge" aria-hidden="true" />
          <span className="qw1-12-chain">
            {STAGES.map((s, i) => (
              <span key={s.id} className="qw1-12-chainitem">
                {i > 0 && (
                  <span className="qw1-12-chainarrow" aria-hidden="true">
                    →
                  </span>
                )}
                <span className="qw1-12-chainstage">{s.name}</span>{" "}
                <span className="qw1-12-chainshape">{s.shape(b, t)}</span>
              </span>
            ))}
          </span>
          <MarginNote tone="pencil" className="qw1-12-chalknote">
            shapes follow B, T
          </MarginNote>
        </div>
      </div>

      <div className="qw1-12-check">
        <p className="qw1-12-prompt">
          With B = 2 and T = 5, tap the basket whose tag reads the query shape <Mono>(2, 5, 4, 16)</Mono>.
        </p>
        <p className="qw1-12-feedback">{feedback}</p>
      </div>

      <Live id="qw1-12-status" msg={msg} />

      <div className="qw1-prose">
        <p className="qw1-para">
          A batch of token ids is a grid <Py>(B, T)</Py>. Embedding turns it into <Py>x</Py>, one 64-number row
          per token.
        </p>
        <p className="qw1-para">
          Queries split 64 into four heads of 16: <Py>(B, T, 4, 16)</Py>. Keys and values share two KV heads:{" "}
          <Py>(B, T, 2, 16)</Py>. The exit writes 256 scores per slot.
        </p>
      </div>

      <TapeNote>Tiny Qwen: vocab 256, 64 wide, 4 Q / 2 KV heads.</TapeNote>

      <div className="qw1-code-wrap">
        <CodeBlock label="1.2_shapes.py" code={PY_SHAPES} output={OUT_SHAPES} highlightLines={[6, 7]} />
      </div>

      <p className="qw1-bridge">Shapes are the plan. Next, count every number Tiny Qwen installs.</p>
    </div>
  );
}
