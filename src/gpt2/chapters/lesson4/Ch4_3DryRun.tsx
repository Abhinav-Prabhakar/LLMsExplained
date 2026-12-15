import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { CANONICAL } from "../../data";
import { TRACE_NORM, TRACE_VEC } from "./l4data";
import { useWidth } from "./parts";
import "./lesson.css";

const GPT_CODE = `# gpt.py — the whole forward pass: ids (B, T) -> logits (B, T, 256)
import numpy as np
SQRT2PI = np.sqrt(2 / np.pi)

def ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def gelu(x):
    return 0.5 * x * (1 + np.tanh(SQRT2PI * (x + 0.044715 * x**3)))

def attn(x, p, nh=4):                       # x: (B, T, 64) -> (B, T, 64)
    B, T, C = x.shape; d = C // nh
    qkv = x @ p['c_attn'] + p['b_attn']                            # (B, T, 192)
    q, k, v = qkv.reshape(B, T, 3, nh, d).transpose(2, 0, 3, 1, 4) # each (B, 4, T, 16)
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d)                   # (B, 4, T, T)
    s = s + np.triu(np.full((T, T), -1e10), 1)                     # no peeking ahead
    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    y = (w @ v).transpose(0, 2, 1, 3).reshape(B, T, C)             # (B, T, 64)
    return y @ p['c_proj'] + p['b_proj']

def block(x, p):
    x = x + attn(ln(x, p['g1'], p['b1']), p)                       # read  + add
    m = gelu(ln(x, p['g2'], p['b2']) @ p['c_fc'] + p['b_fc']) @ p['m_proj'] + p['m_bias']
    return x + m                                                   # think + add

def gpt_forward(ids, P):                    # ids: (B, T) ints in 0..255
    B, T = ids.shape
    x = P['wte'][ids] + P['wpe'][:T]                               # (B, T, 64)
    for p in P['blocks']:
        x = block(x, p)                                            # (B, T, 64)
    x = ln(x, P['gf'], P['bf'])                                    # ln_f -> (B, T, 64)
    return x @ P['wte'].T                                          # tied -> (B, T, 256)

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

rng = np.random.default_rng(0)
w = lambda *s: rng.standard_normal(s) * 0.02
C, H, V = 64, 256, 256
P = {'wte': w(V, C), 'wpe': w(64, C), 'gf': np.ones(C), 'bf': np.zeros(C), 'blocks': [
    {'c_attn': w(C, 3 * C), 'b_attn': np.zeros(3 * C), 'c_proj': w(C, C), 'b_proj': np.zeros(C),
     'c_fc': w(C, H), 'b_fc': np.zeros(H), 'm_proj': w(H, C), 'm_bias': np.zeros(C),
     'g1': np.ones(C), 'b1': np.zeros(C), 'g2': np.ones(C), 'b2': np.zeros(C)} for _ in range(2)]}
ids = np.array([[116, 104, 101, 32, 99]])   # five ids in 0..255: "t h e ␣ c", shape (1, 5)
logits = gpt_forward(ids, P)
print(logits.shape, logits[0, -1, :3].round(3))
canon = softmax(np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2]))
print(canon.round(4), canon[:5].sum().round(3))`;

const GPT_OUT = `(1, 5, 256) [-0.035  0.046 -0.018]
[0.4281 0.2349 0.1575 0.0955 0.0579 0.026 ] 0.974`;

type GlyphKind = "prompt" | "embed" | "attn" | "mlp" | "ruler" | "head";
const STATIONS: { id: number; name: string; tag: string; sub: string; glyph: GlyphKind }[] = [
  { id: 1, name: "Prompt", tag: "ids (1, 5)", sub: "five tokens", glyph: "prompt" },
  { id: 2, name: "Embed", tag: "x (1, 5, 64)", sub: "wte[ids] + wpe[:T]", glyph: "embed" },
  { id: 3, name: "Block 1 · attention", tag: "(1, 5, 64)", sub: "q, k, v (1, 5, 64) → scores (1, 4, 5, 5)", glyph: "attn" },
  { id: 4, name: "Block 1 · MLP", tag: "(1, 5, 64)", sub: "c_fc (1, 5, 256) → GELU → c_proj → add", glyph: "mlp" },
  { id: 5, name: "Block 2 · attention", tag: "(1, 5, 64)", sub: "q, k, v (1, 5, 64) → scores (1, 4, 5, 5)", glyph: "attn" },
  { id: 6, name: "Block 2 · MLP", tag: "(1, 5, 64)", sub: "(1, 5, 256) → GELU → add", glyph: "mlp" },
  { id: 7, name: "ln_f", tag: "x (1, 5, 64)", sub: "mean 0, std ≈ 1", glyph: "ruler" },
  { id: 8, name: "Tied head", tag: "logits (1, 5, 256)", sub: "last row @ wte.T", glyph: "head" },
];

const PEEK_LINE: Record<number, string> = {
  1: "Five token ids; no vectors yet.",
  2: "last position: wte[id] + wpe[4] · norm 0.214",
  3: "norm 0.231 · q, k, v split into 4 heads of 16",
  4: "norm 0.346 · hidden (1, 5, 256) narrowed back to 64",
  5: "norm 0.374",
  6: "norm 0.379",
  7: "norm 7.982 · every row mean 0, std ≈ 1",
  8: "row of 256 scores for position 5 · norm 2.563",
};

type GateState = "closed" | "open" | "answered";
type BoardKey = "ln_f" | "wte + wpe" | "softmax";
const BOARDS: { key: BoardKey; label: string }[] = [
  { key: "ln_f", label: "ln_f" },
  { key: "wte + wpe", label: "wte + wpe" },
  { key: "softmax", label: "softmax" },
];
const GATE_OK = "Right: ln_f once at the top, then the tied head.";
const GATE_EMB =
  "Embeddings already happened at station 2; blocks never add them again. What polishes the row before the head?";
const GATE_SOFTMAX = "Softmax needs logits first. One station to go before the scores exist.";
const END_NOTE =
  "End of the line. The station shapes are Tiny GPT-2's real shapes; this six-candidate table is the hand-worked one.";

const TOKENS = CANONICAL.tokens;
const PROBS = CANONICAL.probs;
const LOGITS = CANONICAL.logits;
const TOP5 = [0, 1, 2, 3, 4];
const TOP5_MASS = (PROBS.slice(0, 5).reduce((a, b) => a + b, 0) * 100).toFixed(1);

type Mode = "snake" | "stack" | "narrow";

function Glyph({ kind }: { kind: GlyphKind }) {
  switch (kind) {
    case "prompt":
      return (
        <svg viewBox="0 0 58 26" aria-hidden="true">
          <path d="M3,8 L55,7 L54,20 L4,19 Z" fill="#FFFBF0" stroke="#23201C" strokeWidth="1.3" strokeDasharray="3 2" />
          <text x="29" y="16" textAnchor="middle" fontSize="8" fontFamily="Patrick Hand, cursive" fill="#23201C">
            the cat sat on the
          </text>
        </svg>
      );
    case "embed":
      return (
        <svg viewBox="0 0 58 26" aria-hidden="true">
          <rect x="3" y="6" width="21" height="15" rx="1.5" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
          <rect x="4.5" y="7.5" width="18" height="12" rx="1" fill="none" stroke="#23201C" strokeWidth="0.8" strokeDasharray="2 1.5" />
          <text x="13.5" y="17" textAnchor="middle" fontSize="7.5" fontFamily="Patrick Hand, cursive">wte</text>
          <text x="29" y="17" textAnchor="middle" fontSize="10" fontFamily="Patrick Hand, cursive">+</text>
          <rect x="34" y="6" width="21" height="15" rx="1.5" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" />
          <rect x="35.5" y="7.5" width="18" height="12" rx="1" fill="none" stroke="#23201C" strokeWidth="0.8" strokeDasharray="2 1.5" />
          <text x="44.5" y="17" textAnchor="middle" fontSize="7.5" fontFamily="Patrick Hand, cursive">wpe</text>
        </svg>
      );
    case "attn":
      return (
        <svg viewBox="0 0 54 26" aria-hidden="true">
          <path d="M9,13 L23,13 L19,5 L13,5 Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.3" strokeLinejoin="round" />
          <line x1="9" y1="21" x2="13" y2="16" stroke="#23201C" strokeWidth="1.2" />
          <line x1="16" y1="23" x2="16" y2="17" stroke="#23201C" strokeWidth="1.2" />
          <line x1="23" y1="21" x2="19" y2="16" stroke="#23201C" strokeWidth="1.2" />
          <path d="M31,13 L37,16 L37,24 L31,21 Z" fill="#FBF7EE" stroke="#23201C" strokeWidth="1.3" strokeLinejoin="round" />
          <path d="M37,16 L47,12 L47,20 L37,24 Z" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.3" strokeLinejoin="round" />
        </svg>
      );
    case "mlp":
      return (
        <svg viewBox="0 0 54 26" aria-hidden="true">
          {[14, 21, 16, 23].map((h, i) => (
            <rect key={i} x={12 + i * 9} y={25 - h} width={6} height={h} rx={2} fill={i === 3 ? "#F6D64A" : "#F4EEE0"} stroke="#23201C" strokeWidth="1.3" />
          ))}
        </svg>
      );
    case "ruler":
      return (
        <svg viewBox="0 0 58 26" aria-hidden="true">
          <rect x="4" y="8" width="50" height="11" rx="2" fill="#E8CF8C" stroke="#6B5218" strokeWidth="1.4" />
          {[9, 15, 21, 27, 33, 39, 45].map((x) => (
            <line key={x} x1={x} y1="9" x2={x} y2={x % 2 === 0 ? 15 : 16.5} stroke="#6B5218" strokeWidth="1.1" />
          ))}
        </svg>
      );
    case "head":
      return (
        <svg viewBox="0 0 58 26" aria-hidden="true">
          <rect x="3" y="6" width="15" height="15" rx="1.5" fill="#FFFBF0" stroke="#23201C" strokeWidth="1.3" />
          <text x="10.5" y="18" textAnchor="middle" fontSize="10" fontFamily="Caveat, cursive">x</text>
          {[0, 1, 2].map((i) => (
            <rect key={i} x={26 + i * 10} y={5 + i * 2} width="12" height="14" rx="1" fill="#FBF7EE" stroke="#2F5D8C" strokeWidth="1.2" />
          ))}
        </svg>
      );
  }
}

function PeekBars({ station, narrow }: { station: number; narrow: boolean }) {
  const target = narrow ? 32 : 64;
  const vec = station > 1 ? TRACE_VEC[station] : null;
  const vals: number[] | null = vec
    ? Array.from({ length: target }, (_, b) => {
        const g = vec.length / target;
        const s = Math.floor(b * g);
        const e = Math.floor((b + 1) * g);
        let sum = 0;
        for (let k = s; k < e; k++) sum += vec[k];
        return sum / Math.max(1, e - s);
      })
    : null;
  const W = 560;
  const H = 36;
  const mid = H / 2;
  const max = vals ? Math.max(...vals.map((v) => Math.abs(v)), 1e-6) : 1;
  const step = W / target;
  const bw = Math.max(2, step * 0.62);
  return (
    <svg className="l4-peek-svg" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
      <line x1={0} y1={mid} x2={W} y2={mid} stroke="rgba(35,32,28,0.25)" strokeWidth={0.8} />
      {Array.from({ length: target }, (_, i) => {
        const x = i * step + (step - bw) / 2;
        if (!vals) {
          return <rect key={i} x={x} y={mid - 0.9} width={bw} height={1.8} fill="rgba(110,103,94,0.35)" />;
        }
        const v = vals[i];
        const h = Math.max(1.2, (Math.abs(v) / max) * (mid - 2));
        return (
          <rect
            key={i}
            x={x}
            y={v >= 0 ? mid - h : mid}
            width={bw}
            height={h}
            fill={v >= 0 ? "#2F5D8C" : "#6E675E"}
            opacity={0.84}
            rx={0.6}
          />
        );
      })}
    </svg>
  );
}

export default function Ch4_3DryRun() {
  const [rootRef, width] = useWidth<HTMLDivElement>();
  const mode: Mode = width <= 300 ? "narrow" : width >= 600 ? "snake" : "stack";

  const [station, setStation] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [peek, setPeek] = useState(false);
  const [gate, setGate] = useState<GateState>("closed");
  const [gateMsg, setGateMsg] = useState("");
  const [gateChoice, setGateChoice] = useState<BoardKey | null>(null);
  const [gatePulse, setGatePulse] = useState(0);
  const [announce, setAnnounce] = useState("");

  const firstBoardRef = useRef<HTMLButtonElement>(null);
  const stepRef = useRef<HTMLButtonElement>(null);
  const runRef = useRef<HTMLButtonElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const plateRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [cardPos, setCardPos] = useState({ left: 0, top: 0, rail: 0 });

  const arrive = (next: number, via: "auto" | "manual") => {
    setStation(next);
    if (via === "manual") {
      const st = STATIONS[next - 1];
      const base = `Station ${next} of 8, ${st.name}, shape ${st.tag}`;
      setAnnounce(next === 8 ? `${base}. ${END_NOTE}` : base);
    }
    if (next === 6 && gate !== "answered") {
      setGate("open");
      setPlaying(false);
      setGateMsg("");
      setGateChoice(null);
    }
  };

  const tryAdvance = (via: "auto" | "manual") => {
    if (station >= 8) return;
    if (station === 6 && gate !== "answered") {
      setPlaying(false);
      if (gate === "open") {
        setGatePulse((k) => k + 1);
      } else {
        setGate("open");
        setGateMsg("");
        setGateChoice(null);
      }
      return;
    }
    arrive(station + 1, via);
  };

  // Autoplay: one station every 1100ms; paused on gate / end / focus inside / unmount.
  useEffect(() => {
    if (!playing) return;
    if (station >= 8 || (station === 6 && gate !== "answered")) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => tryAdvance("auto"), 1100);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, station, gate]);

  // Focus moves into the gate when it opens (including a re-pulse), and to Step when the gate is answered.
  useEffect(() => {
    if (gate === "open") firstBoardRef.current?.focus();
  }, [gate, gatePulse]);
  useEffect(() => {
    if (gate === "answered") stepRef.current?.focus();
  }, [gate]);

  // Signal-card / rail geometry follows the active station plate.
  useLayoutEffect(() => {
    const compute = () => {
      const plate = plateRefs.current[station - 1];
      if (!plate) return;
      if (mode === "snake") {
        const onTop = station <= 4;
        const atEnd = station === 8;
        setCardPos({
          left: onTop || atEnd ? plate.offsetLeft + plate.offsetWidth - 14 : plate.offsetLeft - 14,
          top: plate.offsetTop + plate.offsetHeight / 2 - 11,
          rail: 0,
        });
      } else {
        setCardPos({
          left: 0,
          top: plate.offsetTop + plate.offsetHeight / 2 - 11,
          rail: plate.offsetTop + plate.offsetHeight / 2,
        });
      }
    };
    compute();
    const inner = trackRef.current;
    if (!inner || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(compute);
    ro.observe(inner);
    return () => ro.disconnect();
  }, [station, mode, width, peek, gate]);

  const onRun = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (station === 8) {
      setStation(1);
      setGate("closed");
      setGateMsg("");
      setGateChoice(null);
      setAnnounce("");
      setPlaying(true);
      return;
    }
    if (station === 6 && gate !== "answered") {
      if (gate === "open") {
        setGatePulse((k) => k + 1);
      } else {
        setGate("open");
        setGateMsg("");
        setGateChoice(null);
      }
      return;
    }
    setPlaying(true);
  };

  const onStep = () => {
    setPlaying(false);
    tryAdvance("manual");
  };
  const onReset = () => {
    setPlaying(false);
    setStation(1);
    setGate("closed");
    setGateMsg("");
    setGateChoice(null);
    setAnnounce("");
  };
  const jump = (k: number) => {
    setPlaying(false);
    setStation(k);
    setGate("closed");
    setGateMsg("");
    setGateChoice(null);
    setAnnounce("");
  };
  const pickBoard = (key: BoardKey) => {
    if (gate === "answered") return;
    setGateChoice(key);
    if (key === "ln_f") {
      setGate("answered");
      setGateMsg(GATE_OK);
      setGatePulse(0);
      setStation(7);
    } else {
      const msg = key === "wte + wpe" ? GATE_EMB : GATE_SOFTMAX;
      setGateMsg(msg);
    }
  };

  const barPct = (p: number) => `${((p / PROBS[0]) * 100).toFixed(1)}%`;

  return (
    <div ref={rootRef} className={`l4-root l4-dry l4-dry-${mode}`}>
      <div
        className="l4-dashboard"
        onFocusCapture={(e) => {
          const target = e.target as HTMLElement;
          if (playing && target !== runRef.current) setPlaying(false);
        }}
      >
        <h3 className="l4-hand-heading">Run the whole thing.</h3>
        <p className="l4-body l4-dry-p1">
          Eight stations, one prompt. Press Step to move the signal card station by station, or Run to watch the
          whole trip.
        </p>

        <div className={`l4-track l4-track-${mode}`}>
          <div className="l4-track-inner" ref={trackRef}>
            {mode === "snake" && (
              <svg className="l4-belts" viewBox="0 0 608 290" aria-hidden="true">
                {[
                  { d: "M148,52 H172", done: station >= 2, arrow: "M166,46 L173,52 L166,58" },
                  { d: "M292,52 H316", done: station >= 3, arrow: "M310,46 L317,52 L310,58" },
                  { d: "M436,52 H460", done: station >= 4, arrow: "M454,46 L461,52 L454,58" },
                  { d: "M584,52 H596 V202 H588", done: station >= 5, arrow: "M594,196 L587,202 L594,208" },
                  { d: "M460,202 H440", done: station >= 6, arrow: "M446,196 L439,202 L446,208" },
                  { d: "M316,202 H296", done: station >= 7, arrow: "M302,196 L295,202 L302,208" },
                  { d: "M172,202 H152", done: station >= 8, arrow: "M158,196 L151,202 L158,208" },
                ].map((seg, i) => (
                  <g key={i} className={`l4-belt-seg${seg.done ? " is-done" : ""}`}>
                    <path d={seg.d} fill="none" strokeWidth={3.2} strokeLinecap="round" strokeLinejoin="round" />
                    <path d={seg.arrow} fill="none" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
                  </g>
                ))}
              </svg>
            )}

            {mode !== "snake" && (
              <span className="l4-rail" aria-hidden="true">
                <i style={{ height: `${cardPos.rail}px` }} />
                <b style={{ top: `${cardPos.rail}px` }} />
              </span>
            )}

            <div className={`l4-stations l4-stations-${mode}`} role="group" aria-label="Eight stations">
              {STATIONS.map((st, idx) => {
                const id = st.id;
                const isDone = id < station;
                const isCurrent = id === station;
                const state = isDone ? "done" : isCurrent ? "current" : "todo";
                const lampState = gate === "answered" && id === 7 && station === 7 ? "done" : state;
                const hideSub = mode === "narrow" && id >= 3 && id <= 6;
                return (
                  <button
                    key={id}
                    ref={(el) => {
                      plateRefs.current[idx] = el;
                    }}
                    type="button"
                    className={`l4-plate l4-plate-${mode} is-${state}`}
                    style={
                      mode === "snake"
                        ? { gridColumn: id <= 4 ? id : 9 - id, gridRow: id <= 4 ? 1 : 2 }
                        : undefined
                    }
                    aria-current={isCurrent ? "step" : undefined}
                    aria-label={`Station ${id}: ${st.name}, shape ${st.tag}${isDone ? ", done" : isCurrent ? ", current" : ""}`}
                    onClick={() => jump(id)}
                  >
                    <span className="l4-plate-head">
                      <span className={`l4-lamp l4-lamp-${lampState}`} aria-hidden="true" />
                      <span className="l4-plate-num" aria-hidden="true">
                        {id}
                      </span>
                      <span className="l4-plate-name">{st.name}</span>
                    </span>
                    {mode !== "narrow" && (
                      <span className="l4-plate-glyph" aria-hidden="true">
                        <Glyph kind={st.glyph} />
                      </span>
                    )}
                    {!hideSub && <span className="l4-plate-sub">{st.sub}</span>}
                    <span className="l4-tag-shape">{st.tag}</span>
                  </button>
                );
              })}
            </div>

            <span className="l4-signal" style={{ left: `${cardPos.left}px`, top: `${cardPos.top}px` }} aria-hidden="true">
              <svg viewBox="0 0 28 22">
                <rect x="1" y="1" width="26" height="20" rx="2.5" fill="#FFFBF0" stroke="#23201C" strokeWidth="1.5" />
                <rect x="18" y="4" width="6" height="5" fill="none" stroke="#2F5D8C" strokeWidth="1" />
                <path d="M10,4 L5,12 L10,12 L8,18 L16,9 L11,9 Z" fill="#F6D64A" stroke="#23201C" strokeWidth="1.1" strokeLinejoin="round" />
              </svg>
            </span>
          </div>
        </div>

        {gate !== "closed" && (
          <div className={`l4-gate${gate === "answered" ? " is-answered" : ""}`}>
            <div className="l4-gate-fork" aria-hidden="true">
              <svg viewBox="0 0 240 22">
                <path d="M120,0 V9 M120,9 C90,9 70,10 44,20 M120,9 V20 M120,9 C150,9 170,10 196,20" fill="none" stroke="#2F5D8C" strokeWidth="2.4" strokeLinecap="round" />
              </svg>
            </div>
            <div className="l4-gate-q" id="l4-gate-q">
              <p className="l4-prompt-hand">Next station?</p>
              <p className="l4-gate-line">The belt has left Block 2 with x (1, 5, 64).</p>
            </div>
            <div
              className={`l4-signboards${gate === "open" ? " is-pulsing" : ""}`}
              key={gatePulse}
              role="group"
              aria-labelledby="l4-gate-q"
            >
              {BOARDS.map((b, i) => (
                <button
                  key={b.key}
                  ref={i === 0 ? firstBoardRef : undefined}
                  type="button"
                  className={`l4-signboard${gate === "answered" && b.key === "ln_f" ? " is-right" : ""}`}
                  aria-pressed={gateChoice === b.key}
                  disabled={gate === "answered"}
                  onClick={() => pickBoard(b.key)}
                >
                  <span className="l4-signboard-board">{b.label}</span>
                  <span className="l4-signboard-post" aria-hidden="true" />
                </button>
              ))}
            </div>
            <p className="l4-feedback l4-gate-feedback" aria-live="polite">
              {gateMsg}
            </p>
            {gate === "answered" && (
              <p className="l4-pencil-note">ln_f once at the very end — then the tied head.</p>
            )}
          </div>
        )}

        <div className="l4-shelf">
          <button
            ref={runRef}
            type="button"
            className={`l4-run${playing ? " is-playing" : ""}`}
            aria-pressed={playing}
            onClick={onRun}
          >
            <span className="l4-run-lever" aria-hidden="true" />
            {playing ? "Pause" : "Run"}
          </button>
          <button
            ref={stepRef}
            type="button"
            className="l4-step"
            disabled={station === 8}
            onClick={onStep}
          >
            {station === 8 ? "End of the line" : "Step →"}
          </button>
          <button type="button" className="l4-reset" onClick={onReset}>
            Reset
          </button>
          <button
            type="button"
            role="switch"
            aria-checked={peek}
            aria-controls="l4-peek-flap"
            aria-label={`Peek inside: ${peek ? "on" : "off"}`}
            className={`l4-peek-switch${peek ? " is-on" : ""}`}
            onClick={() => setPeek((v) => !v)}
          >
            <span className="l4-switch-track" aria-hidden="true">
              <span className="l4-switch-knob" />
            </span>
            <span>Peek inside</span>
          </button>
          <span className="l4-counter" aria-live="off">
            Station {station} of 8
          </span>
        </div>

        <div id="l4-peek-flap" className="l4-peek" hidden={!peek}>
          <div className="l4-peek-head">
            <span className="l4-peek-title">peek inside · last position &apos;the&apos;</span>
            {station > 1 && <span className="l4-peek-norm">norm {TRACE_NORM[station].toFixed(3)}</span>}
          </div>
          <div className="l4-peek-bars">
            <PeekBars station={station} narrow={mode === "narrow"} />
          </div>
          <p className="l4-peek-line">{PEEK_LINE[station]}</p>
          {station === 7 && (
            <p className="l4-pencil-note l4-peek-note">Centred at 0, std ≈ 1 — here norm 7.982.</p>
          )}
        </div>

        <p className="l4-body l4-dry-p2">
          The station shapes are Tiny GPT-2&apos;s real shapes. The bar chart is our hand-worked table for &apos;the
          cat sat on the&apos; — the same six numbers you will train against in Lesson 5.
        </p>

        <div className="l4-output">
          <div className="l4-output-left">
            <p className="l4-prompt-slip">the cat sat on the</p>
            {station === 8 && (
              <span className="l4-top-pick-tag">top pick: &quot; mat&quot; · {(PROBS[0] * 100).toFixed(1)}%</span>
            )}
          </div>
          <div className="l4-output-right">
            {station < 8 ? (
              <div className="l4-bars-empty">
                <div className="l4-empty-slots" aria-hidden="true">
                  {[0, 1, 2, 3, 4, 5].map((i) => (
                    <span key={i} />
                  ))}
                </div>
                <p className="l4-hint">Bars open at station 8.</p>
              </div>
            ) : (
              <div className="l4-bars">
                {TOP5.map((ti, row) => (
                  <div key={ti} className={`l4-bar-row${row === 0 ? " is-top" : ""}`}>
                    <span className="l4-bar-tok">&quot;{TOKENS[ti]}&quot;</span>
                    <span className="l4-bar-track">
                      <span
                        className="l4-bar-fill"
                        style={{ width: barPct(PROBS[ti]), animationDelay: `${row * 45}ms` }}
                      />
                      {row === 0 && (
                        <span className="l4-top-arrow" aria-hidden="true">
                          <svg viewBox="0 0 26 10">
                            <path d="M2,8 C6,2 14,2 22,5 M17,1 L23,5 L16,8" fill="none" stroke="#23201C" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
                          </svg>
                          top pick
                        </span>
                      )}
                    </span>
                    <span className="l4-bar-val">{PROBS[ti].toFixed(3)}</span>
                    <span className="l4-bar-logit">logit {LOGITS[ti].toFixed(1)}</span>
                  </div>
                ))}
                <div className="l4-sixth">
                  <span className="l4-sixth-stub" aria-hidden="true">
                    <i style={{ width: barPct(PROBS[5]) }} />
                  </span>
                  <span className="l4-sixth-txt">6th: &quot;{TOKENS[5]}&quot; {PROBS[5].toFixed(3)} — below the top-5 cut</span>
                </div>
                <p className="l4-mass">top 5 hold {TOP5_MASS}% of the mass</p>
              </div>
            )}
          </div>
        </div>

        {station === 8 && <p className="l4-feedback l4-endnote">{END_NOTE}</p>}
        <span className="l4-sr" aria-live="polite" aria-atomic="true">
          {announce}
        </span>
      </div>

      <p className="l4-bridge">That is the whole forward pass. Next lesson: measure the surprise, and nudge every weight.</p>

      <p className="l4-code-note">
        Point at <code>gpt_forward(ids, P)</code> — embed, loop blocks, ln_f, tied head — and{" "}
        <code>qkv.reshape(B, T, 3, nh, d).transpose(2, 0, 3, 1, 4)</code>: four heads, scores (1, 4, 5, 5), mask
        before softmax. Lab note: the Tiny GPT-2 lab run uses a raw-byte tokenizer, so this prompt is 19 bytes
        there — same function, T = 19.
      </p>
      <CodeBlock code={GPT_CODE} label="lesson4/gpt.py" highlightLines={[15, 27, 33]} output={GPT_OUT} />
    </div>
  );
}
