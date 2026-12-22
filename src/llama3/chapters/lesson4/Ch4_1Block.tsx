import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { RoughFrame } from "../../../components/Doodle";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { TINY } from "../../data";
import { MintTick, PointNote, Rough, START_NORM, WIRING_READINGS, type WiringKey } from "./parts";
import "./lesson.css";

const BLOCK_CODE = `# block.py — two pre-norm blocks around one 5-token row: x (5, 64) -> (5, 64)
import numpy as np
rng, T, C, F = np.random.default_rng(0), 5, 64, 176
def rmsnorm(x, g, eps=1e-5):
    return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
def silu(z): s = 1 / (1 + np.exp(-z)); return z * s
def attn(x):                                  # toy stand-in for 3.3's grouped attention
    s = x @ x.T / np.sqrt(C) + np.triu(np.full((T, T), -np.inf), 1)
    a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    return a @ x @ p['wo']
p = {k: rng.standard_normal(sh) * 0.02 for k, sh in
     {'w_gate': (C, F), 'w_up': (C, F), 'w_down': (F, C), 'wo': (C, C)}.items()}
def swiglu(x):
    gate = silu(x @ p['w_gate']); return (gate * (x @ p['w_up'])) @ p['w_down']
x = rng.standard_normal((T, C)); before = np.linalg.norm(x, axis=-1).mean()
for _ in range(2):
    x = x + attn(rmsnorm(x, np.ones(C))); x = x + swiglu(rmsnorm(x, np.ones(C)))
print(x.shape, round(float(before), 3), round(float(np.linalg.norm(x, axis=-1).mean()), 3))`;

const BLOCK_OUT = `(5, 64) 8.576 8.752`;

type Pos = "before" | "after";
type SublayerId = "attn" | "feed";
type Placement = Record<SublayerId, Pos>;

const CHANGED = "Wiring changed — press RUN.";
const IDLE = "Press RUN to read the meter.";

const STATUS: Record<WiringKey, string> = {
  bb: `Pre-norm, as Llama 3 wires it: both norms read the stream first. Row norm ${START_NORM.toFixed(
    3
  )} → ${WIRING_READINGS.bb.toFixed(3)} after two blocks.`,
  ba: `Attention reads a normalised copy; the feed's norm sits after its add and pins the row norm at ${WIRING_READINGS.ba.toFixed(
    3
  )}.`,
  ab: `Attention's norm sits after its add; the feed still reads a normalised copy. Row norm ends at ${WIRING_READINGS.ab.toFixed(
    3
  )}.`,
  aa: `Both norms sit after their adds, re-scaling every sum: row norm pinned at ${WIRING_READINGS.aa.toFixed(
    3
  )}.`,
};

const ROWS = [
  { id: "attn" as SublayerId, n: 1, label: "1 · Grouped attention", manifold: "attn", out: null },
  {
    id: "feed" as SublayerId,
    n: 2,
    label: "2 · SwiGLU feed",
    manifold: "swiglu",
    out: "out (5, 64) → next block",
  },
] as const;

const DIAGRAMS = [
  {
    n: 1 as const,
    formula: "attn(rmsnorm(x))",
    name: "Diagram 1: attn of rmsnorm of x",
    nudge: "No residual add here: attention's edit would replace x.",
  },
  {
    n: 2 as const,
    formula: "x + attn(rmsnorm(x))",
    name: "Diagram 2: x plus attn of rmsnorm of x",
    nudge: "",
  },
  {
    n: 3 as const,
    formula: "rmsnorm(x + attn(x))",
    name: "Diagram 3: rmsnorm of x plus attn of x",
    nudge: "That is post-norm. Llama 3 reads a normalised x first.",
  },
] as const;

const REVEAL = "Diagram 2: attention reads rmsnorm(x), and its edit is added back to the untouched x.";

function Gauge({ value, ran }: { value: number; ran: boolean }) {
  const p = Math.max(0, Math.min(100, ((value - 6) / 4) * 100));
  const startP = ((START_NORM - 6) / 4) * 100;
  const label = `Signal meter, mean row norm after two blocks: ${
    ran ? value.toFixed(3) : "—"
  }, start ${START_NORM.toFixed(3)}`;
  return (
    <div className={`ll4-1-gauge${ran ? "" : " is-idle"}`} role="img" aria-label={label}>
      <p className="ll4-1-gaugetitle">signal meter · mean row L2 norm</p>
      <div className="ll4-1-tube" style={{ "--ll4-p": p } as CSSProperties}>
        <span className="ll4-1-tubefill" aria-hidden="true" />
        <span className="ll4-1-needle" aria-hidden="true" />
        <span className="ll4-1-startdash" style={{ "--ll4-s": startP } as CSSProperties} aria-hidden="true" />
        <span className="ll4-1-startlbl" style={{ "--ll4-s": startP } as CSSProperties} aria-hidden="true">
          start {START_NORM.toFixed(3)}
        </span>
        <span className="ll4-1-bracket" aria-hidden="true" />
        <span className="ll4-1-bracketlbl" aria-hidden="true">
          √{TINY.dModel} = 8
        </span>
        {[6, 7, 8, 9, 10].map((v) => (
          <span
            key={v}
            className="ll4-1-gtick"
            style={{ "--ll4-t": ((v - 6) / 4) * 100 } as CSSProperties}
            aria-hidden="true"
          >
            <span className="ll4-1-gtickmark" />
            <span className="ll4-1-gticknum">{v}</span>
          </span>
        ))}
      </div>
      <p className="ll4-1-gaugeread">after 2 blocks: {ran ? value.toFixed(3) : "—"}</p>
      <p className="ll4-1-gaugefoot">toy check · seed 0</p>
    </div>
  );
}

function DiagramNum({ n }: { n: number }) {
  return (
    <span className="ll4-1-dnum">
      <svg viewBox="0 0 28 28" aria-hidden="true" focusable="false">
        <Rough
          paths={roughEllipse(14, 14, 24, 24, {
            seed: `ll4-1-diag-${n}`,
            stroke: "#23201c",
            strokeWidth: 1.5,
            roughness: 1.8,
          })}
        />
      </svg>
      <span>{n}</span>
    </span>
  );
}

function Seat({
  id,
  n,
  pos,
  label,
  placed,
  onSeat,
  onClick,
  onDown,
  onMove,
  onUp,
  plugRef,
  dragStyle,
  dragging,
}: {
  id: SublayerId;
  n: number;
  pos: Pos;
  label: string;
  placed: Pos;
  onSeat: (pos: Pos) => void;
  onClick: () => void;
  onDown: (e: ReactPointerEvent<HTMLButtonElement>) => void;
  onMove: (e: ReactPointerEvent<HTMLButtonElement>) => void;
  onUp: (e: ReactPointerEvent<HTMLButtonElement>) => void;
  plugRef: (el: HTMLButtonElement | null) => void;
  dragStyle?: CSSProperties;
  dragging: boolean;
}) {
  const active = placed === pos;
  return (
    <div
      className={`ll4-1-seat${active ? " is-filled" : ""}`}
      data-seat=""
      data-seat-id={id}
      data-seat-pos={pos}
    >
      <span className="ll4-1-seatlabel">{label}</span>
      <div className="ll4-1-ringwrap">
        <button
          type="button"
          className="ll4-1-socket"
          aria-pressed={active}
          aria-label={`Socket ${pos === "before" ? "BEFORE" : "AFTER"} for RMSNorm ${n}`}
          onClick={() => onSeat(pos)}
        >
          <span className="ll4-1-ring" aria-hidden="true" />
        </button>
        {active && (
          <button
            type="button"
            ref={plugRef}
            role="switch"
            aria-checked={pos === "before"}
            aria-label={`RMSNorm ${n} placement: ${pos === "before" ? "before sublayer" : "after add"}`}
            className={`ll4-1-plug${dragging ? " is-dragging" : ""}`}
            style={dragStyle}
            onClick={onClick}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
          >
            <span className="ll4-1-hex" aria-hidden="true">
              g{n}
            </span>
            <span className="ll4-1-plugtxt">RMSNorm g{n}</span>
          </button>
        )}
      </div>
    </div>
  );
}

export default function Ch4_1Block() {
  const [placement, setPlacement] = useState<Placement>({ attn: "before", feed: "before" });
  const [ran, setRan] = useState(false);
  const [touched, setTouched] = useState(false);
  const [announce, setAnnounce] = useState("");
  const [picked, setPicked] = useState<1 | 2 | 3 | null>(null);
  const [solved, setSolved] = useState(false);
  const [drag, setDrag] = useState<{ id: SublayerId; dx: number; dy: number } | null>(null);

  const plugRefs = useRef<Record<SublayerId, HTMLButtonElement | null>>({ attn: null, feed: null });
  const focusPlug = useRef<SublayerId | null>(null);
  const dragState = useRef<{ id: SublayerId; x: number; y: number; moved: boolean } | null>(null);
  const suppressClick = useRef(false);

  const key = `${placement.attn[0]}${placement.feed[0]}` as WiringKey;
  const showing = ran && !touched;
  const gaugeValue = showing ? WIRING_READINGS[key] : START_NORM;
  const statusText = showing ? STATUS[key] : touched ? CHANGED : IDLE;

  useEffect(() => {
    const id = focusPlug.current;
    if (!id) return;
    focusPlug.current = null;
    plugRefs.current[id]?.focus();
  }, [placement]);

  const move = (id: SublayerId, pos: Pos, focus = false) => {
    if (placement[id] === pos) return;
    setPlacement((p) => ({ ...p, [id]: pos }));
    setRan(false);
    setTouched(true);
    setAnnounce(CHANGED);
    if (focus) focusPlug.current = id;
  };

  const toggle = (id: SublayerId) => {
    move(id, placement[id] === "before" ? "after" : "before", true);
  };

  const run = () => {
    setRan(true);
    setTouched(false);
    setAnnounce(STATUS[key]);
  };

  const onDown = (id: SublayerId) => (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    suppressClick.current = false;
    dragState.current = { id, x: e.clientX, y: e.clientY, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onMove = (id: SublayerId) => (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragState.current;
    if (!d || d.id !== id) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) > 6) d.moved = true;
    if (d.moved) setDrag({ id, dx, dy });
  };

  const onUp = (id: SublayerId) => (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragState.current;
    dragState.current = null;
    setDrag(null);
    if (!d || !d.moved) return;
    suppressClick.current = true;
    window.setTimeout(() => {
      suppressClick.current = false;
    }, 0);
    const ownSeat = plugRefs.current[id]?.closest<HTMLElement>("[data-seat]");
    for (const hit of document.elementsFromPoint(e.clientX, e.clientY)) {
      const seatEl = hit.closest<HTMLElement>("[data-seat]");
      if (seatEl && seatEl !== ownSeat && seatEl.dataset.seatId === id) {
        move(id, seatEl.dataset.seatPos === "after" ? "after" : "before", true);
        break;
      }
    }
  };

  const onPlugClick = (id: SublayerId) => () => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    toggle(id);
  };

  const pickDiagram = (n: 1 | 2 | 3) => {
    if (solved) return;
    setPicked(n);
    if (n === 2) {
      setSolved(true);
      setAnnounce(REVEAL);
    } else {
      const nudge = DIAGRAMS.find((d) => d.n === n)?.nudge ?? "";
      setAnnounce(nudge);
    }
  };

  let checkFeedback: ReactNode = null;
  if (solved) {
    checkFeedback = (
      <>
        Diagram 2: attention reads <Py>rmsnorm(x)</Py>, and its edit is added back to the untouched x.
      </>
    );
  } else if (picked !== null) {
    checkFeedback = DIAGRAMS.find((d) => d.n === picked)?.nudge ?? null;
  }

  return (
    <div className="ll4-1">
      <div className="ll4-1-inner">
      <p className="ll4-body ll4-1-p1">
        One block runs two sublayers in a row. First attention looks across positions; then the SwiGLU feed
        lets each token think alone. Each sublayer reads a normalised copy of the stream and adds its edit
        back to the untouched original.
      </p>

      <div className={`ll4-1-stage${showing ? " is-ran" : ""}`}>
        <div className="ll4-1-panel">
          <RoughFrame seed="ll4-1-panel" stroke="#6E675E" />
          <span className="ll4-1-screw ll4-1-screw-tl" aria-hidden="true" />
          <span className="ll4-1-screw ll4-1-screw-tr" aria-hidden="true" />
          <span className="ll4-1-screw ll4-1-screw-bl" aria-hidden="true" />
          <span className="ll4-1-screw ll4-1-screw-br" aria-hidden="true" />
          <p className="ll4-1-panellabel">Sublayer plumbing · one Llama block</p>

          {ROWS.map((row) => (
            <div className="ll4-1-row" key={row.id}>
              <p className="ll4-1-rowlabel">{row.label}</p>
              <div className="ll4-1-circuit">
                <span className="ll4-1-inlet">x (5, 64)</span>
                <div className="ll4-1-upper">
                  <Seat
                    id={row.id}
                    n={row.n}
                    pos="before"
                    label="BEFORE · reads x"
                    placed={placement[row.id]}
                    onSeat={(pos) => move(row.id, pos)}
                    onClick={onPlugClick(row.id)}
                    onDown={onDown(row.id)}
                    onMove={onMove(row.id)}
                    onUp={onUp(row.id)}
                    plugRef={(el) => {
                      plugRefs.current[row.id] = el;
                    }}
                    dragStyle={
                      drag && drag.id === row.id
                        ? ({
                            "--ll4-dx": `${drag.dx}px`,
                            "--ll4-dy": `${drag.dy}px`,
                          } as CSSProperties)
                        : undefined
                    }
                    dragging={!!drag && drag.id === row.id}
                  />
                  <span className="ll4-1-pipe" aria-hidden="true" />
                  <div className="ll4-1-manifold">
                    <span>{row.manifold}</span>
                  </div>
                  <span className="ll4-1-pipe" aria-hidden="true" />
                  <span className="ll4-1-plus" aria-hidden="true">
                    +
                  </span>
                  <span className="ll4-1-pipe" aria-hidden="true" />
                  <Seat
                    id={row.id}
                    n={row.n}
                    pos="after"
                    label="AFTER · reads x + edit"
                    placed={placement[row.id]}
                    onSeat={(pos) => move(row.id, pos)}
                    onClick={onPlugClick(row.id)}
                    onDown={onDown(row.id)}
                    onMove={onMove(row.id)}
                    onUp={onUp(row.id)}
                    plugRef={(el) => {
                      plugRefs.current[row.id] = el;
                    }}
                    dragStyle={
                      drag && drag.id === row.id
                        ? ({
                            "--ll4-dx": `${drag.dx}px`,
                            "--ll4-dy": `${drag.dy}px`,
                          } as CSSProperties)
                        : undefined
                    }
                    dragging={!!drag && drag.id === row.id}
                  />
                  {row.id === "attn" && <span className="ll4-1-elbow" aria-hidden="true" />}
                </div>
                <span className="ll4-1-hose" aria-hidden="true" />
                <span className="ll4-1-hoselabel">residual x (unchanged)</span>
              </div>
              {row.out && <p className="ll4-1-outtag">{row.out}</p>}
            </div>
          ))}
        </div>

        <Gauge value={gaugeValue} ran={showing} />
      </div>

      <p className="ll4-1-status">{statusText}</p>
      <p className="ll4-live ll4-sr" role="status" aria-live="polite">
        {announce}
      </p>

      <div className="ll4-1-runrow">
        <div className="ll4-1-leverwrap">
          <button
            type="button"
            className={`ll4-1-lever${ran ? " is-down" : ""}`}
            onClick={run}
            aria-describedby="ll4-1-pressnote"
          >
            <span className="ll4-1-leverarm" aria-hidden="true" />
            <span className="ll4-1-leverknob" aria-hidden="true" />
            <span className="ll4-1-leverlabel">RUN</span>
          </button>
          <svg className="ll4-1-leverarc" viewBox="0 0 80 60" aria-hidden="true" focusable="false">
            <Rough
              paths={roughLine(18, 44, 62, 14, {
                seed: "ll4-1-lever",
                stroke: "#6e675e",
                strokeWidth: 1.4,
                roughness: 1.6,
              })}
            />
          </svg>
          <span className="ll4-1-pressnote" id="ll4-1-pressnote">
            press to run
          </span>
          {ran && (
            <MarginNote tone="ink" className="ll4-1-rantag">
              ran
            </MarginNote>
          )}
        </div>
      </div>

      <p className="ll4-body ll4-1-p2">
        That is pre-norm: each RMSNorm sits at the entrance, not after the add. Tiny Llama stacks two
        blocks; Llama 3 8B stacks thirty-two.
      </p>

      <div className="ll4-1-check">
        <p className="ll4-1-checkprompt">Which mini-diagram shows how attention joins?</p>
        <div className="ll4-1-diagrams" role="group" aria-label="Which wiring joins attention?">
          {DIAGRAMS.map((d) => (
            <button
              key={d.n}
              type="button"
              className={`ll4-1-diagram${picked === d.n ? " is-picked" : ""}${
                solved && d.n === 2 ? " is-right" : ""
              }`}
              aria-pressed={picked === d.n}
              aria-label={d.name}
              onClick={() => pickDiagram(d.n)}
            >
              <DiagramNum n={d.n} />
              <span className="ll4-1-draw" aria-hidden="true">
                {d.n === 1 && (
                  <span className="ll4-1-drow">
                    <b>x</b>
                    <i />
                    <b>norm</b>
                    <i />
                    <b>attn</b>
                    <i />
                    <b>out</b>
                  </span>
                )}
                {d.n === 2 && (
                  <>
                    <span className="ll4-1-drow">
                      <b>x</b>
                      <i />
                      <b>norm</b>
                      <i />
                      <b>attn</b>
                      <i />
                      <b>+</b>
                      <i />
                      <b>out</b>
                    </span>
                    <span className="ll4-1-dres">
                      <b>x</b>
                      <i />
                    </span>
                  </>
                )}
                {d.n === 3 && (
                  <>
                    <span className="ll4-1-drow">
                      <b>x</b>
                      <i />
                      <b>attn</b>
                      <i />
                      <b>+</b>
                      <i />
                      <b>norm</b>
                      <i />
                      <b>out</b>
                    </span>
                    <span className="ll4-1-dres">
                      <b>x</b>
                      <i />
                    </span>
                  </>
                )}
              </span>
              <span className="ll4-1-dformula">{d.formula}</span>
              {solved && d.n === 2 && <MintTick className="ll4-1-diagtick" />}
            </button>
          ))}
        </div>
        <p className={`ll4-1-checkfb${solved ? " is-reveal" : picked !== null ? " is-nudge" : ""}`}>
          {checkFeedback}
        </p>
      </div>

      <PointNote>
        <Py>x = x + attn(rmsnorm(x, ...)); x = x + swiglu(rmsnorm(x, ...))</Py> (each sublayer reads a
        normalised copy and the edit is added back to the untouched <Py>x</Py>, twice per block for two
        blocks) and <Py>rmsnorm(x, g)</Py> (<Py>g * x / sqrt(mean(x²) + eps)</Py>: no mean subtraction,
        no beta; <Py>np.ones(C)</Py> stands in for the learned gains <Py>g1</Py>, <Py>g2</Py>).{" "}
        <Py>attn</Py> is a deliberately small causal stand-in for 3.3&apos;s grouped attention so the loop
        stays inside 18 lines; shapes and norms are the point.
      </PointNote>
      <CodeBlock code={BLOCK_CODE} label="lesson4/block.py" highlightLines={[4, 17]} output={BLOCK_OUT} />
      <p className="ll4-bridge">Next: stack the blocks and open the separate output head.</p>
      </div>
    </div>
  );
}
