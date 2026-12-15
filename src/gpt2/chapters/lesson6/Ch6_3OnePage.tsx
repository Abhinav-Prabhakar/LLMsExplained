import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { CodeBlock } from "../../kit/CodeBlock";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughRect } from "../../../lib/rough";
import {
  CANONICAL_CHANCES,
  CHECKLIST,
  KEY_SENTENCES,
  NEXT_STEPS,
  POSTER_COLOPHON_LEFT,
  POSTER_COLOPHON_RIGHT,
  POSTER_CONFIG_LINE,
  POSTER_HOTSPOTS,
  TRAIN_FOOTER,
  TRAIN_STEPS,
  TRAIN_TITLE,
  splitHighlight,
  type Hotspot,
  type SegmentId,
} from "./poster";
import "./lesson.css";

const RECAP_PY = `# recap.py — GPT-2's whole forward pass plus one sampled token (tiny sizes so it runs here)
import numpy as np
T, C, H, L, V, eps = 8, 16, 2, 2, 32, 1e-5
sm = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True)))
ln = lambda x, g: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * g
gelu = lambda x: .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x**3)))
rng = np.random.default_rng(0); w = lambda *s: rng.normal(0, .05, s); g = lambda: rng.normal(1, .02, C)
P = dict(wte=w(V, C), wpe=w(T, C), lnf=g(), blk=[dict(ln1=g(), qkv=w(C, 3*C), o=w(C, C), ln2=g(), fc=w(C, 4*C), proj=w(4*C, C)) for _ in range(L)])

def gpt2(ids):
    x = P["wte"][ids] + P["wpe"][:len(ids)]                             # 1 tokens + positions (T, C)
    for b in P["blk"]:                                                  # 2 pre-LN block, × L
        h = ln(x, b["ln1"]); q, k, v = np.split(h @ b["qkv"], 3, -1)    # 3 q, k, v (T, C)
        q, k, v = (a.reshape(-1, H, C // H).transpose(1, 0, 2) for a in (q, k, v))  # 4 (H, T, d)
        mask = np.triu(np.full((len(ids), len(ids)), -1e10), 1)         # 5 -1e10 above diagonal
        wts = sm(q @ k.transpose(0, 2, 1) / np.sqrt(C // H) + mask)      # 6 causal weights (H, T, T)
        x = x + (wts @ v).transpose(1, 0, 2).reshape(len(ids), C) @ b["o"]  # 7 mix V, add
        x = x + gelu(ln(x, b["ln2"]) @ b["fc"]) @ b["proj"]             # 8 MLP + add
    return ln(x, P["lnf"]) @ P["wte"].T                                # 9 tied logits (T, V)

logits = gpt2(np.array([1, 4, 2, 9, 0, 7, 3, 5]))                      # (8, 32)
p = sm(logits[-1])                                                     # 10 last-row probs (32,)
pick = int(np.searchsorted(p.cumsum(), np.random.default_rng(7).random()))  # u = 0.625095
print("logits", logits.shape, "| p sums to", round(float(p.sum()), 6), "| pick", pick)`;

const RECAP_OUT = `logits (8, 32) | p sums to 1.0 | pick 20`;

interface HotCtl {
  active: number;
  pinned: number | null;
  activate: (id: number) => void;
  hover: (id: number) => void;
  leave: () => void;
  toggle: (id: number) => void;
  key: (e: KeyboardEvent<HTMLButtonElement>) => void;
}

const RING_TICKS: Record<number, [number, number]> = {
  1: [0, 15],
  2: [0, 15],
  3: [0, 15],
  4: [0, 14],
  5: [0, 14],
  6: [0, 14],
  7: [0, 14],
  8: [0, 14],
  9: [0, 14],
  10: [0, 14],
  11: [0, 14],
  12: [0, 14],
};

function SketchBox({
  x,
  y,
  w,
  h,
  seed,
  fill = "#fbf7ee",
  stroke = "#23201c",
  label,
  className = "",
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  seed: string;
  fill?: string;
  stroke?: string;
  label?: ReactNode;
  className?: string;
}) {
  const outline = roughRect(x, y, w, h, { seed, stroke, strokeWidth: 1.55, roughness: 1.05 });
  return (
    <g className={`l6-box ${className}`.trim()}>
      <rect x={x} y={y} width={w} height={h} rx={3.5} fill={fill} />
      {outline.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill="none"
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          strokeLinecap="round"
          className="l6-box-outline"
        />
      ))}
      {label}
    </g>
  );
}

function Flow({
  d,
  tone = "pencil",
  dashed = false,
  className = "",
}: {
  d: string;
  tone?: "pencil" | "blue" | "red";
  dashed?: boolean;
  className?: string;
}) {
  const stroke = tone === "blue" ? "#2f5d8c" : tone === "red" ? "#c8462f" : "#6e675e";
  const cls = `l6-flow${dashed ? " is-dashed" : ""}${className ? ` ${className}` : ""}`;
  if (dashed) {
    return <path d={d} className={cls} stroke={stroke} fill="none" markerEnd={`url(#l6-arrow-${tone})`} />;
  }
  return (
    <path
      d={d}
      className={`${cls} l6-ink`}
      stroke={stroke}
      fill="none"
      markerEnd={`url(#l6-arrow-${tone})`}
      pathLength={1}
    />
  );
}

function Seg({ id, activeSeg, children }: { id: SegmentId; activeSeg: SegmentId; children: ReactNode }) {
  return (
    <g data-seg={id} className={`l6-seg ${id === activeSeg ? "is-lit" : "is-dim"}`}>
      {children}
    </g>
  );
}

function RingArt({ spot, ctl }: { spot: Hotspot; ctl: HotCtl }) {
  const [dx, dy] = RING_TICKS[spot.id] ?? [0, 14];
  const active = ctl.active === spot.id;
  const pinned = ctl.pinned === spot.id;
  return (
    <g
      className={`l6-ring-art${active ? " is-active" : ""}${pinned ? " is-pinned" : ""}`}
      style={{ "--i": spot.id } as CSSProperties}
      aria-hidden="true"
    >
      <line
        x1={spot.x}
        y1={spot.y + 11}
        x2={spot.x + dx}
        y2={spot.y + 11 + dy}
        className="l6-ring-tick"
        stroke="#6e675e"
        strokeWidth={1.4}
        strokeLinecap="round"
      />
      <circle cx={spot.x} cy={spot.y} r={12.5} className="l6-ring-outer" />
      <circle cx={spot.x} cy={spot.y} r={10.2} className="l6-ring-inner" />
      <text x={spot.x} y={spot.y + 4.4} textAnchor="middle" className="l6-ring-num">
        {spot.id}
      </text>
    </g>
  );
}

function HotspotButton({ spot, ctl, layout }: { spot: Hotspot; ctl: HotCtl; layout: "wide" | "stack" }) {
  const props = {
    type: "button" as const,
    "data-hotspot": spot.id,
    tabIndex: ctl.active === spot.id ? 0 : -1,
    "aria-label": `Hotspot ${spot.id}: ${spot.title}`,
    "aria-pressed": ctl.pinned === spot.id,
    onClick: () => ctl.toggle(spot.id),
    onFocus: () => ctl.activate(spot.id),
    onKeyDown: ctl.key,
    onPointerEnter: (e: ReactPointerEvent<HTMLButtonElement>) => {
      if (e.pointerType === "mouse") ctl.hover(spot.id);
    },
    onPointerLeave: (e: ReactPointerEvent<HTMLButtonElement>) => {
      if (e.pointerType === "mouse") ctl.leave();
    },
  };
  if (layout === "wide") {
    return (
      <button
        {...props}
        className="l6-hotspot-btn"
        style={{ left: `${(spot.x / 608) * 100}%`, top: `${(spot.y / 650) * 100}%` }}
      />
    );
  }
  return (
    <button {...props} className="l6-stack-hot">
      <span
        className={`l6-stack-ring${ctl.active === spot.id ? " is-active" : ""}${
          ctl.pinned === spot.id ? " is-pinned" : ""
        }`}
        aria-hidden="true"
      >
        {spot.id}
      </span>
    </button>
  );
}

function WideBand1({
  ctl,
  activeSeg,
  drawn,
  entering,
  bandRef,
}: {
  ctl: HotCtl;
  activeSeg: SegmentId;
  drawn: boolean;
  entering: boolean;
  bandRef: RefObject<HTMLDivElement | null>;
}) {
  return (
    <div
      ref={bandRef}
      className={`l6-band1-wide${drawn ? "" : " is-undrawn"}${entering ? " is-entering" : ""}`}
      data-hotspot-group
      onPointerLeave={() => {
        if (ctl.pinned !== null) ctl.activate(ctl.pinned);
      }}
    >
      <svg viewBox="0 0 608 650" className="l6-band1-svg" aria-hidden="true" focusable="false">
        <defs>
          {(["pencil", "blue", "red"] as const).map((tone) => (
            <marker
              key={tone}
              id={`l6-arrow-${tone}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto-start-reverse"
            >
              <path
                d="M1 1 L9 5 L1 9"
                fill="none"
                stroke={tone === "blue" ? "#2f5d8c" : tone === "red" ? "#c8462f" : "#6e675e"}
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </marker>
          ))}
        </defs>

        <Seg id="prompt" activeSeg={activeSeg}>
          <SketchBox
            x={14}
            y={48}
            w={104}
            h={38}
            seed="poster-prompt"
            fill="#f6f0e3"
            label={
              <text x={66} y={72} textAnchor="middle" className="l6-svg-hand">
                the cat sat on the
              </text>
            }
          />
          <path d="M16 58 l2 6 3-7 4 6 4-7 5 7 5-6 6 7 6-7 5 6 6-7 5 6 6-6 5 7 6-6 5 6 7-6 6 7 5-7 6 6 6-6" className="l6-tear" />
          <Flow d="M122 64 C 130 60, 138 59, 146 60" />
          <text x={133} y={42} textAnchor="middle" className="l6-svg-small">
            cut &amp; look up
          </text>
        </Seg>

        <Seg id="tokens" activeSeg={activeSeg}>
          {["\"the\"", "\" cat\"", "\" sat\"", "\" on\"", "\" the\""].map((tok, i) => {
            const tx = 148 + i * 54;
            return (
              <g key={tok + i} transform={`rotate(${i % 2 === 0 ? -1.4 : 1.2} ${tx + 25} 64)`}>
                <rect x={tx} y={50} width={50} height={28} rx={2.5} fill="#f6f0e3" stroke="#23201c" strokeWidth={1.3} />
                <text x={tx + 25} y={69} textAnchor="middle" className="l6-svg-token">
                  {tok}
                </text>
              </g>
            );
          })}
          <text x={286} y={96} textAnchor="middle" className="l6-svg-small">
            5 tokens · GPT-2 BPE · 50,257 pieces
          </text>
          <Flow d="M422 62 C 440 60, 460 60, 484 62" />
          <text x={452} y={44} textAnchor="middle" className="l6-svg-small">
            embed
          </text>
        </Seg>

        <Seg id="embed" activeSeg={activeSeg}>
          {[0, 1, 2, 3, 4].map((i) => (
            <g key={i} transform={`translate(${492 + i * 1.5} ${16 + i * 13})`}>
              <rect x={0} y={0} width={96} height={13} rx={2} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.1} />
              <rect x={0} y={6.5} width={96} height={6.5} rx={1.5} fill="#dbe8f3" stroke="#2f5d8c" strokeWidth={0.9} />
              <line x1={4} y1={3.2} x2={60} y2={3.2} stroke="#6e675e" strokeWidth={0.8} opacity={0.65} />
              <line x1={4} y1={10} x2={72} y2={10} stroke="#2f5d8c" strokeWidth={0.8} opacity={0.65} />
            </g>
          ))}
          <text x={542} y={100} textAnchor="middle" className="l6-svg-mono">
            wte[ids] + wpe[:T]
          </text>
          <text x={542} y={114} textAnchor="middle" className="l6-svg-small">
            (T, 768)
          </text>

          <g>
            <rect x={486} y={122} width={44} height={34} rx={2} fill="#f4eee0" stroke="#23201c" strokeWidth={1.3} />
            <line x1={486} y1={133} x2={530} y2={133} stroke="#6e675e" strokeWidth={1} />
            <line x1={486} y1={144} x2={530} y2={144} stroke="#6e675e" strokeWidth={1} />
            <circle cx={508} cy={128} r={1.2} fill="#6e675e" />
            <circle cx={508} cy={139} r={1.2} fill="#6e675e" />
            <circle cx={508} cy={150} r={1.2} fill="#6e675e" />
          </g>
          <text x={508} y={166} textAnchor="middle" className="l6-svg-tiny">
            wte
          </text>
          <text x={508} y={176} textAnchor="middle" className="l6-svg-tiny">
            50,257 × 768
          </text>

          <g>
            <rect x={552} y={124} width={40} height={28} rx={4} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.2} />
            <ellipse cx={572} cy={124} rx={20} ry={4.5} fill="#f4eee0" stroke="#23201c" strokeWidth={1.2} />
            <path d="M552 128 v22 c0 5 40 5 40 0 v-22" fill="none" stroke="#6e675e" strokeWidth={1} />
          </g>
          <text x={572} y={166} textAnchor="middle" className="l6-svg-tiny">
            wpe
          </text>
          <text x={572} y={176} textAnchor="middle" className="l6-svg-tiny">
            1,024 × 768
          </text>

          <Flow d="M542 188 V206 H14 V270 H22" />
        </Seg>

        <Seg id="ln1" activeSeg={activeSeg}>
          <SketchBox
            x={24}
            y={244}
            w={34}
            h={52}
            seed="poster-ln1"
            label={
              <text x={41} y={264} textAnchor="middle" className="l6-svg-label">
                ln_1
              </text>
            }
          />
          {[0, 1, 2, 3, 4].map((i) => (
            <line
              key={i}
              x1={28}
              y1={277 + i * 3}
              x2={i % 2 === 0 ? 40 : 37}
              y2={277 + i * 3}
              stroke="#6e675e"
              strokeWidth={0.9}
            />
          ))}
          <circle cx={35} cy={288} r={2.6} fill="#fbf7ee" stroke="#23201c" strokeWidth={1} />
          <circle cx={47} cy={288} r={2.6} fill="#fbf7ee" stroke="#23201c" strokeWidth={1} />
          <text x={35} y={284} textAnchor="middle" className="l6-svg-tiny">
            γ
          </text>
          <text x={47} y={284} textAnchor="middle" className="l6-svg-tiny">
            β
          </text>
          <Flow d="M58 270 H64" />
        </Seg>

        <Seg id="qkv" activeSeg={activeSeg}>
          <SketchBox
            x={66}
            y={246}
            w={48}
            h={48}
            seed="poster-cattn"
            label={
              <text x={90} y={273} textAnchor="middle" className="l6-svg-label">
                c_attn
              </text>
            }
          />
          <Flow d="M114 270 C 116 254, 116 238, 118 228" tone="blue" />
          <Flow d="M114 270 H118" tone="red" />
          <Flow d="M114 270 C 116 286, 116 300, 118 310" />
          <rect x={118} y={216} width={22} height={17} rx={4} fill="#e2ecf6" stroke="#2f5d8c" strokeWidth={1.2} />
          <text x={129} y={228} textAnchor="middle" className="l6-svg-tag">
            Q
          </text>
          <rect x={118} y={255} width={22} height={17} rx={4} fill="#f8e2dc" stroke="#c8462f" strokeWidth={1.2} />
          <text x={129} y={267} textAnchor="middle" className="l6-svg-tag">
            K
          </text>
          <rect x={118} y={294} width={22} height={17} rx={4} fill="#f6d64a" stroke="#23201c" strokeWidth={1.2} />
          <text x={129} y={306} textAnchor="middle" className="l6-svg-tag">
            V
          </text>
          <Flow d="M140 224 C 145 242, 145 256, 146 262" tone="blue" />
          <Flow d="M140 263 H146" tone="red" />
          <Flow d="M140 302 C 145 284, 145 276, 146 276" />

          {Array.from({ length: 12 }, (_, i) => (
            <line
              key={i}
              x1={146}
              y1={270}
              x2={176}
              y2={224 + i * 8.4}
              stroke="#6e675e"
              strokeWidth={0.9}
              opacity={0.8}
            />
          ))}
          <text x={160} y={338} textAnchor="middle" className="l6-svg-small">
            12 heads × 64
          </text>
        </Seg>

        <Seg id="mask" activeSeg={activeSeg}>
          <Flow d="M176 270 H188" />
          <g>
            <rect x={190} y={242} width={32} height={56} fill="#f6f0e3" stroke="#23201c" strokeWidth={1.1} />
            {Array.from({ length: 4 }, (_, r) =>
              Array.from({ length: 4 }, (_, c) => {
                const blocked = c > r;
                return (
                  <g key={`${r}-${c}`}>
                    <rect
                      x={190 + c * 8}
                      y={242 + r * 14}
                      width={8}
                      height={14}
                      fill={blocked ? "#efe6d5" : "#fbf7ee"}
                      stroke="#6e675e"
                      strokeWidth={0.6}
                    />
                    {blocked && (
                      <path
                        d={`M${191 + c * 8} ${244 + r * 14} L${197 + c * 8} ${254 + r * 14} M${197 + c * 8} ${244 + r * 14} L${191 + c * 8} ${254 + r * 14}`}
                        stroke="#c8462f"
                        strokeWidth={0.7}
                        opacity={0.8}
                      />
                    )}
                  </g>
                );
              })
            )}
          </g>
          <text x={206} y={234} textAnchor="middle" className="l6-svg-tiny">
            mask
          </text>
          <Flow d="M222 270 H226" />
          <g>
            <rect x={228} y={246} width={32} height={48} rx={2} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.1} />
            {Array.from({ length: 4 }, (_, r) => {
              const widths = [5, 9, 13, 18];
              return widths.map((wd, c) => (
                <rect
                  key={`${r}-${c}`}
                  x={231 + (18 - wd) / 2}
                  y={250 + r * 10}
                  width={wd}
                  height={4}
                  rx={1}
                  fill={c === 3 ? "#f6d64a" : "#dbe8f3"}
                  stroke="#2f5d8c"
                  strokeWidth={0.5}
                />
              ));
            })}
          </g>
          <text x={244} y={338} textAnchor="middle" className="l6-svg-small">
            softmax
          </text>
        </Seg>

        <Seg id="mix" activeSeg={activeSeg}>
          <Flow d="M260 270 H266" />
          <circle cx={284} cy={270} r={17} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.4} />
          <path d="M276 276 L281 264 L286 276 L291 264" fill="none" stroke="#6e675e" strokeWidth={1.1} strokeLinecap="round" />
          <text x={284} y={283} textAnchor="middle" className="l6-svg-tiny">
            mix V
          </text>
          <Flow d="M302 270 H306" />
          <SketchBox
            x={308}
            y={246}
            w={42}
            h={48}
            seed="poster-attn-proj"
            label={
              <text x={329} y={273} textAnchor="middle" className="l6-svg-label">
                c_proj
              </text>
            }
          />
          <Flow d="M350 270 H356" />
          <circle cx={366} cy={270} r={9} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.4} />
          <path d="M361 270 H371 M366 265 V275" stroke="#23201c" strokeWidth={1.6} strokeLinecap="round" />
          <Flow d="M16 258 V216 H366 V247" tone="blue" />
          <text x={110} y={212} textAnchor="middle" className="l6-svg-tiny l6-blue-note">
            residual
          </text>
        </Seg>

        <Seg id="ln2" activeSeg={activeSeg}>
          <Flow d="M375 270 H381" />
          <SketchBox
            x={383}
            y={246}
            w={34}
            h={48}
            seed="poster-ln2"
            label={
              <text x={400} y={273} textAnchor="middle" className="l6-svg-label">
                ln_2
              </text>
            }
          />
          <Flow d="M417 270 H423" />
        </Seg>

        <Seg id="mlp" activeSeg={activeSeg}>
          <polygon points="425,256 463,242 463,298 425,284" fill="#f4eee0" stroke="#23201c" strokeWidth={1.4} strokeLinejoin="round" />
          <text x={444} y={232} textAnchor="middle" className="l6-svg-small">
            c_fc
          </text>
          <Flow d="M463 270 H467" />
          <rect x={467} y={246} width={34} height={48} rx={2} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.2} />
          <path d="M472 286 C 480 286, 481 254, 495 254" fill="none" stroke="#2f5d8c" strokeWidth={1.6} strokeLinecap="round" />
          <line x1={472} y1={270} x2={496} y2={270} stroke="#6e675e" strokeWidth={0.8} strokeDasharray="2 3" />
          <text x={484} y={306} textAnchor="middle" className="l6-svg-small">
            GELU
          </text>
          <Flow d="M501 270 H503" />
          <polygon points="505,242 543,256 543,284 505,298" fill="#f4eee0" stroke="#23201c" strokeWidth={1.4} strokeLinejoin="round" />
          <text x={524} y={232} textAnchor="middle" className="l6-svg-small">
            c_proj
          </text>
          <Flow d="M543 270 H549" />
          <circle cx={560} cy={270} r={9} fill="#fbf7ee" stroke="#23201c" strokeWidth={1.4} />
          <path d="M555 270 H565 M560 265 V275" stroke="#23201c" strokeWidth={1.6} strokeLinecap="round" />
          <Flow d="M376 270 V354 H560 V282" tone="blue" />
          <text x={444} y={320} textAnchor="middle" className="l6-svg-tiny">
            768 → 3,072
          </text>
          <text x={524} y={320} textAnchor="middle" className="l6-svg-tiny">
            3,072 → 768
          </text>
          <text x={292} y={418} textAnchor="middle" className="l6-svg-tiny l6-red-note">
            keep K and V on the tray; read only the new token
          </text>
          <path d="M24 372 V380 H560 V372" fill="none" stroke="#6e675e" strokeWidth={1.3} strokeLinecap="round" />
          <text x={292} y={398} textAnchor="middle" className="l6-svg-small">
            × 12 blocks · 7,087,872 each · 85,054,464 total
          </text>
        </Seg>

        <Seg id="head" activeSeg={activeSeg}>
          <Flow d="M570 270 H578 V492 H558" />
          <text x={430} y={430} textAnchor="middle" className="l6-svg-mono">
            logits = ln_f(x) @ wte.T
          </text>
          <text x={430} y={446} textAnchor="middle" className="l6-svg-small">
            (T, 50,257)
          </text>
          <SketchBox
            x={510}
            y={476}
            w={46}
            h={38}
            seed="poster-lnf"
            label={
              <text x={533} y={499} textAnchor="middle" className="l6-svg-label">
                ln_f
              </text>
            }
          />
          <g>
            <rect x={444} y={474} width={56} height={48} rx={2} fill="#f4eee0" stroke="#23201c" strokeWidth={1.4} />
            <line x1={444} y1={489} x2={500} y2={489} stroke="#6e675e" strokeWidth={1} />
            <line x1={444} y1={504} x2={500} y2={504} stroke="#6e675e" strokeWidth={1} />
            <circle cx={472} cy={484} r={1.2} fill="#6e675e" />
            <circle cx={472} cy={499} r={1.2} fill="#6e675e" />
            <circle cx={472} cy={514} r={1.2} fill="#6e675e" />
            <text x={472} y={497} textAnchor="middle" className="l6-svg-label">
              wte
            </text>
            <text x={472} y={510} textAnchor="middle" className="l6-svg-tiny">
              tied
            </text>
          </g>
          <Flow d="M510 496 H502" />
          <Flow d="M444 500 H354" />
          <path
            d="M508 152 H588 V540 H478 V524"
            fill="none"
            stroke="#c8462f"
            strokeWidth={1.5}
            strokeDasharray="4 4"
            markerEnd="url(#l6-arrow-red)"
            className="l6-thread"
          />
          <text x={528} y={558} textAnchor="middle" className="l6-svg-tiny l6-red-note">
            same rows, tied — no new matrix
          </text>
        </Seg>

        <Seg id="sample" activeSeg={activeSeg}>
          <text x={230} y={430} textAnchor="middle" className="l6-svg-small">
            top 6 of 50,257 — illustrative
          </text>
          <line x1={262} y1={522} x2={354} y2={522} stroke="#23201c" strokeWidth={1.2} />
          {[46, 37, 31, 23, 15, 4].map((h, i) => (
            <g key={i}>
              <rect
                x={267 + i * 14}
                y={522 - h}
                width={11}
                height={h}
                fill={i === 0 ? "#f6d64a" : "#f4eee0"}
                stroke="#23201c"
                strokeWidth={1.1}
              />
            </g>
          ))}
          {CANONICAL_CHANCES.map((c, i) => (
            <text
              key={c.token}
              x={272 + i * 14}
              y={532}
              textAnchor="end"
              transform={`rotate(-55 ${272 + i * 14} 532)`}
              className="l6-svg-tiny"
            >
              {`"${c.token}"`}
            </text>
          ))}
          <text x={307} y={568} textAnchor="middle" className="l6-svg-tiny">
            logits 3.0 2.4 2.0 1.5 1.0 0.2
          </text>
          <text x={307} y={584} textAnchor="middle" className="l6-svg-small">
            take the last row: (50,257,)
          </text>

          <Flow d="M260 500 H204" className="l6-sample-arrow" />
          <text x={246} y={474} textAnchor="middle" className="l6-svg-small">
            softmax ÷ T · top-k · top-p
          </text>

          {[32, 23, 18, 13, 9, 5].map((h, i) => (
            <rect
              key={i}
              x={104 + i * 15}
              y={520 - h}
              width={11}
              height={h}
              fill={i === 0 ? "#f6d64a" : "#f4eee0"}
              stroke="#23201c"
              strokeWidth={1.1}
            />
          ))}
          <text x={150} y={540} textAnchor="middle" className="l6-svg-tiny">
            42.8 23.5 15.7
          </text>
          <text x={150} y={554} textAnchor="middle" className="l6-svg-tiny">
            9.6 5.8 2.6%
          </text>
          <line x1={161} y1={464} x2={161} y2={520} stroke="#c8462f" strokeWidth={1.5} />
          <rect x={164} y={462} width={17} height={15} rx={2} fill="#f8e2dc" stroke="#c8462f" strokeWidth={1.1} />
          <text x={172.5} y={473} textAnchor="middle" className="l6-svg-tag l6-red-note">
            u
          </text>
          <Flow d="M100 500 H90" />
        </Seg>

        <Seg id="append" activeSeg={activeSeg}>
          <SketchBox
            x={14}
            y={476}
            w={74}
            h={40}
            seed="poster-output"
            fill="#f6f0e3"
            label={
              <>
                <text x={51} y={491} textAnchor="middle" className="l6-svg-tiny">
                  next:
                </text>
                <text x={51} y={508} textAnchor="middle" className="l6-svg-hand">
                  " mat"
                </text>
              </>
            }
          />
          <path
            d="M51 520 V630 H8 V108 H126"
            fill="none"
            stroke="#6e675e"
            strokeWidth={1.5}
            strokeDasharray="4 4"
            markerEnd="url(#l6-arrow-pencil)"
            className="l6-thread"
          />
          <path
            d="M126 108 V84"
            fill="none"
            stroke="#6e675e"
            strokeWidth={1.5}
            strokeDasharray="4 4"
            markerEnd="url(#l6-arrow-pencil)"
            className="l6-thread"
          />
          <text x={300} y={606} textAnchor="middle" className="l6-svg-small">
            append · keep K &amp; V · read only the new token · stop at 1,024
          </text>

          <g>
            <rect x={486} y={592} width={54} height={25} rx={3} fill="#f4eee0" stroke="#23201c" strokeWidth={1.3} />
            <rect x={491} y={602} width={14} height={11} rx={1.5} fill="#dbe8f3" stroke="#2f5d8c" strokeWidth={0.9} />
            <rect x={507} y={602} width={14} height={11} rx={1.5} fill="#cfe8d5" stroke="#3f7a55" strokeWidth={0.9} />
            <rect x={523} y={602} width={14} height={11} rx={1.5} fill="#dbe8f3" stroke="#2f5d8c" strokeWidth={0.9} />
            <text x={513} y={598} textAnchor="middle" className="l6-svg-tiny">
              K / V tray
            </text>
          </g>
          <text x={544} y={610} className="l6-svg-tiny">
            K/V tray
          </text>

          <line x1={598} y1={160} x2={598} y2={420} stroke="#6e675e" strokeWidth={1.2} />
          {[0, 1, 2, 3, 4].map((i) => (
            <line
              key={i}
              x1={592}
              y1={160 + i * 65}
              x2={598}
              y2={160 + i * 65}
              stroke="#6e675e"
              strokeWidth={1.1}
            />
          ))}
          <text x={588} y={290} textAnchor="middle" transform="rotate(-90 588 290)" className="l6-svg-tiny">
            0 —— 1,024 tokens
          </text>
        </Seg>

        <g className="l6-ring-layer">
          {POSTER_HOTSPOTS.map((spot) => (
            <RingArt key={spot.id} spot={spot} ctl={ctl} />
          ))}
        </g>
      </svg>
      <div className="l6-hotspot-layer" role="group" aria-label="Poster hotspots" data-hotspot-group>
        {POSTER_HOTSPOTS.map((spot) => (
          <HotspotButton key={spot.id} spot={spot} ctl={ctl} layout="wide" />
        ))}
      </div>
    </div>
  );
}

function StackBand1({ ctl }: { ctl: HotCtl }) {
  return (
    <div
      className="l6-stack l6-poster-stack"
      role="group"
      aria-label="Poster hotspots"
      data-hotspot-group
      onPointerLeave={() => {
        if (ctl.pinned !== null) ctl.activate(ctl.pinned);
      }}
    >
      <section className="l6-stack-unit">
        <div className="l6-stack-head">
          <HotspotButton spot={POSTER_HOTSPOTS[0]} ctl={ctl} layout="stack" />
          <h3>Prompt</h3>
        </div>
        <div className="l6-stack-slip">the cat sat on the</div>
        <p className="l6-stack-arrow">↓ cut &amp; look up</p>
      </section>

      <section className="l6-stack-unit">
        <div className="l6-stack-head">
          <HotspotButton spot={POSTER_HOTSPOTS[1]} ctl={ctl} layout="stack" />
          <h3>Tokens</h3>
        </div>
        <div className="l6-stack-tokens">
          {["\"the\"", "\" cat\"", "\" sat\"", "\" on\"", "\" the\""].map((tok, i) => (
            <span key={tok + i}>{tok}</span>
          ))}
        </div>
        <p className="l6-stack-note">5 tokens · GPT-2 BPE · 50,257 pieces</p>
      </section>

      <section className="l6-stack-unit">
        <div className="l6-stack-head">
          <HotspotButton spot={POSTER_HOTSPOTS[2]} ctl={ctl} layout="stack" />
          <h3>Embed + position</h3>
        </div>
        <div className="l6-stack-embed" aria-hidden="true">
          {[0, 1, 2, 3, 4].map((i) => (
            <span key={i} className="l6-stack-embed-card">
              <span />
              <span />
            </span>
          ))}
        </div>
        <p className="l6-stack-code">wte[ids] + wpe[:T]</p>
        <p className="l6-stack-note">(T, 768)</p>
        <p className="l6-stack-note">wte 50,257 × 768 · wpe 1,024 × 768</p>
      </section>

      <section className="l6-stack-unit l6-stack-block">
        <div className="l6-stack-blockhead">× 12 blocks · one at a time</div>

        <div className="l6-stack-step">
          <HotspotButton spot={POSTER_HOTSPOTS[3]} ctl={ctl} layout="stack" />
          <span className="l6-stack-step-label">ln_1</span>
          <span className="l6-stack-step-note">LayerNorm, then γ and β</span>
        </div>
        <div className="l6-stack-down" aria-hidden="true">↓</div>

        <div className="l6-stack-step">
          <HotspotButton spot={POSTER_HOTSPOTS[4]} ctl={ctl} layout="stack" />
          <span className="l6-stack-step-label">c_attn → Q · K · V</span>
          <span className="l6-stack-step-note">12 heads × 64</span>
        </div>
        <div className="l6-stack-down" aria-hidden="true">↓</div>

        <div className="l6-stack-step">
          <HotspotButton spot={POSTER_HOTSPOTS[5]} ctl={ctl} layout="stack" />
          <span className="l6-stack-step-label">causal mask + softmax</span>
          <span className="l6-stack-step-note">no peeking right</span>
        </div>
        <div className="l6-stack-down" aria-hidden="true">↓</div>

        <div className="l6-stack-step">
          <HotspotButton spot={POSTER_HOTSPOTS[6]} ctl={ctl} layout="stack" />
          <span className="l6-stack-step-label">mix V → attn c_proj → +</span>
          <span className="l6-stack-step-note">residual rail</span>
        </div>
        <div className="l6-stack-down" aria-hidden="true">↓</div>

        <div className="l6-stack-step">
          <HotspotButton spot={POSTER_HOTSPOTS[7]} ctl={ctl} layout="stack" />
          <span className="l6-stack-step-label">ln_2</span>
          <span className="l6-stack-step-note">ready for the MLP</span>
        </div>
        <div className="l6-stack-down" aria-hidden="true">↓</div>

        <div className="l6-stack-step">
          <HotspotButton spot={POSTER_HOTSPOTS[8]} ctl={ctl} layout="stack" />
          <span className="l6-stack-step-label">c_fc 768 → 3,072</span>
          <span className="l6-stack-step-note">GELU (tanh approx)</span>
        </div>
        <div className="l6-stack-step l6-stack-step-cont">
          <span className="l6-stack-step-label">mlp c_proj 3,072 → 768</span>
          <span className="l6-stack-step-note">add back → +</span>
        </div>
        <div className="l6-stack-bracket">× 12 blocks · 7,087,872 each · 85,054,464 total</div>
        <p className="l6-stack-note">keep K and V on the tray; read only the new token</p>
      </section>

      <section className="l6-stack-unit">
        <div className="l6-stack-head">
          <HotspotButton spot={POSTER_HOTSPOTS[9]} ctl={ctl} layout="stack" />
          <h3>ln_f + tied head</h3>
        </div>
        <div className="l6-stack-tied">
          <span className="l6-stack-chip">ln_f</span>
          <span>→</span>
          <span className="l6-stack-chip l6-stack-chip-tied">wte · tied</span>
        </div>
        <p className="l6-stack-code">logits = ln_f(x) @ wte.T</p>
        <p className="l6-stack-note">(T, 50,257) · same rows, tied — no new matrix</p>
      </section>

      <section className="l6-stack-unit">
        <div className="l6-stack-head">
          <HotspotButton spot={POSTER_HOTSPOTS[10]} ctl={ctl} layout="stack" />
          <h3>Sample</h3>
        </div>
        <p className="l6-stack-note">top 6 of 50,257 — illustrative</p>
        <div className="l6-stack-bars" aria-hidden="true">
          {[46, 37, 31, 23, 15, 4].map((h, i) => (
            <span key={i} style={{ "--h": h } as CSSProperties} />
          ))}
        </div>
        <p className="l6-stack-mono">logits 3.0 2.4 2.0 1.5 1.0 0.2</p>
        <p className="l6-stack-arrow">↓ softmax ÷ T · top-k · top-p</p>
        <div className="l6-stack-raffle" aria-hidden="true">
          {[32, 23, 18, 13, 9, 5].map((h, i) => (
            <span key={i} style={{ "--h": h } as CSSProperties} />
          ))}
          <span className="l6-stack-u">u</span>
        </div>
        <p className="l6-stack-chances">
          <span className="l6-stack-chance-long">42.8 23.5 15.7 9.6 5.8 2.6%</span>
          <span className="l6-stack-chance-short">43 24 16 10 6 3%</span>
        </p>
      </section>

      <section className="l6-stack-unit">
        <div className="l6-stack-head">
          <HotspotButton spot={POSTER_HOTSPOTS[11]} ctl={ctl} layout="stack" />
          <h3>Append + KV cache</h3>
        </div>
        <div className="l6-stack-output">
          next: <strong>" mat"</strong>
        </div>
        <p className="l6-stack-loop">
          ↓ append · keep K &amp; V · read only the new token · stop at 1,024
        </p>
        <div className="l6-stack-kvline">
          <span className="l6-stack-kv" aria-hidden="true">
            K / V tray
          </span>
          <span className="l6-stack-note">context 0 —— 1,024 tokens</span>
        </div>
      </section>
    </div>
  );
}

function PosterBands() {
  return (
    <>
      <section className="l6-band2" aria-label="Training strip and six sentences">
        <div className="l6-train-strip">
          <span className="l6-paperclip" aria-hidden="true">
            <svg viewBox="0 0 18 40" focusable="false">
              <path
                d="M5 12 v20 a4 4 0 0 0 8 0 V8 a5.5 5.5 0 0 0 -11 0 v24 a7 7 0 0 0 14 0 V12"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
          </span>
          <div className="l6-train-text">
            <span className="l6-train-title">{TRAIN_TITLE}</span>
            {TRAIN_STEPS.map((s) => (
              <span key={s} className="l6-train-step">
                {s}
              </span>
            ))}
            <span className="l6-train-footer">{TRAIN_FOOTER}</span>
          </div>
        </div>

        <div className="l6-sentences">
          <h3 className="l6-band-title">Six sentences to keep</h3>
          <ol className="l6-sentence-list">
            {KEY_SENTENCES.map((s, i) => {
              const [pre, hit, post] = splitHighlight(s);
              return (
                <li key={i} className="l6-sentence">
                  {pre}
                  <mark className="l6-swipe">{hit}</mark>
                  {post}
                </li>
              );
            })}
          </ol>
        </div>
      </section>

      <section className="l6-band3" aria-label="What you built and what to try next">
        <div className="l6-built">
          <h3 className="l6-band-title">You built it</h3>
          <ul className="l6-checklist">
            {CHECKLIST.map((item) => (
              <li key={item}>
                <span className="l6-checkbox" aria-hidden="true">
                  <svg viewBox="0 0 20 20" focusable="false">
                    <path
                      d="M4.4 11 8.2 14.6 15.8 5.6"
                      fill="none"
                      stroke="#275a3a"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="l6-gonext">
          <h3 className="l6-band-title">Go next</h3>
          <ol className="l6-next-list">
            {NEXT_STEPS.map((s, i) => (
              <li key={s.text}>
                <svg className="l6-next-arrow" viewBox="0 0 34 20" aria-hidden="true" focusable="false">
                  <path
                    d={`M3 ${4 + i * 5} C 13 ${3 + i * 5}, 22 ${8 + i * 2}, 29 ${16 + i}`}
                    fill="none"
                    stroke="#6e675e"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                  />
                  <path d="M23 15 L30 16 L27 9" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <a href={s.href}>{s.text}</a>
              </li>
            ))}
          </ol>
        </div>
      </section>

      <footer className="l6-poster-footer">
        <p className="l6-colophon-left">{POSTER_COLOPHON_LEFT}</p>
        <p className="l6-colophon-right">
          {POSTER_COLOPHON_RIGHT[0]}
          <br />
          {POSTER_COLOPHON_RIGHT[1]}
        </p>
        <p className="l6-config-line">{POSTER_CONFIG_LINE}</p>
      </footer>
    </>
  );
}

export default function Ch6_3OnePage() {
  const reducedMotion = usePrefersReducedMotion();
  const [active, setActive] = useState(1);
  const [pinnedId, setPinnedId] = useState<number | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [drawn, setDrawn] = useState(true);
  const [entering, setEntering] = useState(false);

  const bandRef = useRef<HTMLDivElement>(null);
  const annTimer = useRef<number | null>(null);
  const leaveTimer = useRef<number | null>(null);
  const drawTimer = useRef<number | null>(null);

  const current = POSTER_HOTSPOTS.find((h) => h.id === active) ?? POSTER_HOTSPOTS[0];
  const activeSeg = current.segmentId;

  useEffect(
    () => () => {
      if (annTimer.current !== null) window.clearTimeout(annTimer.current);
      if (leaveTimer.current !== null) window.clearTimeout(leaveTimer.current);
      if (drawTimer.current !== null) window.clearTimeout(drawTimer.current);
    },
    []
  );

  useEffect(() => {
    if (reducedMotion) return;
    const el = bandRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    let seen = false;
    const io = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        if (entry.intersectionRatio >= 0.35) {
          if (!seen) {
            seen = true;
            setDrawn(true);
            setEntering(true);
            if (drawTimer.current !== null) window.clearTimeout(drawTimer.current);
            drawTimer.current = window.setTimeout(() => {
              setEntering(false);
              drawTimer.current = null;
            }, 1750);
          }
          io.disconnect();
        } else if (!seen) {
          setDrawn(false);
        }
      },
      { threshold: [0, 0.35] }
    );
    io.observe(el);
    return () => {
      io.disconnect();
      if (drawTimer.current !== null) {
        window.clearTimeout(drawTimer.current);
        drawTimer.current = null;
      }
    };
  }, [reducedMotion]);

  const announceNow = (id: number) => {
    if (leaveTimer.current !== null) {
      window.clearTimeout(leaveTimer.current);
      leaveTimer.current = null;
    }
    if (annTimer.current !== null) {
      window.clearTimeout(annTimer.current);
      annTimer.current = null;
    }
    const spot = POSTER_HOTSPOTS.find((h) => h.id === id);
    if (spot) setAnnouncement(`${spot.id} · ${spot.reminder}`);
  };

  const announceSoon = (id: number) => {
    if (leaveTimer.current !== null) {
      window.clearTimeout(leaveTimer.current);
      leaveTimer.current = null;
    }
    if (annTimer.current !== null) window.clearTimeout(annTimer.current);
    annTimer.current = window.setTimeout(() => {
      const spot = POSTER_HOTSPOTS.find((h) => h.id === id);
      if (spot) setAnnouncement(`${spot.id} · ${spot.reminder}`);
      annTimer.current = null;
    }, 250);
  };

  const ctl: HotCtl = {
    active,
    pinned: pinnedId,
    activate: (id) => {
      setActive(id);
      announceNow(id);
    },
    hover: (id) => {
      setActive(id);
      announceSoon(id);
    },
    leave: () => {
      if (pinnedId === null) return;
      const pinned = pinnedId;
      if (leaveTimer.current !== null) window.clearTimeout(leaveTimer.current);
      leaveTimer.current = window.setTimeout(() => {
        leaveTimer.current = null;
        setActive(pinned);
        announceSoon(pinned);
      }, 40);
    },
    toggle: (id) => {
      setActive(id);
      setPinnedId((p) => (p === id ? null : id));
      announceNow(id);
    },
    key: (e) => {
      const ids = POSTER_HOTSPOTS.map((h) => h.id);
      const idx = Math.max(0, ids.indexOf(active));
      let next: number | null = null;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") next = ids[(idx + 1) % ids.length];
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = ids[(idx - 1 + ids.length) % ids.length];
      else if (e.key === "Home") next = ids[0];
      else if (e.key === "End") next = ids[ids.length - 1];
      else if (e.key === "Escape") {
        e.preventDefault();
        if (leaveTimer.current !== null) window.clearTimeout(leaveTimer.current);
        leaveTimer.current = null;
        setPinnedId(null);
        return;
      }
      if (next === null) return;
      e.preventDefault();
      setActive(next);
      announceNow(next);
      const group = e.currentTarget.closest("[data-hotspot-group]");
      const targets = group?.querySelectorAll<HTMLButtonElement>(`[data-hotspot="${next}"]`);
      const visible = targets ? Array.from(targets).find((btn) => btn.getClientRects().length > 0) : null;
      visible?.focus();
    },
  };

  return (
    <div className="l6 l6-s3">
      <p className="l6-lede">
        One job, one machine, one sheet. Hover or tap a numbered circle to read the reminder; the labels are everything
        you built.
      </p>

      <figure className="l6-poster-figure">
        <div className="l6-poster">
          <span className="l6-corner-tape l6-tape-tl" aria-hidden="true" />
          <span className="l6-corner-tape l6-tape-tr" aria-hidden="true" />
          <span className="l6-corner-tape l6-tape-bl" aria-hidden="true" />
          <span className="l6-corner-tape l6-tape-br" aria-hidden="true" />
          <span className="l6-crease l6-crease-v" aria-hidden="true">
            fold
          </span>
          <span className="l6-crease l6-crease-h" aria-hidden="true">
            fold
          </span>

          <header className="l6-poster-head">
            <div>
              <h2 className="l6-poster-title">GPT-2, on one page</h2>
              <p className="l6-poster-sub">One job — guess the next token — from prompt to sample.</p>
            </div>
            <span className="l6-poster-stamp">
              Course 01 ·
              <br />
              Lesson 6
            </span>
          </header>
          <p className="l6-poster-hint">Hover or tap a numbered circle for the reminder.</p>

          <div className="l6-note-strip">
            <span className="l6-note-pin" aria-hidden="true" />
            <p className="l6-note-visible" key={current.id}>
              <span className="l6-note-num">{current.id} ·</span> {current.reminder}
            </p>
          </div>

          <WideBand1 ctl={ctl} activeSeg={activeSeg} drawn={drawn} entering={entering} bandRef={bandRef} />
          <StackBand1 ctl={ctl} />
          <PosterBands />
        </div>
      </figure>

      <div className="l6-print-row">
        <button type="button" className="l6-print" onClick={() => window.print()}>
          Print this page
        </button>
      </div>

      <p className="l6-bridge">
        That's the whole machine. Keep the page; the code below is the same drawing in ten lines.
      </p>

      <div className="l6-code">
        <CodeBlock code={RECAP_PY} label="recap.py" output={RECAP_OUT} highlightLines={[11, 19, 23]} />
        <p className="l6-point">
          <code>{'x = P["wte"][ids] + P["wpe"][:len(ids)]'}</code> (the same dictionary lookup opens the model and, at{" "}
          <code>{'return ln(x, P["lnf"]) @ P["wte"].T'}</code>, closes it — tied head, no second matrix, no bias); and
          step 10 <code>np.searchsorted(p.cumsum(), u)</code> (the whole machine ends in the same one-uniform draw as
          6.0).
        </p>
        <p className="l6-mapping">
          Mapping to the poster: 1 → step 1, 2 → steps 2–4, 3 → steps 5–8, 4 → step 9, 5 → step 10.
        </p>
      </div>

      <div className="sr-only" aria-live="polite">
        {announcement}
      </div>
    </div>
  );
}
