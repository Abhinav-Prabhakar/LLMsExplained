import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { roughArrow } from "../../../lib/rough";
import { TINY, LLAMA3_8B, CANONICAL, fmt } from "../../data";
import { MintTick, PointNote, Rough, Tape } from "./parts";
import "./lesson.css";

const HEAD_CODE = `# head.py — stack 2 blocks, final RMSNorm, untied lm_head
import numpy as np
rng = np.random.default_rng(0)
V, C, L, F = 256, 64, 2, 176
def rmsnorm(x, g, eps=1e-5): return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
def block(x, p): return x + rmsnorm(x, p['g']) @ p['w'] @ p['w'].T * 0.02
def params(V, C, L, H, KV, F):
    D = C // H; attn = 2 * C * C + 2 * C * KV * D
    return 2 * V * C + C + L * (attn + 3 * C * F + 2 * C)
emb = rng.standard_normal((V, C)) * 0.02
lm_head = rng.standard_normal((V, C)) * 0.02      # separate, not tied to emb
blocks = [{'g': np.ones(C), 'w': rng.standard_normal((C, C))} for _ in range(L)]
x = emb[np.array([[0, 1, 2, 3, 4]])]              # ids (1, 5) -> (1, 5, 64)
for p in blocks: x = block(x, p)                  # stack the L blocks
x = rmsnorm(x, np.ones(C))                        # g_f: polish once at the top
logits = x @ lm_head.T                            # (1, 5, 256)
print(x.shape, logits.shape)
print(f"Tiny {params(256, 64, 2, 4, 2, 176):,} | 8B {params(128256, 4096, 32, 32, 8, 14336):,}")`;

const HEAD_OUT = `(1, 5, 64) (1, 5, 256)
Tiny 125,248 | 8B 8,030,261,248`;

const LEDGER_SEP = `Separate tables, as Llama 3 ships: ${fmt(
  LLAMA3_8B.emb + LLAMA3_8B.lmHead
)} for emb + lm_head, and ${fmt(LLAMA3_8B.params)} in total.`;
const LEDGER_TIED = `Tied counterfactual: one table does both jobs, saving ${fmt(
  LLAMA3_8B.untiedExtra
)} and leaving ${fmt(LLAMA3_8B.tiedParams)}.`;

const NUDGE_TIED = "That's the tied counterfactual: Llama 3 keeps lm_head separate.";
const REVEAL_B = `8.03B = ${fmt(LLAMA3_8B.params)}: Llama 3 keeps lm_head separate from emb, while tying would save ${fmt(
  LLAMA3_8B.untiedExtra
)} and land at ${fmt(LLAMA3_8B.tiedParams)}.`;

const TRAY_COL_IDS = Array.from({ length: LLAMA3_8B.layers }, (_, i) => i + 1);
const LAST_TRAY = LLAMA3_8B.layers - 1;
const TINY_TIED = TINY.params - TINY.lmHead;

/** Brass arc dial geometry: values 0..3 on a semicircle. */
const ARC = { cx: 98, cy: 108, r: 78 } as const;
const arcPoint = (v: number, r: number) => {
  const a = Math.PI - (v / 3) * Math.PI;
  return [ARC.cx + Math.cos(a) * r, ARC.cy - Math.sin(a) * r] as const;
};
const ARC_PATH = `M ${ARC.cx - ARC.r} ${ARC.cy} A ${ARC.r} ${ARC.r} 0 0 1 ${ARC.cx + ARC.r} ${ARC.cy}`;
const TICK_DATA = [0, 1, 2, 3].map((v) => {
  const [x1, y1] = arcPoint(v, ARC.r);
  const [x2, y2] = arcPoint(v, ARC.r - 11);
  const [tx, ty] = arcPoint(v, ARC.r + 13);
  return {
    v,
    x1,
    y1,
    x2,
    y2,
    tx,
    ty,
    anchor: (v === 0 ? "start" : v === 3 ? "end" : "middle") as "start" | "end" | "middle",
  };
});
const NEEDLE = arcPoint(3, ARC.r - 16);

export default function Ch4_2Head() {
  const [separate, setSeparate] = useState(true);
  const [tray, setTray] = useState(1);
  const [roving, setRoving] = useState(1);
  const [cols, setCols] = useState(4);
  const [picked, setPicked] = useState<"tied" | "untied" | null>(null);
  const [solved, setSolved] = useState(false);
  const [announce, setAnnounce] = useState("");

  const reduced = usePrefersReducedMotion();
  const target = separate ? LLAMA3_8B.params : LLAMA3_8B.tiedParams;
  const prevTarget = useRef(target);
  const [shown, setShown] = useState<number>(target);

  const gridRef = useRef<HTMLDivElement>(null);
  const trayRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    const from = prevTarget.current;
    prevTarget.current = target;
    if (reduced || from === target) {
      setShown(target);
      return;
    }
    let raf = 0;
    const t0 = performance.now();
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / 280);
      setShown(Math.round(from + (target - from) * k));
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, reduced]);

  useEffect(() => {
    const el = gridRef.current;
    if (!el) return;
    const measure = () => {
      const tpl = getComputedStyle(el).gridTemplateColumns;
      const n = tpl.split(/\s+/).filter((s) => s && s !== "none").length;
      if (n > 0) setCols(n);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const toggleHead = (next: boolean) => {
    setSeparate(next);
    setAnnounce(next ? LEDGER_SEP : LEDGER_TIED);
  };

  const onTrayKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = i;
    if (e.key === "ArrowRight") next = Math.min(LAST_TRAY, i + 1);
    else if (e.key === "ArrowLeft") next = Math.max(0, i - 1);
    else if (e.key === "ArrowDown") next = Math.min(LAST_TRAY, i + cols);
    else if (e.key === "ArrowUp") next = Math.max(0, i - cols);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = LAST_TRAY;
    else return;
    e.preventDefault();
    setRoving(next + 1);
    trayRefs.current[next]?.focus();
  };

  const pickPlate = (id: "tied" | "untied") => {
    if (solved) return;
    setPicked(id);
    if (id === "untied") {
      setSolved(true);
      setAnnounce(REVEAL_B);
    } else {
      setAnnounce(NUDGE_TIED);
    }
  };

  let checkFeedback: ReactNode = null;
  if (solved) {
    checkFeedback = (
      <>
        8.03B = {fmt(LLAMA3_8B.params)}: Llama 3 keeps <Py>lm_head</Py> separate from <Py>emb</Py>,
        while tying would save {fmt(LLAMA3_8B.untiedExtra)} and land at {fmt(LLAMA3_8B.tiedParams)}.
      </>
    );
  } else if (picked === "tied") {
    checkFeedback = (
      <>
        That&apos;s the tied counterfactual: Llama 3 keeps <Py>lm_head</Py> separate.
      </>
    );
  }

  const ledgerMsg = separate ? LEDGER_SEP : LEDGER_TIED;
  const quiet = CANONICAL.tokens[0];
  const quietLogit = CANONICAL.logits[0].toFixed(2);

  return (
    <div className="ll4-2">
      <p className="ll4-body ll4-2-p1">
        Two tables open the show. <Py>emb</Py> turns token ids into rows; <Py>lm_head</Py> is a second table
        that scores every possible next token. Llama 3 never ties them together.
      </p>

      <div className="ll4-2-stage">
        <div className="ll4-2-left">
          <div className="ll4-2-cabs">
            <p className="ll4-2-banner">
              <Tape className="ll4-2-bannertape-l" />
              <Tape className="ll4-2-bannertape-r" />
              Nothing is tied.
            </p>
            <div className="ll4-2-cabpair">
              <div className="ll4-2-cab">
                <p className="ll4-2-plate">emb (128,256 × 4,096)</p>
                <div className="ll4-2-drawers" aria-hidden="true">
                  {[0, 1, 2].map((i) => (
                    <span key={i} className="ll4-2-drawer">
                      <span className="ll4-2-pull" />
                    </span>
                  ))}
                </div>
                <p className="ll4-2-count">{fmt(LLAMA3_8B.emb)}</p>
                <p className="ll4-2-cabtag">input lookup</p>
              </div>
              <div className={`ll4-2-cab${separate ? "" : " is-ghost"}`}>
                <p className="ll4-2-plate">lm_head (128,256 × 4,096)</p>
                <div className="ll4-2-drawers" aria-hidden="true">
                  {[0, 1, 2].map((i) => (
                    <span key={i} className="ll4-2-drawer">
                      <span className="ll4-2-pull" />
                    </span>
                  ))}
                </div>
                <p className="ll4-2-count">{separate ? fmt(LLAMA3_8B.lmHead) : "not counted"}</p>
                <p className="ll4-2-cabtag">{separate ? "output scores" : "shares emb rows"}</p>
              </div>
              {!separate && (
                <svg
                  className="ll4-2-ghostarrow"
                  viewBox="0 0 40 20"
                  aria-hidden="true"
                  focusable="false"
                >
                  <Rough
                    paths={roughArrow(2, 10, 36, 10, {
                      seed: "ll4-2-ghost-arrow",
                      stroke: "#6e675e",
                      strokeWidth: 1.8,
                    })}
                  />
                </svg>
              )}
            </div>
          </div>

          <div className="ll4-2-ledger">
            <p className="ll4-2-ledgertotal">
              8B total: {fmt(shown)} · {(shown / 1e9).toFixed(2)}B
            </p>
            <p className="ll4-2-ledgertiny">
              Tiny: {fmt(TINY.params)} untied · {fmt(TINY_TIED)} tied
            </p>
            {!separate && (
              <MarginNote tone="pencil" className="ll4-2-saved">
                saved {fmt(LLAMA3_8B.untiedExtra)}
              </MarginNote>
            )}
          </div>

          <div className="ll4-2-togglewrap">
            <span className="ll4-2-toggletitle">Output head</span>
            <Toggle
              id="ll4-2-headtoggle"
              label="Output head"
              checked={separate}
              onChange={toggleHead}
              offText="tied · counterfactual"
              onText="separate · Llama 3"
            />
          </div>
          <p className="ll4-2-ledgerfb">{ledgerMsg}</p>
        </div>

        <div className="ll4-2-mid">
          <div className="ll4-2-cap">
            <span className="ll4-2-captext">g_f · final RMSNorm · 4,096</span>
            <svg className="ll4-2-swirl" viewBox="0 0 40 20" aria-hidden="true" focusable="false">
              <path
                d="M2 12 C8 2, 22 2, 26 10 S 18 20, 10 14 S 10 6, 18 8"
                fill="none"
                stroke="#6e675e"
                strokeWidth="1.4"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <p className="ll4-2-trayshead">
            {LLAMA3_8B.layers} identical trays · {fmt(LLAMA3_8B.layer)} each
          </p>
          <div className="ll4-2-grid" role="group" aria-label={`${LLAMA3_8B.layers} block trays`} ref={gridRef}>
            {TRAY_COL_IDS.map((k, i) => (
              <button
                key={k}
                ref={(el) => {
                  trayRefs.current[i] = el;
                }}
                type="button"
                className={`ll4-2-tray${tray === k ? " is-picked" : ""}`}
                aria-pressed={tray === k}
                aria-label={`Tray ${k} of ${LLAMA3_8B.layers}, ${fmt(LLAMA3_8B.layer)} parameters`}
                tabIndex={roving === k ? 0 : -1}
                onClick={() => {
                  setTray(k);
                  setRoving(k);
                }}
                onKeyDown={(e) => onTrayKey(e, i)}
              >
                <span className="ll4-2-traynum">{k}</span>
                <span className="ll4-2-traylip" aria-hidden="true" />
              </button>
            ))}
          </div>
          <p className="ll4-2-trayread">
            Tray {tray} · {fmt(LLAMA3_8B.layer)} = attn {fmt(LLAMA3_8B.layerAttn)} + SwiGLU{" "}
            {fmt(LLAMA3_8B.layerFfn)} + norms {fmt(LLAMA3_8B.layerNorms)}
          </p>
          <p className="ll4-2-xarrow">x after g_f →</p>
        </div>

        <div className="ll4-2-meter">
          <ShapeTag tone="plain" className="ll4-2-msrc ll4-2-msrc1">
            x after g_f (1, 4,096)
          </ShapeTag>
          <div className="ll4-2-arcwrap">
            <svg
              className="ll4-2-arc"
              viewBox="0 0 196 130"
              role="img"
              aria-label={`Brass candidate meter: ${quiet.trim()} logit ${quietLogit}`}
            >
              <path d={ARC_PATH} fill="none" stroke="#6b5218" strokeWidth="2.4" />
              {TICK_DATA.map((t) => (
                <g key={t.v}>
                  <line x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} stroke="#23201c" strokeWidth="1.6" />
                  <text
                    x={t.tx}
                    y={t.ty}
                    textAnchor={t.anchor}
                    className="ll4-2-arctick"
                    dominantBaseline="middle"
                  >
                    {t.v}
                  </text>
                </g>
              ))}
              <line
                x1={ARC.cx}
                y1={ARC.cy}
                x2={NEEDLE[0]}
                y2={NEEDLE[1]}
                stroke="#23201c"
                strokeWidth="2.6"
                strokeLinecap="round"
              />
              <circle cx={ARC.cx} cy={ARC.cy} r="6" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.6" />
              <circle cx={ARC.cx} cy={ARC.cy} r="2" fill="#23201c" />
            </svg>
          </div>
          <p className="ll4-2-meterread">&quot;{quiet}&quot; · {quietLogit}</p>
          <ShapeTag tone="plain" className="ll4-2-msrc ll4-2-msrc2">
            lm_head row &quot;{quiet}&quot;
          </ShapeTag>
          <p className="ll4-2-meternote">one of 128,256 rows</p>
        </div>
      </div>

      <p className="ll4-body ll4-2-p2">
        Between them sit 32 identical trays, one per pre-norm block — two trays for Tiny Llama. After the
        last tray, one RMSNorm polishes the row and the separate head turns it into scores.
      </p>

      <div className="ll4-2-check">
        <p className="ll4-2-checkprompt">Which 8B count does Llama 3 ship?</p>
        <div className="ll4-2-plates" role="group" aria-label="Which 8B count does Llama 3 ship?">
          <button
            type="button"
            className={`ll4-2-platebtn${picked === "tied" ? " is-picked" : ""}`}
            aria-pressed={picked === "tied"}
            onClick={() => pickPlate("tied")}
          >
            <span className="ll4-2-platenum">7.50B</span>
            <span className="ll4-2-platenote">tied</span>
          </button>
          <button
            type="button"
            className={`ll4-2-platebtn${picked === "untied" ? " is-picked" : ""}${
              solved ? " is-right" : ""
            }`}
            aria-pressed={picked === "untied"}
            onClick={() => pickPlate("untied")}
          >
            <span className="ll4-2-platenum">8.03B</span>
            <span className="ll4-2-platenote">untied</span>
            {solved && <MintTick className="ll4-2-platetick" />}
          </button>
        </div>
        <p
          className={`ll4-2-checkfb${solved ? " is-reveal" : picked === "tied" ? " is-nudge" : ""}`}
        >
          {checkFeedback}
        </p>
      </div>

      <p className="ll4-live ll4-sr" role="status" aria-live="polite">
        {announce}
      </p>

      <PointNote>
        <Py>logits = x @ lm_head.T</Py> (the final polished row <Py>(1, 5, 64)</Py> dots with the separate{" "}
        <Py>lm_head</Py> table <Py>(64, 256)</Py> to give <Py>(1, 5, 256)</Py> logits, no bias) and{" "}
        <Py>{'print(f"Tiny {params(...):,} | 8B {params(...):,}")'}</Py> (the counter adds{" "}
        <Py>2·V·C</Py> for <Py>emb</Py> + <Py>lm_head</Py>, <Py>C</Py> for <Py>g_f</Py>, and per layer{" "}
        <Py>wq + wk + wv + wo + 3·C·F + 2·C</Py>, reproducing Tiny <Py>125,248</Py> and 8B{" "}
        <Py>8,030,261,248</Py>). <Py>block</Py> is a tiny shape-preserving residual edit standing in for the
        full block so the stack loop and head stay in focus.
      </PointNote>
      <CodeBlock code={HEAD_CODE} label="lesson4/head.py" highlightLines={[16, 18]} output={HEAD_OUT} />
      <p className="ll4-bridge">Next: run one prompt through every stage to six odds.</p>
    </div>
  );
}
