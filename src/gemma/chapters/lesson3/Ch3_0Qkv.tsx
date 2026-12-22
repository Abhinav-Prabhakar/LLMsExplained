import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { fmt } from "../../data";
import {
  BIAS_30_CLOSED,
  BIAS_30_OPEN,
  CHECK30_PROMPT,
  CHECK30_REVEAL,
  MODE_30_2B,
  MODE_30_TINY,
  QKV_CODE,
  QKV_OUT,
  RINGS_ORDER,
  SCENE_30_INITIAL,
  check30,
  ringAnnouncement,
  ringsFor,
  ringSummary,
  type Mode30,
  type RingId,
  Paths,
} from "./parts";
import "./lesson.css";

const Q_HEADS = ["Q0", "Q1", "Q2", "Q3"] as const;

export default function Ch3_0Qkv() {
  const [mode, setMode] = useState<Mode30>("tiny");
  const [activeRing, setActiveRing] = useState<RingId>("wq");
  const [biasOpen, setBiasOpen] = useState(false);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [solved, setSolved] = useState(false);
  const [sceneMsg, setSceneMsg] = useState(SCENE_30_INITIAL);
  const [checkMsg, setCheckMsg] = useState("");
  const [checkKind, setCheckKind] = useState<"nudge" | "solved">("nudge");
  const [checkCount, setCheckCount] = useState(0);

  const { rings, total, gqa, heads, kvHeads } = ringSummary(mode);
  const active = rings.find((r) => r.id === activeRing) ?? rings[0];
  const tiny = mode === "tiny";

  const art = useMemo(() => {
    const ring = (id: RingId) => [
      ...roughEllipse(50, 50, 78, 78, {
        seed: `gm3-10-ring-${id}-o`,
        stroke: "#8a6a2f",
        strokeWidth: 3.2,
        roughness: 1.1,
        fill: "#d8b56a",
      }),
      ...roughEllipse(50, 50, 55, 55, {
        seed: `gm3-10-ring-${id}-i`,
        stroke: "#8a6a2f",
        strokeWidth: 1.8,
        roughness: 1.2,
      }),
      ...roughLine(30, 31, 42, 20, { seed: `gm3-10-ring-${id}-glint`, stroke: "#f9ecc4", strokeWidth: 2 }),
    ];
    return {
      wq: ring("wq"),
      wk: ring("wk"),
      wv: ring("wv"),
      wo: ring("wo"),
      tray: [
        ...roughEllipse(110, 54, 196, 76, {
          seed: "gm3-10-tray-rim",
          stroke: "#3c4a3f",
          strokeWidth: 2.2,
          roughness: 1.4,
          fill: "#435247",
        }),
        ...roughEllipse(110, 48, 172, 54, {
          seed: "gm3-10-tray-velvet",
          stroke: "#2f3a32",
          strokeWidth: 1.3,
          roughness: 1.3,
          fill: "#5a6a5d",
        }),
      ],
      biasArrow: roughArrow(20, 86, 76, 66, { seed: "gm3-10-bias-arrow", stroke: "#2f5d8c", strokeWidth: 1.7 }),
      ringArrow: roughArrow(12, 10, 50, 28, { seed: "gm3-10-ring-arrow", stroke: "#6e675e", strokeWidth: 1.5 }),
      mixArrow: roughArrow(4, 24, 58, 10, { seed: "gm3-10-mix-arrow", stroke: "#2f5d8c", strokeWidth: 1.8 }),
      bracketLine: roughLine(14, 22, 286, 22, { seed: "gm3-10-bracket", stroke: "#8a6a2f", strokeWidth: 2.2, roughness: 1.6 }),
      clips: [0, 1, 2, 3].map((kv) =>
        roughEllipse(140, 22, 264, 36, {
          seed: `gm3-10-clip-${kv}`,
          stroke: "#8a6a2f",
          strokeWidth: 2.4,
          roughness: 1.1,
          fill: "#e4c986",
        })
      ),
      totalPlate: roughRect(2, 4, 194, 62, {
        seed: "gm3-10-total",
        stroke: "#6e675e",
        strokeWidth: 1.5,
        roughness: 1.5,
      }),
      tick: [
        ...roughLine(3, 12, 10, 19, { seed: "gm3-10-tick-a", stroke: "#275a3a", strokeWidth: 2.6 }),
        ...roughLine(10, 19, 24, 3, { seed: "gm3-10-tick-b", stroke: "#275a3a", strokeWidth: 2.6 }),
      ],
    };
  }, []);

  const selectRing = (id: RingId) => {
    setActiveRing(id);
    const ring = rings.find((r) => r.id === id);
    if (ring) setSceneMsg(ringAnnouncement(mode, ring));
  };

  const toggleMode = (on: boolean) => {
    const next: Mode30 = on ? "2b" : "tiny";
    setMode(next);
    setSceneMsg(next === "2b" ? MODE_30_2B : MODE_30_TINY);
  };

  const toggleBias = () => {
    const next = !biasOpen;
    setBiasOpen(next);
    setSceneMsg(next ? BIAS_30_OPEN : BIAS_30_CLOSED);
  };

  const toggleChip = (q: string) => {
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(q)) next.delete(q);
      else next.add(q);
      return next;
    });
  };

  const confirm = () => {
    setCheckCount((n) => n + 1);
    if (solved) {
      setCheckKind("solved");
      setCheckMsg(CHECK30_REVEAL);
      return;
    }
    const res = check30(picked);
    setCheckKind(res.kind);
    setCheckMsg(res.text);
    if (res.kind === "solved") setSolved(true);
  };

  const pairs = Array.from({ length: kvHeads }, (_, kv) => [2 * kv, 2 * kv + 1]);
  const outShape = tiny ? "out (1, 5, 64)" : "out (B, T, 2304)";
  const qShape = tiny ? "q (1, 4, 5, 16)" : "q (B, 8, T, 256)";
  const kvShape = tiny ? "k, v (1, 2, 5, 16)" : "k, v (B, 4, T, 256)";

  return (
    <section className="gm3-root gm3-10" aria-label="Q, K, V projection rings">
      <div className="gm3-10-top">
        <p className="gm3-handline">Four rings, no bias.</p>
        <div className="gm3-10-toggle">
          <Toggle
            id="gm3-10-mode"
            label="Model size"
            checked={mode === "2b"}
            onChange={toggleMode}
            offText="Tiny · 4 Q / 2 KV"
            onText="Gemma 2 2B · 8 Q / 4 KV"
          />
        </div>
      </div>

      <p className="gm3-sr-only" aria-live="polite">
        {sceneMsg}
      </p>

      <div className="gm3-10-bench">
        <div className="gm3-10-rodrow">
          <div className="gm3-slip gm3-10-inslip">{tiny ? "x (1, 5, 64)" : "x (B, T, 2304)"}</div>
          <div className="gm3-10-rod" aria-hidden="true">
            <svg viewBox="0 0 180 24" preserveAspectRatio="none">
              <Paths paths={roughLine(4, 12, 174, 12, { seed: "gm3-10-rod", stroke: "#2f5d8c", strokeWidth: 2.4 })} />
              {Array.from({ length: 14 }, (_, i) => (
                <circle key={i} cx={14 + i * 11.6} cy={12} r={3} fill="#cfe2ee" stroke="#2f5d8c" strokeWidth={1} />
              ))}
            </svg>
          </div>
          <span className="gm3-10-cap gm3-hand">
            each ring = one weight matrix
            <svg className="gm3-10-cap-arrow" viewBox="0 0 62 36" aria-hidden="true">
              <Paths paths={art.ringArrow} />
            </svg>
          </span>
        </div>

        <div className="gm3-10-rings">
          {RINGS_ORDER.map((id) => {
            const ring = ringsFor(mode).find((r) => r.id === id);
            if (!ring) return null;
            return (
              <button
                key={id}
                type="button"
                className={`gm3-10-ring${activeRing === id ? " is-active" : ""}`}
                aria-pressed={activeRing === id}
                aria-label={`${id} ring, shape ${ring.shape}, ${fmt(ring.count)} parameters`}
                onClick={() => selectRing(id)}
              >
                <span className="gm3-10-cradle" aria-hidden="true" />
                <svg className="gm3-10-ring-svg" viewBox="0 0 100 100" aria-hidden="true">
                  <Paths paths={art[id]} />
                </svg>
                <span className="gm3-10-ring-name">{id}</span>
                <span className="gm3-10-ring-tag" key={mode}>
                  <span className="gm3-10-ring-shape">
                    <span className="gm3-10-tagid">{id} </span>
                    {ring.shape}
                  </span>
                  <span className="gm3-10-ring-sep" aria-hidden="true">
                    {" · "}
                  </span>
                  <span className="gm3-10-ring-count">{fmt(ring.count)}</span>
                </span>
              </button>
            );
          })}
        </div>

        {mode === "2b" && <p className="gm3-10-notsq">2,304 → 2,048 → 2,304: not square</p>}

        <div className="gm3-10-jobslot" key={`${active.id}-${mode}`}>
          <span className="gm3-10-jobname">{active.id}</span>
          <span className="gm3-10-jobtext">{active.job}</span>
        </div>

        <div className="gm3-10-returnline">
          <svg className="gm3-10-mix-arrow" viewBox="0 0 64 34" aria-hidden="true">
            <Paths paths={art.mixArrow} />
          </svg>
          <span className="gm3-10-mix">scores → softmax → @ v</span>
          <span className="gm3-slip gm3-10-outslip">{outShape}</span>
        </div>

        <div className="gm3-10-shapetags">
          <ShapeTag tone="blue">{qShape}</ShapeTag>
          <ShapeTag>{kvShape}</ShapeTag>
          <ShapeTag tone="mint">{outShape}</ShapeTag>
        </div>

        <div className="gm3-10-bracket">
          <svg className="gm3-10-bracket-line" viewBox="0 0 300 44" preserveAspectRatio="none" aria-hidden="true">
            <Paths paths={art.bracketLine} />
          </svg>
          <div className="gm3-10-wires" aria-hidden="true">
            {Array.from({ length: heads }, (_, h) => (
              <span key={h} className="gm3-10-wire gm3-10-wire-q">
                Q{h}
              </span>
            ))}
            <span className="gm3-10-wire-sep">·</span>
            {Array.from({ length: kvHeads }, (_, kv) => (
              <span key={kv} className="gm3-10-wire gm3-10-wire-kv">
                KV{kv}
              </span>
            ))}
          </div>
          <div className="gm3-10-loops">
            {pairs.map(([a, b], kv) => (
              <div key={`${mode}-${kv}`} className="gm3-10-loop">
                <svg className="gm3-10-loop-svg" viewBox="0 0 280 44" preserveAspectRatio="none" aria-hidden="true">
                  <Paths paths={art.clips[kv]} />
                </svg>
                <span className="gm3-10-loop-text">
                  Q{a}, Q{b} → KV{kv}
                </span>
              </div>
            ))}
          </div>
          <div className="gm3-10-bracketfoot">
            <span className="gm3-hand gm3-10-bracketnote">{tiny ? "4 Q share 2 KV" : "still pairs: group 2"}</span>
            <span className="gm3-mono gm3-10-gqatag">[{gqa.join(", ")}]</span>
          </div>
        </div>

        <div className="gm3-10-bottomrow">
          <div className="gm3-10-traywrap">
            <button
              type="button"
              className="gm3-10-tray"
              aria-expanded={biasOpen}
              aria-controls="gm3-10-bias-card"
              aria-label="Bias tray"
              onClick={toggleBias}
            >
              <svg className="gm3-10-tray-svg" viewBox="0 0 220 110" aria-hidden="true">
                <Paths paths={art.tray} />
              </svg>
              <span className="gm3-10-tray-tag">bias · empty</span>
              <span className="gm3-10-tray-arrow" aria-hidden="true">
                <svg viewBox="0 0 90 96">
                  <Paths paths={art.biasArrow} />
                </svg>
              </span>
              <span className="gm3-10-tray-note gm3-hand">no bias, anywhere</span>
            </button>
            {biasOpen && (
              <div id="gm3-10-bias-card" className="gm3-10-bias-card">
                <Py>attention_bias: false</Py> — no bias on <Py>wq</Py>, <Py>wk</Py>, <Py>wv</Py>, <Py>wo</Py> or any
                norm.
              </div>
            )}
          </div>

          <div className="gm3-10-total">
            <svg className="gm3-10-total-bg" viewBox="0 0 198 70" preserveAspectRatio="none" aria-hidden="true">
              <Paths paths={art.totalPlate} />
            </svg>
            <span className="gm3-10-total-label">attention params {fmt(total)}</span>
            <span className="gm3-10-total-sum">{rings.map((r) => fmt(r.count)).join(" + ")}</span>
          </div>
        </div>
      </div>

      <div className="gm3-10-check">
        <p className="gm3-10-prompt">{CHECK30_PROMPT}</p>
        <div className="gm3-10-checkrow">
          <span className="gm3-hand gm3-10-fortag">for Tiny Gemma</span>
          <div className="gm3-10-chips">
            {Q_HEADS.map((q) => {
              const on = picked.has(q);
              const ticked = solved && (q === "Q2" || q === "Q3");
              return (
                <button
                  key={q}
                  type="button"
                  className={`gm3-10-chip${on ? " is-on" : ""}${ticked ? " is-ticked" : ""}`}
                  aria-pressed={on}
                  onClick={() => toggleChip(q)}
                >
                  {q}
                  {ticked && (
                    <svg className="gm3-10-chip-tick" viewBox="0 0 27 22" aria-hidden="true">
                      <Paths paths={art.tick} />
                    </svg>
                  )}
                </button>
              );
            })}
          </div>
          <button type="button" className="gm3-10-confirm" onClick={confirm}>
            Confirm
          </button>
        </div>
        <p className={`gm3-check-msg gm3-10-checkmsg${checkKind === "nudge" ? " is-nudge" : " is-solved"}`} aria-live="polite">
          {checkMsg && <span key={checkCount}>{checkMsg}</span>}
        </p>
      </div>

      <div className="gm3-prose gm3-10-prose">
        <p>Each layer projects the row four times. Three rings make queries, keys and values; the fourth mixes the heads back into one row.</p>
        <p>
          No bias vectors: the velvet tray stays empty. Tiny Gemma shares 2 KV heads among 4 query heads: <Py>Q0</Py>,{" "}
          <Py>Q1</Py> read <Py>KV0</Py>; <Py>Q2</Py>, <Py>Q3</Py> read <Py>KV1</Py>.
        </p>
        <p>At 2B the row is 2,304 wide, but queries and output are 2,048: not square. Tiny is square by coincidence (4 × 16 = 64).</p>
      </div>

      <div className="gm3-snippet">
        <CodeBlock code={QKV_CODE} label="qkv.py" output={QKV_OUT} />
        <ul className="gm3-points">
          <li>
            <Py>wq (C, H * D)</Py>, <Py>wk/wv (C, KV * D)</Py>, <Py>wo (H * D, C)</Py> — four matrices, and no bias
            vector attached to any of them; sizes 4,096 + 2,048 + 2,048 + 4,096 = 12,288
          </li>
          <li>
            <Py>[h // (H // KV) for h in range(H)]</Py> — prints [0, 0, 1, 1]: Q0, Q1 read KV0; Q2, Q3 read KV1.
          </li>
        </ul>
      </div>

      <div className="gm3-bridgewrap">
        <MarginNote tone="pencil">Next: who each head may look back at.</MarginNote>
      </div>
    </section>
  );
}
