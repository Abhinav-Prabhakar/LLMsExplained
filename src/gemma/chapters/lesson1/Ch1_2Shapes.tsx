import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import {
  REVEAL_12,
  Rich,
  RoughG,
  TRAYS,
  Tick,
  nudgeFor,
  wheelValue,
  type TrayDef,
  type TrayId,
} from "./parts";
import "./lesson.css";

const PY_SHAPES = `import numpy as np

B, T, C, H, KV, D, F, V = 2, 5, 64, 4, 2, 16, 256, 256
rng = np.random.default_rng(0)
ids = rng.integers(0, V, size=(B, T))                  # (2, 5)
x = rng.normal(size=(B, T, C))                         # (2, 5, 64)
q = (x @ rng.normal(size=(C, H * D))).reshape(B, T, H, D).transpose(0, 2, 1, 3)
k = (x @ rng.normal(size=(C, KV * D))).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
v = (x @ rng.normal(size=(C, KV * D))).reshape(B, T, KV, D).transpose(0, 2, 1, 3)
gate = x @ rng.normal(size=(C, F))                     # (2, 5, 256)
logits = np.zeros((B, T, V))                           # (2, 5, 256) tied rows
print(ids.shape, x.shape, q.shape, k.shape, v.shape, gate.shape, logits.shape)
print(q.shape[3] == D and k.shape[1] == KV)`;

const OUT_SHAPES = `(2, 5) (2, 5, 64) (2, 4, 5, 16) (2, 2, 5, 16) (2, 2, 5, 16) (2, 5, 256) (2, 5, 256)
True`;

const WHEEL_LABELS = ["Hundreds", "Tens", "Ones"] as const;

const KILN_ART = roughRect(4, 4, 592, 512, {
  seed: "gm1-12-kiln",
  stroke: "#6e3d2c",
  strokeWidth: 2,
  roughness: 1.6,
});

const BRICK_LINES = Array.from({ length: 9 }, (_, row) => {
  const y = 74 + row * 50;
  const lines = roughLine(10, y, 590, y + (row % 2 === 0 ? 1 : -1), {
    seed: `gm1-12-brick-${row}`,
    stroke: "#7e4432",
    strokeWidth: 1.3,
    roughness: 1.4,
  });
  const joints = [0, 1, 2, 3, 4, 5].flatMap((c) => {
    const x = 58 + c * 96 + (row % 2 === 0 ? 0 : 46);
    if (x > 575) return [];
    return roughLine(x, y, x + 1, y + 50, {
      seed: `gm1-12-brick-${row}-${c}`,
      stroke: "#7e4432",
      strokeWidth: 1.1,
      roughness: 1.3,
    });
  });
  return [...lines, ...joints];
}).flat();

const railArt = (suffix: string) => [
  ...roughLine(12, 4, 588, 4, {
    seed: `gm1-12-rail${suffix}`,
    stroke: "#2F5D8C",
    strokeWidth: 3,
    roughness: 1.2,
  }),
  ...roughEllipse(12, 4, 10, 8, {
    seed: `gm1-12-rail${suffix}:cap-l`,
    stroke: "#2F5D8C",
    strokeWidth: 2,
    roughness: 1.1,
  }),
  ...roughEllipse(588, 4, 10, 8, {
    seed: `gm1-12-rail${suffix}:cap-r`,
    stroke: "#2F5D8C",
    strokeWidth: 2,
    roughness: 1.1,
  }),
];

const RAIL_A = railArt("");
const RAIL_B = railArt(":b");
const RAIL_C = railArt(":c");

const TRAY_ROUGH: Record<TrayId, ReturnType<typeof roughRect>> = Object.fromEntries(
  TRAYS.map((t) => [
    t.id,
    roughRect(3, 3, 94, 94, {
      seed: `gm1-12-tray-${t.id}`,
      stroke: "#4f575c",
      strokeWidth: 1.6,
      roughness: 1.35,
    }),
  ])
) as Record<TrayId, ReturnType<typeof roughRect>>;

const HOLDER_ROUGH: Record<TrayId, ReturnType<typeof roughRect>> = Object.fromEntries(
  TRAYS.map((t) => [
    t.id,
    roughRect(2, 2, 96, 36, {
      seed: `gm1-12-holder-${t.id}`,
      stroke: "#6b5326",
      strokeWidth: 1.4,
      roughness: 1.25,
    }),
  ])
) as Record<TrayId, ReturnType<typeof roughRect>>;

const PLATE_ART = roughRect(3, 3, 594, 144, {
  seed: "gm1-12-plate",
  stroke: "#6b5326",
  strokeWidth: 1.8,
  roughness: 1.4,
});

const WHEEL_ART = [0, 1, 2].map((i) =>
  roughRect(2, 2, 54, 62, {
    seed: `gm1-12-wheel-${i}`,
    stroke: "#6b5326",
    strokeWidth: 1.5,
    roughness: 1.25,
  })
);

function shapeSentence(b: number, t: number): string {
  return `Batch ${b}, tokens ${t}. ${TRAYS.map((tr) => `${tr.name} ${tr.shape(b, t)}`).join("; ")}.`;
}

export default function Ch1_2Shapes() {
  const [batch, setBatch] = useState(2);
  const [tokens, setTokens] = useState(5);
  const [announce, setAnnounce] = useState("Batch 2, tokens 5. Six tray shapes stamped.");
  const [statusTick, setStatusTick] = useState(0);
  const [flipped, setFlipped] = useState<Set<TrayId>>(() => new Set());

  const [wheels, setWheels] = useState<[number, number, number]>([0, 0, 0]);
  const [spin, setSpin] = useState<[number, number, number]>([0, 0, 0]);
  const [moved, setMoved] = useState(false);
  const [solved, setSolved] = useState(false);
  const [checkLine, setCheckLine] = useState("");
  const [checkTick, setCheckTick] = useState(0);

  const value = wheelValue(wheels);
  const value3 = String(value).padStart(3, "0");
  const hint = solved ? REVEAL_12 : moved ? nudgeFor(value) : "";

  const say = (text: string) => {
    setAnnounce(text);
    setStatusTick((t) => t + 1);
  };

  const sayCheck = (text: string) => {
    setCheckLine(text);
    setCheckTick((t) => t + 1);
  };

  const stepBatch = (d: 1 | -1) => {
    const next = Math.min(4, Math.max(1, batch + d));
    if (next === batch) return;
    setBatch(next);
    say(shapeSentence(next, tokens));
  };

  const stepTokens = (d: 1 | -1) => {
    const next = Math.min(8, Math.max(1, tokens + d));
    if (next === tokens) return;
    setTokens(next);
    say(shapeSentence(batch, next));
  };

  const toggleTray = (t: TrayDef) => {
    const next = new Set(flipped);
    const was = next.has(t.id);
    if (was) next.delete(t.id);
    else next.add(t.id);
    setFlipped(next);
    const shape = t.shape(batch, tokens);
    say(was ? `${t.name} ${shape}. ${t.job}.` : `${t.name} ${shape}. ${t.recipe}.`);
  };

  const pressWheel = (wi: number, dir: 1 | -1) => {
    const next: [number, number, number] = [wheels[0], wheels[1], wheels[2]];
    next[wi] = (next[wi] + dir + 10) % 10;
    const v = wheelValue(next);
    const v3 = String(v).padStart(3, "0");
    setWheels(next);
    setMoved(true);
    setSpin((prev) => {
      const spun: [number, number, number] = [prev[0], prev[1], prev[2]];
      spun[wi] += 1;
      return spun;
    });
    if (v === 256 && !solved) {
      setSolved(true);
      sayCheck(`Counter 256: ${REVEAL_12}`);
    } else if (solved || v === 256) {
      sayCheck(`Counter ${v3}. ${REVEAL_12}`);
    } else {
      sayCheck(`Counter ${v3}: ${nudgeFor(v)}`);
    }
  };

  return (
    <div className="gm1-ch gm1-12">
      <p className="gm1-handline">Turn B and T. Tap a tray.</p>

      <div className="gm1-12-kiln">
        <svg className="gm1-12-kilnart" viewBox="0 0 600 520" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <RoughG paths={KILN_ART} />
          <RoughG paths={BRICK_LINES} />
        </svg>

        <div className="gm1-12-lintel">
          <div className="gm1-12-stepper">
            <span className="gm1-12-steplabel">B</span>
            <button
              type="button"
              className="gm1-12-stepbtn"
              aria-label="Decrease batch B"
              disabled={batch <= 1}
              onClick={() => stepBatch(-1)}
            >
              −
            </button>
            <span className="gm1-12-stepval">{batch}</span>
            <button
              type="button"
              className="gm1-12-stepbtn"
              aria-label="Increase batch B"
              disabled={batch >= 4}
              onClick={() => stepBatch(1)}
            >
              +
            </button>
          </div>
          <div className="gm1-12-stepper">
            <span className="gm1-12-steplabel">T</span>
            <button
              type="button"
              className="gm1-12-stepbtn"
              aria-label="Decrease tokens T"
              disabled={tokens <= 1}
              onClick={() => stepTokens(-1)}
            >
              −
            </button>
            <span className="gm1-12-stepval">{tokens}</span>
            <button
              type="button"
              className="gm1-12-stepbtn"
              aria-label="Increase tokens T"
              disabled={tokens >= 8}
              onClick={() => stepTokens(1)}
            >
              +
            </button>
          </div>
          <span className="gm1-12-readout">{`B = ${batch} · T = ${tokens}`}</span>
          <span className="gm1-12-rangenote">B 1–4 · T 1–8</span>
        </div>

        <div className="gm1-12-mouth">
          <MarginNote tone="pencil" className="gm1-12-flipnote">
            tap a tray to flip brass label
          </MarginNote>
          <div className="gm1-12-trays">
            <span className="gm1-12-railline gm1-12-railline-a" aria-hidden="true">
              <svg viewBox="0 0 600 8" preserveAspectRatio="none" focusable="false">
                <RoughG paths={RAIL_A} />
              </svg>
            </span>
            <span className="gm1-12-railline gm1-12-railline-b" aria-hidden="true">
              <svg viewBox="0 0 600 8" preserveAspectRatio="none" focusable="false">
                <RoughG paths={RAIL_B} />
              </svg>
            </span>
            <span className="gm1-12-railline gm1-12-railline-c" aria-hidden="true">
              <svg viewBox="0 0 600 8" preserveAspectRatio="none" focusable="false">
                <RoughG paths={RAIL_C} />
              </svg>
            </span>
            {TRAYS.map((t) => {
              const isFlipped = flipped.has(t.id);
              const shape = t.shape(batch, tokens);
              return (
                <button
                  key={t.id}
                  type="button"
                  className={`gm1-12-tray${isFlipped ? " is-flipped" : ""}`}
                  aria-pressed={isFlipped}
                  onClick={() => toggleTray(t)}
                >
                  <svg className="gm1-12-trayrough" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <RoughG paths={TRAY_ROUGH[t.id]} />
                  </svg>
                  <span className="gm1-12-glass">
                    {t.tag && <span className="gm1-12-lookuptag">{t.tag}</span>}
                    <span className="gm1-12-tname">{t.name}</span>
                    <span key={`${batch}-${tokens}-${t.id}`} className="gm1-12-tshape">
                      {shape}
                    </span>
                    <span className="gm1-12-axes" aria-hidden="true">
                      <span className="gm1-12-axb">B</span>
                      {t.id === "q" || t.id === "kv" ? <span className="gm1-12-axgap" /> : null}
                      <span className="gm1-12-axt">T</span>
                    </span>
                    <svg className="gm1-12-fliptab" viewBox="0 0 22 14" aria-hidden="true" focusable="false">
                      <path d="M2 5 H19 M15 1 L19 5 L15 9 M20 10 H3 M7 6 L3 10 L7 14" fill="none" stroke="#7c6133" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </span>
                  <span className="gm1-12-holder">
                    <svg className="gm1-12-holderrough" viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                      <RoughG paths={HOLDER_ROUGH[t.id]} />
                    </svg>
                    <span className="gm1-12-hinge" aria-hidden="true" />
                    {isFlipped && <Tick className="gm1-12-holdertick" />}
                    <span key={isFlipped ? "back" : "front"} className="gm1-12-face">
                      {isFlipped ? t.recipe : t.job}
                    </span>
                    <svg className="gm1-12-fliparrow" viewBox="0 0 22 14" aria-hidden="true" focusable="false">
                      <path d="M2 5 H19 M15 1 L19 5 L15 9 M20 10 H3 M7 6 L3 10 L7 14" fill="none" stroke="#7c6133" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </span>
                </button>
              );
            })}
          </div>
          <p className="gm1-12-axisnote">
            <svg viewBox="0 0 44 16" aria-hidden="true" focusable="false">
              <path d="M2 9 C 12 4, 28 6, 41 10 M 35 4 L 42 10 L 34 14" fill="none" stroke="#6E675E" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            T moves right in q and k, v
          </p>
        </div>

        <div className="gm1-12-counter">
          <p className="gm1-12-prompt">
            <Rich text="Set the counter to the width of Tiny Gemma's tied logits for one token slot." />
          </p>
          <div className="gm1-12-faceplate">
            <svg className="gm1-12-plateart" viewBox="0 0 600 150" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              <RoughG paths={PLATE_ART} />
            </svg>
            <div className="gm1-12-wheels">
              <span className="gm1-12-platelabel">tied logits width per slot</span>
              <div className="gm1-12-wheelsrow">
                {WHEEL_LABELS.map((label, wi) => (
                  <div key={label} className={`gm1-12-wheel gm1-12-wheel-${wi}`}>
                    <button
                      type="button"
                      className="gm1-12-wheelbtn"
                      aria-label={`${label} wheel up`}
                      onClick={() => pressWheel(wi, 1)}
                    >
                      <svg viewBox="0 0 16 10" aria-hidden="true" focusable="false">
                        <path d="M2 8 L8 2 L14 8" fill="none" stroke="#23201C" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>
                    <span className="gm1-12-digitwindow">
                      <svg className="gm1-12-wheelrough" viewBox="0 0 58 66" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                        <RoughG paths={WHEEL_ART[wi]} />
                      </svg>
                      <span key={`${wi}-${spin[wi]}`} className="gm1-12-digit">
                        {wheels[wi]}
                      </span>
                    </span>
                    <button
                      type="button"
                      className="gm1-12-wheelbtn"
                      aria-label={`${label} wheel down`}
                      onClick={() => pressWheel(wi, -1)}
                    >
                      <svg viewBox="0 0 16 10" aria-hidden="true" focusable="false">
                        <path d="M2 2 L8 8 L14 2" fill="none" stroke="#23201C" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>
                  </div>
                ))}
                <span className="gm1-12-turnnote" aria-hidden="true">turn the wheels; 0–9</span>
              </div>
              {solved && <Tick className="gm1-12-tick" />}
            </div>
            <div className="gm1-12-hintplate" aria-hidden="true">
              <span key={`${value3}-${solved}-${moved}`} className="gm1-12-hinttext">
                {hint ? <Rich text={hint} /> : ""}
              </span>
            </div>
          </div>
        </div>
      </div>

      <p className="gm1-sr gm1-12-status" role="status" aria-live="polite">
        <span key={statusTick}>{announce}</span>
      </p>
      <p className="gm1-sr gm1-12-check" role="status" aria-live="polite">
        <span key={checkTick}>{checkLine ? <Rich text={checkLine} /> : ""}</span>
      </p>

      <div className="gm1-prose">
        <p className="gm1-para">
          Front axes keep the batch and seat counts; the last axes belong to the model. Change B or T
          and every tray restamps at once.
        </p>
        <p className="gm1-para">
          Tap a tray to flip its brass label from plain job to axis recipe. <Py>q</Py> carries 4 query
          heads, while <Py>k, v</Py> share 2 KV heads, so their shapes differ.
        </p>
      </div>

      <div className="gm1-code-wrap">
        <CodeBlock
          label="shapes.py"
          code={PY_SHAPES}
          output={OUT_SHAPES}
          highlightLines={[7, 8]}
        />
        <ul className="gm1-code-notes">
          <li>
            <span className="gm1-code-ref">line 7</span>
            <Py>{"q = (x @ rng.normal(size=(C, H * D))).reshape(B, T, H, D).transpose(0, 2, 1, 3)"}</Py>
            <span className="gm1-note-body">
              {" — (2, 5, 64) becomes (2, 4, 5, 16): B stays first, a new head axis H = 4 lands before T, and the last axis splits into D = 16."}
            </span>
          </li>
          <li>
            <span className="gm1-code-ref">line 8</span>
            <Py>{"k = (x @ rng.normal(size=(C, KV * D))).reshape(B, T, KV, D).transpose(0, 2, 1, 3)"}</Py>
            <span className="gm1-note-body">
              {" — "}
              <Py>k</Py>
              {" and "}
              <Py>v</Py>
              {" keep "}
              <Py>KV = 2</Py>
              {" ("}
              <Py>(2, 2, 5, 16)</Py>
              {"), while "}
              <Py>gate</Py>
              {" is "}
              <Py>(2, 5, 256)</Py>
              {" and the tied "}
              <Py>logits</Py>
              {" ends at "}
              <Py>(2, 5, 256)</Py>
              {"."}
            </span>
          </li>
        </ul>
      </div>

      <p className="gm1-bridge">Shapes sit on the shelves. Next: every part that fills them, hung on a pegboard.</p>
    </div>
  );
}
