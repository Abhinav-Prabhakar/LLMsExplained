import { useState, type ReactNode } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { roughEllipse, roughLine, roughRect, type PathSpec } from "../../../lib/rough";
import { fmt } from "../../data";
import {
  DISTILL_STRIP,
  MintTick,
  PRESETS,
  RoughPaths,
  buildScaleView,
  customSummary,
  presetByName,
  presetSummary,
  sameCfg,
  type Cfg,
  type PresetName,
} from "./parts";
import "./lesson.css";

const SCALE_PY = `def count(V, C, L, H, KV, D, F):
    attn = C * H * D + 2 * C * KV * D + H * D * C
    mlp = 3 * C * F
    layer = attn + mlp + 4 * C
    total = V * C + C + L * layer
    return attn, mlp, layer, total, total * 2

cfgs = {"2B": (256000, 2304, 26, 8, 4, 256, 9216),
        "9B": (256000, 3584, 42, 16, 8, 256, 14336),
        "27B": (256000, 4608, 46, 32, 16, 128, 36864)}
for name, cfg in cfgs.items():
    attn, mlp, layer, total, bf16 = count(*cfg)
    print(name, total, bf16, f"{bf16 / 2**30:.2f} GiB")
    print("   attn", attn, "layer", layer, "q-width/hidden", cfg[3] * cfg[5], cfg[1])`;

const SCALE_OUT = `2B 2614341888 5228683776 4.87 GiB
   attn 14155776 layer 77865984 q-width/hidden 2048 2304
9B 9241705984 18483411968 17.21 GiB
   attn 44040192 layer 198195200 q-width/hidden 4096 3584
27B 27227128320 54454256640 50.71 GiB
   attn 56623104 layer 566249472 q-width/hidden 4096 4608`;

const CHECK_PROMPT = "Tap the plaque of the model distilled from 27B that saw 8T tokens.";

const NUDGES: Record<Exclude<PresetName, "9B">, string> = {
  Tiny: "Tiny Gemma is our own lab build, trained on the glassworks verse on a laptop; it has no 27B teacher.",
  "2B": "2B is distilled from 27B too, but it saw 2T tokens, not 8T.",
  "27B": "27B is the teacher itself — 13T tokens, not distilled from a larger Gemma 2.",
};

const REVEAL =
  "9B: distilled from 27B and trained on 8T tokens. 2B shares the teacher but saw 2T; 27B is the teacher at 13T.";

type SliderKey = keyof Cfg;

interface SliderDef {
  key: SliderKey;
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
}

/** DOM order: Layers, Width, Query heads, KV heads, Head dim, GeGLU hidden, Vocab. */
const SLIDERS: readonly SliderDef[] = [
  { key: "L", id: "gm6-12-layers", label: "Layers", min: 1, max: 60, step: 1 },
  { key: "C", id: "gm6-12-width", label: "Width", min: 64, max: 6144, step: 64 },
  { key: "H", id: "gm6-12-heads", label: "Query heads", min: 1, max: 48, step: 1 },
  { key: "KV", id: "gm6-12-kv", label: "KV heads", min: 1, max: 24, step: 1 },
  { key: "D", id: "gm6-12-headdim", label: "Head dim", min: 16, max: 512, step: 16 },
  { key: "F", id: "gm6-12-hidden", label: "GeGLU hidden", min: 256, max: 49152, step: 256 },
  { key: "V", id: "gm6-12-vocab", label: "Vocab", min: 256, max: 256000, step: 256 },
];

const BENCH_LINE = roughLine(2, 7, 598, 8, {
  seed: "gm6-12-bench",
  stroke: "#8a6d43",
  strokeWidth: 2,
  roughness: 1.5,
});

const BOARD_FRAME = [
  ...roughRect(4, 4, 252, 272, {
    seed: "gm6-12-board",
    stroke: "#d7cfba",
    strokeWidth: 1.6,
    roughness: 1.7,
  }),
];

const PLAQUE_ART: Record<PresetName, PathSpec[]> = {
  Tiny: [
    ...roughRect(3, 3, 118, 74, {
      seed: "gm6-12-plaque-Tiny",
      stroke: "#3d6b7a",
      strokeWidth: 1.7,
      roughness: 1.5,
    }),
    ...roughLine(14, 14, 104, 13, {
      seed: "gm6-12-plaque-Tiny:glaze-a",
      stroke: "#a9cfd6",
      strokeWidth: 1.4,
      roughness: 1.5,
    }),
  ],
  "2B": [
    ...roughRect(3, 3, 118, 74, {
      seed: "gm6-12-plaque-2B",
      stroke: "#7c5a2b",
      strokeWidth: 1.7,
      roughness: 1.5,
    }),
    ...roughLine(14, 14, 104, 13, {
      seed: "gm6-12-plaque-2B:glaze-a",
      stroke: "#d9b663",
      strokeWidth: 1.4,
      roughness: 1.5,
    }),
  ],
  "9B": [
    ...roughRect(3, 3, 118, 74, {
      seed: "gm6-12-plaque-9B",
      stroke: "#2f5d8c",
      strokeWidth: 1.7,
      roughness: 1.5,
    }),
    ...roughLine(14, 14, 104, 13, {
      seed: "gm6-12-plaque-9B:glaze-a",
      stroke: "#9bb7d2",
      strokeWidth: 1.4,
      roughness: 1.5,
    }),
  ],
  "27B": [
    ...roughRect(3, 3, 118, 74, {
      seed: "gm6-12-plaque-27B",
      stroke: "#3f7a55",
      strokeWidth: 1.7,
      roughness: 1.5,
    }),
    ...roughLine(14, 14, 104, 13, {
      seed: "gm6-12-plaque-27B:glaze-a",
      stroke: "#a4cfb0",
      strokeWidth: 1.4,
      roughness: 1.5,
    }),
  ],
};

const PIN_ART = (n: number): PathSpec[] =>
  roughEllipse(6, 6, 9, 9, {
    seed: `gm6-12-pin-${n}`,
    stroke: "#7c6133",
    strokeWidth: 1.6,
    roughness: 1.1,
  });

const STRIP_LINE = roughLine(4, 9, 420, 8, {
  seed: "gm6-12-strip",
  stroke: "#8a7d69",
  strokeWidth: 1.4,
  roughness: 1.5,
});

/** Inline mono spans for the two recipe names in the body copy. */
function Mono({ children }: { children: ReactNode }) {
  return <Py>{children}</Py>;
}

export default function Ch6_2Scale() {
  const [cfg, setCfg] = useState<Cfg>({ ...presetByName("2B").cfg });
  const [baseName, setBaseName] = useState<PresetName>("2B");
  const [sceneLive, setSceneLive] = useState(() => presetSummary(presetByName("2B")));

  const [solved, setSolved] = useState(false);
  const [nudge, setNudge] = useState<string | null>(null);
  const [missName, setMissName] = useState<PresetName | null>(null);
  const [missSeq, setMissSeq] = useState(0);
  const [tapSeq, setTapSeq] = useState(0);
  const [checkLive, setCheckLive] = useState("");

  const matched = PRESETS.find((p) => sameCfg(p.cfg, cfg)) ?? null;
  const base = matched ?? presetByName(baseName);
  const tinyRecipe = matched?.name === "Tiny";
  const view = buildScaleView(cfg, base, tinyRecipe);

  const updateCfg = (patch: Partial<Cfg>) => {
    const next: Cfg = { ...cfg, ...patch };
    if (next.H < next.KV) next.KV = Math.max(1, next.H);
    setCfg(next);
    const nextMatched = PRESETS.find((p) => sameCfg(p.cfg, next)) ?? null;
    const nextBase = nextMatched ?? presetByName(baseName);
    const nextView = buildScaleView(next, nextBase, nextMatched?.name === "Tiny");
    setSceneLive(customSummary(nextView, nextMatched?.name ?? null));
  };

  const loadPreset = (name: PresetName) => {
    const p = presetByName(name);
    setCfg({ ...p.cfg });
    setBaseName(name);
    setSceneLive(presetSummary(p));
  };

  const tapPlaque = (name: PresetName) => {
    setTapSeq((s) => s + 1);
    if (name === "9B") {
      setSolved(true);
      setNudge(null);
      setMissName(null);
      setCheckLive(REVEAL);
      return;
    }
    if (solved) {
      setCheckLive(REVEAL);
      return;
    }
    setNudge(NUDGES[name]);
    setMissName(name);
    setMissSeq((s) => s + 1);
    setCheckLive(NUDGES[name]);
  };

  return (
    <div className="gm6-ch gm6-12">
      <p className="gm6-12-handwrap">
        <span className="gm6-12-hand">Slide the recipe; read the chalk.</span>
        <svg
          className="gm6-12-handline"
          viewBox="0 0 220 8"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <RoughPaths
            paths={roughLine(2, 4, 218, 5, {
              seed: "gm6-12-hand",
              stroke: "#c8462f",
              strokeWidth: 2,
              roughness: 1.3,
            })}
          />
        </svg>
      </p>

      <div className="gm6-12-bench">
        {/* ---------- Preset keys (DOM before sliders, per keyboard order) ---------- */}
        <div className="gm6-12-keys">
          <span className="gm6-12-keyslabel">Load recipe</span>
          <div className="gm6-12-keyrow" role="group" aria-label="Load recipe">
            {PRESETS.map((p) => (
              <button
                key={p.name}
                type="button"
                className="gm6-12-key"
                aria-pressed={matched?.name === p.name}
                aria-label={`Load ${p.name} recipe`}
                onClick={() => loadPreset(p.name)}
              >
                {p.name}
              </button>
            ))}
          </div>
          {!matched && <span className="gm6-12-custom">custom recipe</span>}
          <span className="gm6-12-keynote">tap a key to load</span>
        </div>

        {/* ---------- Seven brass sliders ---------- */}
        <div className="gm6-12-sliders">
          {SLIDERS.map((s) => {
            const value = cfg[s.key];
            return (
              <div
                key={s.key}
                className={`gm6-12-slider gm6-12-slider-${s.key.toLowerCase()}`}
              >
                <Slider
                  id={s.id}
                  label={s.label}
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={value}
                  onChange={(v) => updateCfg({ [s.key]: v } as Partial<Cfg>)}
                  minLabel={fmt(s.min)}
                  maxLabel={fmt(s.max)}
                  valueText={fmt(value)}
                />
              </div>
            );
          })}
        </div>

        {/* ---------- Back ledge: four glazed plaques (check options) ---------- */}
        <div className="gm6-12-ledge">
          <div className="gm6-12-plaques">
            {PRESETS.map((p) => {
              const isSolvedPlaque = solved && p.name === "9B";
              const isMiss = !solved && nudge !== null && missName === p.name;
              return (
                <button
                  key={p.name}
                  type="button"
                  className={`gm6-12-plaque gm6-12-plaque-${p.name}`}
                  onClick={() => tapPlaque(p.name)}
                >
                  <svg
                    className="gm6-12-plaqueglaze"
                    viewBox="0 0 124 80"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    <RoughPaths paths={PLAQUE_ART[p.name]} />
                  </svg>
                  <span
                    key={isMiss ? `m${missSeq}` : "calm"}
                    className={`gm6-12-plaquein${isMiss ? " is-miss" : ""}`}
                  >
                    <span className="gm6-12-plaquename">{p.name}</span>
                    <span className="gm6-12-plaquesub">
                      {p.cfg.L} layers · {fmt(p.cfg.C)} wide
                    </span>
                    {isSolvedPlaque && <MintTick className="gm6-12-plaquetick" />}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* ---------- Chalk spec board (the chapter's one container panel) ---------- */}
        <div className="gm6-12-boardwrap">
          <div className="gm6-12-board">
            <svg
              className="gm6-12-boardframe"
              viewBox="0 0 260 280"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths paths={BOARD_FRAME} />
            </svg>
            <div
              key={`${cfg.V}-${cfg.C}-${cfg.L}-${cfg.H}-${cfg.KV}-${cfg.D}-${cfg.F}-${base.name}`}
              className="gm6-12-boardinner"
            >
              <p className="gm6-12-chalkline gm6-12-chalk-params">{view.paramsLine}</p>
              <p className="gm6-12-chalkline gm6-12-chalk-weights">{view.weightsLine}</p>
              <p className="gm6-12-chalkline gm6-12-chalk-layer">{view.layerLine}</p>
              <p className="gm6-12-chalkline gm6-12-chalk-geglu">
                {view.hiddenLine}
                <span className="gm6-12-arrow gm6-12-arrow-geglu" aria-hidden="true" />
              </p>
              <div className="gm6-12-chalkgroup">
                <p className={`gm6-12-chalkline gm6-12-qline${view.differs ? " is-diff" : ""}`}>
                  {view.qLine}
                </p>
                <span
                  className={`gm6-12-tag ${
                    view.differs ? "gm6-12-tag-red" : "gm6-12-tag-pencil"
                  }`}
                >
                  {view.qTag}
                </span>
                {view.qNote && (
                  <span className="gm6-12-pencilnote gm6-12-qnote">
                    <span className="gm6-12-arrow gm6-12-arrow-q" aria-hidden="true" />
                    {view.qNote}
                  </span>
                )}
              </div>
              <div className="gm6-12-chalkgroup">
                <p className="gm6-12-chalkline gm6-12-chalk-scalar">{view.scalarLine}</p>
                {view.scalarNote && (
                  <span className="gm6-12-pencilnote gm6-12-scalarnote">
                    {view.scalarNote}
                    <span className="gm6-12-arrow gm6-12-arrow-scalar" aria-hidden="true" />
                  </span>
                )}
              </div>
              <p className="gm6-12-chalkline gm6-12-chalk-kv">{view.kvLine}</p>
            </div>
          </div>
        </div>

        {/* ---------- Pinned distillation / tokens strip ---------- */}
        <div className="gm6-12-strip">
          <svg
            className="gm6-12-pin gm6-12-pin-a"
            viewBox="0 0 12 12"
            aria-hidden="true"
            focusable="false"
          >
            <RoughPaths paths={PIN_ART(1)} />
          </svg>
          <svg
            className="gm6-12-pin gm6-12-pin-b"
            viewBox="0 0 12 12"
            aria-hidden="true"
            focusable="false"
          >
            <RoughPaths paths={PIN_ART(2)} />
          </svg>
          <svg
            className="gm6-12-stripline"
            viewBox="0 0 424 10"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <RoughPaths paths={STRIP_LINE} />
          </svg>
          <div className="gm6-12-stripentries">
            {DISTILL_STRIP.map((entry) => {
              const on = matched?.name === entry.name;
              return (
                <span
                  key={entry.name}
                  className={`gm6-12-stripentry${on ? " is-on" : ""}`}
                >
                  <span className="gm6-12-striphl" aria-hidden="true" />
                  <span className="gm6-12-striptext">{entry.text}</span>
                  {on && <span className="gm6-12-here">you are here</span>}
                  {!on && <span className="gm6-12-stripslash" aria-hidden="true" />}
                </span>
              );
            })}
          </div>
          <p className="gm6-12-tinynote">
            <span className={`gm6-12-tinyentry${matched?.name === "Tiny" ? " is-on" : ""}`}>
              <span className="gm6-12-striphl" aria-hidden="true" />
              <span>Tiny · our lab build · glassworks verse</span>
              {matched?.name === "Tiny" && <span className="gm6-12-here">you are here</span>}
            </span>
          </p>
        </div>

        <svg
          className="gm6-12-benchedge"
          viewBox="0 0 600 14"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <RoughPaths paths={BENCH_LINE} />
        </svg>
      </div>

      {/* ---------- Check prompt strip ---------- */}
      <section className="gm6-12-check" aria-label="Check yourself">
        <p className="gm6-12-checkprompt">{CHECK_PROMPT}</p>
        <div className="gm6-12-checkstatus">
          {!solved && nudge && <p className="gm6-12-nudge">{nudge}</p>}
          {solved && (
            <p className="gm6-12-reveal">
              <MintTick className="gm6-12-revealtick" />
              <span>{REVEAL}</span>
            </p>
          )}
        </div>
        <p className="gm6-sr" role="status" aria-live="polite">
          <span key={tapSeq}>{checkLive}</span>
        </p>
      </section>

      <p className="gm6-sr" role="status" aria-live="polite">
        {sceneLive}
      </p>

      <div className="gm6-prose">
        <p>
          Every Gemma 2 model is the same recipe: a tied catalog, no biases, four sandwich norms per
          layer, GeGLU feed-forward, and a query scale set by <Mono>query_pre_attn_scalar</Mono>.
        </p>
        <p>
          The three real sizes all have non-square attention: q-width differs from hidden width. 27B
          sets <Mono>query_pre_attn_scalar</Mono> to 144, not <Mono>head_dim</Mono> 128. GeGLU runs 4×
          wide in 2B and 9B, 8× in 27B; 2B and 9B are distilled from 27B.
        </p>
      </div>

      <div className="gm6-code">
        <CodeBlock
          label="scale.py"
          code={SCALE_PY}
          output={SCALE_OUT}
          highlightLines={[2, 5, 6]}
        />
        <ul className="gm6-code-notes">
          <li>
            <span className="gm6-code-ref">line 2</span>
            <Py>attn = C * H * D + 2 * C * KV * D + H * D * C</Py>
            <span>
              {" "}
              — q and o are (C, H·D) and (H·D, C); k and v are (C, KV·D). When H·D ≠ C, q and o are
              non-square — true for 2B, 9B and 27B
            </span>
          </li>
          <li>
            <span className="gm6-code-ref">lines 5–6</span>
            <Py>total = V * C + C + L * layer</Py>
            <span>
              {" "}
              and <Py>total * 2</Py> — one tied catalog, final norm, L layers; bf16 is two bytes per
              parameter; the printed totals are 2,614,341,888 / 9,241,705,984 / 27,227,128,320
            </span>
          </li>
        </ul>
      </div>

      <p className="gm6-bridge">Next: fold the whole glassworks onto one page.</p>
    </div>
  );
}
