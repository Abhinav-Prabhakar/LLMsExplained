import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine, roughRect, type PathSpec } from "../../../lib/rough";
import { fmt } from "../../data";
import {
  Live,
  PRESETS,
  PRESET_DEFAULT,
  RATIO_72_7,
  Tick,
  biasAddText,
  count,
  customAnnounce,
  groupText,
  kvChalkLine,
  presetAnnounce,
  presetMatch,
  presetState,
  useSay,
  weightsChalk,
  type DialState,
} from "./parts";
import "./lesson.css";

const PY_SCALE = `small, big = 7_615_616_512, 72_706_203_648
bs = small * 2; bb = big * 2                       # bf16: 2 bytes per parameter
print(f"7B:  {bs:,} B = {bs / 1e9:.2f} GB = {bs / 1024**3:.2f} GiB")
print(f"72B: {bb:,} B = {bb / 1e9:.2f} GB = {bb / 1024**3:.2f} GiB")
print("ratio:", round(big / small, 2), "| bf16 bytes match:", bb == 145_412_407_296)`;

const OUT_SCALE = `7B:  15,231,233,024 B = 15.23 GB = 14.19 GiB
72B: 145,412,407,296 B = 145.41 GB = 135.43 GiB
ratio: 9.55 | bf16 bytes match: True`;

const CHECK_PROMPT = "Tap the model lantern whose bf16 weights are 145,412,407,296 B.";
const REVEAL =
  "72B: 72,706,203,648 params × 2 bytes = 145,412,407,296 B bf16 — the exact total_size in the Hugging Face model index. That is 145.41 GB / 135.43 GiB.";
const NUDGE_7B =
  "7B is 7,615,616,512 params → 15,231,233,024 B bf16. You need a model about 9.55× larger.";
const NUDGE_32B = "32B is 32,763,876,352 params → 65,527,752,704 B bf16. Tap the largest lantern.";
const PRICES = ["7B", "32B", "72B"] as const;
type Price = (typeof PRICES)[number];

function clamp(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

function pathEls(paths: PathSpec[]) {
  return paths.map((p, i) => (
    <path key={i} d={p.d} fill={p.fill} stroke={p.stroke} strokeWidth={p.strokeWidth} strokeLinecap="round" strokeLinejoin="round" />
  ));
}

function ScaleSvg({ i, frac }: { i: number; frac: number }) {
  const rod = roughLine(30, 10, 30, 48, { seed: `qw6-12-rod-${i}`, stroke: "#8a6a2a", strokeWidth: 2.4, roughness: 1.1 });
  const pan = roughLine(10, 52, 50, 52, { seed: `qw6-12-pan-${i}`, stroke: "#8a6a2a", strokeWidth: 3.2, roughness: 1.2 });
  const poiseY = 18 + (1 - clamp(frac, 0, 1)) * 22;
  const poise = roughRect(23, poiseY, 14, 6, {
    seed: `qw6-12-poise-${i}`,
    stroke: "#6b5326",
    strokeWidth: 1.1,
    roughness: 0.9,
    fill: "#c9a24b",
  });
  const ring = roughEllipse(30, 7, 12, 10, {
    seed: `qw6-12-ring-${i}`,
    stroke: "#8a6a2a",
    strokeWidth: 1.8,
    roughness: 1.1,
  });
  return (
    <svg className="qw6-12-scale-svg" viewBox="0 0 60 58" aria-hidden="true" focusable="false">
      {pathEls(ring)}
      {pathEls(rod)}
      {pathEls(poise)}
      {[16, 22, 28, 34, 40, 46].map((y) => (
        <line key={y} x1="26" y1={y} x2={y % 12 === 4 ? 35 : 34} y2={y} stroke="#6e675e" strokeWidth="0.8" />
      ))}
      {pathEls(pan)}
      <path d="M12 52 q 18 18 36 0" fill="none" stroke="#8a6a2a" strokeWidth="1.6" />
      <path d="M39 50 l4 3 l-3 4" fill="none" stroke="#c8462f" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function PresetLantern({ name, active, onLoad }: { name: string; active: boolean; onLoad: () => void }) {
  return (
    <button
      type="button"
      className={`qw6-12-preset${active ? " is-active" : ""}`}
      aria-pressed={active}
      aria-label={`Load ${name} model`}
      onClick={onLoad}
    >
      <span className="qw6-12-preset-string" aria-hidden="true" />
      <span className="qw6-12-preset-body">
        <span className="qw6-12-preset-ribs" aria-hidden="true" />
        <span className="qw6-12-preset-name">{name}</span>
        <span className="qw6-12-preset-dot" aria-hidden="true" />
      </span>
    </button>
  );
}

function PriceLantern({
  name,
  ticked,
  onTap,
}: {
  name: Price;
  ticked: boolean;
  onTap: () => void;
}) {
  return (
    <button type="button" className={`qw6-12-price${ticked ? " is-ticked" : ""}`} onClick={onTap}>
      <span className="qw6-12-twig" aria-hidden="true" />
      <span className="qw6-12-price-lant">
        <svg className="qw6-12-price-svg" viewBox="0 0 40 52" aria-hidden="true" focusable="false">
          <path d="M12 12 Q20 7 28 12 L30 34 Q20 40 10 34 Z" fill="#f7d77e" stroke="#23201c" strokeWidth="1.4" strokeLinejoin="round" />
          <path d="M16 10 V37 M20 9 V38 M24 10 V37" fill="none" stroke="#b0883a" strokeWidth="0.9" />
          <rect x="13" y="8" width="14" height="4" rx="1.2" fill="#3a2e22" />
          <rect x="14" y="36" width="12" height="3.6" rx="1.2" fill="#3a2e22" />
          <path d="M18 40 q3 6 0 10 M22 40 q3 6 0 10" fill="none" stroke="#c8462f" strokeWidth="1.2" strokeLinecap="round" />
        </svg>
        <span className="qw6-12-price-name">{name}</span>
        {ticked && <Tick className="qw6-12-price-tick" />}
      </span>
    </button>
  );
}

export default function Ch6_2Scale() {
  const [state, setState] = useState<DialState>(PRESET_DEFAULT);
  const [msg, say] = useSay(presetAnnounce("7B"));
  const [solved, setSolved] = useState(false);
  const [nudge, setNudge] = useState<string | null>(null);
  const [missKey, setMissKey] = useState(0);

  const matched = presetMatch(state);
  const c = count(state);
  const is72 = matched === "72B";
  const epsLine = matched === "14B" || matched === "32B" || matched === "72B";

  const apply = (patch: Partial<DialState>) => {
    const next = { ...state, ...patch };
    if (patch.heads !== undefined) next.kvHeads = clamp(next.kvHeads, 1, next.heads);
    if (patch.kvHeads !== undefined) next.kvHeads = clamp(next.kvHeads, 1, next.heads);
    setState(next);
    say(customAnnounce(next));
  };

  const loadPreset = (name: string) => {
    setState(presetState(name));
    setNudge(null);
    say(presetAnnounce(name));
  };

  const tapPrice = (name: Price) => {
    if (solved) {
      say(REVEAL);
      return;
    }
    if (name === "72B") {
      setSolved(true);
      setNudge(null);
      say(REVEAL);
      return;
    }
    const n = name === "7B" ? NUDGE_7B : NUDGE_32B;
    setNudge(n);
    setMissKey((k) => k + 1);
    say(n);
  };

  const scales: { label: string; value: string; frac: number; tiedMini?: boolean }[] = [
    { label: "Layers", value: String(state.layers), frac: state.layers / 80 },
    { label: "d_model", value: fmt(state.dModel), frac: state.dModel / 8192 },
    { label: "Heads", value: String(state.heads), frac: state.heads / 64 },
    { label: "KV heads", value: String(state.kvHeads), frac: state.kvHeads / 64 },
    { label: "Head dim", value: String(state.headDim), frac: state.headDim / 256 },
    { label: "Hidden", value: fmt(state.hidden), frac: state.hidden / 32768 },
    { label: "Vocab", value: fmt(state.vocab), frac: state.vocab / 262144 },
    { label: "Tied head", value: state.tied ? "Tied" : "Untied", frac: 0.5, tiedMini: true },
    { label: "Q/K/V biases", value: state.biases ? "On" : "Off", frac: 0.5 },
  ];

  return (
    <div className="qw6-ch qw6-12">
      <p className="qw6-handline">Nine scales weigh one recipe.</p>

      {/* beam with eight preset lanterns */}
      <div className="qw6-12-beam">
        <div className="qw6-12-beamwood" aria-hidden="true" />
        <div className="qw6-12-presets">
          {PRESETS.map((p) => (
            <PresetLantern key={p.name} name={p.name} active={matched === p.name} onLoad={() => loadPreset(p.name)} />
          ))}
        </div>
        {!matched && (
          <MarginNote tone="pencil" className="qw6-12-custom">
            custom recipe
          </MarginNote>
        )}
      </div>

      {/* nine hanging scales */}
      <div className="qw6-12-scaleswrap">
        <div className="qw6-12-scales" aria-hidden="true">
          {scales.map((s, i) => (
            <div key={s.label} className="qw6-12-scale">
              <ScaleSvg i={i} frac={s.frac} />
              <div className="qw6-12-pan">
                <span className="qw6-12-sname">{s.label}</span>
                <span className="qw6-12-sval">{s.value}</span>
                <span className="qw6-12-chalktick" />
              </div>
              {s.tiedMini && (
                <div className="qw6-12-tiedmini">
                  <svg viewBox="0 0 68 20" className="qw6-12-tiedsvg" aria-hidden="true" focusable="false">
                    {state.tied ? (
                      <>
                        <rect x="4" y="4" width="22" height="12" rx="2" fill="#fbf3e0" stroke="#23201c" strokeWidth="1.1" />
                        <rect x="42" y="4" width="22" height="12" rx="2" fill="#fbf3e0" stroke="#23201c" strokeWidth="1.1" />
                        <path d="M26 10 H42" stroke="#2f5d8c" strokeWidth="1.3" strokeDasharray="2 2" />
                        <text x="15" y="13" textAnchor="middle" fontSize="5.6" fontFamily="ui-monospace, monospace" fill="#23201c">
                          emb
                        </text>
                        <text x="53" y="13" textAnchor="middle" fontSize="5.6" fontFamily="ui-monospace, monospace" fill="#23201c">
                          lm_head
                        </text>
                      </>
                    ) : (
                      <>
                        <rect x="3" y="4" width="22" height="12" rx="2" fill="#fbf3e0" stroke="#23201c" strokeWidth="1.1" />
                        <rect x="42" y="4" width="22" height="12" rx="2" fill="#fbf3e0" stroke="#23201c" strokeWidth="1.1" />
                        <path d="M29 10 H39" stroke="#6e675e" strokeWidth="1.1" strokeDasharray="1 3" />
                        <text x="14" y="13" textAnchor="middle" fontSize="5.6" fontFamily="ui-monospace, monospace" fill="#23201c">
                          emb
                        </text>
                        <text x="53" y="13" textAnchor="middle" fontSize="5.6" fontFamily="ui-monospace, monospace" fill="#23201c">
                          lm_head
                        </text>
                      </>
                    )}
                  </svg>
                  <span className="qw6-12-tiednote">0.5B–3B tied</span>
                </div>
              )}
            </div>
          ))}
        </div>
        <div className="qw6-12-group">
          <svg className="qw6-12-groupbracket" viewBox="0 0 120 10" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            <path d="M2 2 V7 H118 V2" fill="none" stroke="#c8462f" strokeWidth="1.4" />
          </svg>
          <span className="qw6-12-groupnote">group = heads ÷ KV heads · group {groupText(state)}</span>
        </div>
      </div>

      <div className="qw6-12-work">
        <div className="qw6-12-controls">
          <div className="qw6-12-sliders">
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-layers"
                label="Layers"
                min={1}
                max={80}
                step={1}
                value={state.layers}
                onChange={(v) => apply({ layers: v })}
                minLabel="1"
                maxLabel="80"
                valueText={String(state.layers)}
              />
            </div>
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-dmodel"
                label="d_model"
                min={64}
                max={8192}
                step={64}
                value={state.dModel}
                onChange={(v) => apply({ dModel: v })}
                minLabel="64"
                maxLabel="8,192"
                valueText={fmt(state.dModel)}
              />
            </div>
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-heads"
                label="Heads"
                min={1}
                max={64}
                step={1}
                value={state.heads}
                onChange={(v) => apply({ heads: v })}
                minLabel="1"
                maxLabel="64"
                valueText={String(state.heads)}
              />
            </div>
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-kv"
                label="KV heads"
                min={1}
                max={64}
                step={1}
                value={state.kvHeads}
                onChange={(v) => apply({ kvHeads: v })}
                minLabel="1"
                maxLabel="64"
                valueText={String(state.kvHeads)}
              />
            </div>
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-headdim"
                label="Head dim"
                min={16}
                max={256}
                step={16}
                value={state.headDim}
                onChange={(v) => apply({ headDim: v })}
                minLabel="16"
                maxLabel="256"
                valueText={String(state.headDim)}
              />
            </div>
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-hidden"
                label="Hidden"
                min={16}
                max={32768}
                step={16}
                value={state.hidden}
                onChange={(v) => apply({ hidden: v })}
                minLabel="16"
                maxLabel="32,768"
                valueText={fmt(state.hidden)}
              />
            </div>
            <div className="qw6-12-ctl">
              <Slider
                id="qw6-12-vocab"
                label="Vocab"
                min={256}
                max={262144}
                step={64}
                value={state.vocab}
                onChange={(v) => apply({ vocab: v })}
                minLabel="256"
                maxLabel="262,144"
                valueText={fmt(state.vocab)}
              />
            </div>
          </div>

          <div className="qw6-12-toggles">
            <div className="qw6-12-togg">
              <Toggle
                id="qw6-12-tied"
                label="Tied head"
                checked={state.tied}
                onChange={(v) => apply({ tied: v })}
                offText="Untied"
                onText="Tied"
              />
            </div>
            <div className="qw6-12-togg">
              <Toggle
                id="qw6-12-biases"
                label="Q/K/V biases"
                checked={state.biases}
                onChange={(v) => apply({ biases: v })}
                offText="Off"
                onText="On"
              />
            </div>
            <div className="qw6-12-togg qw6-12-togg-reset">
              <button type="button" className="qw6-12-reset" onClick={() => loadPreset("7B")}>
                Reset
              </button>
            </div>
          </div>
        </div>

        {/* the chapter's single container panel: chalk spec board */}
        <div className="qw6-12-board">
          {is72 && (
            <svg className="qw6-12-arrow72" viewBox="0 0 120 64" aria-hidden="true" focusable="false">
              <path d="M8 56 C 36 52, 64 38, 104 14" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeDasharray="4 3" />
              <path d="M93 10 L106 12 L99 24" fill="none" stroke="#6e675e" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
          <div className="qw6-12-board-lines" key={`${fmt(c.total)}-${matched ?? "custom"}`}>
            <p className="qw6-12-chalk qw6-12-chalk-strong">params {fmt(c.total)}</p>
            <p className="qw6-12-chalk">{weightsChalk(c, matched)}</p>
            <p className="qw6-12-chalk">
              layer {fmt(c.layer)} = attn {fmt(c.attn)} + SwiGLU {fmt(c.swiglu)} + norms {fmt(c.norms)}
            </p>
            <p className="qw6-12-chalk">{kvChalkLine(state, matched)}</p>
            <p className="qw6-12-chalk">
              tied {state.tied ? "yes" : "no"} · biases {state.biases ? "on" : "off"}
            </p>
            {epsLine && <p className="qw6-12-chalk qw6-12-chalk-small">eps 1e-5</p>}
            {is72 && (
              <p className="qw6-12-chalk qw6-12-chalk-ratio">
                72B vs 7B = <span className="qw6-12-ratio">{RATIO_72_7}×</span>
              </p>
            )}
          </div>
          <span className="qw6-12-biasslip">{biasAddText(state)}</span>
          <span className="qw6-12-duster" aria-hidden="true" />
        </div>
      </div>

      {/* price check lanterns */}
      <div className="qw6-12-check">
        <p className="qw6-12-prompt">{CHECK_PROMPT}</p>
        <div className="qw6-12-prices">
          {PRICES.map((name) => (
            <PriceLantern key={name} name={name} ticked={name === "72B" && solved} onTap={() => tapPrice(name)} />
          ))}
        </div>
        <div className="qw6-12-feedback">
          {solved && (
            <p className="qw6-12-reveal">
              <Tick className="qw6-12-reveal-tick" />
              <span>{REVEAL}</span>
            </p>
          )}
          {!solved && nudge && (
            <p className="qw6-12-nudge" key={missKey}>
              {nudge}
            </p>
          )}
        </div>
      </div>

      <Live msg={msg} />

      <div className="qw6-prose">
        <p className="qw6-para">
          Every Qwen 2.5 model runs the same recipe: layers of biased Q, K and V, grouped attention, SwiGLU,
          and an untied head except on 0.5B to 3B. Nine scales hold the dials; eight model lanterns snap them
          to presets. Params are two vocab × width tables (one if tied), a final norm, and L layers. 7B holds
          7,615,616,512 weights: 15.23 GB in bf16. 72B holds 72,706,203,648, exactly 9.55× more and
          145,412,407,296 B, the Hugging Face index size.
        </p>
      </div>

      <div className="qw6-code-wrap">
        <CodeBlock label="6.2_scale72b.py" code={PY_SCALE} output={OUT_SCALE} />
      </div>
    </div>
  );
}
