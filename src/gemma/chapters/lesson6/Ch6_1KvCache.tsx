import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine } from "../../../lib/rough";
import { fmt } from "../../data";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import {
  KV_MODELS,
  MintTick,
  RoughPaths,
  cacheFor,
  cssVars,
  fmtMem,
  modelById,
  perTokenAnnounce,
  perTokenLabel,
  type CacheInfo,
  type ModelId,
} from "./parts";
import "./lesson.css";

const KV_PY = `def kv_bytes(layers, kv_heads, head_dim, tokens, width=2):
    per_token = 2 * layers * kv_heads * head_dim * width   # K and V
    return per_token, per_token * tokens

print("tiny", kv_bytes(2, 2, 16, 64, width=4))             # fp32 lab
for name, L, KV, D in [("2B", 26, 4, 256), ("9B", 42, 8, 256), ("27B", 46, 16, 128)]:
    print(name, kv_bytes(L, KV, D, 8192))                  # bf16, full context
for name, L, KV, D in [("2B", 26, 4, 256), ("9B", 42, 8, 256), ("27B", 46, 16, 128)]:
    one = 2 * KV * D * 2                                   # bytes / token / layer
    capped = (L // 2) * one * 4096 + (L // 2) * one * 8192 # local cap 4,096; global 8,192
    print(name, "capped MiB", capped // 2**20)`;

const KV_OUT = `tiny (512, 32768)
2B (106496, 872415232)
9B (344064, 2818572288)
27B (376832, 3087007744)
2B capped MiB 624
9B capped MiB 2016
27B capped MiB 2208`;

const CHECK_PROMPT =
  "For Gemma 2 2B at 8,192 tokens with the local cap on, set the two flip-windows: local ___ MiB, global ___ MiB, total ___ MiB.";

const REVEAL =
  "13 local layers × 4,096 tokens × 4,096 B = 208 MiB; 13 global layers × 8,192 × 4,096 B = 416 MiB. Total 624 MiB — the uncapped cache was 832 MiB.";

const LOCAL_STOPS = [104, 208, 416, 832];
const GLOBAL_STOPS = [208, 416, 832, 1664];

function nudgeFor(local: number, global: number): string {
  if (local === 208 && global !== 416) {
    return "Local side is right at 208 MiB. The 13 global layers keep all 8,192 tokens: 13 × 8,192 × 4,096 B = 416 MiB.";
  }
  if (global === 416 && local !== 208) {
    return "Global side is right at 416 MiB. The 13 local layers stop at 4,096 tokens: 13 × 4,096 × 4,096 B = 208 MiB.";
  }
  if (local === 416 && global === 208) {
    return "Check which half is capped: the frosted local layers stop at 4,096 tokens (208 MiB); the clear global layers keep all 8,192 (416 MiB).";
  }
  if (local === 832) {
    return "That's both halves in the local window. The 13 local layers hold 4,096 tokens each: 13 × 4,096 × 4,096 B = 208 MiB.";
  }
  return "Each half is 13 layers × 4,096 B per layer per token × its tokens: local caps at 4,096 tokens (208 MiB); global keeps 8,192 (416 MiB).";
}

function modelLive(m: ModelId, tokens: number, cap: boolean, cache: CacheInfo): string {
  return `${m} at ${fmt(tokens)} tokens, cap ${cap ? "on" : "off"}: local layers ${fmtMem(
    cache.localBytes
  )}, global layers ${fmtMem(cache.globalBytes)}, total ${fmtMem(cache.totalBytes)}, ${perTokenAnnounce(cache.perToken)}.`;
}

function PaneStack({
  side,
  count,
  ratio,
}: {
  side: "local" | "global";
  count: number;
  ratio: number;
}) {
  return (
    <div className="gm6-11-stack">
      {Array.from({ length: count }, (_, idx) => {
        const fromBottom = count - 1 - idx;
        const fill = Math.max(0, Math.min(1, ratio * count - fromBottom));
        return (
          <div
            key={`gm6-11-pane-${side}-${idx}`}
            className={`gm6-11-pane gm6-11-pane-${side}`}
          >
            <span
              className="gm6-11-panefill"
              style={cssVars({ "--gm6-fill": `${(fill * 100).toFixed(2)}%` })}
            />
          </div>
        );
      })}
    </div>
  );
}

export default function Ch6_1KvCache() {
  const reduced = usePrefersReducedMotion();
  const initialModel = modelById("2B");
  const [modelId, setModelId] = useState<ModelId>("2B");
  const [tokens, setTokens] = useState(initialModel.ctxMax);
  const [cap, setCap] = useState(() => reduced);
  const [sceneLive, setSceneLive] = useState(() => {
    const initCache = cacheFor(initialModel, initialModel.ctxMax, reduced);
    return modelLive("2B", initialModel.ctxMax, reduced, initCache);
  });

  // Check: two flip-window steppers.
  const [localIdx, setLocalIdx] = useState(0);
  const [globalIdx, setGlobalIdx] = useState(0);
  const [touched, setTouched] = useState(false);
  const [solved, setSolved] = useState(false);
  const [nudgeMsg, setNudgeMsg] = useState<string | null>(null);
  const [checkLive, setCheckLive] = useState("");
  const [stepSeq, setStepSeq] = useState(0);

  const model = modelById(modelId);
  const cache = cacheFor(model, tokens, cap);
  const ctxMax = model.ctxMax;
  const localRatio = (cap ? Math.min(tokens, model.window) : tokens) / ctxMax;
  const globalRatio = tokens / ctxMax;
  const capRatio = model.window / ctxMax;
  const cappedActuallyHelps = cap && cache.localTokens < tokens;
  const layerWord = cache.localLayers === 1 ? "layer" : "layers";

  const localSub =
    model.id === "Tiny"
      ? `layer 0 · cap ${fmt(model.window)}`
      : `layer 0, 2, … · cap ${fmt(model.window)}`;
  const globalSub =
    model.id === "Tiny"
      ? `layer 1 · all ${fmt(ctxMax)}`
      : `layer 1, 3, … · all ${fmt(ctxMax)}`;

  const chooseModel = (id: ModelId) => {
    const next = modelById(id);
    setModelId(id);
    setTokens(next.ctxMax);
    setCap(false);
    setSceneLive(modelLive(next.id, next.ctxMax, false, cacheFor(next, next.ctxMax, false)));
  };

  const moveTokens = (v: number) => {
    setTokens(v);
    const nextCache = cacheFor(model, v, cap);
    setSceneLive(
      `${model.id} at ${fmt(v)} tokens, cap ${cap ? "on" : "off"}: local layers ${fmtMem(
        nextCache.localBytes
      )}, global layers ${fmtMem(nextCache.globalBytes)}, total ${fmtMem(nextCache.totalBytes)}.`
    );
  };

  const changeCap = (on: boolean) => {
    setCap(on);
    const nextCache = cacheFor(model, tokens, on);
    if (on) {
      setSceneLive(
        `Local cap on at ${fmt(model.window)}: ${model.id} local layers ${fmtMem(
          nextCache.localBytes
        )}, global layers ${fmtMem(nextCache.globalBytes)}, total ${fmtMem(nextCache.totalBytes)}.`
      );
    } else {
      setSceneLive(
        `Local cap off: ${model.id} local layers ${fmtMem(nextCache.localBytes)}, global layers ${fmtMem(
          nextCache.globalBytes
        )}, total ${fmtMem(nextCache.totalBytes)}.`
      );
    }
  };

  const localVal = LOCAL_STOPS[localIdx];
  const globalVal = GLOBAL_STOPS[globalIdx];
  const checkTotal = localVal + globalVal;

  const commitCheck = (l: number, g: number, wasSolved: boolean) => {
    const total = l + g;
    setTouched(true);
    setStepSeq((s) => s + 1);
    const lead = `Local ${l} MiB, global ${g} MiB, total ${total} MiB.`;
    if (l === 208 && g === 416) {
      setSolved(true);
      setNudgeMsg(null);
      setCheckLive(`${lead} ${REVEAL}`);
    } else if (wasSolved) {
      setCheckLive(lead);
    } else {
      const msg = nudgeFor(l, g);
      setNudgeMsg(msg);
      setCheckLive(`${lead} ${msg}`);
    }
  };

  const stepLocal = (delta: number) => {
    const nextIdx = Math.max(0, Math.min(LOCAL_STOPS.length - 1, localIdx + delta));
    if (nextIdx === localIdx) return;
    setLocalIdx(nextIdx);
    commitCheck(LOCAL_STOPS[nextIdx], globalVal, solved);
  };

  const stepGlobal = (delta: number) => {
    const nextIdx = Math.max(0, Math.min(GLOBAL_STOPS.length - 1, globalIdx + delta));
    if (nextIdx === globalIdx) return;
    setGlobalIdx(nextIdx);
    commitCheck(localVal, GLOBAL_STOPS[nextIdx], solved);
  };

  const ringPaths = cappedActuallyHelps
    ? roughEllipse(50, 50, 95, 78, {
        seed: "gm6-11-total-ring",
        stroke: "#c8462f",
        strokeWidth: 1.9,
        roughness: 1.8,
      })
    : [];

  return (
    <div className="gm6-ch gm6-11">
      <div className="gm6-11-scene">
        <div className="gm6-11-windowcol">
          <p className="gm6-11-handwrap">
            <span className="gm6-11-hand">Two sashes, two cache sizes.</span>
            <svg
              className="gm6-11-handline"
              viewBox="0 0 200 8"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths
                paths={roughLine(2, 4, 198, 5, {
                  seed: "gm6-11-hand",
                  stroke: "#c8462f",
                  strokeWidth: 2,
                  roughness: 1.3,
                })}
              />
            </svg>
          </p>

          <div className="gm6-11-window">
            <div className="gm6-11-lintel">
              <svg
                className="gm6-11-altticks"
                viewBox="0 0 60 12"
                aria-hidden="true"
                focusable="false"
              >
                {Array.from({ length: 7 }, (_, i) => (
                  <rect
                    key={i}
                    x={2 + i * 8}
                    y={2}
                    width={5}
                    height={8}
                    rx={1}
                    fill={i % 2 === 0 ? "#23201c" : "#fbf7ee"}
                    stroke="#23201c"
                    strokeWidth="1.2"
                  />
                ))}
              </svg>
              <span className="gm6-11-lintelnote">layer 0 local, layer 1 global, alternating</span>
            </div>

            <div className="gm6-11-wallframe">
              <div className="gm6-11-sash gm6-11-sash-local">
                <div className="gm6-11-sashhead">
                  <span className="gm6-11-shashtitle">local layers</span>
                  <span className="gm6-11-sashsub">{localSub}</span>
                </div>
                <div className="gm6-11-stackwrap">
                  <PaneStack side="local" count={cache.localLayers} ratio={localRatio} />
                  {cap && (
                    <div
                      key={`cap-${modelId}-${model.window}`}
                      className="gm6-11-capline"
                      style={cssVars({ "--gm6-capy": `${(capRatio * 100).toFixed(2)}%` })}
                    >
                      <span className="gm6-11-caplinelabel">cap line</span>
                    </div>
                  )}
                </div>
                <div className="gm6-11-sashfoot">
                  <span key={fmtMem(cache.localBytes)} className="gm6-11-sashmem">
                    local {fmtMem(cache.localBytes)}
                  </span>
                  <span className="gm6-11-sashlayers">
                    {cache.localLayers} {layerWord}
                  </span>
                </div>
                <div className="gm6-11-frost" aria-hidden="true" />
              </div>

              <div className="gm6-11-mullion">
                <span
                  key={`clip-${modelId}-${cap ? "on" : "off"}`}
                  className="gm6-11-capclip"
                  aria-hidden="true"
                />
                <div className={`gm6-11-captag${cap ? " is-on" : ""}`}>
                  {cap ? `cap on · ${fmt(model.window)}` : "cap off"}
                </div>
              </div>

              <div className="gm6-11-sash gm6-11-sash-global">
                <div className="gm6-11-sashhead">
                  <span className="gm6-11-shashtitle">global layers</span>
                  <span className="gm6-11-sashsub">{globalSub}</span>
                </div>
                <div className="gm6-11-stackwrap">
                  <PaneStack side="global" count={cache.globalLayers} ratio={globalRatio} />
                </div>
                <div className="gm6-11-sashfoot">
                  <span key={fmtMem(cache.globalBytes)} className="gm6-11-sashmem">
                    global {fmtMem(cache.globalBytes)}
                  </span>
                  <span className="gm6-11-sashlayers">
                    {cache.globalLayers} {layerWord}
                  </span>
                </div>
              </div>
            </div>

            <div className="gm6-11-windowsill">
              <span className="gm6-11-sillbracket">
                {cache.localLayers} + {cache.globalLayers} layers
              </span>
              <span className="gm6-11-sillslip">K and V only, no scores</span>
            </div>
          </div>

          <p className="gm6-11-legend">frosted = local layers · clear = global layers</p>
        </div>

        <div className="gm6-11-controls">
          <span className="gm6-11-ctllabel" id="gm6-11-model-label">
            Model
          </span>
          <div className="gm6-11-models" role="group" aria-labelledby="gm6-11-model-label">
            {KV_MODELS.map((m) => (
              <button
                key={m.id}
                type="button"
                className="gm6-11-model"
                aria-pressed={modelId === m.id}
                aria-label={`Show ${m.id} KV cache`}
                onClick={() => chooseModel(m.id)}
              >
                {m.id}
              </button>
            ))}
          </div>

          <div className="gm6-11-slider">
            <Slider
              id="gm6-11-ctx"
              label="Context"
              min={0}
              max={ctxMax}
              step={1}
              value={tokens}
              onChange={moveTokens}
              minLabel="0"
              maxLabel={`${fmt(ctxMax)} tokens`}
              valueText={`${fmt(tokens)} tokens`}
            />
          </div>

          <div className="gm6-11-toggle">
            <Toggle
              id="gm6-11-cap"
              label="Local window cap"
              checked={cap}
              onChange={changeCap}
              offText="Off"
              onText={`On · local ${fmt(model.window)}`}
            />
          </div>
        </div>
      </div>

      <div className="gm6-11-platewrap">
        <div className="gm6-11-plate">
          <span key={fmtMem(cache.totalBytes)} className="gm6-11-totalplate">
            total {fmtMem(cache.totalBytes)}
          </span>
          <span
            key={`${perTokenLabel(cache.perToken)}-${cache.localLayers}-${cache.globalLayers}-${layerWord}`}
            className="gm6-11-subplate"
          >
            {perTokenLabel(cache.perToken)} · {cache.localLayers} local + {cache.globalLayers} global{" "}
            {layerWord}
          </span>
          {cappedActuallyHelps && (
            <svg
              className="gm6-11-ring"
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <RoughPaths paths={ringPaths} />
            </svg>
          )}
        </div>
      </div>

      <section className="gm6-11-check" aria-label="Check yourself">
        <p className="gm6-11-checkprompt">{CHECK_PROMPT}</p>
        <div className="gm6-11-flaps">
          <div className="gm6-11-flap">
            <span className="gm6-11-flaplabel">local</span>
            <div className="gm6-11-flaprow">
              <button
                type="button"
                className="gm6-11-step"
                aria-label="Decrease local MiB"
                disabled={localIdx === 0}
                onClick={() => stepLocal(-1)}
              >
                −
              </button>
              <div className="gm6-11-windowflap" aria-label={`local ${localVal} MiB`}>
                <span key={localVal} className="gm6-11-flapnum">
                  {localVal}
                </span>
                <span className="gm6-11-flapunit">MiB</span>
              </div>
              <button
                type="button"
                className="gm6-11-step"
                aria-label="Increase local MiB"
                disabled={localIdx === LOCAL_STOPS.length - 1}
                onClick={() => stepLocal(1)}
              >
                +
              </button>
            </div>
          </div>

          <div className="gm6-11-flap">
            <span className="gm6-11-flaplabel">global</span>
            <div className="gm6-11-flaprow">
              <button
                type="button"
                className="gm6-11-step"
                aria-label="Decrease global MiB"
                disabled={globalIdx === 0}
                onClick={() => stepGlobal(-1)}
              >
                −
              </button>
              <div className="gm6-11-windowflap" aria-label={`global ${globalVal} MiB`}>
                <span key={globalVal} className="gm6-11-flapnum">
                  {globalVal}
                </span>
                <span className="gm6-11-flapunit">MiB</span>
              </div>
              <button
                type="button"
                className="gm6-11-step"
                aria-label="Increase global MiB"
                disabled={globalIdx === GLOBAL_STOPS.length - 1}
                onClick={() => stepGlobal(1)}
              >
                +
              </button>
            </div>
          </div>

          <div className="gm6-11-flap gm6-11-flaptotal">
            <span className="gm6-11-flaplabel">total</span>
            <div className="gm6-11-flaprow">
              <div className="gm6-11-windowflap gm6-11-windowflap-total" aria-label={`total ${checkTotal} MiB`}>
                <span key={checkTotal} className="gm6-11-flapnum">
                  {checkTotal}
                </span>
                <span className="gm6-11-flapunit">MiB</span>
                {solved && <MintTick className="gm6-11-flaptick" />}
              </div>
            </div>
          </div>
        </div>

        <div className="gm6-11-checkstatus">
          {touched && !solved && nudgeMsg && <p className="gm6-11-nudge">{nudgeMsg}</p>}
          {solved && (
            <p className="gm6-11-reveal">
              <MintTick className="gm6-11-revealtick" />
              <span>{REVEAL}</span>
            </p>
          )}
        </div>
        <p className="gm6-sr" role="status" aria-live="polite">
          <span key={stepSeq}>{checkLive}</span>
        </p>
      </section>

      <p className="gm6-sr" role="status" aria-live="polite">
        {sceneLive}
      </p>

      <div className="gm6-prose">
        <p>
          Generating one token at a time reuses the keys and values of every earlier token, so
          generation stores them: the KV cache. Neither K nor V changes once written.
        </p>
        <p>
          Gemma 2 alternates local and global layers, so the cache splits in two. With the local cap on,
          2B's 13 local layers stop at 4,096 tokens (208 MiB) while the 13 global layers keep all 8,192
          (416 MiB).
        </p>
      </div>

      <div className="gm6-code">
        <CodeBlock
          label="kv_cache.py"
          code={KV_PY}
          output={KV_OUT}
          highlightLines={[2, 10]}
        />
        <ul className="gm6-code-notes">
          <li>
            <span className="gm6-code-ref">line 2</span>
            <Py>per_token = 2 * layers * kv_heads * head_dim * width   # K and V</Py>
            <span>
              {" "}
              — two matrices (K and V), every layer, every KV head, every head_dim slot, times the byte
              width (4 for the fp32 lab, 2 for bf16)
            </span>
          </li>
          <li>
            <span className="gm6-code-ref">line 10</span>
            <Py>capped = (L // 2) * one * 4096 + (L // 2) * one * 8192</Py>
            <span> — half the layers are local and stop at 4,096 tokens; half are global and keep all 8,192</span>
          </li>
        </ul>
      </div>

      <p className="gm6-bridge">Next: grow the same recipe to 2B, 9B and 27B.</p>
    </div>
  );
}
