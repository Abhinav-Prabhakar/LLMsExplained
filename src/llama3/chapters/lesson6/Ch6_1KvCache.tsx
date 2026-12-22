import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { fmt } from "../../data";
import {
  KV_CODE,
  KV_OUT,
  KV_PRESET_LIST,
  LabSlider,
  TickStamp,
  fmtKv,
  kvForPreset,
  tinyFractionLabel,
  type KvPresetId,
} from "./parts";
import "./lesson.css";

const TAG_PROMPT = "Full GQA rack, 8,192 tokens. Shipping weight?";
const TAG_REVEAL =
  "1 GiB. 8,192 tokens × 128 KiB = 1,073,741,824 bytes. GQA stores 8 shared KV heads, not 32.";
const TAG_NUDGE_4 = "4 GiB is MHA's 32 KV heads. GQA stores 8.";
const TAG_NUDGE_16 = "One token is 128 KiB. Multiply by 8,192.";

const CAPTIONS: Record<KvPresetId | "zero", string> = {
  gqa: "One 128 KiB box per token; 1,024 boxes a shelf.",
  mha: "Four boxes per token; 4,096 on each shelf.",
  tiny: "Tiny's whole window is a quarter of one box.",
  zero: "No tokens cached yet: slide the context up.",
};

type TagPick = "1gib" | "4gib" | "16gib" | null;

function Box({ small = false }: { small?: boolean }) {
  return (
    <span className={`ll6-1-box${small ? " ll6-1-box-sm" : ""}`}>
      <span className="ll6-1-boxstencil">128 KiB</span>
    </span>
  );
}

function GqaStack() {
  return (
    <div className="ll6-1-pallet">
      <div className="ll6-1-boxrow">
        <Box />
        <Box />
        <Box />
      </div>
      <span className="ll6-1-palletbase" aria-hidden="true" />
    </div>
  );
}

function MhaStacks() {
  return (
    <div className="ll6-1-mhastacks">
      {[0, 1, 2, 3].map((s) => (
        <div key={s} className="ll6-1-minipallet">
          <Box small />
          <Box small />
          <Box small />
        </div>
      ))}
    </div>
  );
}

export default function Ch6_1KvCache() {
  const reduced = usePrefersReducedMotion();
  const [preset, setPreset] = useState<KvPresetId>("gqa");
  const [ctx, setCtx] = useState(8192);
  const [status, setStatus] = useState("");
  const [tagPick, setTagPick] = useState<TagPick>(null);

  const info = KV_PRESET_LIST.find((p) => p.id === preset) ?? KV_PRESET_LIST[1];
  const v = useMemo(() => kvForPreset(preset, ctx), [preset, ctx]);
  const caption = ctx === 0 ? CAPTIONS.zero : CAPTIONS[preset];

  const [displayTotal, setDisplayTotal] = useState(() => kvForPreset("gqa", 8192).totalBytes);
  const lastPreset = useRef<KvPresetId>(preset);
  const prevBytes = useRef(displayTotal);

  useEffect(() => {
    const target = v.totalBytes;
    const presetChanged = lastPreset.current !== preset;
    lastPreset.current = preset;
    if (!presetChanged || reduced) {
      setDisplayTotal(target);
      prevBytes.current = target;
      return;
    }
    const from = prevBytes.current;
    if (from === target) {
      setDisplayTotal(target);
      return;
    }
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / 180);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplayTotal(Math.round(from + (target - from) * eased));
      if (t < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        prevBytes.current = target;
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [preset, v.totalBytes, reduced]);

  const choosePreset = (id: KvPresetId) => {
    const nextInfo = KV_PRESET_LIST.find((p) => p.id === id);
    if (!nextInfo) return;
    const nextCtx = nextInfo.maxCtx;
    setPreset(id);
    setCtx(nextCtx);
    setStatus(`${nextInfo.name} at ${fmt(nextCtx)} tokens: ${fmtKv(kvForPreset(id, nextCtx).totalBytes)}.`);
  };

  const chooseTag = (id: Exclude<TagPick, null>) => {
    setTagPick(id);
    if (id === "1gib") setStatus(TAG_REVEAL);
    else if (id === "4gib") setStatus(TAG_NUDGE_4);
    else setStatus(TAG_NUDGE_16);
  };

  const ticks = info.midMarks.map((m) => ({ label: fmt(m), pct: m / info.maxCtx }));
  const tinyFill = preset === "tiny" && ctx > 0 ? (ctx / 256) * 100 : 0;

  return (
    <div className="ll6-ch1">
      <p className="ll6-body">
        To generate token ten, attention needs keys and values for every token before it. Without help it
        recomputes them all; with a cache it stores each once.
      </p>

      <section className="ll6-1-scene" aria-label="Quay warehouse pallet rack and KV cache manifest">
        <div className="ll6-1-presets" role="group" aria-label="KV cache preset">
          {KV_PRESET_LIST.map((p) => (
            <Fragment key={p.id}>
              <button
                type="button"
                className={`ll6-1-plate${preset === p.id ? " is-active" : ""}`}
                aria-pressed={preset === p.id}
                aria-label={`${p.name}, ${p.plateBottom.replace(" KV", " KV heads")}, ${p.dtype}`}
                onClick={() => choosePreset(p.id)}
              >
                <span className="ll6-1-plate-full">{p.plate}</span>
                <span className="ll6-1-plate-two">
                  <span>{p.plateTop}</span>
                  <span>{p.plateBottom}</span>
                </span>
              </button>
              {preset === p.id && (
                <span className="ll6-1-dtype" aria-label={`dtype ${info.dtype}`}>
                  {info.dtype}
                </span>
              )}
            </Fragment>
          ))}
        </div>

        <div className="ll6-1-main">
          <div className="ll6-1-rackcol">
            <div className="ll6-1-rackstencil">KV CACHE · 128 KiB BOXES</div>
            <div
              key={preset}
              className={`ll6-1-rack ll6-1-rack-${preset}`}
              role="img"
              aria-label={`${info.name} cache rack at ${fmt(ctx)} tokens`}
            >
              {preset === "tiny" ? (
                <div className={`ll6-1-tinybay${ctx > 0 ? " is-filled" : ""}`}>
                  <span className="ll6-1-baytick">0</span>
                  {ctx > 0 ? (
                    <>
                      <span className="ll6-1-tinybox">
                        <span className="ll6-1-tinyfill" style={{ width: `${tinyFill}%` }} />
                        <span className="ll6-1-boxstencil ll6-1-tinystencil">128 KiB</span>
                      </span>
                      <span className="ll6-1-tinylabels">
                        <span className="ll6-1-tinybracket">
                          {fmtKv(v.totalBytes)} = {tinyFractionLabel(ctx)}
                        </span>
                        <span className="ll6-1-tinymath">{ctx} × 512 B</span>
                      </span>
                    </>
                  ) : (
                    <span className="ll6-1-empty">empty</span>
                  )}
                </div>
              ) : (
                Array.from({ length: 8 }, (_, row) => {
                  const bay = 7 - row;
                  const filled = bay < v.shelves;
                  return (
                    <div
                      key={bay}
                      className={`ll6-1-shelf${filled ? " is-filled" : ""}`}
                      style={{ animationDelay: `${(7 - bay) * 60}ms` }}
                    >
                      <span className="ll6-1-baytick">{bay}</span>
                      {filled ? (
                        <>
                          {preset === "gqa" ? <GqaStack /> : <MhaStacks />}
                          <span className="ll6-1-shelflabel">
                            <span className="ll6-1-label-full">
                              {preset === "gqa" ? "1,024 boxes · 128 MiB" : "4 pallets · 4,096 boxes · 512 MiB"}
                            </span>
                            <span className="ll6-1-label-short">
                              {preset === "gqa" ? "1,024 × 128 KiB" : "4 × 1,024 boxes"}
                            </span>
                          </span>
                        </>
                      ) : (
                        <span className="ll6-1-empty">empty</span>
                      )}
                      <span className="ll6-1-shelftick" aria-hidden="true">
                        1,024 tokens
                      </span>
                    </div>
                  );
                })
              )}
            </div>
            <p className="ll6-1-caption">{caption}</p>
          </div>

          <aside className="ll6-1-manifest" aria-label="KV cache manifest">
            <span className="ll6-1-clip" aria-hidden="true">
              <svg viewBox="0 0 64 28" focusable="false">
                <rect x="4" y="10" width="56" height="15" rx="4" fill="#d9b45a" stroke="#6b5218" strokeWidth="1.6" />
                <rect x="13" y="3" width="38" height="11" rx="4" fill="none" stroke="#6b5218" strokeWidth="1.8" />
                <line x1="12" y1="18" x2="52" y2="18" stroke="#f5e3ae" strokeWidth="1.4" />
                <circle cx="18" cy="23" r="1.3" fill="#6b5218" />
                <circle cx="46" cy="23" r="1.3" fill="#6b5218" />
              </svg>
            </span>
            <div className="ll6-1-manifest-head">manifest · KV cache</div>
            <div className="ll6-1-total">{fmtKv(displayTotal)}</div>
            <div className="ll6-1-totalbytes">{fmt(displayTotal)} bytes</div>
            <div className="ll6-1-pertok">{fmtKv(v.perToken)} / token</div>
            <div className="ll6-1-formula">{v.formula}</div>
            <div className="ll6-1-ruled" aria-hidden="true" />
            <dl className="ll6-1-counters">
              <div className="ll6-1-counter">
                <dt>passes with cache</dt>
                <dd>{fmt(v.cached)}</dd>
              </div>
              <div className="ll6-1-counter">
                <dt>
                  <span className="ll6-1-cfull">passes if recomputed</span>
                  <span className="ll6-1-cshort">if recomputed</span>
                </dt>
                <dd>{fmt(v.recompute)}</dd>
              </div>
              <div className="ll6-1-counter">
                <dt>saved</dt>
                <dd>{fmt(v.saved)}</dd>
              </div>
            </dl>
            {preset !== "tiny" && ctx === 8192 && (
              <span className="ll6-1-savednote" aria-hidden="true">
                ≈ 4,096× fewer passes
              </span>
            )}
          </aside>
        </div>

        <div className="ll6-1-context">
          <LabSlider
            id="ll6-ctx"
            label="context (tokens)"
            min={0}
            max={info.maxCtx}
            step={info.step}
            value={ctx}
            onChange={setCtx}
            valueText={fmt(ctx)}
            ariaValueText={`${fmt(ctx)} tokens`}
            minLabel="0"
            maxLabel={fmt(info.maxCtx)}
            ticks={ticks}
            className="ll6-1-context-slider"
          />
        </div>
      </section>

      <p className="ll6-body ll6-1-p2">
        GQA keeps 8 KV heads per layer instead of 32, then copies each four times while computing. Fewer
        boxes, same logits.
      </p>

      <div className="ll6-1-tagzone">
        <div className="ll6-1-tagwrap">
          <svg className="ll6-1-twine" viewBox="0 0 140 120" aria-hidden="true" focusable="false">
            <path
              d="M6 6 C 36 4, 70 24, 96 66 C 106 82, 116 96, 132 112"
              fill="none"
              stroke="#8a7448"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <path
              d="M10 10 C 42 10, 74 30, 100 72"
              fill="none"
              stroke="#b39a62"
              strokeWidth="1.3"
              strokeLinecap="round"
            />
          </svg>
          <div className="ll6-1-tag">
            <span className="ll6-1-eyelet" aria-hidden="true" />
            <span className="ll6-1-taglabel">shipping tag</span>
            <p className="ll6-1-tagprompt">{TAG_PROMPT}</p>
            <div className="ll6-1-stamps" role="group" aria-label="Shipping weight answers">
              {(
                [
                  ["1gib", "1 GiB"],
                  ["4gib", "4 GiB"],
                  ["16gib", "16 GiB"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={`ll6-1-stamp${tagPick === id ? " is-picked" : ""}${
                    id === "1gib" && tagPick === id ? " is-correct" : ""
                  }`}
                  aria-pressed={tagPick === id}
                  onClick={() => chooseTag(id)}
                >
                  {label}
                </button>
              ))}
            </div>
            {tagPick === "1gib" && <TickStamp className="ll6-1-tagtick" />}
          </div>
        </div>
        <div className="ll6-1-tagfeedback">
          {tagPick === "1gib" && (
            <p className="ll6-1-reveal">
              <TickStamp className="ll6-1-reveal-tick" />
              <span>{TAG_REVEAL}</span>
            </p>
          )}
          {tagPick === "4gib" && <p className="ll6-1-miss">{TAG_NUDGE_4}</p>}
          {tagPick === "16gib" && <p className="ll6-1-miss">{TAG_NUDGE_16}</p>}
        </div>
      </div>

      <p className="ll6-body ll6-1-bridge">
        Cache warm. Next: stack the layers and widen the tower until Tiny becomes 8B.
      </p>

      <section className="ll6-code" aria-label="Python: KV cache bytes per token and at full context">
        <CodeBlock label="kv_cache.py" code={KV_CODE} output={KV_OUT} highlightLines={[3, 13, 14, 15]} />
        <ul className="ll6-points">
          <li>
            <Py>return 2 * heads * layers * head_dim * bytes_per</Py> — exactly K and V, every layer, every
            KV head, every head_dim number (for 8B: 2 × 8 × 32 × 128 × 2 = 131,072 bytes = 128 KiB per
            token).
          </li>
          <li>
            The three call lines: only <Py>heads</Py> changes between MHA and GQA (32 → 8, a 4× cut), while
            Tiny swaps <Py>head_dim</Py> 16, 2 layers, 2 KV heads and <Py>float32</Py> (4 bytes) for 512
            B/token and 32 KiB at 64 tokens. Passing <Py>heads = 32</Py> gives the full-MHA counterfactual 4
            GiB.
          </li>
        </ul>
      </section>

      <div className="ll6-sr-only" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </div>
    </div>
  );
}
