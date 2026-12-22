import { useLayoutEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Toggle } from "../../../components/Toggle";
import { roughLine, type PathSpec } from "../../../lib/rough";
import { fmt, KV, LLAMA3_8B, TINY } from "../../data";
import { NudgeFace, Tick } from "./parts";
import "./lesson.css";

const REPEAT_CODE = `import numpy as np
B, T, H, KV, D = 2, 5, 4, 2, 16          # Tiny Llama attention dims
rng = np.random.default_rng(0)
q = rng.normal(size=(B, H, T, D))         # (2, 4, 5, 16) query heads
k = rng.normal(size=(B, KV, T, D))        # (2, 2, 5, 16) stored once
v = rng.normal(size=(B, KV, T, D))
k_rep = np.repeat(k, H // KV, axis=1)     # (2, 4, 5, 16) copied at compute
v_rep = np.repeat(v, H // KV, axis=1)     # (2, 4, 5, 16)
scores = q @ k_rep.swapaxes(-1, -2) / np.sqrt(D)      # (2, 4, 5, 5)
future = np.triu(np.ones((T, T), dtype=bool), k=1)
scores = np.where(future, -np.inf, scores)            # causal lid
e = np.exp(scores - scores.max(axis=-1, keepdims=True))
attn = e / e.sum(axis=-1, keepdims=True)  # (2, 4, 5, 5) weights
out = attn @ v_rep                        # (2, 4, 5, 16)
print(k_rep.shape, v_rep.shape)
print(attn.sum(-1).min().round(6), attn.sum(-1).max().round(6))
print(attn.sum(axis=-1)[0, 0])            # [1. 1. 1. 1. 1.]`;

const REPEAT_OUT = `(2, 4, 5, 16) (2, 4, 5, 16)
1.0 1.0
[1. 1. 1. 1. 1.]`;

type Preset = "tiny" | "8b";
type Mode = "gqa" | "mha";

const JACK_NUDGES: Record<number, string> = {
  0: "KV 0 serves heads 0–3. Head 5 is next.",
  2: "One group too far: heads 4–7 share KV 1.",
  3: "KV 3 serves heads 12–15. Count from zero.",
  4: "KV 4 serves heads 16–19. Head 5 is far left.",
  5: "That is the query number. Four queries share a jack.",
  6: "KV 6 serves heads 24–27. Start at KV 0.",
  7: "KV 7 serves heads 28–31. Head 5 is much earlier.",
};
const CHECK_REVEAL = "KV head 1. Query heads 4–7 share it, and 5 // 4 = 1.";

const TINY_MHA_BYTES = 2 * TINY.layers * TINY.heads * TINY.headDim * 4;

const PLUG = 44;
const PLUG_GAP = 8;
const TAG_H = 18;
const CORD_GAP = 18;
const JACK = 44;

function columnHeight(group: number): number {
  return TAG_H + group * PLUG + (group - 1) * PLUG_GAP + CORD_GAP + JACK;
}

export default function Ch3_2Gqa() {
  const [preset, setPreset] = useState<Preset>("tiny");
  const [mode, setMode] = useState<Mode>("gqa");
  const [q, setQ] = useState(2);
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [narrow, setNarrow] = useState(false);
  const bayRef = useRef<HTMLElement>(null);

  useLayoutEffect(() => {
    const el = bayRef.current;
    if (!el) return;
    const measure = () => setNarrow(el.clientWidth < 456);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const cfg = preset === "tiny" ? TINY : LLAMA3_8B;
  const group = mode === "gqa" ? cfg.heads / cfg.kvHeads : 1;
  const storedKv = mode === "gqa" ? cfg.kvHeads : cfg.heads;
  const kvHead = Math.floor(q / group);
  const repeated = group * storedKv;

  const tiny = preset === "tiny";
  const cacheActive = tiny
    ? mode === "gqa"
      ? KV.tinyBytesPerToken
      : TINY_MHA_BYTES
    : mode === "gqa"
      ? KV.kibPerToken
      : KV.mhaBytesPerToken / 1024;
  const cacheGhost = tiny
    ? mode === "gqa"
      ? TINY_MHA_BYTES
      : KV.tinyBytesPerToken
    : mode === "gqa"
      ? KV.mhaBytesPerToken / 1024
      : KV.kibPerToken;
  const activeLabel = tiny ? `${fmt(cacheActive)} B/token` : `${fmt(cacheActive)} KiB/token`;
  const ghostLabel = tiny ? `${fmt(cacheGhost)} B/token` : `${fmt(cacheGhost)} KiB/token`;
  const ratio = tiny ? "2×" : "4×";
  const ratioTag = mode === "gqa" ? `GQA ${ratio} smaller` : `MHA ${ratio} larger`;
  const contextLine = tiny
    ? `64 tokens: ${fmt(KV.tinyKib64)} KiB · MHA ${fmt(KV.tinyKib64 * 2)} KiB`
    : `8,192 tokens: ${fmt(KV.gib8k)} GiB · MHA ${fmt(KV.mhaGib8k)} GiB`;
  const barPct = mode === "gqa" ? (tiny ? 50 : 25) : 100;

  const perBank = preset === "8b" ? (narrow ? 4 : 8) : Math.min(storedKv, 4);
  const banks: number[][] = [];
  for (let start = 0; start < storedKv; start += perBank) {
    banks.push(Array.from({ length: Math.min(perBank, storedKv - start) }, (_, i) => start + i));
  }

  function plugAnnounce(head: number, g: number, kv: number, m: Mode): string {
    return m === "gqa"
      ? `Query head ${head} selected. Patched to KV head ${kv}: ${head} // ${g} = ${kv}.`
      : `Query head ${head} selected. Patched to KV head ${head}: MHA, one each.`;
  }

  function choosePlug(head: number) {
    setQ(head);
    setAnnouncement(plugAnnounce(head, group, Math.floor(head / group), mode));
  }

  function choosePreset(next: Preset) {
    const nextCfg = next === "tiny" ? TINY : LLAMA3_8B;
    const nextQ = q < nextCfg.heads ? q : nextCfg.heads - 1;
    const nextGroup = mode === "gqa" ? nextCfg.heads / nextCfg.kvHeads : 1;
    const nextKv = Math.floor(nextQ / nextGroup);
    const moved = nextQ !== q;
    setPreset(next);
    setQ(nextQ);
    const label = next === "tiny" ? "Tiny" : "8B";
    const modeText = mode === "gqa" ? "GQA" : "MHA";
    const cache =
      next === "tiny"
        ? `${fmt(mode === "gqa" ? KV.tinyBytesPerToken : TINY_MHA_BYTES)} B per token`
        : `${fmt(mode === "gqa" ? KV.kibPerToken : KV.mhaBytesPerToken / 1024)} KiB per token`;
    const ratioText = next === "tiny" ? "2×" : "4×";
    const ratioClause = mode === "gqa" ? `GQA ${ratioText} smaller` : `MHA ${ratioText} larger`;
    const core = `${label} preset, ${modeText}. ${fmt(nextCfg.heads)} query heads, ${fmt(
      nextCfg.kvHeads
    )} KV heads, group of ${nextGroup}. Query head ${nextQ} patches to KV head ${nextKv}: ${nextQ} // ${nextGroup} = ${nextKv}. KV cache ${cache}; ${ratioClause}.`;
    setAnnouncement(
      moved ? `${label} preset, ${modeText}. Selection moved to query head ${nextQ}: ${nextQ} // ${nextGroup} = ${nextKv}.` : core
    );
  }

  function chooseMode(next: Mode) {
    setMode(next);
    const g = next === "gqa" ? cfg.heads / cfg.kvHeads : 1;
    if (next === "gqa") {
      setAnnouncement(
        `GQA on: ${cfg.kvHeads} KV heads stored, each serving ${g} query heads. Repeat K and V at compute time.`
      );
    } else {
      setAnnouncement(
        `MHA: one key and value head per query head. ${cfg.heads} KV heads stored; cache ${
          tiny ? `${fmt(TINY_MHA_BYTES)} B` : `${fmt(KV.mhaBytesPerToken / 1024)} KiB`
        } per token.`
      );
    }
  }

  function chooseJack(j: number) {
    setPick(j);
    if (j === 1) {
      setSolved(true);
      setAnnouncement(CHECK_REVEAL);
    } else {
      setAnnouncement(JACK_NUDGES[j]);
    }
  }

  const miss = pick !== null && pick !== 1 && !solved;

  return (
    <div className="ll3-root ll3-gqa">
      <h2 className="ll3-scene-head">One jack, four query plugs.</h2>

      <section className="ll3-bay" aria-label="Harbor radio patch bay" ref={bayRef}>
        <span className="ll3-bay-screw ll3-bay-screw-l" aria-hidden="true" />
        <span className="ll3-bay-screw ll3-bay-screw-r" aria-hidden="true" />
        <span className="ll3-bay-vents" aria-hidden="true" />
        <div className="ll3-bay-head">
          <span className="ll3-bay-title">attention patch bay</span>
          <div className="ll3-bay-presets" role="group" aria-label="Model preset">
            <button
              type="button"
              className="ll3-preset"
              aria-pressed={preset === "tiny"}
              onClick={() => choosePreset("tiny")}
            >
              Tiny · 4 Q / 2 KV
            </button>
            <button
              type="button"
              className="ll3-preset"
              aria-pressed={preset === "8b"}
              onClick={() => choosePreset("8b")}
            >
              8B · 32 Q / 8 KV
            </button>
          </div>
        </div>
        <div className="ll3-bay-mode">
          <span className="ll3-bay-mode-label">KV sharing</span>
          <Toggle
            id="ll3-gqa-switch"
            label="KV sharing"
            checked={mode === "mha"}
            onChange={(v) => chooseMode(v ? "mha" : "gqa")}
            offText="GQA"
            onText="MHA"
          />
        </div>

        <div className="ll3-gqa-field" role="group" aria-label="Query plugs">
          {banks.map((bank) => (
            <div className="ll3-gqa-bank" key={bank[0]}>
              {banks.length > 1 && (
                <span className="ll3-gqa-bank-cap">
                  KV {bank[0]}–{bank[bank.length - 1]}
                </span>
              )}
              <div className="ll3-gqa-cols">
                {bank.map((j) => {
                  const lit = kvHead === j;
                  const heads = Array.from({ length: group }, (_, g) => j * group + g);
                  const served = q >= heads[0] && q <= heads[heads.length - 1];
                  const colH = columnHeight(group);
                  const cordColor = lit ? "#2f5d8c" : "#6e675e";
                  const cordPaths: PathSpec[] = [];
                  const jackTop = colH - JACK;
                  if (group === 1) {
                    const h = heads[0];
                    cordPaths.push(
                      ...roughLine(22, TAG_H + PLUG, 22, jackTop, {
                        seed: `cord-${preset}-${mode}-${h}`,
                        stroke: cordColor,
                        strokeWidth: 2,
                        roughness: 1.1,
                      })
                    );
                  } else {
                    const firstY = TAG_H + PLUG / 2;
                    cordPaths.push(
                      ...roughLine(49, firstY, 49, jackTop + 18, {
                        seed: `cord-${preset}-${mode}-bus-${j}`,
                        stroke: cordColor,
                        strokeWidth: 2,
                        roughness: 1.1,
                      }),
                      ...roughLine(49, jackTop + 18, 22, jackTop + 8, {
                        seed: `cord-${preset}-${mode}-tail-${j}`,
                        stroke: cordColor,
                        strokeWidth: 2,
                        roughness: 0.8,
                      })
                    );
                    heads.forEach((h, i) => {
                      const y = TAG_H + PLUG / 2 + i * (PLUG + PLUG_GAP);
                      cordPaths.push(
                        ...roughLine(44, y, 49, y, {
                          seed: `cord-${preset}-${mode}-${h}`,
                          stroke: cordColor,
                          strokeWidth: 2,
                          roughness: 0.8,
                        })
                      );
                    });
                  }
                  return (
                    <div className={`ll3-gqa-col${lit ? " is-lit" : ""}`} key={j}>
                      <span className="ll3-gqa-tag" aria-hidden="true">
                        ×{group}
                      </span>
                      <div className="ll3-gqa-plugs">
                        {heads.map((h) => (
                          <button
                            key={h}
                            type="button"
                            className={`ll3-gqa-plug${q === h ? " is-sel" : ""}`}
                            aria-pressed={q === h}
                            aria-label={`Query head ${h}`}
                            onClick={() => choosePlug(h)}
                          >
                            <span>Q{h}</span>
                          </button>
                        ))}
                      </div>
                      <span className="ll3-gqa-cord" aria-hidden="true" />
                      <svg
                        className={`ll3-gqa-cords${lit ? " is-lit" : ""}`}
                        viewBox={`0 0 54 ${colH}`}
                        aria-hidden="true"
                        focusable="false"
                      >
                        {cordPaths.map((p, i) => (
                          <path
                            key={i}
                            d={p.d}
                            fill="none"
                            stroke={p.stroke}
                            strokeWidth={p.strokeWidth}
                            strokeLinecap="round"
                          />
                        ))}
                      </svg>
                      <span className={`ll3-gqa-jack${lit ? " is-lit" : ""}`}>
                        <span className="ll3-gqa-jack-lab">KV {j}</span>
                        {lit && <span className="ll3-gqa-lit">lit</span>}
                      </span>
                      {served && <span className="ll3-gqa-served">served by KV {j}</span>}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="ll3-gqa-gauge" role="img" aria-label={`KV cache per token. ${activeLabel} now, ${ghostLabel} without sharing. ${ratioTag}. ${contextLine}.`}>
          <div className="ll3-gqa-gauge-head">
            <span className="ll3-gqa-gauge-lab">KV cache per token</span>
            <span className="ll3-gqa-gauge-mode">{tiny ? "Tiny · fp32" : "8B · bf16"}</span>
            <span className="ll3-gqa-ratio">{ratioTag}</span>
          </div>
          <div className="ll3-gqa-bars">
            <div className="ll3-gqa-bar-row">
              <span className="ll3-gqa-bar-name">{mode === "gqa" ? "GQA" : "MHA"}</span>
              <span className="ll3-gqa-bar-track">
                <span className="ll3-gqa-bar-fill" style={{ width: `${barPct}%` }} />
              </span>
              <span className="ll3-gqa-bar-val">{activeLabel}</span>
            </div>
            <div className="ll3-gqa-bar-row is-ghost">
              <span className="ll3-gqa-bar-name">{mode === "gqa" ? "MHA" : "GQA"}</span>
              <span className="ll3-gqa-bar-track">
                <span className="ll3-gqa-bar-ghost" style={{ width: `${barPct === 100 ? (tiny ? 50 : 25) : 100}%` }} />
              </span>
              <span className="ll3-gqa-bar-val">{ghostLabel}</span>
            </div>
          </div>
          <div className="ll3-gqa-gauge-foot">
            <span className="ll3-gqa-brace" aria-hidden="true">
              {ratio}
            </span>
            <span>{contextLine}</span>
          </div>
        </div>
      </section>

      <p className="ll3-gqa-formula">
        Q{q} → KV {kvHead} · {mode === "gqa" ? `${q} // ${group} = ${kvHead}` : "MHA, one each"}
      </p>

      <div className="ll3-gqa-store" role="img" aria-label={`Stored once: ${storedKv} K and ${storedKv} V heads. Repeated at compute: ${repeated} K and ${repeated} V, times ${group}.`}>
        <div className="ll3-gqa-store-row">
          <span className="ll3-gqa-store-lab">stored once</span>
          <span className="ll3-gqa-ribbons">
            {Array.from({ length: storedKv }, (_, i) => (
              <span key={`k${i}`} className="ll3-gqa-ribbon ll3-gqa-ribbon-k" />
            ))}
            {Array.from({ length: storedKv }, (_, i) => (
              <span key={`v${i}`} className="ll3-gqa-ribbon ll3-gqa-ribbon-v" />
            ))}
          </span>
          <span className="ll3-gqa-store-count">
            {storedKv} K + {storedKv} V
          </span>
          <span className="ll3-gqa-padlock" aria-hidden="true">
            <svg viewBox="0 0 20 22" focusable="false">
              <rect x="3" y="9" width="14" height="11" rx="2" fill="none" stroke="#6e675e" strokeWidth="1.6" />
              <path d="M6.5 9 V6.5 a3.5 3.5 0 0 1 7 0 V9" fill="none" stroke="#6e675e" strokeWidth="1.6" />
              <circle cx="10" cy="14" r="1.4" fill="#6e675e" />
            </svg>
          </span>
          <span className="ll3-gqa-store-note">each KV head stored once</span>
        </div>
        <div className="ll3-gqa-store-row">
          <span className="ll3-gqa-store-lab">repeated at compute</span>
          <span className="ll3-gqa-ribbons">
            {group > 1 &&
              Array.from({ length: repeated }, (_, i) => (
                <span key={`rk${i}`} className="ll3-gqa-ribbon is-ghost ll3-gqa-ribbon-k" />
              ))}
            {group > 1 &&
              Array.from({ length: repeated }, (_, i) => (
                <span key={`rv${i}`} className="ll3-gqa-ribbon is-ghost ll3-gqa-ribbon-v" />
              ))}
            {group === 1 && <span className="ll3-gqa-ribbon-note">×1</span>}
          </span>
          <span className="ll3-gqa-store-count">
            {repeated} K + {repeated} V
          </span>
          <span className="ll3-gqa-repeat-call">repeat(k, {group}, axis=1)</span>
        </div>
      </div>

      <div className="ll3-prose">
        <p>
          Query plugs are query heads; KV jacks store keys and values. GQA stores each jack once and
          repeats it only at compute time.
        </p>
        <p>
          Tiny Llama: 4 query heads share 2 KV heads. At 8B, 32 query heads share 8, so its cache is
          four times smaller.
        </p>
      </div>

      <p className="ll3-bridge">Every piece is ready. Next, read the whole function line by line.</p>

      <section className="ll3-slip" aria-label="Check yourself">
        <span className="ll3-slip-stub" aria-hidden="true" />
        <p className="ll3-slip-head">8B service slip</p>
        <p className="ll3-slip-context">8B · 32 Q / 8 KV · group of 4</p>
        <p className="ll3-check-prompt">
          8B preset: 32 query heads, 8 KV heads. Which KV jack does query head 5 use?
        </p>
        <div className="ll3-slip-patch">
          <span className="ll3-slip-q">query head 5</span>
          <span className={`ll3-slip-cord${solved ? " is-patched" : ""}`} aria-hidden="true" />
          <span className="ll3-slip-note">Tiny: Q 2 → KV 1 (2 // 2)</span>
        </div>
        <div className="ll3-jacks" role="group" aria-label="Choose the KV jack for query head 5">
          {Array.from({ length: 8 }, (_, j) => {
            const isPick = pick === j;
            const patched = solved && j === 1;
            return (
              <button
                key={j}
                type="button"
                className={`ll3-jack-btn${isPick ? " is-picked" : ""}${miss && isPick ? " is-circled" : ""}${
                  patched ? " is-patched" : ""
                }`}
                aria-pressed={isPick}
                onClick={() => chooseJack(j)}
              >
                <span className="ll3-jack-brass" aria-hidden="true" />
                <span className="ll3-jack-lab">KV {j}</span>
                {patched && <Tick className="ll3-jack-tick" />}
              </button>
            );
          })}
        </div>
        {solved && (
          <div className="ll3-slip-good">
            <span className="ll3-stamp" aria-hidden="true">
              patched
            </span>
            <span className="ll3-slip-annot">5 // 4 = 1</span>
            <p>KV head 1. Query heads 4–7 share it, and 5 // 4 = 1.</p>
          </div>
        )}
        {miss && (
          <p className="ll3-check-nudge">
            <NudgeFace />
            <span>{JACK_NUDGES[pick]}</span>
          </p>
        )}
      </section>

      <section className="ll3-code" aria-label="Python: repeat KV heads">
        <CodeBlock label="repeat_kv.py" code={REPEAT_CODE} output={REPEAT_OUT} highlightLines={[6, 7, 15, 16]} />
        <ul className="ll3-points">
          <li>
            <Py>k_rep = np.repeat(k, H // KV, axis=1)</Py>: <Py>axis=1</Py> is the head axis,{" "}
            <Py>H // KV = 2</Py>, so each of the two stored KV heads becomes two adjacent copies: heads 0
            and 1 both use KV 0, heads 2 and 3 both use KV 1. Shapes read <Py>(2, 4, 5, 16)</Py> while the
            stored <Py>k</Py> stays <Py>(2, 2, 5, 16)</Py>.
          </li>
          <li>
            Every one of the <Py>2 × 4 × 5 = 40</Py> attention rows sums to 1.0 (min{" "}
            <Py>0.9999999999999998</Py>, max <Py>1.0000000000000002</Py>; max <Py>|row sum − 1| = 2.22e-16</Py>)
            with future cells exactly 0.0.
          </li>
        </ul>
      </section>

      <p className="ll3-sr-only" role="status" aria-live="polite">
        {announcement}
      </p>
    </div>
  );
}
