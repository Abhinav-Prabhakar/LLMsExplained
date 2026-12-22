import { useMemo, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { MIXTRAL_8X7B, TINY } from "../../data";
import {
  cacheLabel,
  RoughGroup,
  Squiggle,
  Tick,
  withCommas,
} from "./parts";
import "./lesson.css";

type Mode = "real" | "tiny";
type Wiring = "gqa" | "mha";

const CHECK_PROMPT = "In Mixtral 8x7B, how many query heads read each KV head?";
const STAMPS = [4, 8, 32] as const;
const CORRECT = 4;
const NUDGES: Record<number, string> = {
  8: "8 is the number of KV heads. Queries outnumber them.",
  32: "That's all the query heads; divide by the 8 KV heads.",
};
const REVEAL =
  "4 query heads share each of the 8 KV heads (32 ÷ 8 = 4). Tiny Mixtral: 4 queries share 2 KV heads (2 each).";

const GQA_CODE = `import numpy as np

T, nh, nkv, hd = 5, 4, 2, 16
rng = np.random.default_rng(0)
q = rng.normal(size=(T, nh, hd))                     # (5, 4, 16)
k = rng.normal(size=(T, nkv, hd))                    # (5, 2, 16)
v = rng.normal(size=(T, nkv, hd))
rep = nh // nkv                                       # 2 query heads share each KV head
k = np.repeat(k, rep, axis=1)                         # (5, 4, 16)
v = np.repeat(v, rep, axis=1)
s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)     # (4, 5, 5)
s = s + np.triu(np.full((T, T), -1e9), 1)             # causal mask
w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
out = np.einsum("hts,shd->thd", w, v)                 # (5, 4, 16)
print(k.shape, s.shape, out.shape)
print(np.round(w.sum(-1), 3).tolist())`;

const GQA_OUT = `(5, 4, 16) (4, 5, 5) (5, 4, 16)
[[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]`;

function groupOf(mode: Mode): number {
  return mode === "real" ? MIXTRAL_8X7B.group : TINY.group;
}

function headsOf(mode: Mode): number {
  return mode === "real" ? MIXTRAL_8X7B.heads : TINY.heads;
}

function kvHeadsOf(mode: Mode): number {
  return mode === "real" ? MIXTRAL_8X7B.kvHeads : TINY.kvHeads;
}

function kvOf(mode: Mode, wiring: Wiring, q: number): number {
  return wiring === "mha" ? q : Math.floor(q / groupOf(mode));
}

interface Stats {
  qParams: number;
  kvParams: number;
  attn: number;
  kvTokenBytes: number;
  kvTokenLabel: string;
}

function stats(mode: Mode, wiring: Wiring): Stats {
  const model = mode === "real" ? MIXTRAL_8X7B : TINY;
  const kHeads = wiring === "gqa" ? model.kvHeads : model.heads;
  const qParams = model.dModel * model.heads * model.headDim;
  const kvParams = model.dModel * kHeads * model.headDim;
  const attn = 2 * model.dModel * model.heads * model.headDim + 2 * kvParams;
  const kvTokenBytes = 2 * model.layers * kHeads * model.headDim * 2;
  return { qParams, kvParams, attn, kvTokenBytes, kvTokenLabel: cacheLabel(kvTokenBytes) };
}

function selectionMessage(mode: Mode, wiring: Wiring, q: number): string {
  const st = stats(mode, wiring);
  const kv = kvOf(mode, wiring, q);
  const place =
    wiring === "gqa" ? `(group ${groupOf(mode)})` : "(own tin)";
  return `Q${q} → KV${kv} ${place}. K and V each ${withCommas(st.kvParams)} params; attention ${withCommas(
    st.attn
  )}; KV cache ${st.kvTokenLabel} per token.`;
}

function selectorMessage(mode: Mode, wiring: Wiring): string {
  const st = stats(mode, wiring);
  const heads = headsOf(mode);
  const kvHeads = kvHeadsOf(mode);
  const kHeads = wiring === "gqa" ? kvHeads : heads;
  const size = mode === "real" ? "Real" : "Tiny";
  const frag = wiring === "gqa" ? ` (group ${groupOf(mode)})` : ", one per query head";
  return `${size}, ${wiring === "gqa" ? "GQA" : "MHA"}: ${heads} query heads over ${kHeads} KV heads${frag}. K and V each ${withCommas(
    st.kvParams
  )} params; attention ${withCommas(st.attn)}; KV cache ${st.kvTokenLabel} per token.`;
}

export default function Ch2_3Gqa() {
  const [mode, setMode] = useState<Mode>("real");
  const [wiring, setWiring] = useState<Wiring>("gqa");
  const [activeHead, setActiveHead] = useState(5);
  const [check, setCheck] = useState<"idle" | "miss" | "solved" | "revealed">("idle");
  const [picked, setPicked] = useState<number | null>(null);
  const [liveMsg, setLiveMsg] = useState(() => selectionMessage("real", "gqa", 5));

  const art = useMemo(() => {
    const strings = Array.from({ length: MIXTRAL_8X7B.kvHeads }, (_, k) => {
      const brushStarts: readonly [number, number][] = [
        [18, 36],
        [62, 36],
        [18, 80],
        [62, 80],
      ];
      return brushStarts.flatMap(([x, y], j) =>
        roughLine(x, y, 40, 18, {
          seed: `mx2-tin-strings-${k}-${j}`,
          stroke: "#6e675e",
          strokeWidth: 1.25,
          roughness: 1.5,
        })
      );
    });
    const rings = Array.from({ length: MIXTRAL_8X7B.kvHeads }, (_, k) =>
      roughEllipse(40, 56, 76, 104, {
        seed: `mx2-tin-ring-${k}`,
        stroke: "#2f5d8c",
        strokeWidth: 2.1,
        roughness: 1.5,
      })
    );
    const selectArrow = roughArrow(40, 52, 40, 23, {
      seed: "mx2-gqa-select-arrow",
      stroke: "#6e675e",
      strokeWidth: 1.5,
      roughness: 1.3,
    });
    const groupBracket = roughLine(2, 4, 2, 62, {
      seed: "mx2-gqa-group-bracket",
      stroke: "#6e675e",
      strokeWidth: 1.5,
      roughness: 1.4,
    });
    const lidPlate = roughRect(8, 8, 72, 72, {
      seed: "mx2-gqa-lid-plate",
      stroke: "#6b5326",
      strokeWidth: 1.7,
      roughness: 1.4,
    });
    const lidRing = roughEllipse(44, 44, 60, 60, {
      seed: "mx2-gqa-lid-ring",
      stroke: "#6b5326",
      strokeWidth: 1.4,
      roughness: 1.2,
    });
    return { strings, rings, selectArrow, groupBracket, lidPlate, lidRing };
  }, []);

  const heads = headsOf(mode);
  const kvHeads = kvHeadsOf(mode);
  const group = groupOf(mode);
  const st = stats(mode, wiring);
  const kv = kvOf(mode, wiring, activeHead);
  const selectedTin = wiring === "gqa" ? kv : activeHead;
  const readout =
    wiring === "gqa"
      ? `Q${activeHead} → KV${kv} (group ${group})`
      : `Q${activeHead} → KV${kv} (own tin)`;
  const tins = Array.from({ length: kvHeads }, (_, k) => ({
    k,
    brushHeads: Array.from({ length: group }, (_, j) => k * group + j),
  }));
  const solved = check === "solved" || check === "revealed";
  const lidStamp = solved ? "4" : "blank";

  const selectHead = (q: number) => {
    setActiveHead(q);
    setLiveMsg(selectionMessage(mode, wiring, q));
  };

  const switchMode = (next: Mode) => {
    setMode(next);
    const nextHeads = headsOf(next);
    const clamped = Math.min(activeHead, nextHeads - 1);
    if (clamped !== activeHead) setActiveHead(clamped);
    setLiveMsg(selectorMessage(next, wiring));
  };

  const switchWiring = (next: Wiring) => {
    setWiring(next);
    setLiveMsg(selectorMessage(mode, next));
  };

  const attempt = (n: number) => {
    setPicked(n);
    if (n === CORRECT) {
      setCheck("solved");
      setLiveMsg(REVEAL);
    } else {
      setCheck("miss");
      setLiveMsg(NUDGES[n] ?? "Try another stamp.");
    }
  };

  const showAnswer = () => {
    setPicked(CORRECT);
    setCheck("revealed");
    setLiveMsg(REVEAL);
  };

  return (
    <div className="mx2-gqa">
      <div className="mx2-prose">
        <h2 className="mx2-subhead">One tin, four brushes.</h2>
        <p>
          Each paint tin is one KV head; its brushes are the query heads that read it. Mixtral 8x7B
          shelves 8 tins with 32 brushes, four per tin; Tiny Mixtral shelves 2 tins with 4 brushes.
        </p>
      </div>

      <section className="mx2-gqa-stage" aria-label="GQA paint-tin rack">
        <div className="mx2-gqa-selectors">
          <div className="mx2-gqa-selgroup" role="group" aria-label="Model size">
            <button
              type="button"
              className="mx2-gqa-sel"
              aria-pressed={mode === "tiny"}
              aria-describedby="mx2-live"
              onClick={() => switchMode("tiny")}
            >
              Tiny (4 Q / 2 KV)
            </button>
            <button
              type="button"
              className="mx2-gqa-sel"
              aria-pressed={mode === "real"}
              aria-describedby="mx2-live"
              onClick={() => switchMode("real")}
            >
              Real (32 Q / 8 KV)
            </button>
          </div>
          <div className="mx2-gqa-selgroup" role="group" aria-label="KV wiring">
            <button
              type="button"
              className="mx2-gqa-sel"
              aria-pressed={wiring === "gqa"}
              aria-describedby="mx2-live"
              onClick={() => switchWiring("gqa")}
            >
              GQA
            </button>
            <button
              type="button"
              className="mx2-gqa-sel"
              aria-pressed={wiring === "mha"}
              aria-describedby="mx2-live"
              onClick={() => switchWiring("mha")}
            >
              MHA (own tin per brush)
            </button>
          </div>
        </div>

        <div className="mx2-gqa-rack-col">
          <div className="mx2-gqa-rack-head">
            <span className="mx2-gqa-tape">shared tins · KV heads</span>
            <p className="mx2-gqa-readout">{readout}</p>
          </div>

          {wiring === "gqa" ? (
            <div key={`gqa-${mode}`} className="mx2-gqa-gqa" role="group" aria-label="Shared KV tins">
              {tins.map((tin) => {
                const isSelected = tin.k === selectedTin;
                return (
                  <div
                    key={tin.k}
                    className={`mx2-gqa-tin${isSelected ? " mx2-is-selected" : ""}`}
                  >
                    <div className="mx2-gqa-tin-head">
                      <span className="mx2-gqa-lid-tag">KV {tin.k}</span>
                      {isSelected && (
                        <span className="mx2-gqa-tag">reads KV {kv}</span>
                      )}
                    </div>
                    <div className="mx2-gqa-brushes">
                      {tin.brushHeads.map((q) => (
                        <button
                          key={q}
                          type="button"
                          className={`mx2-gqa-brush${activeHead === q ? " mx2-is-active" : ""}`}
                          aria-pressed={activeHead === q}
                          aria-label={`Query head ${q}, reads KV head ${kvOf(mode, "gqa", q)}`}
                          aria-describedby="mx2-live"
                          onClick={() => selectHead(q)}
                        >
                          Q{q}
                        </button>
                      ))}
                    </div>
                    <svg
                      className="mx2-gqa-strings"
                      viewBox="0 0 80 110"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      focusable="false"
                    >
                      <RoughGroup paths={art.strings[tin.k]} />
                      {isSelected && <RoughGroup paths={art.selectArrow} />}
                    </svg>
                    {isSelected && (
                      <svg
                        className="mx2-gqa-ring"
                        viewBox="0 0 80 110"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                        focusable="false"
                      >
                        <RoughGroup paths={art.rings[tin.k]} />
                      </svg>
                    )}
                    {tin.k === 0 && (
                      <span className="mx2-gqa-group-tag" aria-hidden="true">
                        <svg viewBox="0 0 6 66" preserveAspectRatio="none">
                          <RoughGroup paths={art.groupBracket} />
                        </svg>
                        group {group}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div key={`mha-${mode}`} className="mx2-gqa-mha" role="group" aria-label="Private KV tins">
              {Array.from({ length: heads }, (_, q) => (
                <button
                  key={q}
                  type="button"
                  className={`mx2-gqa-private${activeHead === q ? " mx2-is-active" : ""}`}
                  aria-pressed={activeHead === q}
                  aria-label={`Query head ${q}, own KV head ${q}`}
                  aria-describedby="mx2-live"
                  onClick={() => selectHead(q)}
                >
                  <span className="mx2-gqa-private-kv">KV {q}</span>
                  <span className="mx2-gqa-private-q">Q{q}</span>
                </button>
              ))}
            </div>
          )}

          {wiring === "gqa" && (
            <MarginNote tone="pencil" className="mx2-gqa-once">
              K &amp; V stored once per group
            </MarginNote>
          )}
        </div>

        <div className="mx2-gqa-numbers" aria-label="GQA attention numbers">
          <div className="mx2-gqa-numgrid">
            <div className="mx2-gqa-numrow">
              <span className="mx2-gqa-numlabel">K params</span>
              <span className="mx2-gqa-numval">{withCommas(st.kvParams)}</span>
            </div>
            <div className="mx2-gqa-numrow">
              <span className="mx2-gqa-numlabel">V params</span>
              <span className="mx2-gqa-numval">{withCommas(st.kvParams)}</span>
            </div>
            <div className="mx2-gqa-numrow">
              <span className="mx2-gqa-numlabel">attention total</span>
              <span className="mx2-gqa-numval">{withCommas(st.attn)}</span>
            </div>
            <div className="mx2-gqa-numrow">
              <span className="mx2-gqa-numlabel">KV cache / token</span>
              <span className="mx2-gqa-numval">{st.kvTokenLabel}</span>
            </div>
          </div>
          <p className="mx2-gqa-qo">
            Q and O stay {withCommas(st.qParams)} each
          </p>
          <MarginNote tone="pencil" className="mx2-gqa-causal">
            causal mask hides future seats
          </MarginNote>
          <MarginNote tone="pencil" className="mx2-gqa-mha-note">
            <span className="mx2-gqa-cross">4× cache for MHA</span> ·{" "}
            <span className="mx2-gqa-ul">512 KiB</span>
          </MarginNote>
        </div>

        <div className="mx2-gqa-check">
          <p className="mx2-check-prompt">{CHECK_PROMPT}</p>
          <div className="mx2-gqa-check-body">
            <div className="mx2-gqa-stamps" role="group" aria-label="Tin lid number stamps">
              {STAMPS.map((n) => {
                const isPicked = picked === n;
                const isCorrect = n === CORRECT && solved;
                return (
                  <button
                    key={n}
                    type="button"
                    className={`mx2-gqa-stamp${isPicked ? " mx2-is-picked" : ""}${
                      isCorrect ? " mx2-is-correct" : ""
                    }`}
                    aria-describedby="mx2-live"
                    onClick={() => attempt(n)}
                  >
                    <span className="mx2-gqa-stamp-num">{n}</span>
                    {isPicked && !isCorrect && <Squiggle className="mx2-gqa-stamp-squiggle" />}
                    {isCorrect && (
                      <span className="mx2-gqa-stamp-ok">
                        <Tick />
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className={`mx2-gqa-lid${solved ? " mx2-is-stamped" : ""}`}>
              <p className="mx2-gqa-lid-label">tin lid · {lidStamp}</p>
              <div className="mx2-gqa-lid-art" aria-hidden="true">
                <svg viewBox="0 0 88 88" className="mx2-gqa-lid-svg">
                  <RoughGroup paths={art.lidPlate} />
                  <RoughGroup paths={art.lidRing} />
                </svg>
                <span className="mx2-gqa-lid-num">{solved ? "4" : ""}</span>
              </div>
              {solved && (
                <span className="mx2-gqa-lid-word">
                  <Tick />
                  <span>stamped</span>
                </span>
              )}
            </div>
          </div>

          <div className="mx2-gqa-status">
            <p id="mx2-live" role="status" aria-live="polite" className="mx2-live">
              {liveMsg}
            </p>
            {check === "miss" && (
              <button type="button" className="mx2-linkbtn" onClick={showAnswer}>
                Show answer
              </button>
            )}
          </div>
        </div>
      </section>

      <p className="mx2-footer mx2-gqa-footer">
        bf16 cache · Tiny {TINY.layers} layers · real {MIXTRAL_8X7B.layers} layers
      </p>

      <div className="mx2-prose">
        <p>
          Flip to MHA and every brush gets its own tin. K and V grow four times — to{" "}
          {withCommas(MIXTRAL_8X7B.dModel * MIXTRAL_8X7B.kvHeads * MIXTRAL_8X7B.headDim * 4)}{" "}
          parameters each — and the cache per token rises from 128 KiB to 512 KiB.
        </p>
      </div>

      <section className="mx2-code" aria-label="Python: grouped causal attention">
        <CodeBlock label="gqa.py" code={GQA_CODE} output={GQA_OUT} />
        <ul className="mx2-points">
          <li>
            <Py>rep = nh // nkv</Py> — 4 query heads ÷ 2 KV heads = 2 query heads per shared KV
            head; real Mixtral: 32 ÷ 8 = 4.
          </li>
          <li>
            <Py>k = np.repeat(k, rep, axis=1)</Py> and <Py>v = np.repeat(v, rep, axis=1)</Py> —
            the 2 KV heads are copied along the head axis to <Py>(5, 4, 16)</Py>, so heads 0–1 use
            KV0 and heads 2–3 use KV1; nothing is stored twice — the repeat is a read pattern.
          </li>
          <li>
            <Py>s = s + np.triu(np.full((T, T), -1e9), 1)</Py> — causal mask hides future seats.
          </li>
          <li>
            the printed weight sums: each of the 4 heads × 5 query rows sums to <Py>1.0</Py>, so{" "}
            <Py>out</Py> is <Py>(5, 4, 16)</Py>.
          </li>
        </ul>
      </section>
    </div>
  );
}
