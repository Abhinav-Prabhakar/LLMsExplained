import { useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { fmt, LLAMA3_8B, TINY } from "../../data";
import { NudgeFace, TapeNote, Tick } from "./parts";
import "./lesson.css";

const C = TINY.dModel;
const D = TINY.headDim;

type TabId = "wq" | "wk" | "wv" | "wo";
type Kv = 1 | 2 | 4;

const TABS: readonly TabId[] = ["wq", "wk", "wv", "wo"];
const KV_CHOICES: readonly Kv[] = [1, 2, 4];

const QKV_CODE = `import numpy as np
T, C, H, KV, D = 5, 64, 4, 2, 16          # Tiny Llama attention dims
rng = np.random.default_rng(0)
x = rng.normal(size=(T, C))               # (5, 64): one row per token
wq = rng.normal(scale=0.1, size=(C, C))   # (64, 64) -> 4 query heads
wk = rng.normal(scale=0.1, size=(C, KV * D))  # (64, 32) -> 2 KV heads
wv = rng.normal(scale=0.1, size=(C, KV * D))  # (64, 32)
wo = rng.normal(scale=0.1, size=(C, C))   # (64, 64) final mixer
q, k, v = x @ wq, x @ wk, x @ wv          # (5, 64), (5, 32), (5, 32)
print(q.shape, k.shape, v.shape)
print(x.shape, wq.shape, wk.shape, wv.shape, wo.shape)
print(wq.size + wk.size + wv.size + wo.size)  # 12288 attention weights`;

const QKV_OUT = `(5, 64) (5, 32) (5, 32)
(5, 64) (64, 64) (64, 32) (64, 32) (64, 64)
12288`;

const CHECK_OPTS = [
  { label: "(T, 64)", cols: 64, nudge: "That is x's width. K is cut narrower." },
  { label: "(T, 32)", cols: 32, nudge: "" },
  { label: "(T, 16)", cols: 16, nudge: "16 is one slice. K holds both KV heads." },
] as const;

const CHECK_REVEAL = "(T, 32): two KV heads × 16 numbers each = 32 per token.";

function tabName(tab: TabId): string {
  return tab === "wq" ? "q" : tab === "wk" ? "k" : tab === "wv" ? "v" : "out";
}

function colsFor(tab: TabId, kv: Kv): number {
  return tab === "wq" || tab === "wo" ? C : kv * D;
}

function countsFor(kv: Kv) {
  const narrow = C * kv * D;
  return { wq: C * C, wk: narrow, wv: narrow, wo: C * C, total: C * C * 2 + narrow * 2 };
}

function tabAnnounce(tab: TabId, kv: Kv): string {
  const cols = colsFor(tab, kv);
  const { wk } = countsFor(kv);
  if (tab === "wo") {
    return `wo selected. Final mixer ${C} by ${C} turns the stitched ${C}-wide result into out, shape (T, ${C}), ${fmt(C * C)} weights.`;
  }
  const count = tab === "wq" ? C * C : wk;
  return `${tab} selected. Pattern ${C} by ${cols} cuts ${tabName(tab)}, ${cols} wide, shape (T, ${cols}), ${fmt(count)} weights.`;
}

function kvAnnounce(kv: Kv): string {
  const cols = kv * D;
  const { total } = countsFor(kv);
  return `${kv} KV head${kv === 1 ? "" : "s"}. wk and wv are ${C} by ${cols}, each cuts a ${cols}-wide strip. Attention weights ${fmt(total)}.`;
}

export default function Ch3_0Qkv() {
  const [tab, setTab] = useState<TabId>("wq");
  const [kv, setKv] = useState<Kv>(2);
  const [pick, setPick] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [hasSwitched, setHasSwitched] = useState(false);

  const cols = colsFor(tab, kv);
  const counts = countsFor(kv);
  const pct = (cols / C) * 100;
  const narrowPct = cols === 64 ? 100 : cols === 32 ? 56 : 30;
  const widthVars = { "--ll3-w": `${pct}%`, "--ll3-w-narrow": `${narrowPct}%` } as CSSProperties;
  const tabLabel: Record<TabId, string> = {
    wq: `wq · ${C} × ${C} · ${fmt(counts.wq)} weights`,
    wk: `wk · ${C} × ${kv * D} · ${fmt(counts.wk)} weights`,
    wv: `wv · ${C} × ${kv * D} · ${fmt(counts.wv)} weights`,
    wo: `wo · ${C} × ${C} · ${fmt(counts.wo)} weights`,
  };
  const patternCount =
    tab === "wq" ? counts.wq : tab === "wk" ? counts.wk : tab === "wv" ? counts.wv : counts.wo;
  const stripLabel =
    tab === "wo" ? `out (T, ${C})` : `${tabName(tab)} (T, ${cols}) · ${tab === "wq" ? "search" : tab === "wk" ? "advertise" : "hand over"}`;

  function chooseTab(next: TabId) {
    if (next !== tab) setHasSwitched(true);
    setTab(next);
    setAnnouncement(tabAnnounce(next, kv));
  }

  function chooseKv(next: Kv) {
    setKv(next);
    setAnnouncement(kvAnnounce(next));
  }

  function chooseShape(i: number) {
    setPick(i);
    if (i === 1) {
      setSolved(true);
      setAnnouncement(CHECK_REVEAL);
    } else {
      setAnnouncement(CHECK_OPTS[i].nudge);
    }
  }

  const miss = pick !== null && pick !== 1 && !solved;

  return (
    <div className="ll3-root ll3-cut">
      <h2 className="ll3-scene-head">One row, four pattern cuts.</h2>

      <section className="ll3-mat" aria-label="Tailor's cutting mat">
        <span className="ll3-mat-label">cutting mat · Tiny Llama attention</span>
        <span className="ll3-pin ll3-pin-a" aria-hidden="true" />
        <span className="ll3-pin ll3-pin-b" aria-hidden="true" />

        <div className="ll3-tape-measure" aria-hidden="true">
          {Array.from({ length: 17 }, (_, i) => (
            <span key={i} className={`ll3-measure-tick${i % 4 === 0 ? " is-major" : ""}`} style={{ left: `${(i / 16) * 100}%` }} />
          ))}
          {[0, 16, 32, 48, 64].map((n) => (
            <span key={n} className="ll3-measure-num" style={{ left: `${(n / 64) * 100}%` }}>
              {n}
            </span>
          ))}
        </div>

        <div className="ll3-mat-top">
          <div className="ll3-tabs" role="group" aria-label="Choose a pattern">
            {TABS.map((t) => {
              const tCols = colsFor(t, kv);
              return (
                <button
                  key={t}
                  type="button"
                  className={`ll3-tab${tab === t ? " is-active" : ""}`}
                  aria-pressed={tab === t}
                  onClick={() => chooseTab(t)}
                >
                  <span className="ll3-tab-name">{t}</span>
                  <span className="ll3-tab-shape">(64, {tCols})</span>
                  {t === "wo" && (
                    <svg className="ll3-tab-stitch" viewBox="0 0 18 10" aria-hidden="true" focusable="false">
                      <path d="M2 1v8M6 1v8M10 1v8M14 1v8M2 5h12" fill="none" stroke="currentColor" strokeWidth="1.2" />
                    </svg>
                  )}
                </button>
              );
            })}
          </div>
          <div className="ll3-kv" role="group" aria-label="Key and value heads">
            <span className="ll3-kv-label">KV heads</span>
            <div className="ll3-kv-row">
              {KV_CHOICES.map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`ll3-snap${kv === k ? " is-active" : ""}`}
                  aria-pressed={kv === k}
                  onClick={() => chooseKv(k)}
                >
                  <span className="ll3-snap-num">{k}</span>
                  {k === 2 && <span className="ll3-snap-tag">Tiny</span>}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="ll3-mat-body">
          <div className="ll3-roll-col">
            <div
              className="ll3-roll"
              role="img"
              aria-label={`Fabric roll x: five cloth rows of 64 numbers each, one row per token.`}
            >
              {Array.from({ length: 5 }, (_, r) => (
                <span key={r} className={`ll3-roll-row${r === 0 ? " is-first" : ""}`} />
              ))}
            </div>
            <span className="ll3-roll-bracket">x (T, 64) · one row per token</span>
            <MarginNote tone="pencil" className="ll3-roll-note">
              64 numbers per token
            </MarginNote>
            <span className="ll3-cut-line" aria-hidden="true" />
          </div>

          <div className="ll3-pattern-col">
            <div
              className={`ll3-pattern ll3-pattern-${tab}`}
              style={widthVars}
              role="img"
              aria-label={`Pattern sheet for ${tab}: ${C} by ${cols}, ${fmt(patternCount)} weights.`}
            >
              <span className="ll3-pattern-weave" aria-hidden="true" />
              <span className="ll3-pattern-pin ll3-pattern-pin-a" aria-hidden="true" />
              <span className="ll3-pattern-pin ll3-pattern-pin-b" aria-hidden="true" />
            </div>
            <span className="ll3-pattern-label">{tabLabel[tab]}</span>
            {(tab === "wk" || tab === "wv") && (
              <span className="ll3-pattern-sub">
                {kv} KV head{kv === 1 ? "" : "s"} × 16
              </span>
            )}
            {tab === "wo" && (
              <MarginNote tone="pencil" className="ll3-pattern-note">
                final mixer, after stitching
              </MarginNote>
            )}
          </div>

          <div className="ll3-strip-col">
            {tab === "wo" && (
              <div className="ll3-press" aria-hidden="true">
                {[0, 1, 2, 3].map((i) => (
                  <span key={i} className="ll3-thread" style={{ left: `${18 + i * 21}%` }} />
                ))}
                <span className="ll3-press-bar" />
              </div>
            )}
            <div
              key={tab}
              className={`ll3-strip ll3-strip-${tab}${hasSwitched ? " is-settling" : ""}`}
              style={widthVars}
              role="img"
              aria-label={`Cut strip ${stripLabel}, ${cols} columns wide.`}
            >
              <span className="ll3-strip-weave" aria-hidden="true" />
            </div>
            <span className="ll3-strip-label">{stripLabel}</span>
            {tab === "wo" && <span className="ll3-strip-note">heads stitched to 64, then mixed</span>}
          </div>

          <svg
            className={`ll3-shears${hasSwitched ? " is-snipping" : ""}`}
            key={tab}
            viewBox="0 0 92 62"
            aria-hidden="true"
            focusable="false"
          >
            <path d="M14 46 62 12" fill="none" stroke="#6e675e" strokeWidth="5.2" strokeLinecap="round" />
            <path d="M18 14 60 48" fill="none" stroke="#9a9184" strokeWidth="4.2" strokeLinecap="round" />
            <path d="M62 12 76 5" fill="none" stroke="#23201c" strokeWidth="3" strokeLinecap="round" />
            <path d="M60 48 76 55" fill="none" stroke="#23201c" strokeWidth="3" strokeLinecap="round" />
            <circle cx="17" cy="47" r="6.5" fill="none" stroke="#23201c" strokeWidth="2.4" />
            <circle cx="20" cy="15" r="6.5" fill="none" stroke="#23201c" strokeWidth="2.4" />
            <circle cx="46" cy="30" r="2.2" fill="#23201c" />
          </svg>
        </div>

        <div
          className="ll3-ledger"
          role="group"
          aria-label={`wq ${fmt(counts.wq)} · wk ${fmt(counts.wk)} · wv ${fmt(counts.wv)} · wo ${fmt(
            counts.wo
          )} = ${fmt(counts.total)} attention weights`}
        >
          <span className="ll3-ledger-rule" aria-hidden="true" />
          <span className="ll3-ledger-g1">
            <span>wq {fmt(counts.wq)}</span>
            <span className="ll3-dot" aria-hidden="true">
              {" "}
              ·{" "}
            </span>
            <span>wk {fmt(counts.wk)}</span>
            <span className="ll3-dot" aria-hidden="true">
              {" "}
              ·{" "}
            </span>
            <span>wv {fmt(counts.wv)}</span>
          </span>
          <span className="ll3-ledger-g2">
            <span className="ll3-dot ll3-ledger-break-dot" aria-hidden="true">
              {" "}
              ·{" "}
            </span>
            <span>wo {fmt(counts.wo)}</span>
            <span className="ll3-ledger-eq">= {fmt(counts.total)} attention weights</span>
          </span>
        </div>

        <div
          className="ll3-bias"
          role="img"
          aria-label="Bias tray: bq, bk, bv, bo all zero. Llama 3 adds no biases."
        >
          <span className="ll3-bias-title">bias tray</span>
          <span className="ll3-bias-spools">
            {["bq", "bk", "bv", "bo"].map((b) => (
              <span key={b} className="ll3-spool">
                <span className="ll3-spool-name">{b}</span>
                <span className="ll3-spool-zero">0</span>
              </span>
            ))}
          </span>
          <TapeNote className="ll3-bias-note">no bias, anywhere</TapeNote>
        </div>
      </section>

      <div className="ll3-mat-margin">
        <MarginNote tone="pencil">
          8B: {LLAMA3_8B.dModel} → {LLAMA3_8B.heads} Q / {LLAMA3_8B.kvHeads} KV
        </MarginNote>
      </div>

      <div className="ll3-prose">
        <p>
          Each token&apos;s row is 64 numbers of cloth. Llama 3 cuts <Py>q</Py> and <Py>k</Py> to compare,{" "}
          <Py>v</Py> to carry, then stitches them back for <Py>wo</Py> to mix.
        </p>
        <p>
          Choose a pattern tab. Tiny Llama has 4 query heads and 2 key/value heads, so <Py>k</Py> and{" "}
          <Py>v</Py> are cut 32 wide. No bias anywhere.
        </p>
      </div>

      <p className="ll3-bridge">Those three strips meet next on a scored grid.</p>

      <section className="ll3-ticket" aria-label="Check yourself">
        <span className="ll3-ticket-hole" aria-hidden="true" />
        <p className="ll3-check-prompt">
          Tiny Llama&apos;s key strip <Py>k</Py> is cut from <Py>x</Py>. Tap its shape.
        </p>
        <div className="ll3-sketch" aria-hidden="true">
          <span className="ll3-sketch-x">
            {[0, 1, 2, 3].map((i) => (
              <span key={i} />
            ))}
          </span>
          <span className="ll3-sketch-lab">x (T, 64)</span>
          <span className="ll3-sketch-spools">
            <span />
            <span />
          </span>
          <span className="ll3-sketch-lab">2 × 16</span>
        </div>
        <div className="ll3-shape-opts" role="group" aria-label="Choose the shape of k">
          {CHECK_OPTS.map((opt, i) => (
            <button
              key={opt.label}
              type="button"
              className={`ll3-shape-opt${pick === i ? " is-picked" : ""}${miss && pick === i ? " is-circled" : ""}`}
              style={{ width: `${(opt.cols / 64) * 100}%` }}
              aria-pressed={pick === i}
              onClick={() => chooseShape(i)}
            >
              <span className="ll3-shape-weave" aria-hidden="true" />
              <span className="ll3-shape-lab">{opt.label}</span>
            </button>
          ))}
        </div>
        {solved && (
          <div className="ll3-check-good">
            <Tick />
            <p>
              <Py>(T, 32)</Py>: two KV heads × 16 numbers each = 32 per token.
            </p>
            <span className="ll3-stamp" aria-hidden="true">
              cut right
            </span>
          </div>
        )}
        {miss && !solved && (
          <p className="ll3-check-nudge">
            <NudgeFace />
            <span>{CHECK_OPTS[pick].nudge}</span>
          </p>
        )}
      </section>

      <section className="ll3-code" aria-label="Python: qkv cuts">
        <CodeBlock label="qkv_cuts.py" code={QKV_CODE} output={QKV_OUT} highlightLines={[6, 7, 12]} />
        <ul className="ll3-points">
          <li>
            <Py>wk</Py> and <Py>wv</Py> are <Py>(64, 32)</Py>, not <Py>(64, 64)</Py>: they hold{" "}
            <Py>KV × D = 2 × 16 = 32</Py> columns, one 16-number key and value slice per KV head, while{" "}
            <Py>wq</Py> and <Py>wo</Py> stay <Py>(64, 64)</Py>.
          </li>
          <li>
            With no biases, the four matrices add straight to <Py>4,096 + 2,048 + 2,048 + 4,096 = 12,288</Py>{" "}
            attention parameters per Tiny layer. <Py>wo</Py> waits until the four heads are stitched back to
            64 wide.
          </li>
        </ul>
      </section>

      <p className="ll3-sr-only" role="status" aria-live="polite">
        {announcement}
      </p>
    </div>
  );
}
