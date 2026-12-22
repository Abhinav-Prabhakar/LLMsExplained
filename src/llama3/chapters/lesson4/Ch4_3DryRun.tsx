import {
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, Py, ShapeTag } from "../../../gpt2/kit/ui";
import { CANONICAL, PROMPT, TINY, fmt, softmaxAt } from "../../data";
import { MintTick, PointNote, ROW64, Tape } from "./parts";
import "./lesson.css";

const DRYRUN_CODE = `# dryrun.py — final RMSNorm, untied head, stable softmax over canonical logits
import numpy as np
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)
V, C = 256, 64
x = rng.standard_normal((1, 5, C))             # stream after 2 blocks: (1, 5, 64)
g_f = np.ones(C)
lm_head = rng.standard_normal((V, C)) * 0.02   # separate head, untied
def rmsnorm(x, g, eps=1e-5):
    return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
logits_all = rmsnorm(x, g_f) @ lm_head.T       # (1, 5, 256)
print("logits", logits_all.shape)
logits = np.array([3.0, 2.5, 2.0, 1.4, 0.9, 0.2])   # canonical six, hand-worked
e = np.exp(logits - logits.max())                     # stable softmax
probs = e / e.sum()
names = [" quiet", " calm", " still", " empty", " bright", " loud"]
print(names[int(probs.argmax())], probs.round(3), "sum:", round(float(probs.sum()), 6))`;

const DRYRUN_OUT = `logits (1, 5, 256)
 quiet [0.424 0.257 0.156 0.086 0.052 0.026] sum: 1.0`;

const T = PROMPT.length;
const D = TINY.dModel;
const V = TINY.vocab;

const CUES = [
  { n: 1, label: "ids", shape: `(1, ${T})` },
  { n: 2, label: "emb", shape: `(1, ${T}, ${D})` },
  { n: 3, label: "block 1", shape: `(1, ${T}, ${D})` },
  { n: 4, label: "block 2", shape: `(1, ${T}, ${D})` },
  { n: 5, label: "g_f", shape: `(1, ${T}, ${D})` },
  { n: 6, label: "head", shape: `(1, ${T}, ${V})` },
] as const;

/** Fixed display order of the six cards (deliberately not sorted). */
const FAN_ORDER = [2, 5, 0, 4, 1, 3] as const;

const CARDS = FAN_ORDER.map((idx) => ({
  idx,
  token: CANONICAL.tokens[idx],
  word: CANONICAL.words[idx],
  logit: CANONICAL.logits[idx],
  prob: CANONICAL.probs[idx],
}));

const RANK: Record<number, number> = {};
Array.from(CANONICAL.probs.keys())
  .sort((a, b) => CANONICAL.probs[b] - CANONICAL.probs[a])
  .forEach((idx, r) => {
    RANK[idx] = r + 1;
  });

const NUDGES: Record<number, string> = {
  0: "Highest at 0.424. Find the runner-up at 0.257.",
  2: "Third at 0.156. The runner-up holds 0.257.",
  3: "Fourth at 0.086. The second-highest probability is 0.257.",
  4: "Fifth at 0.052. Aim higher: the runner-up holds 0.257.",
  5: "Smallest card at 0.026. The runner-up holds 0.257.",
};

const signed = (v: number, digits = 3) => v.toFixed(digits).replace("-", "−");
const FIRST_SIX = ROW64.slice(0, 6)
  .map((v) => signed(v))
  .join(", ");
const ODDS_SUM = softmaxAt(1).reduce((a, b) => a + b, 0);

const FLOW_CHIPS = ["rmsnorm", "grouped attention", "+", "rmsnorm", "SwiGLU", "+"] as const;

export default function Ch4_3DryRun() {
  const [station, setStation] = useState(0);
  const [peekOpen, setPeekOpen] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [solved, setSolved] = useState(false);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const go = (n: number) => {
    const clamped = Math.max(0, Math.min(5, n));
    if (clamped !== 4) setPeekOpen(false);
    setStation(clamped);
  };

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next: number | null = null;
    if (e.key === "ArrowRight") next = (i + 1) % CUES.length;
    else if (e.key === "ArrowLeft") next = (i + CUES.length - 1) % CUES.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = CUES.length - 1;
    if (next === null) return;
    e.preventDefault();
    go(next);
    tabRefs.current[next]?.focus();
  };

  const pickCard = (idx: number) => {
    if (solved) return;
    setPicked(idx);
    if (idx === 1) setSolved(true);
  };

  let feedback: ReactNode = null;
  if (solved) {
    feedback = (
      <>
        <Py>{" calm"}</Py> is second at 0.257, behind <Py>{" quiet"}</Py> at 0.424. Ranking: 0.424 &gt;
        0.257 &gt; 0.156 &gt; 0.086 &gt; 0.052 &gt; 0.026.
      </>
    );
  } else if (picked !== null) {
    feedback = NUDGES[picked] ?? null;
  }

  const renderStage = () => {
    switch (station) {
      case 0:
        return (
          <div key={station} className="ll4-3-stat ll4-3-ids">
            <p className="ll4-3-statlabel">22 raw bytes → ids (1, 22)</p>
            <div className="ll4-3-bytetiles" aria-hidden="true">
              {PROMPT.split("").map((ch, i) => (
                <span key={i} className={`ll4-3-byte${ch === " " ? " is-space" : ""}`}>
                  {ch === " " ? "␣" : ch}
                </span>
              ))}
            </div>
            <MarginNote tone="blue" className="ll4-3-hand">
              Tiny Llama reads bytes
            </MarginNote>
          </div>
        );
      case 1:
        return (
          <div key={station} className="ll4-3-stat ll4-3-emb">
            <p className="ll4-3-formula">x = emb[ids]</p>
            <div className="ll4-3-shapeflow">
              <ShapeTag>ids (1, 22)</ShapeTag>
              <span className="ll4-3-flowarr" aria-hidden="true">
                →
              </span>
              <ShapeTag tone="blue">
                x (1, 22, {D})
              </ShapeTag>
            </div>
            <div className="ll4-3-ticks" aria-hidden="true">
              {Array.from({ length: 64 }, (_, i) => (
                <span key={i} className="ll4-3-tick" />
              ))}
            </div>
            <p className="ll4-3-statlabel">64 numbers per seat</p>
            <span className="ll4-3-srctag">emb · {fmt(TINY.emb)}</span>
          </div>
        );
      case 2:
      case 3:
        return (
          <div key={station} className="ll4-3-stat ll4-3-block">
            <div className="ll4-3-miniflow">
              {FLOW_CHIPS.map((chip, i) => (
                <span key={`${chip}-${i}`} className="ll4-3-flowitem">
                  {i > 0 && (
                    <span className="ll4-3-flowsep" aria-hidden="true">
                      →
                    </span>
                  )}
                  <span className={`ll4-3-chip${chip === "+" ? " is-plus" : ""}`}>{chip}</span>
                </span>
              ))}
            </div>
            <p className="ll4-3-statlabel">pre-norm block</p>
            {station === 3 && (
              <MarginNote tone="blue" className="ll4-3-hand">
                same wiring, fresh weights
              </MarginNote>
            )}
            <ShapeTag tone="blue" className="ll4-3-outtag">
              out (1, 22, {D})
            </ShapeTag>
          </div>
        );
      case 4:
        return (
          <div key={station} className="ll4-3-stat ll4-3-gf">
            <p className="ll4-3-formula">x = rmsnorm(x, g_f)</p>
            <div className="ll4-3-shapeflow">
              <ShapeTag>g_f (64,)</ShapeTag>
              <ShapeTag tone="blue">
                (1, 22, {D})
              </ShapeTag>
            </div>
            <button
              type="button"
              className="ll4-3-peekbtn"
              aria-expanded={peekOpen}
              aria-controls="ll4-3-peek"
              onClick={() => setPeekOpen((v) => !v)}
            >
              {peekOpen ? "Hide row" : "Peek last row"}
            </button>
            <div id="ll4-3-peek" className="ll4-3-peek" hidden={!peekOpen}>
              <div className="ll4-3-rowstrip" aria-hidden="true">
                {ROW64.map((v, i) => {
                  const h = (Math.abs(v) / 3.55) * 26;
                  return (
                    <span
                      key={i}
                      className={`ll4-3-rowtick${v < 0 ? " is-neg" : ""}`}
                      style={
                        {
                          left: `${((i + 0.5) / ROW64.length) * 100}%`,
                          height: `${h}px`,
                          top: v >= 0 ? `${32 - h}px` : "32px",
                        } as CSSProperties
                      }
                    />
                  );
                })}
                <span className="ll4-3-rowzero" />
              </div>
              <p className="ll4-3-peekread">last seat · 64 numbers · RMS 1.000</p>
              <p className="ll4-3-peeksmall">first six: {FIRST_SIX}</p>
              <MarginNote tone="pencil" className="ll4-3-peektag">
                snippet seed-0 row
              </MarginNote>
            </div>
          </div>
        );
      case 5:
      default:
        return (
          <div key={station} className="ll4-3-stat ll4-3-head">
            <p className="ll4-3-formula">logits = rmsnorm(x, g_f) @ lm_head.T</p>
            <div className="ll4-3-shapeflow">
              <ShapeTag tone="blue">
                (1, 22, {V})
              </ShapeTag>
              <span className="ll4-3-statlabel">last seat: 256 scores</span>
            </div>
            <span className="ll4-3-srctag">
              lm_head (256 × 64) · {fmt(TINY.lmHead)}
            </span>
            <div className="ll4-3-softmax">
              <svg
                className="ll4-3-softmaxarrow"
                viewBox="0 0 240 68"
                aria-hidden="true"
                focusable="false"
              >
                <path
                  pathLength={1}
                  d="M8 6 C 26 52, 110 66, 190 46"
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
                <path
                  pathLength={1}
                  d="M177 38 L 192 46 L 178 55"
                  fill="none"
                  stroke="#2f5d8c"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span className="ll4-3-softmaxlabel">softmax over six candidates →</span>
            </div>
          </div>
        );
    }
  };

  return (
    <div className="ll4-3">
      <div className="ll4-3-sheet">
        <Tape className="ll4-3-sheettape" />
        <span className="ll4-3-hole ll4-3-hole1" aria-hidden="true" />
        <span className="ll4-3-hole ll4-3-hole2" aria-hidden="true" />

        <div className="ll4-3-sheethead">
          <p className="ll4-3-tapenote">22 bytes in, six odds out.</p>
          <p className="ll4-3-slate">prompt: &quot;{PROMPT}&quot;</p>
          <span className="ll4-3-bytesbadge">{PROMPT.length} bytes</span>
        </div>

        <p className="ll4-body ll4-3-p1">
          Every piece now takes its cue in one line. The prompt&apos;s 22 bytes become rows, two blocks
          edit them in place, and one last RMSNorm polishes the final seat.
        </p>

        <div className="ll4-3-tabrow" role="tablist" aria-label="Cue stations">
          {CUES.map((c, i) => (
            <button
              key={c.n}
              ref={(el) => {
                tabRefs.current[i] = el;
              }}
              type="button"
              role="tab"
              id={`ll4-3-tab-${c.n}`}
              className={`ll4-3-tab${station === i ? " is-active" : ""}`}
              aria-selected={station === i}
              aria-current={station === i ? "step" : undefined}
              aria-controls="ll4-3-stage"
              tabIndex={station === i ? 0 : -1}
              onClick={() => go(i)}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              <span className="ll4-3-tabnum">{c.n}</span>
              <span className="ll4-3-tablabel">{c.label}</span>
              <span className="ll4-3-tabshape">{c.shape}</span>
            </button>
          ))}
        </div>

        <div className="ll4-3-steprow">
          <button
            type="button"
            className="ll4-3-stepbtn"
            disabled={station === 0}
            onClick={() => go(station - 1)}
          >
            ← Previous cue
          </button>
          <button
            type="button"
            className="ll4-3-stepbtn"
            disabled={station === 5}
            onClick={() => go(station + 1)}
          >
            Next cue →
          </button>
        </div>

        <div
          className="ll4-3-stage"
          id="ll4-3-stage"
          role="tabpanel"
          aria-labelledby={`ll4-3-tab-${CUES[station].n}`}
        >
          {renderStage()}
        </div>

        <p className="ll4-body ll4-3-p2">
          A separate head turns that 64-number row into 256 scores. Softmax over the six candidates gives
          the odds: <Py>{" quiet"}</Py> leads at 0.424; <Py>{" calm"}</Py> follows at 0.257.
        </p>

        <div className="ll4-3-envelope">
          <div className="ll4-3-envhead">
            <p className="ll4-3-flapnote">curtain call · six candidates</p>
            <p className="ll4-3-checkprompt">Tap the second-most-likely card.</p>
          </div>

          <div className={`ll4-3-fan${station === 5 ? " is-cue6" : ""}`} role="group" aria-label="Tap the second-most-likely card.">
            {CARDS.map((c) => (
              <button
                key={c.idx}
                type="button"
                className={`ll4-3-card${picked === c.idx ? " is-picked" : ""}${
                  solved && c.idx === 1 ? " is-right" : ""
                }`}
                aria-pressed={picked === c.idx}
                aria-label={`${c.token.trim()}, logit ${c.logit.toFixed(1)}, probability ${c.prob.toFixed(
                  3
                )}`}
                onClick={() => pickCard(c.idx)}
              >
                <span className="ll4-3-token">{c.token}</span>
                <span className="ll4-3-cardval">logit {c.logit.toFixed(1)}</span>
                <span className="ll4-3-cardval">prob {c.prob.toFixed(3)}</span>
                {solved && (
                  <span className="ll4-3-rank">
                    {RANK[c.idx]} {c.word}
                  </span>
                )}
                {solved && c.idx === 1 && <MintTick className="ll4-3-cardtick" />}
              </button>
            ))}
          </div>

          <div className="ll4-3-envbody" aria-hidden="true">
            <span className="ll4-3-envstripe" />
            <span className="ll4-3-envfold" />
            <span className="ll4-3-envflap" />
          </div>

          <p className="ll4-3-sumtag">six odds sum to {Math.round(ODDS_SUM)}</p>
          <p
            className={`ll4-3-feedback ll4-live${solved ? " is-reveal" : picked !== null ? " is-nudge" : ""}`}
            role="status"
            aria-live="polite"
          >
            {feedback}
          </p>
        </div>
      </div>

      <PointNote>
        <Py>logits_all = rmsnorm(x, g_f) @ lm_head.T</Py> (final RMSNorm then the separate head:{" "}
        <Py>(1, 5, 64) @ (64, 256) → (1, 5, 256)</Py>; <Py>x</Py> here is a toy 5-token post-block stream)
        and <Py>e = np.exp(logits - logits.max()); probs = e / e.sum()</Py> (stable softmax over the
        canonical six logits; the printed array is rounded to three decimals, while <Py>sum: 1.0</Py> is
        the sum of the unrounded probabilities because the rounded odds sum to 1.001).
      </PointNote>
      <CodeBlock
        code={DRYRUN_CODE}
        label="lesson4/dryrun.py"
        highlightLines={[11, 14]}
        output={DRYRUN_OUT}
      />
      <p className="ll4-bridge">
        That is the whole forward pass. Next lesson: what those odds cost when the answer is quiet.
      </p>
    </div>
  );
}
