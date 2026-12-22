import { useEffect, useState, type CSSProperties } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { Slider } from "../../../components/Slider";
import { Toggle } from "../../../components/Toggle";
import { roughEllipse, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import tinyRun from "../../lab/tinyRun.json";
import { fmtInt, fmtLoss, fmtShare, RoughPaths, Star, Tick } from "./parts";
import "./lesson.css";

interface RawCheckpoint {
  step?: unknown;
  loss?: unknown;
  sample?: unknown;
  expert_load?: unknown;
}

interface Checkpoint {
  step: number;
  loss: number;
  sample: string;
  expert_load: number[];
}

const ZERO_COUNTS = [0, 0, 0, 0, 0, 0, 0, 0];

function safeCounts(raw: unknown): number[] {
  if (!Array.isArray(raw) || raw.length !== 8) return [...ZERO_COUNTS];
  const out = raw.map((v) => Number(v));
  return out.every((v) => Number.isFinite(v)) ? out : [...ZERO_COUNTS];
}

function numOr(v: unknown, fallback = 0): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

const cfg = (tinyRun.config ?? {}) as unknown as Record<string, unknown>;
const vocab = numOr(cfg.vocab_size);
const blockSize = numOr(cfg.block_size);
const dModel = numOr(cfg.d_model);
const nHeads = numOr(cfg.n_heads);
const nKvHeads = numOr(cfg.n_kv_heads);
const nLayers = numOr(cfg.n_layers);
const numExperts = numOr(cfg.num_experts);
const topK = numOr(cfg.top_k);
const params = numOr(cfg.params);
const activeParams = numOr(cfg.active_params);

const corpus = typeof tinyRun.corpus === "string" ? tinyRun.corpus : "";
const corpusBytes = new TextEncoder().encode(corpus).length;
const corpusFirstLine = corpus.split("\n")[0];
const prompt = typeof tinyRun.prompt === "string" ? tinyRun.prompt : "";

const rawCheckpoints: RawCheckpoint[] = Array.isArray(tinyRun.checkpoints)
  ? (tinyRun.checkpoints as unknown as RawCheckpoint[])
  : [];
const rawFinalCounts = Array.isArray(tinyRun.expert_load)
  ? safeCounts(tinyRun.expert_load)
  : ([...ZERO_COUNTS] as number[]);
const rawFinalLoss = numOr(tinyRun.final_loss, NaN);
const fallbackLoss = Number.isFinite(rawFinalLoss) ? rawFinalLoss : 0;

const checkpoints: Checkpoint[] = rawCheckpoints.length
  ? rawCheckpoints.map((c) => ({
      step: numOr(c.step),
      loss: numOr(c.loss, fallbackLoss),
      sample: typeof c.sample === "string" ? c.sample : "",
      expert_load: safeCounts(c.expert_load),
    }))
  : [{ step: 0, loss: fallbackLoss, sample: corpus, expert_load: rawFinalCounts }];

const N = checkpoints.length;
const FINAL_LOSS = Number.isFinite(rawFinalLoss) ? rawFinalLoss : checkpoints[N - 1].loss;

const parsedLossSteps: [number, number][] = Array.isArray(tinyRun.loss_steps)
  ? (tinyRun.loss_steps as unknown[]).flatMap((p) => {
      if (!Array.isArray(p) || p.length < 2) return [];
      const step = Number(p[0]);
      const loss = Number(p[1]);
      return Number.isFinite(step) && Number.isFinite(loss) ? [[step, loss] as [number, number]] : [];
    })
  : [];
const lossSteps: [number, number][] = parsedLossSteps.length
  ? parsedLossSteps
  : ([[0, FINAL_LOSS]] as [number, number][]);

const firstStep = lossSteps[0][0];
const totalSteps = lossSteps[lossSteps.length - 1][0];
const firstLoss = fmtLoss(lossSteps[0][1]);
const lastLoss = fmtLoss(lossSteps[lossSteps.length - 1][1]);
const maxLoss = Math.max(...lossSteps.map((p) => p[1]), ...checkpoints.map((c) => c.loss), FINAL_LOSS);
const yMax = Math.ceil(maxLoss) || 1;
const midStep = Math.round(totalSteps / 2);

const finalCounts = rawFinalCounts;
const finalSum = finalCounts.reduce((a, b) => a + b, 0);
const finalMax = Math.max(...finalCounts);
const finalLeaders = finalCounts.flatMap((c, i) => (c === finalMax ? [i] : []));

const rawNext = (tinyRun.next_token ?? {}) as unknown as Record<string, unknown>;
const oddsCandidates = Array.isArray(rawNext.candidates) ? rawNext.candidates.map(String) : [];
const oddsLogits = Array.isArray(rawNext.logits) ? rawNext.logits.map((v) => numOr(v)) : [];
const oddsProbs = Array.isArray(rawNext.probs) ? rawNext.probs.map((v) => numOr(v)) : [];
const odds = oddsCandidates.map((candidate, i) => ({
  candidate,
  logit: oddsLogits[i] ?? 0,
  prob: oddsProbs[i] ?? 0,
}));
const topOdds = odds.length
  ? odds.reduce((best, o, i) => (o.prob > odds[best].prob ? i : best), 0)
  : -1;

const CH_W = 300;
const CH_H = 180;
const PAD = { l: 34, r: 14, t: 14, b: 28 };
const PLOT_W = CH_W - PAD.l - PAD.r;
const PLOT_H = CH_H - PAD.t - PAD.b;
const xOf = (step: number) => PAD.l + (totalSteps > 0 ? step / totalSteps : 0) * PLOT_W;
const yOf = (loss: number) => PAD.t + PLOT_H - (loss / yMax) * PLOT_H;
const pctX = (x: number) => (x / CH_W) * 100;
const pctY = (y: number) => (y / CH_H) * 100;
const CURVE_POINTS = lossSteps.map(([s, l]) => `${xOf(s).toFixed(2)},${yOf(l).toFixed(2)}`).join(" ");

const CHART_AXIS_X = roughLine(PAD.l, PAD.t + PLOT_H, CH_W - PAD.r + 2, PAD.t + PLOT_H, {
  seed: "mx5-3-curve",
  stroke: "#6E675E",
  strokeWidth: 1.5,
});
const CHART_AXIS_Y = roughLine(PAD.l, PAD.t + PLOT_H, PAD.l, PAD.t - 4, {
  seed: "mx5-3-curve-y",
  stroke: "#6E675E",
  strokeWidth: 1.5,
});

const LAMP_RINGS = Array.from({ length: 8 }, (_, k) =>
  roughEllipse(12, 12, 20, 20, {
    seed: `mx5-3-lamp-${k}`,
    stroke: "#23201C",
    strokeWidth: 1.5,
    roughness: 1.1,
  })
);

const PENNANT_FLAG = [
  ...roughLine(2, 2, 2, 24, { seed: "mx5-3-flag", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughLine(2, 2, 16, 7, { seed: "mx5-3-flag-top", stroke: "#6E675E", strokeWidth: 1.4 }),
  ...roughLine(16, 7, 2, 12, { seed: "mx5-3-flag-bot", stroke: "#6E675E", strokeWidth: 1.4 }),
];

const CURL_A = roughEllipse(10, 30, 16, 54, {
  seed: "mx5-3-scroll-a",
  stroke: "#6E675E",
  strokeWidth: 1.4,
  roughness: 1.3,
});
const CURL_B = roughEllipse(10, 30, 16, 54, {
  seed: "mx5-3-scroll-b",
  stroke: "#6E675E",
  strokeWidth: 1.4,
  roughness: 1.3,
});

const STAMP_FRAME = roughRect(1, 1, 128, 24, {
  seed: "mx5-3-stamp",
  stroke: "#6E675E",
  strokeWidth: 1.4,
  roughness: 1.5,
});

const BANNER_RULE = roughLine(2, 2, 276, 2, {
  seed: "mx5-3-banner",
  stroke: "rgba(110, 103, 94, 0.42)",
  strokeWidth: 1.2,
  roughness: 1.4,
});

const CHECK_PROMPT = "At the final checkpoint, tap the busiest platform (expert).";

const TRAIN_PY = `import numpy as np

# top2[layer, token] = the two experts picked (2 layers × 8 tokens × 2 slots)
top2 = np.array([[[0, 2], [1, 4], [0, 6], [0, 3], [2, 5], [5, 7], [0, 5], [2, 3]],
                 [[0, 3], [2, 5], [0, 7], [1, 2], [0, 4], [3, 6], [0, 2], [5, 6]]])
load = np.bincount(top2.ravel(), minlength=8)       # final token-assignment counts
print(load.tolist(), "sum", int(load.sum()))
print("nonzero experts:", int((load > 0).sum()), "| busiest:", int(load.argmax()), int(load.max()))`;

const TRAIN_OUT = `[8, 2, 6, 4, 2, 5, 3, 2] sum 32
nonzero experts: 8 | busiest: 0 8`;

function successSentence(leaders: number[], maxCount: number, sum: number): string {
  const share = ((maxCount / (sum || 1)) * 100).toFixed(1);
  if (leaders.length === 1) {
    return `Expert ${leaders[0]} leads with ${maxCount} of ${sum} assignments (${share}%).`;
  }
  return `Experts ${leaders.join(" and ")} tie for busiest, each with ${maxCount} of ${sum} assignments.`;
}

function SampleText({ sample }: { sample: string }) {
  const at = sample.indexOf(" station");
  if (at < 0) return <>{sample}</>;
  const end = at + " station".length;
  return (
    <>
      {sample.slice(0, at)}
      <span className="mx5-3-uline">{sample.slice(at, end)}</span>
      {sample.slice(end)}
    </>
  );
}

function LampBody({
  k,
  count,
  share,
  pct,
  leader,
  starved,
  inked,
  ticked,
}: {
  k: number;
  count: number;
  share: string;
  pct: number;
  leader: boolean;
  starved: boolean;
  inked: boolean;
  ticked: boolean;
}) {
  return (
    <>
      <span className="mx5-3-lamptags">
        {leader && (
          <span className={`mx5-3-tag mx5-3-tag-busiest${inked ? " mx5-is-inked" : ""}`}>busiest</span>
        )}
        {starved && <span className="mx5-3-tag mx5-3-tag-starved">starved</span>}
      </span>
      <span className="mx5-3-lamphead" aria-hidden="true">
        <span className="mx5-3-lampglow" />
        <RoughPaths paths={LAMP_RINGS[k]} className="mx5-3-lampring" viewBox="0 0 24 24" preserveAspectRatio="xMidYMid meet" />
      </span>
      <span className="mx5-3-lamptrack" aria-hidden="true">
        <span className="mx5-3-lampfill" style={{ "--mx5-fill": `${pct}%` } as CSSProperties} />
      </span>
      <span className="mx5-3-lampelab">E{k}</span>
      <span className="mx5-3-lampnum">
        <span className="mx5-3-lampcount">{count}</span>
        <span className="mx5-3-lampdot" aria-hidden="true">
          ·
        </span>
        <span className="mx5-3-lampshare">{share}</span>
      </span>
      {ticked && <Tick className="mx5-3-lamptick" />}
    </>
  );
}

export default function Ch5_3Train() {
  const reduced = usePrefersReducedMotion();
  const [index, setIndex] = useState(() => Math.max(0, N - 1));
  const [playing, setPlaying] = useState(false);
  const [showOdds, setShowOdds] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [answered, setAnswered] = useState(false);
  const [checkSeq, setCheckSeq] = useState(0);

  const safeIndex = Math.max(0, Math.min(N - 1, index));
  const cp = checkpoints[safeIndex];
  const counts = cp.expert_load;
  const sum = counts.reduce((a, b) => a + b, 0);
  const maxCount = Math.max(...counts);
  const nonzero = counts.filter((c) => c > 0).length;
  const isFinal = safeIndex === N - 1;

  useEffect(() => {
    if (!playing) return;
    if (reduced) {
      setPlaying(false);
      return;
    }
    if (safeIndex >= N - 1) {
      setPlaying(false);
      return;
    }
    const id = window.setInterval(() => {
      setIndex((i) => Math.min(i + 1, N - 1));
    }, 1200);
    return () => window.clearInterval(id);
  }, [playing, safeIndex, reduced]);

  const handlePlay = () => {
    if (reduced) {
      setPlaying(false);
      setIndex((i) => (N > 0 ? (i + 1) % N : 0));
      return;
    }
    if (playing) {
      setPlaying(false);
      return;
    }
    if (safeIndex >= N - 1) setIndex(0);
    setPlaying(true);
  };

  const resetRun = () => {
    setPlaying(false);
    setIndex(Math.max(0, N - 1));
  };

  const scrub = (v: number) => {
    setPlaying(false);
    if (N <= 1) {
      setIndex(0);
      return;
    }
    setIndex(Math.max(0, Math.min(N - 1, Math.round(v))));
  };

  const tapBar = (k: number) => {
    if (!isFinal) return;
    setPicked(k);
    setAnswered(true);
    setCheckSeq((s) => s + 1);
  };

  const showAnswer = () => {
    setPicked(finalLeaders.length === 1 ? finalLeaders[0] : null);
    setAnswered(true);
    setCheckSeq((s) => s + 1);
  };

  const success = answered && (picked === null || finalCounts[picked] === finalMax);
  let feedback: string | null = null;
  if (answered) {
    if (picked === null || finalCounts[picked] === finalMax) {
      feedback = successSentence(finalLeaders, finalMax, finalSum);
    } else {
      feedback = `Expert ${picked} has ${finalCounts[picked]} assignments; the leader has ${finalMax}.`;
    }
  }

  const stepLive = `Checkpoint ${safeIndex + 1} of ${N}: step ${cp.step}, loss ${fmtLoss(cp.loss)}.`;
  const chartLabel = `Loss curve from step ${firstStep} (loss ${firstLoss}) to step ${totalSteps} (loss ${lastLoss}); ${lossSteps.length} points; selected step ${cp.step}, loss ${fmtLoss(
    cp.loss
  )}.`;

  const selX = xOf(cp.step);
  const selY = yOf(cp.loss);
  const selLeft = Math.min(70, Math.max(30, pctX(selX)));
  const selTop = pctY(selY);
  const selBelow = selTop < 26;

  const playLabel = reduced ? "Step" : playing ? "Pause" : "Play";

  return (
    <div className="mx5-scene mx5-3">
      <div className="mx5-prose">
        <p>
          The lab script trains Tiny Mixtral on raw bytes from a station corpus: prompt{" "}
          <Py>{`"${prompt}"`}</Py>, {fmtInt(params)} installed weights, {fmtInt(activeParams)} awake per token. Each step:
          batch, forward, blame, AdamW.
        </p>
      </div>

      <section className="mx5-3-board" aria-label="Station arrival board">
        <header className="mx5-3-head">
          <p className="mx5-3-runhead">Tiny Mixtral · lab run</p>
          <div className="mx5-3-chips">
            <span className="mx5-3-chip">vocab {vocab}</span>
            <span className="mx5-3-chip">context {blockSize}</span>
            <span className="mx5-3-chip">d_model {dModel}</span>
            <span className="mx5-3-chip">
              {nHeads} heads · {nKvHeads} KV
            </span>
            <span className="mx5-3-chip">{nLayers} layers</span>
            <span className="mx5-3-chip">
              {numExperts} experts · top-{topK}
            </span>
            <span className="mx5-3-chip">
              {fmtInt(params)} params · {fmtInt(activeParams)} active
            </span>
          </div>
          <div className="mx5-3-corpus">
            <span className="mx5-3-corpuslabel">training text · {fmtInt(corpusBytes)} bytes</span>
            <code className="mx5-3-corpuspreview">{`"${corpusFirstLine}"`}</code>
          </div>
        </header>

        <div className="mx5-3-top">
          <div className="mx5-3-chart" role="img" aria-label={chartLabel}>
            <div className="mx5-3-chartplot">
              <svg className="mx5-3-chartsvg" viewBox="0 0 300 180" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                {CHART_AXIS_X.map((p, i) => (
                  <path key={`ax${i}`} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} vectorEffect="non-scaling-stroke" />
                ))}
                {CHART_AXIS_Y.map((p, i) => (
                  <path key={`ay${i}`} d={p.d} fill="none" stroke={p.stroke} strokeWidth={p.strokeWidth} vectorEffect="non-scaling-stroke" />
                ))}
                {[0, yMax / 2, yMax].map((v, i) => (
                  <line
                    key={`yt${i}`}
                    className="mx5-3-tick"
                    x1={PAD.l - 5}
                    y1={yOf(v)}
                    x2={PAD.l}
                    y2={yOf(v)}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                {[0, midStep, totalSteps].map((s, i) => (
                  <line
                    key={`xt${i}`}
                    className="mx5-3-tick"
                    x1={xOf(s)}
                    y1={PAD.t + PLOT_H}
                    x2={xOf(s)}
                    y2={PAD.t + PLOT_H + 5}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                <polyline className="mx5-3-curve-dust" points={CURVE_POINTS} vectorEffect="non-scaling-stroke" />
                <polyline className="mx5-3-curve-line" points={CURVE_POINTS} vectorEffect="non-scaling-stroke" />
                <line
                  className="mx5-3-dropline"
                  x1={selX}
                  y1={selY}
                  x2={selX}
                  y2={PAD.t + PLOT_H}
                  vectorEffect="non-scaling-stroke"
                />
              </svg>

              <span className="mx5-3-ylab">loss</span>
              <span className="mx5-3-xlab">step</span>
              {[0, yMax / 2, yMax].map((v, i) => (
                <span key={`ylv${i}`} className="mx5-3-ytick" style={{ top: `${pctY(yOf(v))}%` }}>
                  {v}
                </span>
              ))}
              {[0, midStep, totalSteps].map((s, i) => (
                <span key={`xlv${i}`} className="mx5-3-xtick" style={{ left: `${pctX(xOf(s))}%` }}>
                  {s}
                </span>
              ))}

              {checkpoints.map((c, i) => (
                <span
                  key={`dot${i}`}
                  className={`mx5-3-cpdot${i === safeIndex ? " mx5-is-selected" : ""}`}
                  style={{ left: `${pctX(xOf(c.step))}%`, top: `${pctY(yOf(c.loss))}%` }}
                />
              ))}

              <span
                className={`mx5-3-seltag${selBelow ? " mx5-is-below" : ""}`}
                style={{
                  left: `${selLeft}%`,
                  top: selBelow ? `calc(${selTop}% + 12px)` : `calc(${selTop}% - 12px)`,
                }}
              >
                step {cp.step} · loss {fmtLoss(cp.loss)}
              </span>

              <span className="mx5-3-pennant">
                <RoughPaths paths={PENNANT_FLAG} className="mx5-3-pennantflag" viewBox="0 0 18 26" preserveAspectRatio="xMidYMid meet" />
                <span>final loss {fmtLoss(FINAL_LOSS)}</span>
              </span>

              <span className="mx5-3-mintstamp">loss ↓ / load spread</span>
            </div>
          </div>

          <article className="mx5-3-banner" aria-label="Checkpoint sample">
            <RoughPaths paths={CURL_A} className="mx5-3-curl mx5-3-curl-l" viewBox="0 0 20 60" preserveAspectRatio="none" />
            <RoughPaths paths={CURL_B} className="mx5-3-curl mx5-3-curl-r" viewBox="0 0 20 60" preserveAspectRatio="none" />
            <span className="mx5-3-tape mx5-3-tape-a" aria-hidden="true" />
            <span className="mx5-3-tape mx5-3-tape-b" aria-hidden="true" />
            <div className="mx5-3-bannerhead">
              <span className="mx5-3-bannerlabel">{`sample · "${prompt}"`}</span>
              <span className="mx5-3-bannerstamp">
                <RoughPaths paths={STAMP_FRAME} className="mx5-3-stampframe" viewBox="0 0 130 26" preserveAspectRatio="none" />
                <span>
                  step {cp.step} · loss {fmtLoss(cp.loss)}
                </span>
              </span>
            </div>
            <RoughPaths paths={BANNER_RULE} className="mx5-3-bannerrule" viewBox="0 0 280 4" preserveAspectRatio="none" />
            <p className="mx5-3-sample">
              <SampleText sample={cp.sample} />
            </p>
          </article>
        </div>

        <div className="mx5-prose mx5-3-mid">
          <p>Press Play to watch checkpoints arrive, or Reset to return to the finished model.</p>
        </div>

        <div className="mx5-3-transport">
          <div className="mx5-3-transbtns">
            <button type="button" className="doodle-btn mx5-3-play" onClick={handlePlay}>
              {playLabel}
            </button>
            <button type="button" className="doodle-btn mx5-3-reset" onClick={resetRun}>
              Reset
            </button>
          </div>
          <div className="mx5-3-sliderwrap">
            <Slider
              id="mx5-3-checkpoint"
              label="checkpoint"
              min={0}
              max={Math.max(0, N - 1)}
              step={1}
              value={safeIndex}
              onChange={scrub}
              minLabel={`step ${checkpoints[0].step}`}
              maxLabel={`step ${checkpoints[N - 1].step}`}
              valueText={`step ${cp.step}`}
            />
            <div className="mx5-3-scrubticks" aria-hidden="true">
              {checkpoints.map((_, i) => (
                <span key={i} style={{ left: `${N > 1 ? (i / (N - 1)) * 100 : 0}%` }} />
              ))}
            </div>
          </div>
          <div className="mx5-3-odds-toggle">
            <span className="mx5-toggle-label">Show final next-token odds</span>
            <Toggle
              id="mx5-3-odds-toggle"
              label="Show final next-token odds"
              checked={showOdds}
              onChange={setShowOdds}
              offText="off"
              onText="on"
            />
          </div>
        </div>

        <div className="mx5-3-lampsec">
          <div className="mx5-3-lampheadrow">
            <p className="mx5-3-lampheading">platform load · step {cp.step}</p>
            <p className="mx5-3-lampsummary">
              {nonzero} of 8 experts busy · {fmtInt(sum)} assignments
            </p>
          </div>
          <div className="mx5-3-promptrow">
            <p className="mx5-3-checkq">{CHECK_PROMPT}</p>
            <button type="button" className="mx5-3-showans" onClick={showAnswer}>
              Show answer
            </button>
            {!isFinal && (
              <p className="mx5-3-away">Reset returns to the final checkpoint to tap a platform.</p>
            )}
          </div>

          <div className="mx5-3-lamps">
            {counts.map((count, k) => {
              const leader = count === maxCount;
              const starved = count === 0;
              const pct = maxCount > 0 ? (count / maxCount) * 100 : 0;
              const share = fmtShare(count, sum);
              const ticked =
                isFinal &&
                success &&
                leader &&
                (picked === null ? finalLeaders.includes(k) : picked === k);
              if (isFinal) {
                return (
                  <button
                    key={k}
                    type="button"
                    className={`mx5-3-lamp${leader ? " mx5-is-leader" : ""}${starved ? " mx5-is-starved" : ""}${
                      ticked ? " mx5-is-success" : ""
                    }`}
                    aria-label={`Expert ${k}, count ${count}`}
                    aria-pressed={picked === k}
                    onClick={() => tapBar(k)}
                  >
                    <LampBody
                      k={k}
                      count={count}
                      share={share}
                      pct={pct}
                      leader={leader}
                      starved={starved}
                      inked={ticked}
                      ticked={ticked}
                    />
                  </button>
                );
              }
              return (
                <div
                  key={k}
                  role="img"
                  aria-label={`Expert ${k}, count ${count}`}
                  className={`mx5-3-lamp${leader ? " mx5-is-leader" : ""}${starved ? " mx5-is-starved" : ""}`}
                >
                  <LampBody
                    k={k}
                    count={count}
                    share={share}
                    pct={pct}
                    leader={leader}
                    starved={starved}
                    inked={false}
                    ticked={false}
                  />
                </div>
              );
            })}
          </div>

          <span className="mx5-sr" aria-live="polite" aria-atomic="true" key={`step-${safeIndex}`}>
            {stepLive}
          </span>
          <div className="mx5-3-checkstrip" aria-live="polite" aria-atomic="false">
            {feedback && (
              <p
                key={`fb-${checkSeq}`}
                className={`g-feedback mx5-3-fb ${success ? "g-feedback-good" : "g-feedback-nudge"}`}
              >
                {feedback}
              </p>
            )}
          </div>
        </div>

        {showOdds && (
          <div className="mx5-3-odds">
            <p className="mx5-3-oddshead">next-token odds · final model</p>
            <div className="mx5-3-oddsrows">
              {odds.map((o, i) => (
                <div
                  key={i}
                  className={`mx5-3-oddrow${i === topOdds ? " mx5-is-top" : ""}`}
                  role="img"
                  aria-label={`"${o.candidate}": probability ${o.prob.toFixed(3)}, logit ${o.logit.toFixed(3)}`}
                >
                  <div className="mx5-3-oddtop">
                    <span className="mx5-3-oddcand">{`"${o.candidate}"`}</span>
                    {i === topOdds && <Star className="mx5-3-oddstar" />}
                    {i === topOdds && <span className="mx5-3-oddtag">top</span>}
                  </div>
                  <div className="mx5-3-oddbar" aria-hidden="true">
                    <span
                      className="mx5-3-oddfill"
                      style={{ width: `${Math.max(0, Math.min(1, o.prob)) * 100}%` }}
                    />
                  </div>
                  <span className="mx5-3-oddtext">
                    p {o.prob.toFixed(3)} · logit {o.logit.toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
            <p className="mx5-3-oddsnote">probs rounded to 3 dp</p>
          </div>
        )}
      </section>

      <div className="mx5-prose">
        <p>
          Scrub the run. Loss falls from {firstLoss} to {fmtLoss(FINAL_LOSS)}, the banner becomes a station sentence, and
          all eight platform lamps stay busy.
        </p>
      </div>

      <CodeBlock code={TRAIN_PY} label="load_hist.py" output={TRAIN_OUT} className="mx5-code" />
      <p className="mx5-bridge">Next: serve the mixture — cache, batch, and fold it onto one page.</p>
    </div>
  );
}
