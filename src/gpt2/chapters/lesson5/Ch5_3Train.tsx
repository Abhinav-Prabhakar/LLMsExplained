import { useEffect, useMemo, useRef, useState } from "react";
import tinyRun from "../../lab/tinyRun.json";
import { Py } from "../../kit/ui";
import { Toggle } from "../../../components/Toggle";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { TrainChart } from "./TrainChart";
import { LiveBatches, BatchSlipCheck } from "./TrainBatch";
import { TrainCode } from "./TrainCode";
import { cleanSample, repeatBytes } from "./math";
import type { TrainCheckpoint, TrainPoint, TrainTab } from "./trainTypes";
import type { TrainTabId } from "./snippets";
import "./lesson.css";

interface RawTinyRun {
  config?: {
    vocab_size?: number;
    block_size?: number;
    n_embd?: number;
    n_head?: number;
    n_layer?: number;
    params?: number;
  };
  corpus?: string;
  prompt?: string;
  loss_steps?: unknown;
  checkpoints?: unknown;
  final_loss?: number;
}

const RAW = tinyRun as unknown as RawTinyRun;

function finiteNumber(v: unknown, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function normalizePoints(input: unknown): TrainPoint[] {
  if (!Array.isArray(input)) return [];
  const out: TrainPoint[] = [];
  for (const row of input) {
    if (
      Array.isArray(row) &&
      row.length >= 2 &&
      typeof row[0] === "number" &&
      typeof row[1] === "number" &&
      Number.isFinite(row[0]) &&
      Number.isFinite(row[1])
    ) {
      out.push([row[0], row[1]]);
    }
  }
  return out;
}

function normalizeCheckpoints(input: unknown): TrainCheckpoint[] {
  if (!Array.isArray(input)) return [];
  const out: TrainCheckpoint[] = [];
  for (const item of input) {
    if (item && typeof item === "object") {
      const rec = item as Record<string, unknown>;
      if (
        typeof rec.step === "number" &&
        Number.isFinite(rec.step) &&
        typeof rec.loss === "number" &&
        Number.isFinite(rec.loss) &&
        typeof rec.sample === "string"
      ) {
        out.push({ step: rec.step, loss: rec.loss, sample: rec.sample });
      }
    }
  }
  return out;
}

function formatInt(n: number): string {
  return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

const RAW_POINTS = normalizePoints(RAW.loss_steps);
const RAW_CPS = normalizeCheckpoints(RAW.checkpoints);
const RAW_CORPUS = typeof RAW.corpus === "string" ? RAW.corpus : "";
const RAW_PROMPT = typeof RAW.prompt === "string" ? RAW.prompt : "";
const RAW_CONFIG = RAW.config ?? {};

export default function Ch5_3Train() {
  const reduced = usePrefersReducedMotion();
  const [dataReady, setDataReady] = useState(false);
  const [playIdx, setPlayIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showBatches, setShowBatches] = useState(false);
  const [activeTab, setActiveTab] = useState<TrainTab>(null);
  const [stampOn, setStampOn] = useState(false);
  const [liveMsg, setLiveMsg] = useState("");

  const prevCpStampRef = useRef<number | null>(null);
  const prevCpLiveRef = useRef<number | null>(null);
  const announceCheckpointRef = useRef(false);

  useEffect(() => {
    setDataReady(true);
  }, []);

  const hasData = dataReady && RAW_POINTS.length > 0;
  const points = hasData ? RAW_POINTS : [];
  const safePoints: TrainPoint[] = hasData ? points : [[0, 0]];
  const N = safePoints.length;
  const lastPoint = safePoints[N - 1];
  const safeIdx = Math.max(0, Math.min(N - 1, playIdx));
  const [step, loss] = safePoints[safeIdx];
  const totalSteps = hasData ? lastPoint[0] : 0;
  const midStep = Math.round(totalSteps / 2);
  const checkpoints = hasData ? RAW_CPS : [];
  const firstCheckpoint = checkpoints[0] ?? null;
  const lastCheckpoint = checkpoints[checkpoints.length - 1] ?? null;
  const finalLoss = hasData
    ? typeof RAW.final_loss === "number" && Number.isFinite(RAW.final_loss)
      ? RAW.final_loss
      : lastPoint[1]
    : null;

  let activeCp: TrainCheckpoint | null = null;
  for (const cp of checkpoints) {
    if (cp.step <= step && (activeCp === null || cp.step >= activeCp.step)) activeCp = cp;
  }
  const activeCpStep = activeCp ? activeCp.step : null;

  const yMax = useMemo(() => {
    if (!hasData) return 1;
    let maxLoss = finalLoss ?? 0;
    for (const [, l] of points) if (l > maxLoss) maxLoss = l;
    for (const cp of checkpoints) if (cp.loss > maxLoss) maxLoss = cp.loss;
    return Math.ceil(10 * maxLoss) / 10;
  }, [hasData, points, checkpoints, finalLoss]);

  const bytes = useMemo(
    () => (hasData ? repeatBytes(new TextEncoder().encode(RAW_CORPUS)) : new Uint8Array()),
    [hasData]
  );

  const rate = Math.max(2, Math.round(N / 12));

  useEffect(() => {
    if (!playing || !hasData) return;
    if (playIdx >= N - 1) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => {
      const next = playIdx + 1;
      announceCheckpointRef.current = true;
      if (next >= N - 1) {
        setPlayIdx(N - 1);
        setPlaying(false);
      } else {
        setPlayIdx(next);
      }
    }, 1000 / rate);
    return () => window.clearTimeout(id);
  }, [playing, playIdx, N, rate, hasData]);

  // Sample swap: announce the new sample once per checkpoint crossing (playback only).
  useEffect(() => {
    const prev = prevCpLiveRef.current;
    if (prev === null) {
      prevCpLiveRef.current = activeCpStep;
      return;
    }
    if (prev === activeCpStep) return;
    prevCpLiveRef.current = activeCpStep;
    if (announceCheckpointRef.current && activeCp) {
      setLiveMsg(`Step ${activeCp.step}: ${activeCp.sample}`);
    }
    announceCheckpointRef.current = false;
  }, [activeCpStep, activeCp]);

  // "new sample" stamp for 900ms, only when motion is allowed.
  useEffect(() => {
    const prev = prevCpStampRef.current;
    if (prev !== activeCpStep) {
      prevCpStampRef.current = activeCpStep;
      if (reduced || prev === null) {
        setStampOn(false);
        return;
      }
      setStampOn(true);
      const id = window.setTimeout(() => setStampOn(false), 900);
      return () => window.clearTimeout(id);
    }
    if (reduced) setStampOn(false);
  }, [activeCpStep, reduced]);

  const checkpointTicks = checkpoints.map((cp) => {
    let idx = 0;
    for (let i = 0; i < N; i++) {
      if (safePoints[i][0] <= cp.step) idx = i;
    }
    return { step: cp.step, left: N > 1 ? (idx / (N - 1)) * 100 : 0 };
  });

  const atEnd = playIdx >= N - 1;
  const hasFlag = hasData && lastCheckpoint !== null && step >= lastCheckpoint.step;

  const togglePlay = () => {
    if (!hasData) return;
    if (playing) {
      setPlaying(false);
      return;
    }
    if (playIdx >= N - 1) {
      announceCheckpointRef.current = false;
      setPlayIdx(0);
      setPlaying(true);
    } else {
      setPlaying(true);
    }
  };

  const restart = () => {
    announceCheckpointRef.current = false;
    setPlaying(false);
    setPlayIdx(0);
  };

  const jumpEnd = () => {
    if (!hasData) return;
    announceCheckpointRef.current = false;
    setPlaying(false);
    setPlayIdx(N - 1);
  };

  const scrub = (value: number) => {
    announceCheckpointRef.current = false;
    setPlaying(false);
    setPlayIdx(Math.max(0, Math.min(N - 1, value)));
  };

  const onShowBatches = (v: boolean) => {
    setShowBatches(v);
    if (!v) setActiveTab((cur) => (cur === "batch" ? null : cur));
  };

  const onTabClick = (tab: TrainTabId) => {
    if (activeTab === tab) {
      setActiveTab(null);
      return;
    }
    setActiveTab(tab);
    if (tab === "batch") setShowBatches(true);
  };

  const vocab = finiteNumber(RAW_CONFIG.vocab_size, 256);
  const context = finiteNumber(RAW_CONFIG.block_size, 64);
  const nEmbd = finiteNumber(RAW_CONFIG.n_embd, 64);
  const nHead = finiteNumber(RAW_CONFIG.n_head, 4);
  const nLayer = finiteNumber(RAW_CONFIG.n_layer, 2);
  const headDim = Math.round(nEmbd / Math.max(1, nHead));
  const params = finiteNumber(RAW_CONFIG.params, 120576);

  const preview = RAW_CORPUS.slice(0, 56) + (RAW_CORPUS.length > 56 ? "…" : "");
  const corpusBytes = new TextEncoder().encode(RAW_CORPUS).length;

  const playLabel = playing ? "Pause run" : atEnd ? "Replay run" : "Play run";

  const activeStamp = activeCp
    ? `step ${activeCp.step} · loss ${activeCp.loss.toFixed(3)}`
    : hasData
      ? `step ${step} · loss ${loss.toFixed(3)}`
      : "—";

  const sampleBody = !hasData
    ? "—"
    : activeCp
      ? cleanSample(activeCp.sample)
      : `(first sample arrives at step ${firstCheckpoint ? firstCheckpoint.step : "—"})`;

  return (
    <div className="l5-scene l5-train">
      <div className="l5-tr-headslip">
        <p className="l5-tr-title">Tiny GPT-2 · lab run</p>
        <div className="l5-tr-chips">
          <span className="l5-tr-chip">vocab {hasData || dataReady ? vocab : "—"}</span>
          <span className="l5-tr-chip">context {hasData || dataReady ? context : "—"}</span>
          <span className="l5-tr-chip">n_embd {hasData || dataReady ? nEmbd : "—"}</span>
          <span className="l5-tr-chip">
            heads {hasData || dataReady ? nHead : "—"} (head_dim {hasData || dataReady ? headDim : "—"})
          </span>
          <span className="l5-tr-chip">layers {hasData || dataReady ? nLayer : "—"}</span>
          <span className="l5-tr-chip">params {hasData || dataReady ? formatInt(params) : "—"}</span>
        </div>
        <p className="l5-tr-corpus">
          training text · &quot;
          <span className="l5-tr-corpuspreview">{hasData || dataReady ? preview : "—"}</span>
          &quot; · {hasData || dataReady ? `${corpusBytes} bytes` : "—"}
        </p>
      </div>

      <TrainChart
        points={points}
        checkpoints={checkpoints}
        playIdx={playIdx}
        n={N}
        step={step}
        loss={loss}
        totalSteps={totalSteps}
        midStep={midStep}
        yMax={yMax}
        finalLoss={finalLoss}
        hasData={hasData}
        hasFlag={hasFlag}
        atEnd={atEnd}
        activeTab={activeTab}
        reduced={reduced}
      />

      <div className="l5-tr-transport">
        <div className="l5-tr-btns">
          <button
            type="button"
            className="doodle-btn l5-tr-tbtn l5-tr-playbtn"
            onClick={togglePlay}
            disabled={!hasData}
          >
            <span className="l5-tr-btnicon" aria-hidden="true">
              {playing ? (
                <svg viewBox="0 0 18 18" focusable="false">
                  <rect x="3.5" y="3" width="4" height="12" rx="1" />
                  <rect x="10.5" y="3" width="4" height="12" rx="1" />
                </svg>
              ) : atEnd ? (
                <svg viewBox="0 0 20 18" focusable="false">
                  <path d="M4 4 C7 5, 9 7, 10 9 C9 11, 7 13, 4 14" fill="none" strokeWidth="2" strokeLinecap="round" />
                  <path d="M10 3 L17 9 L10 15 Z" />
                </svg>
              ) : (
                <svg viewBox="0 0 18 18" focusable="false">
                  <path d="M5 3 L15 9 L5 15 Z" />
                </svg>
              )}
            </span>
            <span className="l5-tr-btnlabel">{playLabel}</span>
          </button>

          <button type="button" className="doodle-btn l5-tr-tbtn" onClick={restart} disabled={!hasData}>
            <span className="l5-tr-btnicon" aria-hidden="true">
              <svg viewBox="0 0 20 18" focusable="false">
                <line x1="4" y1="3" x2="4" y2="15" strokeWidth="2" />
                <path d="M16 3 L7 9 L16 15 Z" />
              </svg>
            </span>
            <span className="l5-tr-btnlabel">Restart</span>
          </button>

          <button type="button" className="doodle-btn l5-tr-tbtn" onClick={jumpEnd} disabled={!hasData}>
            <span className="l5-tr-btnicon" aria-hidden="true">
              <svg viewBox="0 0 20 18" focusable="false">
                <path d="M3 3 L12 9 L3 15 Z" />
                <line x1="16" y1="3" x2="16" y2="15" strokeWidth="2" />
              </svg>
            </span>
            <span className="l5-tr-btnlabel">Jump to end</span>
          </button>
        </div>

        <div className="l5-tr-scrubwrap">
          <label htmlFor="train-step" className="l5-tr-scrublabel">
            step
          </label>
          <div className="l5-tr-scrubtrack">
            <input
              id="train-step"
              className="l5-tr-scrubinput"
              type="range"
              min={0}
              max={Math.max(0, N - 1)}
              step={1}
              value={safeIdx}
              disabled={!hasData}
              aria-valuetext={
                hasData ? `step ${step}, loss ${loss.toFixed(3)}` : "step —, loss —"
              }
              onChange={(e) => scrub(Number(e.target.value))}
            />
            <div className="l5-tr-scrubticks" aria-hidden="true">
              {checkpointTicks.map((t) => (
                <span key={t.step} className="l5-tr-scrubtick" style={{ left: `${t.left}%` }} />
              ))}
            </div>
          </div>
        </div>

        <div className="l5-tr-togglewrap">
          <span className="l5-tr-togglelabel">Show batches</span>
          <Toggle
            id="train-show-batches"
            label="Show batches"
            checked={showBatches}
            onChange={onShowBatches}
            offText="off"
            onText="on"
          />
        </div>
      </div>

      {showBatches && (
        <LiveBatches
          bytes={bytes}
          playIdx={playIdx}
          n={N}
          ringed={activeTab === "batch"}
        />
      )}

      <BatchSlipCheck />

      <section
        className={`l5-tr-sample${activeTab === "sample" ? " is-ringed" : ""}`}
        aria-label="Sample printout"
      >
        <div className="l5-tr-samplehead">
          <span className="l5-tr-sampleprompt">
            sample · prompt: <span className="l5-tr-samplequote">&quot;{hasData ? RAW_PROMPT : "—"}&quot;</span>
          </span>
          <span className="l5-tr-samplestamp">{activeStamp}</span>
        </div>
        <div
          key={activeCpStep ?? "none"}
          className={`l5-tr-samplebody${hasData && activeCp ? "" : " is-placeholder"}`}
          tabIndex={0}
          role="region"
          aria-label="Sample text"
        >
          {sampleBody}
        </div>
        {stampOn && <span className="l5-tr-newsample">new sample</span>}
      </section>

      <TrainCode activeTab={activeTab} onTabClick={onTabClick} reduced={reduced} />

      <div className="l5-sr" aria-live="polite" aria-atomic="true">
        {liveMsg}
      </div>

      <div className="l5-prose">
        <p>
          Everything in this lesson lives in one loop: grab a batch of <Py>(x, y)</Py> byte pairs, run the forward
          pass, measure surprise, pass blame backward, and let AdamW nudge all 120,576 weights.
        </p>
        <p>
          This is a real run of our two-layer, 64-wide Tiny GPT-2 on raw bytes. Early samples are noise; later ones
          spell words, then lines.
        </p>
        <p>
          Flip <Py>Show batches</Py> to see the trick underneath: <Py>y</Py> is <Py>x</Py> shifted one byte, so every
          byte predicts the one that comes next.
        </p>
      </div>

      <p className="l5-bridge">That is a trained model. Next: how to pick its next token.</p>
    </div>
  );
}
