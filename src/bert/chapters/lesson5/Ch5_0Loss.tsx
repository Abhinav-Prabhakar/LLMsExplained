import { useState, type CSSProperties } from "react";
import { Slider } from "../../../components/Slider";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote } from "../../../gpt2/kit/ui";
import { Sketch } from "../../../components/Doodle";
import { roughEllipse, roughLine, roughArrow } from "../../../lib/rough";
import { CANONICAL } from "../../data";
import {
  TOKENS,
  TARGET_P,
  LOSS,
  punched,
  meanLoss,
  canonicalProbs as CANON_PROBS,
} from "./parts";
import "./lesson.css";

const MLM_CODE = `import numpy as np

logits  = np.array([[2.0, 1.0, 0.5, 0.2, 0.1],
                    [0.1, 0.2, 0.3, 2.2, 0.4],
                    [1.0, 0.4, 1.8, 0.2, 0.1],
                    [0.3, 0.1, 0.2, 0.4, 1.5]])   # (T=4, vocab=5)
targets = np.array([0, 3, 2, 4])
active  = np.array([1, 0, 1, 0])                 # 1 = chosen MLM slot
peak = logits.max(-1, keepdims=True)
logp = logits - peak - np.log(np.exp(logits - peak).sum(-1, keepdims=True))
loss = -logp[np.arange(4), targets]              # one loss per slot
print("per-slot:", np.round(loss, 3).tolist())
print("active  :", np.flatnonzero(active).tolist(), "mean:", round(float(loss[active == 1].mean()), 3))`;

const MLM_OUT = `per-slot: [0.645, 0.453, 0.733, 0.767]
active  : [0, 2] mean: 0.689`;

const PROSE =
  "The encoder predicts a word at every slot, but the loss only listens where a ticket was punched. For each chosen slot, cross-entropy takes the probability of the true word: −ln(p). Average those, and the other slots cost nothing — even though their probabilities were computed. At 15%, two of twelve slots pay.";

const CHECK_SLOTS = [
  { token: "[CLS]", p: 0.92, punched: false },
  { token: "[MASK]", p: 0.444, punched: true },
  { token: "tired", p: 0.31, punched: false },
] as const;

const CORRECT = "Yes — the punched slot pays −ln(0.444) = 0.813; the others cost nothing.";
const NUDGE_CLS = "[CLS] wasn't chosen for masking, so its 0.920 costs nothing.";
const NUDGE_TIRED = "tired wasn't chosen either. Only the punched slot pays.";
const REVEAL =
  "Loss = −ln(0.444) = 0.813. Only chosen slots are averaged; every other slot's probability is ignored.";

type RoughPath = ReturnType<typeof roughLine>[number];

function RoughPaths({ paths }: { paths: RoughPath[] }) {
  return (
    <>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          stroke={p.stroke}
          strokeWidth={p.strokeWidth}
          fill={p.fill}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </>
  );
}

/* ---------- Drawn conductor's ticket punch ---------- */

const PUNCH_PATHS: RoughPath[] = [
  ...roughEllipse(46, 6, 6, 6, {
    seed: "b5-loss-punch",
    stroke: "#23201C",
    strokeWidth: 1.4,
    fill: "#F6D64A",
  }),
  ...roughLine(46, 9, 50, 19, { seed: "b5-loss-punch:wire", stroke: "#6E675E", strokeWidth: 1.3 }),
  ...roughLine(20, 22, 64, 20, { seed: "b5-loss-punch:top", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(20, 22, 16, 51, { seed: "b5-loss-punch:l", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(64, 20, 66, 51, { seed: "b5-loss-punch:r", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(16, 51, 66, 51, { seed: "b5-loss-punch:mid", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(13, 51, 9, 65, { seed: "b5-loss-punch:jl", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(69, 51, 73, 65, { seed: "b5-loss-punch:jr", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughLine(9, 65, 73, 65, { seed: "b5-loss-punch:jb", stroke: "#23201C", strokeWidth: 1.9 }),
  ...roughEllipse(42, 58, 15, 15, {
    seed: "b5-loss-punch:die",
    stroke: "#23201C",
    strokeWidth: 1.6,
    fill: "#FBF7EE",
  }),
  ...roughLine(47, 58, 54, 54, { seed: "b5-loss-punch:notch1", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(47, 58, 53, 62, { seed: "b5-loss-punch:notch2", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(30, 27, 37, 46, { seed: "b5-loss-punch:h1", stroke: "#6E675E", strokeWidth: 1 }),
  ...roughLine(40, 25, 47, 46, { seed: "b5-loss-punch:h2", stroke: "#6E675E", strokeWidth: 1 }),
  ...roughLine(50, 24, 57, 46, { seed: "b5-loss-punch:h3", stroke: "#6E675E", strokeWidth: 1 }),
];

const STRIP_EDGE_PATHS: RoughPath[] = [
  ...roughLine(4, 5, 604, 6, { seed: "b5-loss-strip", stroke: "#23201C", strokeWidth: 1.5 }),
  ...roughLine(4, 86, 604, 85, { seed: "b5-loss-strip:bot", stroke: "#23201C", strokeWidth: 1.5 }),
];

const CHECK_EDGE_PATHS: RoughPath[] = [
  ...roughLine(6, 4, 358, 5, { seed: "b5-loss-check", stroke: "#23201C", strokeWidth: 1.5 }),
  ...roughLine(8, 104, 356, 103, { seed: "b5-loss-check:bot", stroke: "#23201C", strokeWidth: 1.5 }),
  ...roughLine(6, 4, 8, 16, { seed: "b5-loss-check:tl", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(358, 5, 356, 17, { seed: "b5-loss-check:tr", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(8, 104, 10, 92, { seed: "b5-loss-check:bl", stroke: "#23201C", strokeWidth: 1.4 }),
  ...roughLine(356, 103, 354, 91, { seed: "b5-loss-check:br", stroke: "#23201C", strokeWidth: 1.4 }),
];

const TICK_RING: RoughPath[] = roughEllipse(28, 28, 44, 44, {
  seed: "b5-loss-tick",
  stroke: "#275A3A",
  strokeWidth: 2.4,
  fill: "#BFE3C6",
});

const NOTE_ARROW: RoughPath[] = roughArrow(6, 3, 22, 15, {
  seed: "b5-loss-note-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.5,
});

const CAND_ARROW: RoughPath[] = roughArrow(22, 5, 4, 17, {
  seed: "b5-loss-cand-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});

const FARE_ARROW: RoughPath[] = roughArrow(5, 18, 20, 3, {
  seed: "b5-loss-fare-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.5,
});

function holePaths(i: number, solid: boolean): RoughPath[] {
  return roughEllipse(8, 8, 12, 12, {
    seed: `b5-loss-hole-${i}`,
    stroke: solid ? "#23201C" : "#6E675E",
    strokeWidth: solid ? 1.6 : 1.1,
    fill: solid ? "#F4EEE0" : undefined,
    roughness: solid ? 1.2 : 1.5,
  });
}

function HoleMark({ index, solid, className = "" }: { index: number; solid: boolean; className?: string }) {
  return (
    <span className={`b5-loss-holebox ${solid ? "b5-is-punched" : "b5-is-guide"} ${className}`.trim()}>
      <svg className="b5-loss-hole b5-loss-hole-solid" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
        <Sketch paths={holePaths(index, true)} />
        <path className="b5-loss-notch" d="M8 8 L14.4 5.2 L13 9.7 Z" fill="#FBF7EE" />
      </svg>
      <svg className="b5-loss-hole b5-loss-hole-guide" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
        <Sketch paths={holePaths(index, false)} />
      </svg>
    </span>
  );
}

export default function Ch5_0Loss() {
  const [rate, setRate] = useState(15);
  const [selected, setSelected] = useState(6);
  const [checkPick, setCheckPick] = useState<number | null>(null);
  const [status, setStatus] = useState("");

  const punchedSlots = punched(rate);
  const punchedSet = new Set(punchedSlots);
  const n = punchedSlots.length;
  const meanText = meanLoss(rate);
  const selPunched = punchedSet.has(selected);

  const onCheck = (pick: number) => {
    const feedback = pick === 1 ? CORRECT : pick === 0 ? NUDGE_CLS : NUDGE_TIRED;
    setCheckPick(pick);
    setStatus(`${feedback} ${REVEAL}`);
  };

  const checkFeedback =
    checkPick === null ? "" : checkPick === 1 ? CORRECT : checkPick === 0 ? NUDGE_CLS : NUDGE_TIRED;

  return (
    <div className="b5-loss">
      <p className="b5-sr" role="status" aria-live="polite" aria-atomic="true">
        {status}
      </p>

      <p className="b5-loss-prose">{PROSE}</p>

      <section className="b5-loss-stripsec" aria-label="Twelve-ticket sentence strip">
        <div className="b5-loss-striphead">
          <h3 className="b5-loss-stripheading">12-ticket sentence strip</h3>
          <svg className="b5-loss-punch" viewBox="0 0 80 84" aria-hidden="true" focusable="false">
            <Sketch paths={PUNCH_PATHS} />
            <line x1="42" y1="69" x2="42" y2="82" stroke="#6E675E" strokeWidth="1.2" strokeDasharray="3 3" />
          </svg>
        </div>

        <div className="b5-loss-stripwrap">
          <div className="b5-loss-strip">
            <svg
              className="b5-loss-stripedge"
              viewBox="0 0 608 92"
              preserveAspectRatio="none"
              aria-hidden="true"
              focusable="false"
            >
              <Sketch paths={STRIP_EDGE_PATHS} />
            </svg>
            <div className="b5-loss-tickets">
              {TOKENS.map((tok, i) => {
                const isPunched = punchedSet.has(i);
                return (
                  <button
                    key={i}
                    type="button"
                    className={`b5-loss-ticket${isPunched ? " b5-is-punched" : ""}${selected === i ? " b5-is-selected" : ""}`}
                    style={{ "--b5-loss-i": isPunched ? punchedSlots.indexOf(i) : 0 } as CSSProperties}
                    aria-pressed={selected === i}
                    aria-label={`slot ${i} ${tok}, ${isPunched ? "punched" : "not counted"}`}
                    onClick={() => setSelected(i)}
                  >
                    <span className="b5-loss-slotnum" aria-hidden="true">
                      {i}
                    </span>
                    <span className="b5-loss-token" aria-hidden="true">
                      {tok}
                    </span>
                    <HoleMark index={i} solid={isPunched} />
                    {isPunched && (
                      <span className="b5-loss-tag" aria-hidden="true">
                        <span className="b5-loss-tagword">slot </span>
                        {i}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
          <span className="b5-loss-paytag">{n} of 12 pay</span>
        </div>
      </section>

      <div className="b5-loss-controls">
        <div className="b5-loss-slider">
          <Slider
            id="b5-loss-rate"
            label="Mask rate"
            min={0}
            max={30}
            step={5}
            value={rate}
            onChange={(v) => setRate(Number(v))}
            minLabel="0%"
            maxLabel="30%"
            valueText={`${rate}% mask rate, ${n} ${n === 1 ? "slot" : "slots"} punched, mean loss ${meanText}`}
          />
        </div>
        <div className="b5-loss-readouts">
          <div className="b5-loss-readout">
            <span className="b5-loss-rlabel">punched</span>
            <span className="b5-loss-rval">{n}</span>
          </div>
          <div className="b5-loss-readout b5-loss-readout-mean">
            <span className="b5-loss-rlabel">mean loss</span>
            <span className="b5-loss-rval">{meanText}</span>
            <span className="b5-loss-handnote b5-loss-handnote-mean">
              <svg viewBox="0 0 28 20" aria-hidden="true" focusable="false">
                <RoughPaths paths={NOTE_ARROW} />
              </svg>
              0% → —
            </span>
          </div>
        </div>
      </div>

      <div className="b5-loss-detail">
        <div key={selected} className="b5-loss-detailin">
          <div className="b5-loss-detailmain">
            <div className="b5-loss-detailhead">
              <span className="b5-loss-detailslot">
                slot {selected} · {TOKENS[selected]}
              </span>
              <span className={`b5-loss-statustag${selPunched ? " b5-is-punched" : ""}`}>
                {selPunched ? "punched" : "not counted"}
              </span>
            </div>
            <div className="b5-loss-detailvals">
              <div className="b5-loss-dval">
                <span className="b5-loss-dlabel">target p</span>
                <span className="b5-loss-dnum">{TARGET_P[selected].toFixed(3)}</span>
              </div>
              <div className="b5-loss-dval">
                <span className="b5-loss-dlabel">loss −ln(p)</span>
                <span className="b5-loss-dnum">{LOSS[selected].toFixed(3)}</span>
              </div>
            </div>
          </div>
          {selected === 6 && (
            <div className="b5-loss-cands">
              <div className="b5-loss-candsgrid">
                {CANONICAL.tokens.map((tok, i) => (
                  <span key={tok} className="b5-loss-cand">
                    {tok} {CANON_PROBS[i].toFixed(3)}
                  </span>
                ))}
              </div>
              <div className="b5-loss-candnote">
                <svg viewBox="0 0 26 20" aria-hidden="true" focusable="false">
                  <RoughPaths paths={CAND_ARROW} />
                </svg>
                <MarginNote tone="pencil">slot 6 = canonical fill-in</MarginNote>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="b5-loss-farewrap">
        <h3 className="b5-loss-faretitle">fare table · per slot</h3>
        <div className="b5-loss-fare" role="table" aria-label="fare table, per slot">
          <div className="b5-loss-farerow b5-loss-fareheadrow" role="row">
            <span className="b5-loss-fsl" role="columnheader">
              slot
            </span>
            <span className="b5-loss-ftok" role="columnheader">
              token
            </span>
            <span className="b5-loss-fp" role="columnheader">
              target p
            </span>
            <span className="b5-loss-floss" role="columnheader">
              loss −ln(p)
            </span>
            <span className="b5-loss-fcount" role="columnheader">
              count
            </span>
          </div>
          {TOKENS.map((tok, i) => {
            const isPunched = punchedSet.has(i);
            return (
              <div
                key={i}
                className={`b5-loss-farerow${isPunched ? " b5-is-punched" : ""}${selected === i ? " b5-is-selected" : ""}`}
                role="row"
              >
                <span className="b5-loss-fsl" role="cell">
                  {i}
                </span>
                <span className="b5-loss-ftok" role="cell">
                  {tok}
                </span>
                <span className="b5-loss-fp" role="cell">
                  <span className="b5-sr">target p </span>
                  {TARGET_P[i].toFixed(3)}
                </span>
                <span className="b5-loss-floss" role="cell">
                  <span className="b5-sr">loss </span>
                  {LOSS[i].toFixed(3)}
                </span>
                <span className="b5-loss-fcount" role="cell">
                  {isPunched && (
                    <svg className="b5-loss-fhole" viewBox="0 0 12 12" aria-hidden="true" focusable="false">
                      <circle cx="6" cy="6" r="4.3" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.4" />
                      <path d="M6 6 L10 4.3 L9.2 7.1 Z" fill="#FBF7EE" />
                    </svg>
                  )}
                  <span className={isPunched ? "b5-loss-fstatus" : "b5-loss-fstatus b5-is-muted"}>
                    {isPunched ? "punched" : "not counted"}
                  </span>
                </span>
              </div>
            );
          })}
        </div>
        <div className="b5-loss-farenote">
          <svg viewBox="0 0 24 20" aria-hidden="true" focusable="false">
            <RoughPaths paths={FARE_ARROW} />
          </svg>
          <MarginNote tone="pencil">probability computed ≠ loss paid</MarginNote>
        </div>
      </div>

      <section className="b5-loss-check" aria-label="Check yourself">
        <p className="b5-loss-prompt">This 3-slot slip has one punched slot. Tap the slot that pays the loss.</p>
        <div className="b5-loss-checkslipwrap">
          <svg
            className="b5-loss-checksketch"
            viewBox="0 0 364 108"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <Sketch paths={CHECK_EDGE_PATHS} />
          </svg>
          <div className="b5-loss-checkrow">
            {CHECK_SLOTS.map((slot, idx) => (
              <button
                key={slot.token}
                type="button"
                className={`b5-loss-checkticket${slot.punched ? " b5-is-punched" : ""}`}
                style={{ "--b5-loss-i": idx } as CSSProperties}
                aria-label={`slot ${idx} ${slot.token}, target probability ${slot.p.toFixed(3)}, ${
                  slot.punched ? "punched" : "not counted"
                }`}
                onClick={() => onCheck(idx)}
              >
                <HoleMark index={idx} solid={slot.punched} className="b5-loss-checkhole" />
                <span className="b5-loss-checktok" aria-hidden="true">
                  {slot.token}
                </span>
                <span className="b5-loss-checkp" aria-hidden="true">
                  target p {slot.p.toFixed(3)}
                </span>
                {slot.punched && (
                  <span className="b5-loss-tag b5-loss-checktag" aria-hidden="true">
                    slot 1
                  </span>
                )}
                {idx === 1 && checkPick === 1 && (
                  <svg className="b5-loss-tickstamp" viewBox="0 0 56 56" aria-hidden="true" focusable="false">
                    <Sketch paths={TICK_RING} />
                    <path
                      d="M16 29 L24.5 38 L41 17"
                      fill="none"
                      stroke="#275A3A"
                      strokeWidth="3.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                )}
              </button>
            ))}
          </div>
        </div>
        {checkPick !== null && (
          <div className="b5-loss-feedbackwrap">
            <p className={`b5-loss-feedback ${checkPick === 1 ? "b5-is-good" : "b5-is-nudge"}`}>
              {checkFeedback}
            </p>
            <p className={`b5-loss-reveal ${checkPick === 1 ? "b5-is-ink" : "b5-is-pencil"}`}>{REVEAL}</p>
          </div>
        )}
      </section>

      <CodeBlock code={MLM_CODE} label="mlm_loss.py" output={MLM_OUT} className="b5-loss-code" />
    </div>
  );
}
