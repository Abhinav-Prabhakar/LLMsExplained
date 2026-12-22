import { useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Toggle } from "../../../components/Toggle";
import { MarginNote, Py } from "../../../gpt2/kit/ui";
import { roughArrow, roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import type { Frame, Mode, SegmentCheckResult } from "./parts";
import {
  CHECK_FRAMES,
  SEGMENT_CORRECT,
  SEGMENT_REVEAL,
  evaluateSegmentCheck,
  framesFor,
  readoutLine,
  readoutSeg,
} from "./parts";
import "./lesson.css";

const ONE_SEQUENCE_CODE = `import numpy as np

ids  = np.array([101, 1996, 4937, 102, 2009, 7771, 102])   # [CLS] the cat [SEP] it slept [SEP]
segs = np.array([0, 0, 0, 0, 1, 1, 1])                      # sentence A / sentence B
pos  = np.arange(len(ids))                                  # 0..6
mask = np.ones(len(ids), dtype=int)                         # 1 = real token
print(ids.shape, segs, pos)
print(mask, mask.sum())`;

const ONE_SEQUENCE_OUT = `(7,) [0 0 0 0 1 1 1] [0 1 2 3 4 5 6]
[1 1 1 1 1 1 1] 7`;

const READOUT_FIELDS = ["token", "id", "segment", "position", "mask"] as const;

const GLASS_EDGE = roughRect(2, 2, 572, 176, {
  seed: "b1-12-glass",
  stroke: "#6E675E",
  strokeWidth: 1.3,
  roughness: 1.5,
});
const SLIP_RULE = roughLine(6, 2, 238, 1, {
  seed: "b1-12-slip-rule",
  stroke: "#6E675E",
  strokeWidth: 1.2,
  roughness: 1.4,
});
const NOTE_ARROW = roughArrow(30, 5, 6, 20, {
  seed: "b1-12-note-arrow",
  stroke: "#2F5D8C",
  strokeWidth: 1.7,
});
const NUDGE_ARROW = roughArrow(6, 18, 26, 4, {
  seed: "b1-12-nudge-arrow",
  stroke: "#6E675E",
  strokeWidth: 1.6,
});

function PencilPaths({ paths }: { paths: ReturnType<typeof roughLine> }) {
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

export default function Ch1_2OneSequence() {
  const reduced = usePrefersReducedMotion();

  const [mode, setMode] = useState<Mode>("pair");
  const [pad, setPad] = useState(true);
  const [selected, setSelected] = useState(4);

  const frames = framesFor(mode, pad);
  const current: Frame = frames[Math.min(selected, frames.length - 1)];

  const [picked, setPicked] = useState<number[]>([]);
  const [feedback, setFeedback] = useState("");
  const [solved, setSolved] = useState(false);
  const [problemSlot, setProblemSlot] = useState<number | null>(null);
  const [announceKey, setAnnounceKey] = useState(0);

  const applyMode = (next: Mode) => {
    if (next === mode) return;
    const nextFrames = framesFor(next, pad);
    setMode(next);
    setSelected((s) => Math.min(s, nextFrames.length - 1));
  };

  const applyPad = (next: boolean) => {
    const nextFrames = framesFor(mode, next);
    setPad(next);
    setSelected((s) => Math.min(s, nextFrames.length - 1));
  };

  const toggleSlot = (slot: number) => {
    setPicked((prev) => (prev.includes(slot) ? prev.filter((s) => s !== slot) : [...prev, slot]));
    setFeedback("");
    setSolved(false);
    setProblemSlot(null);
  };

  const stampIt = () => {
    const result: SegmentCheckResult = evaluateSegmentCheck(picked);
    if (result.kind === "correct") {
      setFeedback(`${SEGMENT_CORRECT} ${SEGMENT_REVEAL}`);
      setSolved(true);
      setProblemSlot(null);
    } else {
      setFeedback(result.text);
      setSolved(false);
      setProblemSlot(result.slot);
    }
    setAnnounceKey((k) => k + 1);
  };

  const readoutValue = (label: (typeof READOUT_FIELDS)[number]): string => {
    switch (label) {
      case "token":
        return current.token;
      case "id":
        return String(current.id);
      case "segment":
        return readoutSeg(current);
      case "position":
        return String(current.position);
      case "mask":
        return String(current.mask);
    }
  };

  return (
    <section className={`b1-12${reduced ? " b1-12-reduced" : ""}`} aria-label="One row">
      <div className="b1-12-controls">
        <div className="b1-12-seg" role="group" aria-label="Sequence mode">
          <button
            type="button"
            className="b1-12-segbtn"
            aria-pressed={mode === "single"}
            onClick={() => applyMode("single")}
          >
            Single
          </button>
          <button
            type="button"
            className="b1-12-segbtn"
            aria-pressed={mode === "pair"}
            onClick={() => applyMode("pair")}
          >
            Pair
          </button>
        </div>
        <div className="b1-12-padwrap">
          <span className="b1-12-padlabel" aria-hidden="true">
            Pad to 12
          </span>
          <Toggle
            id="b1-12-pad"
            label="Pad to 12"
            checked={pad}
            onChange={applyPad}
            offText="Off"
            onText="On"
          />
        </div>
      </div>

      <div className="b1-12-table">
        <svg
          className="b1-12-glass"
          viewBox="0 0 576 180"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <PencilPaths paths={GLASS_EDGE} />
        </svg>

        <div className="b1-12-keyrow">
          <div className="b1-12-key" aria-hidden="true">
            <span>seg</span>
            <span>pos</span>
          </div>
          <div className="b1-12-boundary">
            <svg className="b1-12-note-arrow" viewBox="0 0 36 26" aria-hidden="true" focusable="false">
              <PencilPaths paths={NOTE_ARROW} />
            </svg>
            <MarginNote tone="blue">[CLS] at 0, [SEP] after each</MarginNote>
          </div>
        </div>

        <div key={`${mode}-${pad}`} className="b1-12-strip">
          {frames.map((f) => {
            const bcol = mode === "pair" && f.slot >= 4 && f.slot <= 6;
            return (
              <div
                key={`${f.slot}-${f.token}-${f.segment}-${f.stamp}`}
                className={`b1-12-col is-${f.stamp.toLowerCase()}${bcol ? " is-bcol" : ""}${
                  f.slot === 4 ? " is-bfirst" : ""
                }${f.slot === 6 ? " is-blast" : ""}`}
              >
                <button
                  type="button"
                  className="b1-12-frame"
                  aria-pressed={selected === f.position}
                  aria-label={`slot ${f.position}: ${readoutLine(f)}`}
                  onClick={() => setSelected(f.position)}
                >
                  <span className={`b1-12-stamp is-${f.stamp.toLowerCase()}`} aria-hidden="true">
                    {f.stamp}
                  </span>
                  <span className="b1-12-token">{f.token}</span>
                </button>
                <div className="b1-12-under" aria-hidden="true">
                  <span>{f.segment}</span>
                  <span>{f.position}</span>
                </div>
                {bcol && (
                  <div className="b1-12-bbracket" aria-hidden="true">
                    {f.slot === 6 && <span className="b1-12-blabel">B</span>}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="b1-12-masknote-wrap">
        <svg className="b1-12-slip-rule" viewBox="0 0 244 6" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <PencilPaths paths={SLIP_RULE} />
        </svg>
        <MarginNote tone="pencil" className="b1-12-masknote">
          mask 1 = real token
        </MarginNote>
      </div>

      <div className="b1-12-readout" role="group" aria-label="frame readout">
        <p className="b1-12-readout-head">frame readout</p>
        <dl className="b1-12-fields">
          {READOUT_FIELDS.map((label) => (
            <div key={label} className="b1-12-field">
              <dt>{label}</dt>
              <dd key={`${current.position}-${mode}-${pad}-${label}`}>{readoutValue(label)}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="b1-12-check">
        <p className="b1-12-prompt">Tap every slot that gets segment stamp 1.</p>
        <div className="b1-12-qslipwrap">
          <div className="b1-12-qslip">
            {CHECK_FRAMES.map((f) => (
              <button
                key={f.slot}
                type="button"
                className={`b1-12-slot${problemSlot === f.slot ? " is-problem" : ""}`}
                aria-label={`slot ${f.slot}: ${f.token}`}
                aria-pressed={picked.includes(f.slot)}
                onClick={() => toggleSlot(f.slot)}
              >
                <span className="b1-12-slot-idx" aria-hidden="true">
                  {f.slot}
                </span>
                <span className="b1-12-slot-tok">{f.token}</span>
              </button>
            ))}
          </div>
          {solved && (
            <span className="b1-12-mintmark" aria-hidden="true">
              <svg viewBox="0 0 44 44" focusable="false">
                <path
                  d="M22 5 C 33 5 39 13 38 23 C 37 34 28 40 18 38 C 8 36 4 27 6 18 C 8 9 16 5 24 5"
                  fill="none"
                  stroke="#275A3A"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                />
                <path
                  d="M13 23 L19.5 29.5 L31.5 15"
                  fill="none"
                  stroke="#275A3A"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
          )}
        </div>
        <button type="button" className="b1-12-stamp-it" onClick={stampIt}>
          Stamp it
        </button>
        <div className="b1-12-feedback" role="status" aria-live="polite" aria-atomic="true">
          {feedback !== "" && (
            <p key={announceKey} className={`b1-12-fb-msg${solved ? " is-good" : " is-nudge"}`}>
              {solved ? (
                <>
                  <span>{SEGMENT_CORRECT}</span>{" "}
                  <span className="b1-12-reveal">
                    Segments: <code className="b1-12-seq">0 0 0 0 1 1 1</code> for{" "}
                    <code className="b1-12-seq">[CLS] the cat [SEP] it slept [SEP]</code>.
                  </span>
                </>
              ) : (
                <>
                  <svg className="b1-12-fb-arrow" viewBox="0 0 36 22" aria-hidden="true" focusable="false">
                    <PencilPaths paths={NUDGE_ARROW} />
                  </svg>
                  <span>{feedback}</span>
                </>
              )}
            </p>
          )}
        </div>
      </div>

      <p className="b1-12-copy">
        BERT doesn't read two sentences side by side. It packs them into one row: <Py>[CLS]</Py>,
        sentence A, <Py>[SEP]</Py>, sentence B, <Py>[SEP]</Py>. Every slot gets three labels — a
        token id, a segment stamp (0 for A, 1 for B) and a position. Short rows are padded out with{" "}
        <Py>[PAD]</Py>, and a mask tells attention which slots are real.
      </p>

      <div className="b1-code-wrap">
        <CodeBlock
          label="one_sequence.py"
          code={ONE_SEQUENCE_CODE}
          output={ONE_SEQUENCE_OUT}
        />
      </div>
    </section>
  );
}
