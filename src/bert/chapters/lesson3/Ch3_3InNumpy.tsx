import { useEffect, useState } from "react";
import { Swoosh } from "../../../components/Doodle";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { MarginNote, ShapeTag } from "../../../gpt2/kit/ui";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { ATTENTION_CODE, ATTENTION_OUT, NONBLANK, STAGE_BY_LINE } from "./parts";
import "./lesson.css";

const STAGE_TAGS = ["project", "scores", "mask + softmax", "mix + merge"] as const;
type StageTag = (typeof STAGE_TAGS)[number];

const FLAPS = [
  { id: "A", code: "(1 - mask)[:, None, None, :] * -1e9" },
  { id: "B", code: "np.triu(np.ones((T, T))) * -1e9" },
  { id: "C", code: "mask * -1e9" },
] as const;
type FlapId = (typeof FLAPS)[number]["id"];

const NUDGES: Record<"B" | "C", string> = {
  B: "That's a future mask. BERT hides padding, not later tokens.",
  C: "mask * -1e9 hits the real tokens (mask 1) and lets the pads through. Flip it: (1 - mask).",
};
const CORRECT =
  "Yes — (1 - mask) is 1 only at pad keys, so -1e9 sinks them and softmax gives them 0.0.";
const REVEAL =
  "(1 - mask)[:, None, None, :] * -1e9 — zeros the real keys, kills the pad keys, broadcasts over batch, heads and queries.";

function navLineOf(line: number): number {
  if (line === 2) return 1;
  if (line === 15) return 14;
  return line;
}

function nextNonBlank(line: number): number {
  const nav = navLineOf(line);
  const idx = NONBLANK.indexOf(nav);
  if (idx < 0 || idx >= NONBLANK.length - 1) return nav;
  return NONBLANK[idx + 1];
}

function activeTagFor(stage: string): StageTag | null {
  if (stage === "project") return "project";
  if (stage === "scores") return "scores";
  if (stage === "mask") return "mask + softmax";
  if (stage === "mix") return "mix + merge";
  return null;
}

export default function Ch3_3InNumpy() {
  const reduced = usePrefersReducedMotion();
  const [line, setLine] = useState(14);
  const [playing, setPlaying] = useState(false);
  const [picked, setPicked] = useState<FlapId | null>(null);
  const [solved, setSolved] = useState(false);
  const [announceKey, setAnnounceKey] = useState(0);

  const stage = STAGE_BY_LINE[line];
  const activeTag = activeTagFor(stage.stage);
  const navLine = navLineOf(line);
  const index = NONBLANK.indexOf(navLine);
  const prevLine = index > 0 ? NONBLANK[index - 1] : null;
  const nextLine = index >= 0 && index < NONBLANK.length - 1 ? NONBLANK[index + 1] : null;

  useEffect(() => {
    if (reduced) setPlaying(false);
  }, [reduced]);

  useEffect(() => {
    if (reduced || !playing) return;
    const id = window.setInterval(() => {
      setLine((prev) => nextNonBlank(prev));
    }, 700);
    return () => window.clearInterval(id);
  }, [playing, reduced]);

  useEffect(() => {
    if (playing && line === 25) setPlaying(false);
  }, [playing, line]);

  const handleLine = (n: number) => {
    setPlaying(false);
    setLine(n);
  };

  const goPrev = () => {
    if (prevLine === null) return;
    setPlaying(false);
    setLine(prevLine);
  };

  const goNext = () => {
    if (nextLine === null) return;
    setPlaying(false);
    setLine(nextLine);
  };

  const togglePlay = () => {
    if (reduced) return;
    if (playing) {
      setPlaying(false);
      return;
    }
    if (line === 25) {
      setLine(1);
      setPlaying(true);
      return;
    }
    setPlaying(true);
  };

  const pick = (id: FlapId) => {
    setPicked(id);
    if (id === "A") setSolved(true);
    setAnnounceKey((k) => k + 1);
  };

  const feedback = picked === null ? null : picked === "A" ? CORRECT : NUDGES[picked];

  return (
    <section className="b3-numpy" aria-label="Bidirectional attention in NumPy">
      <p className="b3-copy b3-numpy-copy">
        Here is bidirectional attention in one function. Project q, k and v; split into four heads;
        score every pair; turn each row into weights; mix the values; stitch the heads back and mix
        with Wo. The only mask is for padding — no future cells,{" "}
        <Swoosh seed="b3-numpy-swoosh" color="#2F5D8C">
          no curtain
        </Swoosh>
        .
      </p>

      <div className="b3-numpy-work">
        <div className="b3-numpy-board">
          <div className="b3-numpy-boardhead">
            <span className="b3-numpy-boardtitle">bert_attention · split-flap board</span>
            <MarginNote tone="pencil" className="b3-numpy-click">
              click a line
            </MarginNote>
          </div>
          <CodeBlock
            label="attention.py"
            code={ATTENTION_CODE}
            activeLine={line}
            onLineClick={handleLine}
            output={ATTENTION_OUT}
          />
          <div className="b3-numpy-notes">
            <div className="b3-numpy-note b3-numpy-note-mask">
              <svg viewBox="0 0 24 14" aria-hidden="true" focusable="false">
                <path d="M2 11 C 10 3, 16 3, 22 7 M16 2 L22 7 L16 12" fill="none" stroke="#2F5D8C" strokeWidth="1.4" strokeLinecap="round" />
              </svg>
              <MarginNote tone="blue">mask pad keys, not the future</MarginNote>
            </div>
            <div className="b3-numpy-note b3-numpy-note-shape">
              <MarginNote tone="pencil">(B, H, T, D) → (B, T, C)</MarginNote>
            </div>
            <div className="b3-numpy-note b3-numpy-note-demo">
              <svg viewBox="0 0 18 24" aria-hidden="true" focusable="false">
                <path d="M4 3 V21 M4 3 C 11 3, 11 11, 4 11 M4 11 C 13 11, 13 21, 4 21" fill="none" stroke="#6E675E" strokeWidth="1.5" strokeLinecap="round" />
              </svg>
              <MarginNote tone="pencil">demo lines re-run the same function</MarginNote>
            </div>
          </div>
        </div>

        <div className="b3-numpy-tensor" aria-live="off">
          <div className="b3-numpy-tensorhead">
            <span className="b3-numpy-stagehead">{stage.heading}</span>
            <span className="b3-numpy-linetag">line {line}</span>
          </div>
          <div className="b3-numpy-stagetags">
            {STAGE_TAGS.map((tag) => (
              <span key={tag} className={`b3-numpy-stagetag${activeTag === tag ? " is-active" : ""}`}>
                {tag}
              </span>
            ))}
          </div>
          <div className="b3-numpy-block">
            <span className="b3-numpy-blocklabel">shape</span>
            <div className="b3-numpy-shapes">
              {stage.shapes.map((shape) => (
                <ShapeTag key={shape}>{shape}</ShapeTag>
              ))}
            </div>
          </div>
          <div className="b3-numpy-block">
            <span className="b3-numpy-blocklabel">first values</span>
            <div className="b3-numpy-values">
              {stage.lines.map((text) => (
                <code key={text}>{text}</code>
              ))}
            </div>
          </div>
        </div>

        <div className="b3-numpy-controls">
          <button type="button" className="b3-numpy-nav" disabled={prevLine === null} onClick={goPrev}>
            Back
          </button>
          <button type="button" className="b3-numpy-nav" disabled={nextLine === null} onClick={goNext}>
            Next
          </button>
          {!reduced && (
            <button
              type="button"
              className="b3-numpy-play"
              aria-pressed={playing}
              aria-label={playing ? "Stop playing" : "Play line-by-line walk"}
              onClick={togglePlay}
            >
              Play
            </button>
          )}
        </div>
      </div>

      <div className="b3-numpy-slip">
        <div className="b3-numpy-sliphead">
          <span className="b3-numpy-sliplabel">line 10</span>
          <span className="b3-numpy-onlypads">
            <MarginNote tone="pencil">only pads are hidden</MarginNote>
            <svg viewBox="0 0 26 16" aria-hidden="true" focusable="false">
              <path d="M2 13 C 10 3, 16 3, 23 8 M16 3 L23 8 L15 12" fill="none" stroke="#6E675E" strokeWidth="1.4" strokeLinecap="round" />
            </svg>
          </span>
        </div>
        <div className="b3-numpy-slipcode">
          <code>scores = scores +</code>
          <span className="b3-numpy-blank" aria-hidden="true">
            <span className="b3-numpy-hinge" />
          </span>
        </div>
        <p className="b3-numpy-prompt">Line 10 hides the padding. Which flap belongs in the blank?</p>
        <div className="b3-numpy-flaps" role="group" aria-label="Choose the missing flap for line 10">
          {FLAPS.map((flap) => {
            const showTick = solved && flap.id === "A";
            const showUnderline = picked === flap.id && flap.id !== "A";
            return (
              <button
                key={flap.id}
                type="button"
                className={`b3-numpy-flap${picked === flap.id ? " is-picked" : ""}${
                  showTick ? " is-correct" : ""
                }${showUnderline ? " is-nudge" : ""}`}
                aria-pressed={picked === flap.id}
                onClick={() => pick(flap.id)}
              >
                <span className="b3-numpy-flaptag">{flap.id}</span>
                <code>{flap.code}</code>
                {showTick && (
                  <span className="b3-numpy-flaptick" aria-hidden="true">
                    <svg viewBox="0 0 28 28" focusable="false">
                      <path d="M5 15 L11 21 L23 6" fill="none" stroke="#2F7A55" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </span>
                )}
                {showUnderline && <span className="b3-numpy-flapunderline" aria-hidden="true" />}
              </button>
            );
          })}
        </div>
        <div className="b3-numpy-result">
          <div role="status" aria-live="polite" aria-atomic="true">
            {feedback && (
              <p
                key={`${picked}-${announceKey}`}
                className={`b3-numpy-feedback${picked === "A" ? " is-good" : " is-nudge"}`}
              >
                <span>{feedback}</span>
                {picked === "A" && (
                  <span className="b3-numpy-stamp">
                    <svg viewBox="0 0 26 26" aria-hidden="true" focusable="false">
                      <path d="M4 14 L10 20 L22 5" fill="none" stroke="#2F7A55" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                    stamped
                  </span>
                )}
              </p>
            )}
          </div>
          {solved && <p className="b3-numpy-reveal">{REVEAL}</p>}
        </div>
      </div>
    </section>
  );
}
