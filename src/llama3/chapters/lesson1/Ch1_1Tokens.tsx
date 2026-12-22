import { useEffect, useRef, useState } from "react";
import { CodeBlock } from "../../../gpt2/kit/CodeBlock";
import { Py } from "../../../gpt2/kit/ui";
import { roughLine, roughRect } from "../../../lib/rough";
import { usePrefersReducedMotion } from "../../../home/useReducedMotion";
import { LLAMA3_8B, TINY, fmt } from "../../data";
import {
  BPE_MERGES_CODE,
  BPE_OUTPUT,
  BPE_TRACE,
  CHECK_TILES,
  SPECIALS,
  RoughPaths,
  TickMark,
  Tok,
  disp,
  type QueueTag,
} from "./parts";
import "./lesson.css";

const ROW_META = [
  { word: " shells", count: "×3" },
  { word: " shells", count: "×3" },
  { word: " shells", count: "×3" },
  { word: " kelp", count: "×2" },
  { word: " kelp", count: "×2" },
  { word: " sand", count: "×1" },
  { word: " sails", count: "×1" },
] as const;

const BODY_PATHS = roughRect(3, 3, 602, 430, {
  seed: "ll11-body",
  stroke: "#8a7b64",
  strokeWidth: 1.6,
  roughness: 1.5,
});

const SLOT_PATHS = [
  ...roughRect(4, 5, 46, 24, { seed: "ll11-slot", fill: "#e2c171", stroke: "#23201c", strokeWidth: 1.6, roughness: 1.2 }),
  ...roughLine(13, 17, 41, 17, { seed: "ll11-slot-line", stroke: "#23201c", strokeWidth: 3, roughness: 0.9 }),
];

const PRESS_PATHS = roughRect(2, 2, 80, 11, {
  seed: "ll11-press",
  fill: "#e2c171",
  stroke: "#23201c",
  strokeWidth: 1.5,
  roughness: 1.1,
});

const STEP0_STATUS = "Merge 1 of 6. Tap the busiest pair in the index.";
const REVEAL_TEXT =
  "<|eot_id|> (128009) ends a chat turn. <|end_of_text|> (128001) closes the whole document.";

export default function Ch1_1Tokens() {
  const reduce = usePrefersReducedMotion();
  const [step, setStep] = useState(0);
  const [sceneStatus, setSceneStatus] = useState(STEP0_STATUS);
  const [lastWinner, setLastWinner] = useState<QueueTag | null>(null);
  const [dip, setDip] = useState<{ key: string; tick: number } | null>(null);
  const [instant, setInstant] = useState(false);

  const [checkPick, setCheckPick] = useState<string | null>(null);
  const [solved, setSolved] = useState(false);
  const [checkTick, setCheckTick] = useState(0);

  const firstTagRef = useRef<HTMLButtonElement>(null);
  const doneRef = useRef<HTMLDivElement>(null);
  const wantFocus = useRef(false);

  const trace = BPE_TRACE;
  const done = step >= 6;
  const current = trace.steps[Math.min(step, 5)];
  const rows = done ? trace.finalRows : current.rows;
  const queue = done ? [] : current.queue;
  const totalMerges = 6;

  useEffect(() => {
    if (!wantFocus.current) return;
    wantFocus.current = false;
    if (done) doneRef.current?.focus();
    else firstTagRef.current?.focus();
  }, [step, done]);

  const pickTag = (tag: QueueTag) => {
    if (done) return;
    setInstant(false);
    if (tag.merged === current.winner.merged) {
      const nextStep = step + 1;
      setLastWinner(tag);
      setDip(null);
      setStep(nextStep);
      setSceneStatus(trace.steps[step].feedback);
      wantFocus.current = true;
    } else {
      const top = current.winner;
      const nudge =
        tag.count < top.count
          ? `${disp(tag.merged)} has ${tag.count}; ${disp(top.merged)} has ${top.count}. Pick the busiest.`
          : `Tied at ${tag.count} — ${disp(top.merged)} comes first in the index.`;
      setSceneStatus(nudge);
      setDip({ key: tag.merged, tick: (dip?.tick ?? 0) + 1 });
    }
  };

  const newStrip = () => {
    setStep(0);
    setLastWinner(null);
    setDip(null);
    setInstant(true);
    setSceneStatus(STEP0_STATUS);
  };

  const tapTile = (tok: string, correct: boolean | undefined) => {
    setCheckPick(tok);
    if (correct) setSolved(true);
    setCheckTick((t) => t + 1);
  };

  const pickedTile = CHECK_TILES.find((t) => t.tok === checkPick);
  const activeNudge = !solved && pickedTile && !pickedTile.correct ? pickedTile.nudge : null;
  const checkAnnouncement = solved ? REVEAL_TEXT : activeNudge ?? "";

  return (
    <div className={`ll1-root ll1-c11${reduce ? " ll1-11-no-motion" : ""}${instant ? " ll1-is-instant" : ""}`}>
      <p className="ll1-hand-line">Run the merge queue: tap the busiest pair.</p>

      <section className="ll1-11-machine" aria-label="Punch-card label maker with merge queue">
        <RoughPaths
          paths={BODY_PATHS}
          viewBox="0 0 608 436"
          preserveAspectRatio="none"
          nonScaling
          className="ll1-11-body-art"
        />

        <div className="ll1-11-top">
          <div className="ll1-11-feed">
            <RoughPaths paths={SLOT_PATHS} viewBox="0 0 54 34" className="ll1-11-slot" />
            <div className="ll1-11-feed-note">
              <svg aria-hidden="true" focusable="false" viewBox="0 0 34 34" className="ll1-11-feed-arrow">
                <path d="M4 5 C 10 18, 18 24, 29 27" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" />
                <path d="M22 20 29 27 20 29" fill="none" stroke="#2f5d8c" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>pieces feed in here</span>
            </div>
          </div>

          <div className="ll1-11-counters">
            <span className="ll1-11-counter">merges done: {step} / {totalMerges}</span>
            <span className="ll1-11-counter-sep" aria-hidden="true">·</span>
            <span className="ll1-11-counter">
              piece types: {done ? trace.finalTypes : `${trace.initialTypes} → ${trace.finalTypes}`}
            </span>
          </div>

          <button type="button" className="ll1-11-reset" onClick={newStrip}>
            New strip
          </button>
        </div>

        <div className="ll1-11-press-track" aria-hidden="true">
          <div
            className="ll1-11-press"
            style={{ left: `calc(${(step / 6) * 100}% - ${(step / 6) * 84}px)` }}
          >
            <RoughPaths
              paths={PRESS_PATHS}
              viewBox="0 0 84 15"
              preserveAspectRatio="none"
              nonScaling
              className="ll1-11-press-art"
            />
          </div>
        </div>

        <div className="ll1-11-strip" role="group" aria-label="Punch-card strip, seven word rows">
          <div className="ll1-11-row-group">
            <div className="ll1-11-row-group-rows">
              {rows.slice(0, 3).map((pieces, ri) => (
                <StripRow key={`${step}-${ri}`} step={step} ri={ri} pieces={pieces} />
              ))}
            </div>
            <div className="ll1-11-copies" aria-hidden="true">
              <span className="ll1-11-copies-bar" />
              <span className="ll1-11-copies-label">3 copies fuse</span>
            </div>
          </div>
          {rows.slice(3).map((pieces, i) => (
            <StripRow key={`${step}-${i + 3}`} step={step} ri={i + 3} pieces={pieces} />
          ))}
        </div>

        {done && <p className="ll1-11-stay">␣kelp, ␣sand, ␣sails stay split</p>}

        <p className="ll1-11-plate">Tap the busiest pair. Tie? First in the index.</p>

        <div className="ll1-11-rack">
          <div className="ll1-11-rack-head">
            <span className="ll1-11-rack-plate">index order — count in the corner</span>
            {lastWinner && (
              <span className="ll1-11-lastwin" aria-hidden="true">
                <svg focusable="false" viewBox="0 0 18 18" className="ll1-11-redtick">
                  <path d="M3 10 7 14 15 4" fill="none" stroke="#c8462f" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                {disp(lastWinner.a)} + {disp(lastWinner.b)}
              </span>
            )}
          </div>

          {!done ? (
            <div className="ll1-11-queue">
              {queue.map((tag, idx) => {
                const dipping = dip?.key === tag.merged;
                return (
                  <button
                    key={`${step}-${tag.merged}`}
                    ref={idx === 0 ? firstTagRef : undefined}
                    type="button"
                    className={`ll1-11-tag${dipping ? " ll1-is-picked-wrong" : ""}`}
                    aria-label={`${disp(tag.a)} + ${disp(tag.b)}, count ${tag.count}`}
                    onClick={() => pickTag(tag)}
                  >
                    <span
                      key={dipping ? `dip-${dip?.tick}` : "steady"}
                      className={`ll1-11-tag-inner${dipping ? " ll1-is-dipping" : ""}`}
                    >
                      <span className="ll1-11-tag-pair">
                        {disp(tag.a)} + {disp(tag.b)}
                      </span>
                      <span className="ll1-11-tag-count" aria-hidden="true">
                        {tag.count}
                      </span>
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="ll1-11-done" ref={doneRef} tabIndex={-1} aria-label="Six merges done">
              <span className="ll1-11-donestamp">
                <TickMark />
                six merges done
              </span>
              <div className="ll1-11-encode">
                <span className="ll1-11-encode-tape" aria-hidden="true" />
                <span className="ll1-11-encode-src">&quot; shells sand&quot;</span>
                <span className="ll1-11-encode-arrow" aria-hidden="true">→</span>
                <span className="ll1-11-encode-out">{trace.encoded.map(disp).join(" | ")}</span>
                <span className="ll1-11-encode-meta">
                  · {" shells sand".length} bytes → {trace.encoded.length} pieces
                </span>
              </div>
            </div>
          )}
        </div>

        <p className="ll1-11-feedback" aria-live="polite">
          <span key={`${step}-${sceneStatus}`}>{sceneStatus}</span>
        </p>
      </section>

      <section className="ll1-11-shelf" aria-label="Brass stamp shelf: special tokens">
        <h2 className="ll1-11-shelf-head">special tokens · IDs 128,000–128,255</h2>
        <div className="ll1-11-shelf-grid">
          {SPECIALS.map((s) => (
            <div key={s.id} className="ll1-11-stamp-tile">
              <span className="ll1-11-stamp-tok">{s.tok}</span>
              <span className="ll1-11-stamp-id">{s.id}</span>
            </div>
          ))}
        </div>
        <div className="ll1-11-ledge" aria-hidden="true" />
        <p className="ll1-11-shelf-plate">
          {fmt(LLAMA3_8B.vocab)} = 128,000 base + 256 special
        </p>
        <p className="ll1-11-shelf-sub">base = 100,000 tiktoken + 28,000 non-English</p>
        <p className="ll1-11-compress">3.94 chars/token on an English sample, up from Llama 2&apos;s 3.17</p>
        <p className="ll1-11-labnote">
          <span className="ll1-11-tape" aria-hidden="true" />
          Our Tiny Llama lab reads raw bytes ({TINY.vocab} pieces), so training fits on a laptop.
        </p>
      </section>

      <section className="ll1-11-check" aria-label="Check yourself: which special token ends a chat turn?">
        <p className="ll1-11-check-prompt">Which special token ends a chat turn? Tap its stamped tile.</p>
        <div className={`ll1-11-tray${activeNudge ? " ll1-has-nudge" : ""}`}>
          {CHECK_TILES.map((tile, idx) => {
            const picked = checkPick === tile.tok;
            const showStamp = solved && tile.correct;
            return (
              <div key={tile.id} className="ll1-11-tile-slot">
                <button
                  type="button"
                  className={`ll1-11-check-tile${picked ? " ll1-is-picked" : ""}${showStamp ? " ll1-is-correct" : ""}`}
                  aria-pressed={picked}
                  onClick={() => tapTile(tile.tok, tile.correct)}
                >
                  <span className="ll1-11-check-tok">{tile.tok}</span>
                  <span className="ll1-11-check-id">{tile.id}</span>
                  {showStamp && (
                    <span className="ll1-11-check-stamp" aria-hidden="true">
                      <TickMark />
                    </span>
                  )}
                </button>
                {picked && activeNudge && (
                  <div className={`ll1-11-nudge ll1-11-note-${idx}`}>
                    <svg aria-hidden="true" focusable="false" viewBox="0 0 26 30" className="ll1-11-nudge-arrow">
                      <path d="M5 27 C 9 20, 12 13, 14 5" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" />
                      <path d="M8 10 14 3 20 10" fill="none" stroke="#6e675e" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                    <span className="ll1-11-nudge-text">{activeNudge}</span>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {solved && (
          <p className="ll1-11-reveal">
            <TickMark />
            <span>
              <Tok>{"<|eot_id|>"}</Tok> (128009) ends a chat turn. <Tok>{"<|end_of_text|>"}</Tok>{" "}
              (128001) closes the whole document.
            </span>
          </p>
        )}

        <div className="ll1-sr-only" aria-live="polite">
          <span key={checkTick}>{checkAnnouncement}</span>
        </div>
      </section>

      <div className="ll1-prose">
        <p>
          BPE starts from bytes and fuses the most frequent neighbouring pair, six times. Ties go to
          the alphabetically first pair.
        </p>
        <p>
          Llama 3&apos;s shelf holds {fmt(LLAMA3_8B.vocab)} pieces: 128,000 base tokens (100,000
          tiktoken plus 28,000 for non-English) and 256 special tokens, IDs 128,000–128,255. On an
          English sample it averages 3.94 characters per token, up from Llama 2&apos;s 3.17.
        </p>
        <p className="ll1-bridge">Pieces become ids. Next: the shapes those ids ride in.</p>
      </div>

      <section className="ll1-code" aria-label="Python: byte-level BPE merge queue">
        <CodeBlock label="bpe.py" code={BPE_MERGES_CODE} output={BPE_OUTPUT} highlightLines={[13, 16]} />
        <ul className="ll1-points">
          <li>
            <Py>{'pair = min(counts, key=lambda p: (-counts[p], "".join(p)))'}</Py> — highest count
            wins; ties go to the alphabetically first pair.
          </li>
          <li>
            <Py>for pair, _ in merges: enc = fuse(enc, pair)</Py> — encoding replays the same six
            fusions in rank order.
          </li>
        </ul>
      </section>
    </div>
  );
}

function StripRow({ step, ri, pieces }: { step: number; ri: number; pieces: string[] }) {
  const meta = ROW_META[ri];
  return (
    <div className="ll1-11-row">
      <span className="ll1-11-row-label">
        <span className="ll1-11-row-word">{disp(meta.word)}</span>
        <span className="ll1-11-row-count">{meta.count}</span>
      </span>
      <span className="ll1-11-cells">
        {pieces.map((piece, ci) => (
          <span
            key={`${step}-${ri}-${ci}-${piece}`}
            className={`ll1-11-cell${piece.length > 1 ? " ll1-is-fused" : ""}${piece === " " ? " ll1-is-space" : ""}`}
            style={{ animationDelay: `${ci * 60}ms` }}
          >
            {disp(piece)}
          </span>
        ))}
      </span>
    </div>
  );
}
