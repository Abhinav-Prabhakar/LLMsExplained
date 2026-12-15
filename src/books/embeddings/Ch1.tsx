import { useMemo, useState, type KeyboardEvent, type MouseEvent } from "react";
import { roughRect } from "../../lib/rough";
import {
  RACK,
  SHELF_SET,
  SP,
  TAPE,
  cutAt,
  judgeSlips,
  previewSlices,
  speak,
} from "./data";
import { Bridge, MintStamp, RoughPaths, ScissorsIcon, WithNotches } from "./parts";
import "./book.css";

const INITIAL_LIVE =
  "Scissors at the start. Move along the tape, snip at gaps, then cut the tape.";

function classify(slice: string): "on" | "off" | "empty" {
  if (slice === "") return "empty";
  return SHELF_SET.has(slice) ? "on" : "off";
}

function PreviewSlice({ slice }: { slice: string }) {
  const kind = classify(slice);
  if (kind === "empty") return <span className="b2-ch1-pv-empty">—</span>;
  return (
    <span className={`b2-ch1-pv-slice is-${kind}`}>
      <WithNotches text={slice} />
      <span className="b2-ch1-pv-mark" aria-hidden="true">
        {kind === "on" ? "✓" : "…"}
      </span>
    </span>
  );
}

export default function Ch1() {
  const [cursor, setCursor] = useState(0);
  const [ticks, setTicks] = useState<Set<number>>(() => new Set());
  const [cutDone, setCutDone] = useState(false);
  const [cutKey, setCutKey] = useState("");
  const [slips, setSlips] = useState<string[]>([]);
  const [cutCount, setCutCount] = useState(0);
  const [feedback, setFeedback] = useState("");
  const [nudge, setNudge] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);
  const [orderOk, setOrderOk] = useState(false);
  const [checkPick, setCheckPick] = useState<string | null>(null);
  const [checkTick, setCheckTick] = useState(0);

  const tickList = useMemo(() => [...ticks].sort((a, b) => a - b), [ticks]);
  const tickKey = tickList.join(",");
  const stale = cutDone && cutKey !== tickKey;

  const preview = useMemo(
    () => previewSlices(TAPE, cursor, tickList),
    [cursor, tickList]
  );

  const allSlices = useMemo(() => cutAt(TAPE, tickList), [tickList]);
  const isolatedSpace = allSlices.some((s) => s === SP);
  const spaceCallout = isolatedSpace
    ? "a space can't sit alone — it rides on the front of the next slip"
    : preview.left.startsWith(SP) ||
        preview.next.startsWith(SP) ||
        (cursor > 0 && TAPE[cursor - 1] === SP)
      ? "a space rides on the front of the next slip"
      : "";

  const showPreview = cursor !== 0 || ticks.size > 0;

  const cursorLabel =
    cursor === 0
      ? "start of tape"
      : cursor === TAPE.length
        ? "end of tape"
        : `gap ${cursor} of ${TAPE.length - 1}`;

  const moveCursor = (next: number) => {
    const c = Math.max(0, Math.min(TAPE.length, next));
    setCursor(c);
  };

  const toggleTickAt = (gap: number) => {
    if (gap <= 0 || gap >= TAPE.length) return;
    const willAdd = !ticks.has(gap);
    const nextTicks = new Set(ticks);
    if (willAdd) nextTicks.add(gap);
    else nextTicks.delete(gap);
    setTicks(nextTicks);
    const pv = previewSlices(TAPE, gap, [...nextTicks]);
    const leftKind = classify(pv.left);
    const leftText =
      leftKind === "empty"
        ? "left empty"
        : `left ${speak(pv.left)}, ${leftKind === "on" ? "on the shelf" : "not on the shelf"}`;
    setLive(`Snip at gap ${gap}. Preview: ${leftText}.`);
  };

  const onTapeKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      moveCursor(cursor - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      moveCursor(cursor + 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      moveCursor(0);
    } else if (e.key === "End") {
      e.preventDefault();
      moveCursor(TAPE.length);
    } else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      toggleTickAt(cursor);
    }
  };

  const onCellClick = (i: number, e: MouseEvent<HTMLSpanElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mid = rect.left + rect.width / 2;
    moveCursor(e.clientX < mid ? i : i + 1);
  };

  const cutTape = () => {
    const result = cutAt(TAPE, tickList);
    const judged = judgeSlips(result);
    setSlips(result);
    setCutDone(true);
    setCutKey(tickKey);
    setCutCount((c) => c + 1);
    setOrderOk(judged.ok);

    if (judged.ok) {
      const fb = "Five slips, every one on the shelf. That's the order.";
      setFeedback(fb);
      setNudge("");
      setLive(
        "Five slips, every one on the shelf: the, space un, believ, able, space bread. That's the cut."
      );
    } else {
      const onShelf = result.length - judged.offShelf.length;
      setOrderOk(false);
      const firstOff = judged.firstOff;
      let msg: string;
      if (firstOff === SP) {
        msg = "a space can't sit alone — it rides on the front of the next slip";
      } else if (firstOff) {
        msg = `"${firstOff}" isn't on the shelf. Look for a cut where both sides are cards on the rack.`;
      } else {
        msg = "Look for a cut where both sides are cards on the rack.";
      }
      setFeedback("");
      setNudge(msg);
      setLive(`${onShelf} of ${result.length} slips are on the shelf. Keep cutting.`);
    }
  };

  const clearTicks = () => {
    setTicks(new Set());
    setCutDone(false);
    setCutKey("");
    setSlips([]);
    setOrderOk(false);
    setFeedback("");
    setNudge("");
    setLive("Ticks cleared. Scissors stayed where they were.");
  };

  const checkSlips = ["the", "␣un", "believ", "able", "bread"];
  const checkCorrect = checkPick === "bread";
  const checkWrong = checkPick !== null && checkPick !== "bread";

  const pickCheck = (s: string) => {
    setCheckPick(s);
    setCheckTick((t) => t + 1);
    if (s === "bread") {
      setLive(
        "That last slip is bread, but the tape reads space bread. The space rides on the piece, so the shelf keeps bread and space bread as two different cards."
      );
    } else {
      setLive("That one matches the tape. Look for a slip where the space got lost.");
    }
  };

  const boardFrame = useMemo(
    () =>
      roughRect(6, 6, 596, 168, {
        seed: "b2-210-board",
        stroke: "#6e675e",
        strokeWidth: 1.7,
        roughness: 1.5,
      }),
    []
  );

  return (
    <div className="b2-root b2-ch1">
      <p className="b2-hand b2-ch1-handline">Snip where the shelf has a card.</p>

      {/* Shelf rack */}
      <div className="b2-ch1-rackwrap" role="group" aria-label="Shelf cards on a twine loop">
        <svg
          className="b2-ch1-racktwine"
          viewBox="0 0 608 22"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <path
            d="M4 12 C 70 3, 132 19, 204 9 S 336 4, 408 12 S 520 17, 604 8"
            fill="none"
            stroke="#4e735f"
            strokeWidth="2.2"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        <div className="b2-ch1-rack">
          {RACK.slice(0, 4).map((piece) => (
            <span className={`b2-ch1-card${piece.startsWith(SP) ? " has-notch" : ""}`} key={piece}>
              <span className="b2-ch1-cardpin" aria-hidden="true" />
              <span className="b2-ch1-cardtext">
                <WithNotches text={piece} />
              </span>
            </span>
          ))}
          <span className="b2-ch1-pair">
            {RACK.slice(4, 6).map((piece) => (
              <span className={`b2-ch1-card${piece.startsWith(SP) ? " has-notch" : ""}`} key={piece}>
                <span className="b2-ch1-cardpin" aria-hidden="true" />
                <span className="b2-ch1-cardtext">
                  <WithNotches text={piece} />
                </span>
              </span>
            ))}
            <span className="b2-ch1-pairbracket" aria-hidden="true" />
            <span className="b2-hand b2-ch1-pairlabel">two different cards</span>
          </span>
          {RACK.slice(6).map((piece) => (
            <span className={`b2-ch1-card${piece.startsWith(SP) ? " has-notch" : ""}`} key={piece}>
              <span className="b2-ch1-cardpin" aria-hidden="true" />
              <span className="b2-ch1-cardtext">
                <WithNotches text={piece} />
              </span>
            </span>
          ))}
        </div>
        <p className="b2-hand b2-ch1-racknote">space rides on the front</p>
      </div>

      {/* Chopping board and tape */}
      <div className="b2-ch1-board">
        <svg
          className="b2-ch1-boardbg"
          viewBox="0 0 608 180"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <rect x="6" y="6" width="596" height="168" rx="10" fill="#ead7b2" />
          <rect x="12" y="12" width="584" height="156" rx="7" fill="none" stroke="rgba(255,255,255,0.28)" strokeWidth="2" />
          <RoughPaths paths={boardFrame} />
          <g fill="none" stroke="rgba(110,70,20,0.17)" strokeWidth="1.3" strokeLinecap="round">
            <path d="M28 38 C 110 30 190 44 292 36 S 468 30 582 40" />
            <path d="M40 132 C 130 124 202 138 310 130 S 490 126 574 134" />
            <path d="M210 74 C 260 69 300 78 356 72" />
            <path d="M430 152 C 468 148 508 155 546 150" />
          </g>
          <g fill="none" stroke="rgba(110,103,94,0.45)" strokeWidth="1.4" strokeLinecap="round">
            <path d="M96 116 l14 6 M116 108 l12 8 M64 144 l16 3" />
          </g>
        </svg>
        {/* offcut curls and eraser crumbs */}
        <svg className="b2-ch1-offcuts" viewBox="0 0 74 48" aria-hidden="true" focusable="false">
          <path
            d="M8 40 C 6 20 22 12 30 22 C 36 31 24 38 20 30 C 18 25 24 21 28 25"
            fill="none"
            stroke="#6e675e"
            strokeWidth="2"
            strokeLinecap="round"
          />
          <path
            d="M38 42 C 40 28 52 22 57 30 C 61 38 50 42 47 35"
            fill="none"
            stroke="#6e675e"
            strokeWidth="1.7"
            strokeLinecap="round"
          />
          <g fill="rgba(110,103,94,0.35)">
            <circle cx="62" cy="16" r="1.2" />
            <circle cx="67" cy="20" r="0.9" />
            <circle cx="58" cy="11" r="0.8" />
          </g>
        </svg>

        <div className="b2-ch1-railzone">
          <div
            className="b2-ch1-tape"
            role="group"
            tabIndex={0}
            aria-label={`Paper tape. ${cursorLabel}. Use left and right arrows to move the scissors, Enter or Space to snip.`}
            onKeyDown={onTapeKeyDown}
          >
            <div className="b2-ch1-rail" aria-hidden="true" />
            <div
              className={`b2-ch1-scissors${cutCount > 0 ? " is-zipping" : ""}`}
              key={`zip-${cutCount}`}
              style={{ left: `calc(${cursor} * var(--b2-cell))` }}
              aria-hidden="true"
            >
              <ScissorsIcon />
              <svg className="b2-ch1-sniparcs" viewBox="0 0 34 26">
                <path d="M3 5 C 11 1 20 1 29 5" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
                <path d="M7 13 C 13 9 20 9 27 13" fill="none" stroke="#6e675e" strokeWidth="1.5" strokeLinecap="round" opacity="0.7" />
              </svg>
            </div>
            <div
              className="b2-ch1-knob"
              style={{ left: `calc(${cursor} * var(--b2-cell))` }}
              aria-hidden="true"
            >
              <span />
            </div>
            <div className="b2-ch1-cells">
              {TAPE.split("").map((ch, i) => (
                <span
                  key={i}
                  className={`b2-ch1-cell${ch === SP ? " is-notch" : ""}${
                    i === cursor ? " is-after-cursor" : ""
                  }`}
                  onClick={(e) => onCellClick(i, e)}
                >
                  {ch === SP ? <WithNotches text={SP} /> : <span aria-hidden="true">{ch}</span>}
                </span>
              ))}
            </div>
            {tickList.map((g) => (
              <span
                key={g}
                className="b2-ch1-tick"
                style={{ left: `calc(${g} * var(--b2-cell))` }}
                aria-hidden="true"
              />
            ))}
            <span
              className="b2-ch1-cursorline"
              style={{ left: `calc(${cursor} * var(--b2-cell))` }}
              aria-hidden="true"
            />
          </div>
        </div>

        <div className="b2-ch1-previewwrap">
          {showPreview ? (
            <div className="b2-ch1-preview" aria-live="off">
              <span className="b2-ch1-pv-side">
                <span className="b2-ch1-pv-label">left:</span>{" "}
                <PreviewSlice slice={preview.left} />
              </span>
              <span className="b2-ch1-pv-dot" aria-hidden="true">
                ·
              </span>
              <span className="b2-ch1-pv-side">
                <span className="b2-ch1-pv-label">next:</span>{" "}
                <PreviewSlice slice={preview.next} />
              </span>
              {spaceCallout && <span className="b2-hand b2-ch1-pv-callout">{spaceCallout}</span>}
            </div>
          ) : (
            <span className="b2-ch1-preview-idle">scissors at the start · gap 0 of 22</span>
          )}
        </div>
      </div>

      {/* Controls under / beside board */}
      <div className="b2-ch1-controls">
        <div className="b2-ch1-ctrl-row">
          <button
            type="button"
            className="b2-btn b2-ch1-snipbtn"
            aria-pressed={ticks.has(cursor)}
            aria-label={
              cursor === 0 || cursor === TAPE.length
                ? "Snip here: move between characters first"
                : `${ticks.has(cursor) ? "Remove tick at" : "Add tick at"} gap ${cursor}`
            }
            disabled={cursor === 0 || cursor === TAPE.length}
            onClick={() => toggleTickAt(cursor)}
          >
            Snip here
          </button>
          <button
            type="button"
            className="b2-btn b2-btn-primary b2-ch1-cutbtn"
            onClick={cutTape}
          >
            Cut the tape
          </button>
          {(ticks.size > 0 || cutDone) && (
            <button type="button" className="b2-link b2-ch1-clear" onClick={clearTicks}>
              Clear ticks
            </button>
          )}
        </div>
        <p className="b2-ch1-cursor-readout">
          Scissors: {cursorLabel}
          {ticks.size > 0 ? ` · ${ticks.size} tick${ticks.size === 1 ? "" : "s"} placed` : " · no ticks yet"}
        </p>
      </div>

      {/* Tray */}
      <div className="b2-ch1-traywrap">
        <div className={`b2-ch1-tray${stale ? " is-stale" : ""}`}>
          <svg
            className="b2-ch1-traybg"
            viewBox="0 0 608 72"
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <path
              d="M6 10 L602 8 L596 62 C 520 68 420 64 304 66 C 190 68 90 66 12 62 Z"
              fill="#d9d7d0"
              stroke="#6e675e"
              strokeWidth="1.6"
              strokeLinejoin="round"
            />
            <path d="M18 18 L590 16" fill="none" stroke="rgba(255,255,255,0.55)" strokeWidth="2" />
            <path d="M16 54 L592 56" fill="none" stroke="rgba(35,32,28,0.18)" strokeWidth="1.4" />
          </svg>
          <div className="b2-ch1-trayhead">
            <span className="b2-ch1-traycount">slips: {slips.length}</span>
            {stale && <span className="b2-ch1-stale-note">ticks changed — cut again</span>}
          </div>
          {slips.length === 0 ? (
            <p className="b2-ch1-trayempty">The tray is empty. Cut the tape to drop slips here.</p>
          ) : (
            <ul className="b2-ch1-slips" aria-label="Cut slips in the tray">
              {slips.map((slip, i) => {
                const on = SHELF_SET.has(slip);
                return (
                  <li
                    key={`${cutCount}-${i}-${slip}`}
                    className={`b2-ch1-tray-slip ${on ? "is-on" : "is-off"}`}
                    style={{ animationDelay: `${Math.min(i, 12) * 60}ms` }}
                  >
                    <span className="b2-ch1-tray-slipword">
                      <WithNotches text={slip === "" ? "—" : slip} />
                    </span>
                    {on ? (
                      <span className="b2-ch1-trayshelf">
                        <span className="b2-ch1-greendot" aria-hidden="true" />
                        <span aria-hidden="true">✓</span>
                        <span className="b2-sr">on the shelf</span>
                      </span>
                    ) : (
                      <span className="b2-ch1-offnote">
                        <svg className="b2-ch1-wavy" viewBox="0 0 60 8" preserveAspectRatio="none" aria-hidden="true">
                          <path
                            d="M1 5 Q 5 1 10 5 T 19 5 T 28 5 T 37 5 T 46 5 T 55 5 T 59 5"
                            fill="none"
                            stroke="#c8462f"
                            strokeWidth="2"
                            strokeLinecap="round"
                          />
                        </svg>
                        <span>not on the shelf</span>
                      </span>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
          {orderOk && !stale && (
            <span className="b2-ch1-orderstamp" aria-hidden="true">
              <ScissorsIcon />
              <span>order up · 5 slips</span>
            </span>
          )}
        </div>

        {(feedback || nudge) && (
          <div className="b2-ch1-feedbackwrap">
            {feedback && <p className="b2-feedback b2-ch1-feedback">{feedback}</p>}
            {nudge && (
              <p className="b2-nudge b2-ch1-nudge">
                <WithNotches text={nudge} />
              </p>
            )}
            {orderOk && !stale && (
              <p className="b2-ch1-compare">
                whole words: 3 slips, 1 missing · letters: 20 slips · pieces: 5 slips, all on the shelf
              </p>
            )}
          </div>
        )}
      </div>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      {/* Spot-the-bug check under the tray */}
      <section className="b2-ch1-check" aria-label="Spot the bug">
        <div className="b2-ch1-checkhead">
          <p className="b2-hand b2-ch1-checkprompt">One slip is wrong for this tape. Tap it.</p>
          <p className="b2-bodytext b2-ch1-checklead">
            The apprentice cut this order and wrote the slips down.
          </p>
        </div>
        <div className="b2-ch1-checkstrip">
          {checkSlips.map((s) => {
            const isPicked = checkPick === s;
            const isRight = s === "bread" && isPicked;
            const isWrongTap = isPicked && s !== "bread";
            return (
              <button
                key={s}
                type="button"
                className={`b2-ch1-checkbtn${isRight ? " is-right" : ""}${
                  isWrongTap ? " is-wrongtap" : ""
                }`}
                aria-pressed={isPicked}
                onClick={() => pickCheck(s)}
              >
                <span className="b2-ch1-checkword">
                  <WithNotches text={s} />
                </span>
                {isRight && (
                  <MintStamp className="b2-ch1-checktick" justCheck aria-hidden="true" />
                )}
                {isWrongTap && (
                  <span
                    key={checkTick}
                    className="b2-ch1-wobblemark"
                    aria-hidden="true"
                  />
                )}
              </button>
            );
          })}
        </div>
        <div className="b2-ch1-checkout">
          {checkWrong && (
            <p className="b2-nudge b2-ch1-checknudge">
              That one matches the tape. Look for a slip where the space got lost.
            </p>
          )}
          {checkCorrect && (
            <p className="b2-reveal b2-ch1-checkreveal">
              That last slip is <span className="b2-ch1-mono">bread</span>, but the tape reads{" "}
              <WithNotches text="␣bread" />. The space rides on the piece, so the shelf keeps{" "}
              <span className="b2-ch1-mono">bread</span> and <WithNotches text="␣bread" /> as two
              different cards.
            </p>
          )}
        </div>
      </section>

      <div className="b2-prose b2-ch1-prose">
        <p>
          Whole words would need a card for every word ever written, and new words would still stop
          the line. Letters work, but a twenty-letter word becomes twenty slips.
        </p>
        <p>
          Pieces sit between: common chunks stay whole, rare words come apart. The space rides on the
          front of the next piece, so <WithNotches text="␣bread" /> and{" "}
          <span className="b2-ch1-mono">bread</span> are two different cards. GPT-2 small keeps
          50,257 of them.
        </p>
      </div>

      <Bridge>Five slips, every one on the shelf. Now each needs a tag.</Bridge>
    </div>
  );
}
