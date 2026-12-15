import { useEffect, useMemo, useRef, useState } from "react";
import { roughRect } from "../../lib/rough";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import {
  BLANK_ANSWER,
  FINAL_LIVE,
  KEEP_NUDGES,
  KEEP_STAMPS,
  NUDGES,
  STATIONS,
  STATION_ORDER,
  STATION_SHUFFLED,
  START_CHAIN,
  speak,
  type BlankId,
  type KeepStamp,
  type StationId,
} from "./data";
import {
  Bridge,
  MaskTape,
  MintStamp,
  RoughPaths,
  StationIcon,
  WithNotches,
} from "./parts";
import "./book.css";

const INITIAL_LIVE =
  "Twine starts at the text. Tap the next station in the front half.";
const UNTIE_LIVE =
  "Untied. Twine starts at the text. Tap the next station in the front half.";
const CARD_COMPLETE_LIVE =
  "Card complete: text, tokens, IDs, rows plus positions, contextual rows.";

type EyePoint = { x: number; y: number };

type MissState = { to: StationId; tick: number };
type WrongState = { blank: BlankId; stamp: KeepStamp; tick: number };

const EYELET_IDS: StationId[] = STATION_ORDER;

function nearPoint(a: EyePoint, b: EyePoint) {
  return Math.abs(a.x - b.x) < 0.5 && Math.abs(a.y - b.y) < 0.5;
}

export default function Ch7() {
  const [step, setStep] = useState(0);
  const [feedback, setFeedback] = useState("");
  const [nudge, setNudge] = useState("");
  const [live, setLive] = useState(INITIAL_LIVE);
  const [miss, setMiss] = useState<MissState | null>(null);
  const [cardOpen, setCardOpen] = useState(false);

  const [blank, setBlank] = useState<BlankId | null>(null);
  const [filled, setFilled] = useState<Record<BlankId, KeepStamp | null>>({
    one: null,
    two: null,
  });
  const [keepNudge, setKeepNudge] = useState("");
  const [wrong, setWrong] = useState<WrongState | null>(null);

  const reduced = usePrefersReducedMotion();

  const fieldRef = useRef<HTMLDivElement | null>(null);
  const textEyeletRef = useRef<HTMLSpanElement | null>(null);
  const eyeletRefs = useRef<Record<StationId, HTMLSpanElement | null>>({
    cut: null,
    tag: null,
    lookup: null,
    stamp: null,
    wash: null,
  });
  const [fieldSize, setFieldSize] = useState({ w: 560, h: 410 });
  const [textPoint, setTextPoint] = useState<EyePoint | null>(null);
  const [points, setPoints] = useState<Partial<Record<StationId, EyePoint>>>({});

  const missTickRef = useRef(0);
  const wrongTickRef = useRef(0);

  // Measure eyelets relative to the field so the twine overlay stays glued
  // across all four layouts (wide S-curve and narrow single column).
  useEffect(() => {
    const el = fieldRef.current;
    if (!el) return;

    const measure = () => {
      const sr = el.getBoundingClientRect();
      if (sr.width <= 0 || sr.height <= 0) return;
      setFieldSize((prev) =>
        Math.abs(prev.w - sr.width) < 0.5 && Math.abs(prev.h - sr.height) < 0.5
          ? prev
          : { w: sr.width, h: sr.height }
      );

      const tr = textEyeletRef.current?.getBoundingClientRect();
      if (tr && tr.width > 0) {
        const tp = {
          x: tr.left - sr.left + tr.width / 2,
          y: tr.top - sr.top + tr.height / 2,
        };
        setTextPoint((prev) => (prev && nearPoint(prev, tp) ? prev : tp));
      }

      const next: Partial<Record<StationId, EyePoint>> = {};
      let allThere = true;
      for (const id of EYELET_IDS) {
        const er = eyeletRefs.current[id]?.getBoundingClientRect();
        if (er && er.width > 0) {
          next[id] = {
            x: er.left - sr.left + er.width / 2,
            y: er.top - sr.top + er.height / 2,
          };
        } else {
          allThere = false;
        }
      }
      if (allThere) {
        setPoints((prev) => {
          for (const id of EYELET_IDS) {
            const a = prev[id];
            const b = next[id];
            if (!a || !b || !nearPoint(a, b)) return next;
          }
          return prev;
        });
      }
    };

    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    window.addEventListener("resize", measure);
    const raf = requestAnimationFrame(measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
      cancelAnimationFrame(raf);
    };
  }, [step, cardOpen]);

  useEffect(() => {
    if (!miss || reduced) return;
    const t = setTimeout(() => setMiss(null), 210);
    return () => clearTimeout(t);
  }, [miss, reduced]);

  useEffect(() => {
    if (!wrong || reduced) return;
    const t = setTimeout(() => setWrong(null), 430);
    return () => clearTimeout(t);
  }, [wrong, reduced]);

  const complete = step === 5;
  const expected: StationId | null = complete ? null : STATION_ORDER[step];

  const tiedPoints: Array<{ id: StationId; point: EyePoint }> = [];
  if (textPoint) {
    for (let i = 0; i < step; i++) {
      const id = STATION_ORDER[i];
      const pt = points[id];
      if (pt) tiedPoints.push({ id, point: pt });
    }
  }

  const lastAnchor: EyePoint | null =
    step > 0 ? (points[STATION_ORDER[step - 1]] ?? textPoint) : textPoint;

  const tiedSegments: Array<{ key: string; from: EyePoint; to: EyePoint; id: StationId }> = [];
  if (textPoint) {
    let prev = textPoint;
    for (let i = 0; i < step; i++) {
      const id = STATION_ORDER[i];
      const pt = points[id];
      if (!pt) continue;
      tiedSegments.push({
        key: `${i === 0 ? "text" : STATION_ORDER[i - 1]}-${id}`,
        from: prev,
        to: pt,
        id,
      });
      prev = pt;
    }
  }

  const fireMiss = (to: StationId) => {
    if (reduced) {
      setMiss(null);
      return;
    }
    missTickRef.current += 1;
    setMiss({ to, tick: missTickRef.current });
  };

  const tapSpool = () => {
    if (complete) {
      setLive(FINAL_LIVE);
    } else {
      setLive("Twine starts at the text. Tap the next station in the front half.");
    }
  };

  const tapStation = (id: StationId) => {
    if (complete) {
      setLive(FINAL_LIVE);
      return;
    }
    if (!expected) return;
    const exp = expected;
    if (id === exp) {
      const nextStep = step + 1;
      setStep(nextStep);
      setNudge("");
      setMiss(null);
      const msg = STATIONS[id].feedback;
      setFeedback(msg);
      if (nextStep === 5) {
        setCardOpen(true);
        setLive(FINAL_LIVE);
      } else {
        setLive(msg);
      }
      return;
    }
    const msg =
      NUDGES[exp]?.[id] ??
      "That station comes later. Follow the twine from the spool.";
    setNudge(msg);
    setLive(msg);
    fireMiss(id);
  };

  const untieAll = () => {
    setStep(0);
    setFeedback("");
    setNudge("");
    setMiss(null);
    setLive(UNTIE_LIVE);
  };

  // Keep-card check handlers
  const kept = filled.one === BLANK_ANSWER.one && filled.two === BLANK_ANSWER.two;

  const openKeep = () => {
    setCardOpen(true);
    setLive("Keep card out. Two smudges. Stamp the missing words.");
  };

  const pickBlank = (id: BlankId) => {
    const n = id === "one" ? 1 : 2;
    if (filled[id]) {
      setLive(`Blank ${n} is stamped: ${filled[id]}.`);
      return;
    }
    setBlank(id);
    setKeepNudge("");
    setLive(`Blank ${n} ready. Pick a stamp.`);
  };

  const pressStamp = (stamp: KeepStamp) => {
    let target: BlankId | null = blank;
    if (!target) {
      if (!filled.one) target = "one";
      else if (!filled.two) target = "two";
    }
    if (!target) {
      const msg = "Both blanks are stamped. Use Smudge again to clear them.";
      setKeepNudge(msg);
      setLive(msg);
      return;
    }
    if (!blank) setBlank(target);
    const n = target === "one" ? 1 : 2;
    if (stamp === BLANK_ANSWER[target]) {
      const nextFilled = { ...filled, [target]: stamp };
      setFilled(nextFilled);
      setBlank(null);
      setKeepNudge("");
      setWrong(null);
      const allDone =
        nextFilled.one === BLANK_ANSWER.one &&
        nextFilled.two === BLANK_ANSWER.two;
      setLive(allDone ? CARD_COMPLETE_LIVE : `Blank ${n} stamped: ${stamp}.`);
      return;
    }
    const msg =
      KEEP_NUDGES[`${target}:${stamp}`] ??
      "That stamp does not fit this blank. Try another.";
    setKeepNudge(msg);
    setLive(msg);
    if (!reduced) {
      wrongTickRef.current += 1;
      setWrong({ blank: target, stamp, tick: wrongTickRef.current });
    } else {
      setWrong(null);
    }
  };

  const smudgeAgain = () => {
    setFilled({ one: null, two: null });
    setBlank(null);
    setKeepNudge("");
    setWrong(null);
    setLive("Card cleared. Tap a blank to make it wet.");
  };

  const sheetFrame = useMemo(
    () =>
      roughRect(3, 3, 594, 900, {
        seed: "b2-270-sheetframe",
        stroke: "#6e675e",
        strokeWidth: 1.4,
        roughness: 1.9,
      }),
    []
  );

  const keepFrame = useMemo(
    () =>
      roughRect(2, 2, 312, 398, {
        seed: "b2-271-keepframe",
        stroke: "rgba(35,32,28,0.55)",
        strokeWidth: 1.3,
        roughness: 1.4,
      }),
    []
  );

  const tiedChips = STATION_ORDER.slice(0, step).map((id, i) => (
    <span className="b2-ch7-chip" key={id}>
      <WithNotches text={STATIONS[id].chip} />
      <span className="b2-ch7-chipidx" aria-hidden="true">
        {i + 1}
      </span>
    </span>
  ));

  const nudgeStyle = (() => {
    if (!lastAnchor) return undefined;
    const maxLeft = Math.max(8, fieldSize.w - 200);
    const maxTop = Math.max(8, fieldSize.h - 74);
    return {
      left: `${Math.max(8, Math.min(maxLeft, lastAnchor.x + 14))}px`,
      top: `${Math.max(8, Math.min(maxTop, lastAnchor.y + 20))}px`,
    };
  })();

  const missGeometry = (() => {
    if (!miss || !lastAnchor) return null;
    const to = points[miss.to];
    if (!to) return null;
    const tx = lastAnchor.x + (to.x - lastAnchor.x) * 0.58;
    const ty = lastAnchor.y + (to.y - lastAnchor.y) * 0.58;
    const cx = (lastAnchor.x + tx) / 2 + 8;
    const cy = Math.max(lastAnchor.y, ty) + 34;
    return { from: lastAnchor, to: { x: tx, y: ty }, cx, cy, tick: miss.tick };
  })();

  const renderBlank = (id: BlankId, label: "1" | "2") => {
    const val = filled[id];
    const wet = blank === id;
    const wrongHere = wrong && wrong.blank === id ? wrong : null;
    return (
      <button
        type="button"
        className={`b2-ch7-blank${wet ? " is-wet" : ""}${
          val ? " is-filled" : ""
        }`}
        aria-pressed={wet}
        aria-label={
          val
            ? `Blank ${label}: ${val}`
            : `Blank ${label}: empty. Tap to make it wet, then pick a stamp.`
        }
        onClick={() => pickBlank(id)}
      >
        {val ? (
          <>
            <span className="b2-ch7-blankword">{val}</span>
            <span className="b2-ch7-blanktick" aria-hidden="true">
              ✓
            </span>
          </>
        ) : (
          <span className="b2-ch7-blanknum">
            [ {label} ]
            <span className="b2-ch7-blanksmudge" aria-hidden="true" />
          </span>
        )}
        {wrongHere && (
          <span
            key={wrongHere.tick}
            className="b2-ch7-blot"
            aria-hidden="true"
          >
            {wrongHere.stamp}
          </span>
        )}
      </button>
    );
  };

  return (
    <div className="b2-root b2-ch7">
      <p className="b2-hand b2-ch7-handline">
        Start at the spool. Tap the next station.
      </p>

      <div
        className={`b2-ch7-sheet${complete ? " is-complete" : ""}${
          cardOpen ? " is-cardopen" : ""
        }`}
      >
        <MaskTape className="b2-ch7-tape tl" />
        <MaskTape className="b2-ch7-tape tr" />
        <MaskTape className="b2-ch7-tape bl" />
        <MaskTape className="b2-ch7-tape br" />

        <svg
          className="b2-ch7-sheetsvg"
          viewBox="0 0 600 906"
          preserveAspectRatio="none"
          aria-hidden="true"
          focusable="false"
        >
          <rect x="0" y="0" width="600" height="905" fill="#f6efdf" />
          <RoughPaths paths={sheetFrame} />
        </svg>

        <div className="b2-ch7-top">
          <div className="b2-ch7-spoolwrap">
            <button
              type="button"
              className="b2-ch7-spool"
              aria-label="Twine spool, pinned at the text eyelet"
              onClick={tapSpool}
            >
              <svg
                className="b2-ch7-spoolsvg"
                viewBox="0 0 96 92"
                aria-hidden="true"
                focusable="false"
              >
                <circle cx="24" cy="10" r="5.2" fill="#d2a545" stroke="#23201c" strokeWidth="1.5" />
                <circle cx="22.6" cy="8.4" r="1.4" fill="rgba(255,255,255,0.6)" />
                <path
                  d="M24 12 C 24 20 34 20 36 28"
                  fill="none"
                  stroke="#6e675e"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
                <g transform="rotate(-12 46 46)">
                  <ellipse cx="46" cy="27" rx="23" ry="8" fill="#e0c69a" stroke="#23201c" strokeWidth="1.6" />
                  <ellipse cx="46" cy="31" rx="13" ry="4" fill="#b7935f" stroke="#23201c" strokeWidth="1.2" />
                  <path
                    d="M24 32 C 20 42 24 55 23 64 C 35 74 58 74 69 64 C 68 54 72 42 68 32 Z"
                    fill="#4e735f"
                    stroke="#23201c"
                    strokeWidth="1.7"
                  />
                  <path
                    d="M27 38 C 40 44 54 44 66 38 M25 46 C 40 53 54 53 67 46 M24 55 C 39 62 55 62 67 55 M26 63 C 40 69 54 69 65 63"
                    fill="none"
                    stroke="rgba(191,227,198,0.65)"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                  <path
                    d="M31 34 C 40 39 52 39 62 34 M28 51 C 41 57 54 57 65 51"
                    fill="none"
                    stroke="rgba(35,32,28,0.4)"
                    strokeWidth="1"
                    strokeLinecap="round"
                  />
                  <ellipse cx="46" cy="68" rx="23" ry="8" fill="#e0c69a" stroke="#23201c" strokeWidth="1.6" />
                  <ellipse cx="46" cy="67" rx="13" ry="4" fill="#fbf7ee" stroke="#23201c" strokeWidth="1.2" />
                  <path
                    d="M64 60 C 76 62 80 70 88 66"
                    fill="none"
                    stroke="#4e735f"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </g>
              </svg>
              <span className="b2-ch7-textslot">
                <span className="b2-ch7-textlabel b2-hand">text</span>
                <span className="b2-ch7-eyelet b2-ch7-text-eyelet" ref={textEyeletRef}>
                  <span className="b2-ch7-eyeletring" aria-hidden="true" />
                </span>
              </span>
            </button>
          </div>

          <div className="b2-ch7-counter" aria-live="off">
            <span className="b2-ch7-counternum">station {step} of 5</span>
            {step > 0 && (
              <button type="button" className="b2-link b2-ch7-untie" onClick={untieAll}>
                Untie all
              </button>
            )}
          </div>
        </div>

        <div className="b2-ch7-paperslip">
          <p className="b2-hand b2-ch7-slip">
            text → tokens → IDs → rows + position → contextual vectors
          </p>
        </div>

        <span className="b2-hand b2-ch7-note n1">
          one loop of twine = the front half
        </span>
        <span className="b2-hand b2-ch7-note n2">five stations, one order</span>

        <div className="b2-ch7-field" ref={fieldRef}>
          <svg
            className="b2-ch7-twinesvg"
            viewBox={`0 0 ${fieldSize.w} ${fieldSize.h}`}
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            {tiedSegments.map((seg) => {
              const { from, to } = seg;
              const cx = (from.x + to.x) / 2 + 10;
              const cy = (from.y + to.y) / 2 + 14;
              return (
                <g key={seg.key}>
                  <path
                    className="b2-ch7-twineseg"
                    d={`M${from.x} ${from.y} Q ${cx} ${cy} ${to.x} ${to.y}`}
                    fill="none"
                    stroke="#4e735f"
                    strokeWidth="2.6"
                    strokeLinecap="round"
                    pathLength={1}
                  />
                  <circle cx={to.x} cy={to.y} r="3.2" fill="#4e735f" />
                  <g
                    className={`b2-ch7-bow${seg.id === STATION_ORDER[step - 1] ? " is-latest" : ""}`}
                    transform={`translate(${to.x} ${to.y})`}
                  >
                    <path
                      d="M0 0 C -10 -9 -16 -2 -8 2 C -4 4 -1 2 0 0 Z"
                      fill="rgba(191,227,198,0.85)"
                      stroke="#35513f"
                      strokeWidth="1.5"
                    />
                    <path
                      d="M0 0 C 10 -9 16 -2 8 2 C 4 4 1 2 0 0 Z"
                      fill="rgba(191,227,198,0.85)"
                      stroke="#35513f"
                      strokeWidth="1.5"
                    />
                    <path
                      d="M0 0 C -3 6 -7 9 -11 12 M0 0 C 3 6 6 9 9 13"
                      fill="none"
                      stroke="#35513f"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                    />
                    <circle cx="0" cy="0" r="2.6" fill="#35513f" />
                  </g>
                </g>
              );
            })}

            {missGeometry && (
              <path
                key={missGeometry.tick}
                className="b2-ch7-misspath"
                d={`M${missGeometry.from.x} ${missGeometry.from.y} Q ${missGeometry.cx} ${missGeometry.cy} ${missGeometry.to.x} ${missGeometry.to.y}`}
                fill="none"
                stroke="#4e735f"
                strokeWidth="2"
                strokeLinecap="round"
                strokeDasharray="5 4"
              />
            )}
          </svg>

          {STATION_SHUFFLED.map((id) => {
            const s = STATIONS[id];
            const tiedIdx = STATION_ORDER.indexOf(id);
            const isTied = tiedIdx > -1 && tiedIdx < step;
            const isLast = isTied && tiedIdx === step - 1;
            return (
              <button
                key={id}
                type="button"
                className={`b2-ch7-card is-${id}${isTied ? " is-tied" : ""}${
                  isLast ? " is-last" : ""
                }`}
                aria-disabled={isTied ? "true" : undefined}
                aria-current={isLast ? "step" : undefined}
                aria-label={`${s.title}: ${s.line}. Output: ${speak(s.output)}.${
                  isTied ? " Tied." : " Tap to tie this station."
                }`}
                onClick={() => tapStation(id)}
              >
                <span className="b2-ch7-cardinner">
                  <StationIcon station={s} className="b2-ch7-stationicon" />
                  <span className="b2-ch7-cardtext">
                    <span className="b2-ch7-cardtitle">{s.title}</span>
                    <span className="b2-ch7-cardline">{s.line}</span>
                    <span className="b2-ch7-cardout">
                      <WithNotches text={s.output} />
                    </span>
                  </span>
                </span>
                <span
                  className="b2-ch7-eyelet b2-ch7-cardeyelet"
                  ref={(el) => {
                    eyeletRefs.current[id] = el;
                  }}
                  aria-hidden="true"
                >
                  <span className="b2-ch7-eyeletring" />
                </span>
                {isTied && (
                  <span className="b2-ch7-tiedmark" aria-hidden="true">
                    tied
                  </span>
                )}
              </button>
            );
          })}

          {nudge && (
            <p className="b2-nudge b2-ch7-nudge" style={nudgeStyle}>
              {nudge}
            </p>
          )}
        </div>

        <div className="b2-ch7-output">
          <span className="b2-ch7-outputlabel">output strip</span>
          <p className="b2-ch7-chain">
            <span className="b2-ch7-startchain">
              <WithNotches text={START_CHAIN} />
            </span>
            {tiedChips}
          </p>
        </div>

        {feedback && (
          <p className="b2-feedback b2-ch7-feedback">{feedback}</p>
        )}

        {complete && (
          <div className="b2-ch7-finalstamp">
            <MintStamp className="b2-ch7-tiedstamp">front half tied</MintStamp>
          </div>
        )}

        <div className={`b2-ch7-keepwrap${cardOpen ? " is-open" : ""}`}>
          <span className="b2-hand b2-ch7-keepnote">keep the card for Book 03</span>
          {!cardOpen ? (
            <button
              type="button"
              className="b2-ch7-peek"
              aria-expanded={false}
              aria-label="Field Card peeking out from under the sheet: two smudged blanks. Tap to pull it out."
              onClick={openKeep}
            >
              <span className="b2-ch7-peekhole" aria-hidden="true" />
              <span className="b2-ch7-peekbody">
                <span className="b2-ch7-peektag">Field Card</span>
                <span className="b2-ch7-peeksmudges" aria-hidden="true">
                  <span className="b2-ch7-peeksmudge">[ 1 ]</span>
                  <span className="b2-ch7-peeksmudge">[ 2 ]</span>
                </span>
                <span className="b2-hand b2-ch7-peektap">pull out</span>
              </span>
            </button>
          ) : (
            <div className="b2-ch7-keepcard">
              <svg
                className="b2-ch7-keepsvg"
                viewBox="0 0 316 402"
                preserveAspectRatio="none"
                aria-hidden="true"
                focusable="false"
              >
                <rect x="0" y="0" width="316" height="402" rx="3" fill="#e9d6ae" />
                <path
                  d="M270 0 C 284 26 306 34 316 49 L 316 0 Z"
                  fill="rgba(150, 104, 48, 0.14)"
                />
                <ellipse
                  cx="292"
                  cy="376"
                  rx="34"
                  ry="22"
                  fill="none"
                  stroke="rgba(120, 80, 32, 0.16)"
                  strokeWidth="5"
                />
                <RoughPaths paths={keepFrame} />
              </svg>

              <div className="b2-ch7-keephead">
                <svg
                  className="b2-ch7-keeploop"
                  viewBox="0 0 48 58"
                  aria-hidden="true"
                  focusable="false"
                >
                  <circle cx="17" cy="13" r="8" fill="#f6efdf" stroke="#6e675e" strokeWidth="1.6" />
                  <path
                    d="M15 6 C 34 -2 46 16 36 32 C 31 40 27 43 30 52"
                    fill="none"
                    stroke="#4e735f"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                  />
                  <path
                    d="M19 6 C 39 6 40 27 25 41"
                    fill="none"
                    stroke="#4e735f"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                  />
                </svg>
                <div className="b2-ch7-keepheading">
                  <p className="b2-ch7-keepkicker">Field Notes · Book 02</p>
                  <p className="b2-ch7-keepkicker b2-hand">Field Card</p>
                  <h3 className="b2-hand b2-ch7-keeptitle">THE FRONT HALF</h3>
                </div>
              </div>

              <p className="b2-hand b2-ch7-keepprompt">
                Two smudges. Stamp the missing words.
              </p>

              <p className="b2-ch7-keepchain">
                <span className="b2-ch7-chainword">text</span>
                <span className="b2-ch7-chainarrow" aria-hidden="true">
                  →
                </span>
                {renderBlank("one", "1")}
                <span className="b2-ch7-chainarrow" aria-hidden="true">
                  →
                </span>
                <span className="b2-ch7-chainword">IDs</span>
                <span className="b2-ch7-chainarrow" aria-hidden="true">
                  →
                </span>
                <span className="b2-ch7-chainword">rows</span>
                <span className="b2-ch7-chainplus" aria-hidden="true">
                  +
                </span>
                {renderBlank("two", "2")}
                <span className="b2-ch7-chainarrow" aria-hidden="true">
                  →
                </span>
                <span className="b2-ch7-chainword">contextual rows</span>
              </p>

              {kept && (
                <div className="b2-ch7-kept">
                  <MintStamp className="b2-ch7-keptstamp">kept</MintStamp>
                </div>
              )}

              {keepNudge && (
                <p className="b2-nudge b2-ch7-keepnudge">{keepNudge}</p>
              )}

              <div
                className="b2-ch7-stamps"
                role="group"
                aria-label="Rubber stamps"
              >
                {KEEP_STAMPS.map((st) => (
                  <button
                    key={st.id}
                    type="button"
                    className={`b2-ch7-ramp${wrong?.stamp === st.id ? " is-pop" : ""}`}
                    aria-label={`Rubber stamp: ${st.label}`}
                    onClick={() => pressStamp(st.id)}
                  >
                    <span className="b2-ch7-ramphandle" aria-hidden="true" />
                    <span className="b2-ch7-rampbase b2-hand">{st.label}</span>
                  </button>
                ))}
              </div>

              {(filled.one || filled.two || keepNudge || kept) && (
                <div className="b2-ch7-smudgerow">
                  <button
                    type="button"
                    className="b2-link b2-ch7-smudgebtn"
                    onClick={smudgeAgain}
                  >
                    Smudge again
                  </button>
                </div>
              )}

              <p className="b2-ch7-keepfoot">
                Field Notes · Book 02 · keep for Book 03
              </p>
            </div>
          )}
        </div>
      </div>

      <p className="b2-sr" role="status" aria-live="polite" aria-atomic="true">
        {live}
      </p>

      <div className="b2-prose b2-ch7-prose">
        <p>
          Every station hands something to the next. Text becomes slips, slips
          become addresses, addresses pull rows, clips stamp positions, and
          neighbours mix in to make each row's coat.
        </p>
        <p>
          When the twine is tied, the machine has what Book 03's blocks expect:
          one contextual vector per token, in order.
        </p>
      </div>

      <Bridge>
        Next book: attention and the transformer block put these coated rows to
        work.
      </Bridge>
    </div>
  );
}
