import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { Bridge, LiveRegion } from "./parts";
import {
  captionFor,
  doubleOutcome,
  fmtPct,
  halveOutcome,
  lossFromP,
  moveCaption,
  P_MAX,
  P_MIN,
  slipsFromLoss,
  type LastMove,
} from "./loss";
import { clamp } from "./toy";
import "./book.css";

type SlipId = "s99" | "s75" | "s50" | "s10";
const SLIPS: Record<SlipId, { pct: string; spoken: string; loss: string }> = {
  s99: { pct: "99%", spoken: "mat 99 percent", loss: "0.01" },
  s75: { pct: "75%", spoken: "mat 75 percent", loss: "0.29" },
  s50: { pct: "50%", spoken: "mat 50 percent", loss: "0.69" },
  s10: { pct: "10%", spoken: "mat 10 percent", loss: "2.30" },
};
const INITIAL_ORDER: SlipId[] = ["s50", "s99", "s10", "s75"];
const CORRECT_ORDER: SlipId[] = ["s99", "s75", "s50", "s10"];
const TICKS = [10, 25, 50, 75, 90] as const;
const SORT_PROMPT = "Sort these four guesses from lowest loss to highest loss.";
const SORT_NUDGE =
  "Not yet. A smaller chance for mat means more surprise — which slip belongs at the high end?";
const SORT_REVEAL =
  "The order is just the chances reversed: 99% → 0.01, 75% → 0.29, 50% → 0.69, 10% → 2.30.";
const SORT_SUCCESS = "Sorted. Smaller chance, bigger surprise: 0.01, 0.29, 0.69, 2.30.";

export default function Ch1() {
  const reduced = usePrefersReducedMotion();
  const [p, setP] = useState(0.5);
  const pRef = useRef(0.5);
  const [lastMove, setLastMove] = useState<LastMove>("init");
  const [lastDelta, setLastDelta] = useState<number | null>(null);
  const [stackTick, setStackTick] = useState(0);
  const [live, setLive] = useState("mat 50%, moon 50%. Loss 0.69 — one slip.");

  const [order, setOrder] = useState<SlipId[]>(INITIAL_ORDER);
  const orderRef = useRef<SlipId[]>(INITIAL_ORDER);
  const [selected, setSelected] = useState<SlipId | null>(null);
  const [solved, setSolved] = useState(false);
  const [nudge, setNudge] = useState("");
  const [wiggling, setWiggling] = useState(false);
  const [dragPos, setDragPos] = useState<{ id: SlipId; dx: number; dy: number } | null>(null);

  const stripRef = useRef<HTMLDivElement>(null);
  const ledgerDrag = useRef({ active: false, pid: -1 });
  const liveTimer = useRef<number | null>(null);
  const checkTimer = useRef<number | null>(null);
  const wiggleTimer = useRef<number | null>(null);
  const suppressClick = useRef(false);
  const slipDrag = useRef<{ id: SlipId; pid: number; startX: number; startY: number; moved: boolean } | null>(null);

  useEffect(
    () => () => {
      if (liveTimer.current !== null) window.clearTimeout(liveTimer.current);
      if (checkTimer.current !== null) window.clearTimeout(checkTimer.current);
      if (wiggleTimer.current !== null) window.clearTimeout(wiggleTimer.current);
    },
    []
  );

  const loss = lossFromP(p);
  const slips = slipsFromLoss(loss);
  const wholeRaw = Math.floor(slips + 1e-9);
  let whole = wholeRaw;
  let frac = slips - wholeRaw;
  if (frac < 1e-6) frac = 0;
  if (frac > 1 - 1e-6) {
    whole += 1;
    frac = 0;
  }
  const matShare = fmtPct(p);
  const moonShare = fmtPct(1 - p);
  const caption = captionFor(p, lastMove, lastDelta);
  const fixedCaption = caption === "The stack is the loss.";

  const clearLiveTimer = () => {
    if (liveTimer.current !== null) {
      window.clearTimeout(liveTimer.current);
      liveTimer.current = null;
    }
  };

  const announce = (msg: string, delay = 0) => {
    clearLiveTimer();
    if (delay > 0) {
      liveTimer.current = window.setTimeout(() => setLive(msg), delay);
    } else {
      setLive(msg);
    }
  };

  const announceScrub = (next: number) => {
    const nextLoss = lossFromP(next);
    announce(`mat ${fmtPct(next)}, moon ${fmtPct(1 - next)}. Loss ${nextLoss.toFixed(2)}.`, 200);
  };

  const applyP = (raw: number, move: LastMove, fromDrag = false) => {
    const next = clamp(Math.round(raw * 100) / 100, P_MIN, P_MAX);
    if (move !== "halve" && move !== "double" && next === pRef.current) return;
    pRef.current = next;
    setP(next);
    setLastMove(move);
    setLastDelta(null);
    if (fromDrag || move === "scrub") announceScrub(next);
  };

  const halve = () => {
    if (pRef.current <= P_MIN + 1e-12) {
      announce("1% is the edge of this toy.");
      return;
    }
    const outcome = halveOutcome(pRef.current);
    const next = outcome.next;
    pRef.current = next;
    setP(next);
    setLastMove("halve");
    setLastDelta(outcome.deltaLoss);
    setStackTick((t) => t + 1);
    announce(
      `${moveCaption("halve", outcome.deltaLoss)} Mat ${fmtPct(next)}, moon ${fmtPct(1 - next)}, loss ${lossFromP(next).toFixed(2)}.`
    );
  };

  const double = () => {
    if (pRef.current >= P_MAX - 1e-12) {
      announce("99% is as sure as this toy goes.");
      return;
    }
    const outcome = doubleOutcome(pRef.current);
    const next = outcome.next;
    pRef.current = next;
    setP(next);
    setLastMove("double");
    setLastDelta(outcome.deltaLoss);
    setStackTick((t) => t + 1);
    announce(
      `${moveCaption("double", outcome.deltaLoss)} Mat ${fmtPct(next)}, moon ${fmtPct(1 - next)}, loss ${lossFromP(next).toFixed(2)}.`
    );
  };

  const pFromClientX = (clientX: number) => {
    const rect = stripRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return pRef.current;
    return clamp((clientX - rect.left) / rect.width, P_MIN, P_MAX);
  };

  const onStripDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    ledgerDrag.current = { active: true, pid: e.pointerId };
    e.currentTarget.setPointerCapture(e.pointerId);
    applyP(pFromClientX(e.clientX), "scrub", true);
  };
  const onStripMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = ledgerDrag.current;
    if (!d.active || d.pid !== e.pointerId) return;
    applyP(pFromClientX(e.clientX), "scrub", true);
  };
  const onStripUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    const d = ledgerDrag.current;
    if (!d.active || d.pid !== e.pointerId) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const onRangeChange = (value: string) => {
    const next = clamp(Number(value), P_MIN, P_MAX);
    pRef.current = next;
    setP(next);
    setLastMove("scrub");
    setLastDelta(null);
    announceScrub(next);
  };

  /* ---------- Slip ordering check ---------- */

  const runCheck = (candidate: SlipId[]) => {
    if (solved) return;
    if (candidate.every((id, i) => id === CORRECT_ORDER[i])) {
      setSolved(true);
      setNudge("");
      setSelected(null);
      announce(SORT_SUCCESS);
      return;
    }
    setNudge(SORT_NUDGE);
    announce(SORT_NUDGE);
    setWiggling(true);
    if (wiggleTimer.current !== null) window.clearTimeout(wiggleTimer.current);
    wiggleTimer.current = window.setTimeout(() => setWiggling(false), reduced ? 0 : 340);
  };

  const scheduleAutoCheck = () => {
    if (checkTimer.current !== null) window.clearTimeout(checkTimer.current);
    checkTimer.current = window.setTimeout(() => {
      checkTimer.current = null;
      runCheck(orderRef.current);
    }, 350);
  };

  const commitOrder = (next: SlipId[], autoCheck: boolean) => {
    orderRef.current = next;
    setOrder(next);
    if (autoCheck) scheduleAutoCheck();
  };

  const swapIndices = (from: number, to: number, announcedPct?: string, slotForMsg?: number) => {
    if (solved || from === to || to < 0 || to >= orderRef.current.length) return;
    const next = orderRef.current.slice();
    const [moved] = next.splice(from, 1);
    next.splice(to, 0, moved);
    setSelected(null);
    commitOrder(next, true);
    if (announcedPct && slotForMsg !== undefined) announce(`${announcedPct} moved to slot ${slotForMsg + 1} of 4.`);
  };

  const moveBetweenSlots = (from: number, to: number) => {
    if (solved || from === to) return;
    const next = orderRef.current.slice();
    const tmp = next[from];
    next[from] = next[to];
    next[to] = tmp;
    setSelected(null);
    commitOrder(next, true);
  };

  const onSlipClick = (id: SlipId, index: number) => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    if (solved) return;
    if (selected === null) {
      setSelected(id);
      return;
    }
    if (selected === id) {
      setSelected(null);
      return;
    }
    const from = orderRef.current.indexOf(selected);
    if (from >= 0) moveBetweenSlots(from, index);
  };

  const onSlipKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>, id: SlipId, index: number) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    if (solved) return;
    const to = e.key === "ArrowLeft" ? index - 1 : index + 1;
    if (to < 0 || to >= orderRef.current.length) return;
    swapIndices(index, to);
    announce(`${SLIPS[id].pct} moved to slot ${to + 1} of 4.`);
  };

  const onSlipPointerDown = (e: ReactPointerEvent<HTMLButtonElement>, id: SlipId) => {
    if (solved) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    slipDrag.current = { id, pid: e.pointerId, startX: e.clientX, startY: e.clientY, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onSlipPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = slipDrag.current;
    if (!d || d.pid !== e.pointerId) return;
    const dx = e.clientX - d.startX;
    const dy = e.clientY - d.startY;
    if (!d.moved && Math.hypot(dx, dy) > 6) d.moved = true;
    if (d.moved) setDragPos({ id: d.id, dx, dy });
  };
  const endSlipDrag = (e: ReactPointerEvent<HTMLButtonElement>, cancelled: boolean) => {
    const d = slipDrag.current;
    if (!d || d.pid !== e.pointerId) return;
    slipDrag.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    setDragPos(null);
    if (!d.moved || cancelled) return;
    suppressClick.current = true;
    window.setTimeout(() => {
      suppressClick.current = false;
    }, 0);
    const from = orderRef.current.indexOf(d.id);
    const el = document.elementFromPoint(e.clientX, e.clientY) as HTMLElement | null;
    const slotEl = el?.closest<HTMLElement>("[data-slot-index]");
    const to = slotEl ? Number(slotEl.dataset.slotIndex) : NaN;
    if (!Number.isNaN(to) && from >= 0) moveBetweenSlots(from, to);
  };

  const stackStyle = {
    "--slips": Math.min(slips, 6.68).toFixed(3),
    "--fill": `${(frac * 100).toFixed(2)}%`,
  } as CSSProperties;
  const atMin = p <= P_MIN + 1e-12;
  const atMax = p >= P_MAX - 1e-12;

  return (
    <div className={`b4-root b4-ch1${wiggling ? " is-wiggling" : ""}`}>
      <div className="b4-c1-stage">
        <div className="b4-c1-left">
          <div className="b4-c1-promptstrip">
            <span className="b4-c1-prompt">the cat sat on the ___</span>
          </div>

          <div
            ref={stripRef}
            className="b4-c1-ledger"
            onPointerDown={onStripDown}
            onPointerMove={onStripMove}
            onPointerUp={onStripUp}
            onPointerCancel={onStripUp}
          >
            <div className="b4-c1-field b4-c1-field-mat" style={{ width: `${p * 100}%` }}>
              <span className="b4-c1-fieldtext">mat {matShare}</span>
            </div>
            <div className="b4-c1-field b4-c1-field-moon" style={{ width: `${(1 - p) * 100}%` }}>
              <span className="b4-c1-fieldtext">moon {moonShare}</span>
            </div>
            <span className="b4-c1-divider" style={{ left: `${p * 100}%` }} aria-hidden="true">
              <span className="b4-c1-pencilpoint" />
              <span className="b4-c1-pencilbody" />
              <span className="b4-c1-pencilferrule" />
              <span className="b4-c1-pencileraser" />
            </span>
          </div>

          <div className="b4-c1-fieldtags" aria-hidden="true">
            <span className="b4-hand b4-c1-tag-right">right word</span>
            <span className="b4-hand b4-c1-tag-wrong">wrong word</span>
          </div>

          <div className="b4-c1-rail">
            <div className="b4-c1-ticks" aria-hidden="true">
              {TICKS.map((t) => (
                <span
                  key={t}
                  className={`b4-c1-tick b4-hand${t === 25 || t === 75 ? " b4-c1-tick-mid" : ""}`}
                  style={{ left: `${t}%` }}
                >
                  {t}%
                </span>
              ))}
            </div>
            <input
              type="range"
              className="b4-c1-range"
              min={P_MIN}
              max={P_MAX}
              step={0.01}
              value={p}
              aria-label="Chance given to mat"
              aria-valuetext={`mat ${matShare}, moon ${moonShare}`}
              onChange={(e) => onRangeChange(e.target.value)}
            />
          </div>

          <div className="b4-c1-stamprow">
            <button
              type="button"
              className={`b4-c1-stampbtn b4-hand${atMin ? " is-capped" : ""}`}
              aria-disabled={atMin}
              onClick={halve}
            >
              <span className="b4-c1-thumb" aria-hidden="true" />
              Halve chance
            </button>
            <button
              type="button"
              className={`b4-c1-stampbtn b4-hand${atMax ? " is-capped" : ""}`}
              aria-disabled={atMax}
              onClick={double}
            >
              <span className="b4-c1-thumb" aria-hidden="true" />
              Double chance
            </button>
          </div>
        </div>

        <div className="b4-c1-right">
          <p className="b4-c1-handline b4-hand">One slip = 0.69 of surprise.</p>

          <div className="b4-c1-stackwrap">
            <div className="b4-c1-stackcol" style={stackStyle} aria-hidden="true">
              <div
                key={`${lastMove}-${stackTick}`}
                className={`b4-c1-slipstack${lastMove === "halve" ? " is-halve" : lastMove === "double" ? " is-double" : ""}`}
              >
                {Array.from({ length: whole }).map((_, i) => (
                  <div key={`full-${i}`} className="b4-c1-slip is-full">
                    <span className="b4-hand">0.69</span>
                  </div>
                ))}
                {frac > 0 ? (
                  <div className="b4-c1-slip is-partial">
                    <span className="b4-c1-partialfill" style={{ height: `${frac * 100}%` }} />
                    <span className="b4-hand b4-c1-partialnum">{frac.toFixed(2)}</span>
                  </div>
                ) : null}
              </div>
              <span className="b4-c1-totaltag b4-hand" style={{ bottom: `calc(var(--slips) * var(--slip-h) + 4px)` }}>
                {loss.toFixed(2)}
              </span>
              <span className="b4-c1-sidenote b4-hand">one slip = ln 2 ≈ 0.69</span>
              <span className="b4-c1-higharrow b4-hand">
                <svg viewBox="0 0 34 44" aria-hidden="true" focusable="false">
                  <path
                    d="M16 41 C4 32 5 14 22 6"
                    fill="none"
                    stroke="#6e675e"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                  />
                  <path d="M15 4 l7 2 -4 6" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                higher = more surprised
              </span>
            </div>
            <div className="b4-c1-bracket" aria-hidden="true">
              <span className="b4-hand">loss</span>
            </div>
          </div>

          <div className="b4-c1-readout">
            <span>mat {matShare}</span>
            <span className="b4-c1-dot">·</span>
            <span>moon {moonShare}</span>
            <span className="b4-c1-dot">·</span>
            <span className="b4-c1-readloss">
              loss <strong>{loss.toFixed(2)}</strong>
            </span>
          </div>

          <div className="b4-c1-captions">
            <p className="b4-c1-stackcaption b4-hand">the stack is the loss</p>
            {!fixedCaption ? <p className="b4-c1-dyncaption">{caption}</p> : null}
            <p className="b4-c1-footnote b4-hand">ln = natural log; the unit is a nat</p>
          </div>
        </div>
      </div>

      <div className="b4-prose b4-c1-prose">
        <p>
          The model hands out odds over next words. Loss reads only the chance it gave the right one, mat: take −ln of
          that chance. This is cross-entropy.
        </p>
        <p>
          A 50–50 guess costs 0.69. Halve the chance and add another 0.69. Double it and the stack shrinks. Lower is
          better.
        </p>
        <Bridge>Loss tells you how wrong you are. The slope tells you which way to move.</Bridge>
      </div>

      <section className="b4-c1-check" aria-label="Check yourself">
        <div className="b4-c1-checkhead">
          <p className="b4-c1-checkprompt">{SORT_PROMPT}</p>
          <p className="b4-c1-checkhint b4-hand">Tap a slip, then tap a slot — or drag.</p>
        </div>
        <div className="b4-c1-shelflabel b4-hand" aria-hidden="true">
          lowest loss → highest loss
        </div>
        <div className="b4-c1-shelfwrap">
          <div className="b4-c1-shelfline" aria-hidden="true" />
          <div
            className={`b4-c1-slots${wiggling ? " is-wiggling" : ""}${solved ? " is-solved" : ""}`}
            role="group"
            aria-label="Guess slips to sort"
          >
            {order.map((id, idx) => {
              const slip = SLIPS[id];
              const dp = dragPos && dragPos.id === id ? dragPos : null;
              return (
                <button
                  key={id}
                  type="button"
                  data-slot-index={idx}
                  className={[
                    "b4-c1-slot",
                    selected === id ? "is-selected" : "",
                    solved ? "is-solved" : "",
                    dp ? "is-dragging" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  aria-label={slip.spoken}
                  aria-pressed={selected === id}
                  aria-disabled={solved}
                  style={
                    dp
                      ? ({ transform: `translate(${dp.dx}px, ${dp.dy}px) rotate(2.4deg)`, zIndex: 4 } as CSSProperties)
                      : undefined
                  }
                  onClick={() => onSlipClick(id, idx)}
                  onKeyDown={(e) => onSlipKeyDown(e, id, idx)}
                  onPointerDown={(e) => onSlipPointerDown(e, id)}
                  onPointerMove={onSlipPointerMove}
                  onPointerUp={(e) => endSlipDrag(e, false)}
                  onPointerCancel={(e) => endSlipDrag(e, true)}
                >
                  <span className="b4-c1-slipmain" aria-hidden="true">
                    mat {slip.pct}
                  </span>
                  {solved ? <span className="b4-sr">loss {slip.loss}</span> : null}
                  <span className="b4-c1-sliploss b4-hand" aria-hidden="true">
                    loss {slip.loss}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
        <div className="b4-c1-checkfoot">
          <button
            type="button"
            className="b4-linkbtn b4-hand"
            aria-disabled={solved}
            onClick={() => {
              if (checkTimer.current !== null) {
                window.clearTimeout(checkTimer.current);
                checkTimer.current = null;
              }
              runCheck(orderRef.current);
            }}
          >
            Check order
          </button>
          {nudge && !solved ? <p className="b4-c1-checknudge">{nudge}</p> : null}
          {solved ? <p className="b4-c1-checkreveal">{SORT_REVEAL}</p> : null}
        </div>
      </section>

      <LiveRegion text={live} />
    </div>
  );
}
