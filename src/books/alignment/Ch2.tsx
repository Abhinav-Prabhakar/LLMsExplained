import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { PROMPT, wordsOf } from "./data";
import { MintStamp, Pencil, Tape } from "./parts";
import "./book.css";

interface CardData {
  id: string;
  num: number;
  name: string;
  icon: "leaf" | "link" | "note" | "alert";
  prompt: string;
  reply: string;
  pattern: string;
  flawed: boolean;
}

const CARDS: CardData[] = [
  {
    id: "basil",
    num: 1,
    name: "basil",
    icon: "leaf",
    prompt: PROMPT,
    reply:
      "Check three things: light, drainage, and watering. Give it six to eight hours of sun, a pot with a drainage hole, and water when the top of the soil feels dry. Pinch the top leaves to keep it bushy.",
    pattern: "pattern: answer first, then a short checklist",
    flawed: false,
  },
  {
    id: "bike",
    num: 2,
    name: "bike chain",
    icon: "link",
    prompt: "My bike chain slips on hills. What should I check?",
    reply:
      "Start with chain wear, then check the derailleur's limit screws and cable tension. If the chain is stretched, replacing it is usually the fix.",
    pattern: "pattern: name the first check, then the next two",
    flawed: false,
  },
  {
    id: "note",
    num: 3,
    name: "note",
    icon: "note",
    prompt: "Write a two-line note asking my neighbour to move their bins.",
    reply: "Hi — could you move your bins back from our gate? We can't get the pram out. Thanks!",
    pattern: "pattern: short, polite, gives the reason",
    flawed: false,
  },
  {
    id: "wrong",
    num: 4,
    name: "wrong one",
    icon: "alert",
    prompt: PROMPT,
    reply: "Basil loves ice cubes — drop three in the pot each night and it will never wilt.",
    pattern: "pattern: confident tone, even when wrong",
    flawed: true,
  },
];

type PocketId = "helps" | "needs";
interface StripData {
  id: string;
  label: string;
  target: PocketId;
}

const STRIPS: StripData[] = [
  { id: "tone", label: "format and tone", target: "helps" },
  { id: "fact", label: "a fact every card gets wrong", target: "needs" },
  { id: "catch", label: "catching a polished wrong reply", target: "needs" },
];

const POCKETS: { id: PocketId; label: string }[] = [
  { id: "helps", label: "SFT helps" },
  { id: "needs", label: "needs more than copying" },
];

const TUCK_RIGHT = "Right — tracing tilts toward what the cards show. It can't fact-check them.";
const TUCK_NUDGE = "SFT tilts toward what the cards show. Can it tell a confident wrong card from a right one?";

function CardIcon({ icon }: { icon: CardData["icon"] }) {
  const common = {
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <svg viewBox="0 0 24 24" className="b6-ch2-tabicon" aria-hidden="true" focusable="false">
      {icon === "leaf" && (
        <g {...common}>
          <path d="M5 19c0-8 5-13 14-14 0 9-5 14-13 14z" />
          <path d="M5 19c3-5 7-8 11-10" />
        </g>
      )}
      {icon === "link" && (
        <g {...common}>
          <path d="M10 14a4 4 0 0 0 5.6 0l3-3a4 4 0 0 0-5.6-5.6l-1.4 1.4" />
          <path d="M14 10a4 4 0 0 0-5.6 0l-3 3A4 4 0 0 0 11 18.6l1.4-1.4" />
        </g>
      )}
      {icon === "note" && (
        <g {...common}>
          <rect x="5" y="4" width="14" height="16" rx="1.5" />
          <path d="M8.5 9h7M8.5 12.5h7M8.5 16h3.5" />
        </g>
      )}
      {icon === "alert" && (
        <g {...common}>
          <path d="M12 4 3.5 19h17z" />
          <path d="M12 10v4.2M12 16.6v.4" />
        </g>
      )}
    </svg>
  );
}

export default function Ch2() {
  const [cardIndex, setCardIndex] = useState(0);
  const card = CARDS[cardIndex];
  const words = wordsOf(card.reply);
  const n = words.length;

  const [tracedCount, setTracedCount] = useState(0);
  const [live, setLive] = useState("");
  const complete = tracedCount >= n;

  const areaRef = useRef<HTMLDivElement>(null);
  const wordRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [tip, setTip] = useState({ x: 18, y: 24 });
  const traceDrag = useRef(false);

  const [placements, setPlacements] = useState<Record<string, PocketId | null>>({
    tone: null,
    fact: null,
    catch: null,
  });
  const [selectedStrip, setSelectedStrip] = useState<string | null>(null);
  const [lip, setLip] = useState<{ stripId: string; pocket: PocketId } | null>(null);
  const [pocketFb, setPocketFb] = useState("");
  const [pocketLive, setPocketLive] = useState("");

  const [drag, setDrag] = useState<{ id: string; x: number; y: number } | null>(null);
  const dragRef = useRef({ id: "", active: false, moved: false, startX: 0, startY: 0, pid: -1 });
  const suppressClick = useRef(false);

  const doneCount = Object.values(placements).filter(Boolean).length;
  const allTucked = doneCount === STRIPS.length;

  const measureTip = useCallback(() => {
    const el = wordRefs.current[Math.min(tracedCount, n - 1)];
    if (!el) return;
    const atEnd = tracedCount >= n;
    const x = el.offsetLeft + (atEnd ? el.offsetWidth - 3 : Math.min(9, el.offsetWidth * 0.4));
    const y = el.offsetTop + el.offsetHeight * 0.82;
    setTip({ x, y });
  }, [tracedCount, n]);

  useLayoutEffect(() => {
    measureTip();
  }, [measureTip, cardIndex]);

  useEffect(() => {
    const area = areaRef.current;
    if (!area || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measureTip());
    ro.observe(area);
    return () => ro.disconnect();
  }, [measureTip]);

  const advanceTo = (raw: number, source: "next" | "slider" | "pointer" | "reset") => {
    const next = Math.max(0, Math.min(n, raw));
    if (next === tracedCount) return;
    setTracedCount(next);
    const pattern = card.pattern.replace(/^pattern:\s*/, "");
    if (next === n) {
      setLive(
        `Card ${card.num} traced. Pattern: ${pattern}.${card.flawed ? " SFT copies what is on the card." : ""}`
      );
    } else if (source === "next") {
      setLive(`Traced ${next} of ${n} words.`);
    } else if ((source === "slider" || source === "pointer") && next > 0 && next % 8 === 0) {
      setLive(`Traced ${next} of ${n} words.`);
    } else if (source === "reset" || next === 0) {
      setLive(`Card ${card.num} reset. 0 of ${n} traced.`);
    }
  };

  const traceFromPointer = (clientX: number, clientY: number) => {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < n; i += 1) {
      const el = wordRefs.current[i];
      if (!el) continue;
      const r = el.getBoundingClientRect();
      const dx = clientX < r.left ? r.left - clientX : clientX > r.right ? clientX - r.right : 0;
      const dy = clientY < r.top ? r.top - clientY : clientY > r.bottom ? r.bottom - clientY : 0;
      const d = Math.hypot(dx, dy) + Math.hypot(clientX - (r.left + r.width / 2), clientY - (r.top + r.height / 2)) * 0.1;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    advanceTo(best + 1, "pointer");
  };

  const onTraceDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== undefined && e.button !== 0) return;
    traceDrag.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    traceFromPointer(e.clientX, e.clientY);
  };

  const onTraceMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!traceDrag.current) return;
    traceFromPointer(e.clientX, e.clientY);
  };

  const onTraceUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    traceDrag.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const selectCard = (i: number) => {
    if (i === cardIndex) return;
    setCardIndex(i);
    setTracedCount(0);
    setLive("");
  };

  const onTabKey = (e: ReactKeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === "ArrowRight") next = (i + 1) % CARDS.length;
    else if (e.key === "ArrowLeft") next = (i - 1 + CARDS.length) % CARDS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = CARDS.length - 1;
    if (next >= 0) {
      e.preventDefault();
      selectCard(next);
      tabRefs.current[next]?.focus();
    }
  };

  /* ---------- Pocket sort ---------- */

  const dropStrip = (stripId: string, pocket: PocketId) => {
    const strip = STRIPS.find((s) => s.id === stripId);
    if (!strip || placements[stripId]) return;
    const next = { ...placements, [stripId]: pocket };
    if (strip.target === pocket) {
      setPlacements(next);
      setLip(null);
      setSelectedStrip(null);
      setPocketFb(TUCK_RIGHT);
      const remaining = STRIPS.filter((s) => !next[s.id]).length;
      if (remaining === 0) {
        setPocketLive(`${TUCK_RIGHT} 1 helps · 2 need more than imitation.`);
      } else {
        setPocketLive(TUCK_RIGHT);
      }
    } else {
      setLip({ stripId, pocket });
      setSelectedStrip(stripId);
      setPocketFb(TUCK_NUDGE);
      setPocketLive(TUCK_NUDGE);
    }
  };

  const onStripClick = (id: string) => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    setLip(null);
    setSelectedStrip((prev) => (prev === id ? null : id));
  };

  const onStripKey = (e: ReactKeyboardEvent<HTMLButtonElement>, id: string) => {
    if (e.key === "1") {
      e.preventDefault();
      dropStrip(id, "helps");
    } else if (e.key === "2") {
      e.preventDefault();
      dropStrip(id, "needs");
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const remaining = STRIPS.filter((s) => !placements[s.id]);
      const idx = remaining.findIndex((s) => s.id === id);
      const nextIdx = e.key === "ArrowDown" ? (idx + 1) % remaining.length : (idx - 1 + remaining.length) % remaining.length;
      const nextEl = document.querySelector<HTMLButtonElement>(`[data-b6-strip="${remaining[nextIdx].id}"]`);
      nextEl?.focus();
    }
  };

  const onStripDown = (e: ReactPointerEvent<HTMLButtonElement>, id: string) => {
    dragRef.current = { id, active: true, moved: false, startX: e.clientX, startY: e.clientY, pid: e.pointerId };
    suppressClick.current = false;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onStripMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d.active || !d.id) return;
    if (!d.moved && Math.hypot(e.clientX - d.startX, e.clientY - d.startY) < 9) return;
    d.moved = true;
    setDrag({ id: d.id, x: e.clientX, y: e.clientY });
  };

  const onStripUp = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d.active) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (!d.moved) return;
    suppressClick.current = true;
    setDrag(null);
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const pocketEl = el ? (el as Element).closest("[data-b6-pocket]") : null;
    if (pocketEl && d.id) {
      dropStrip(d.id, pocketEl.getAttribute("data-b6-pocket") as PocketId);
    }
  };

  const onStripCancel = () => {
    dragRef.current.active = false;
    setDrag(null);
  };

  return (
    <div className="b6-root b6-ch2">
      <div className="b6-ch2-book">
        <div className="b6-ch2-tabs" role="tablist" aria-label="Copybook cards">
          {CARDS.map((c, i) => (
            <button
              key={c.id}
              ref={(el) => {
                tabRefs.current[i] = el;
              }}
              type="button"
              role="tab"
              id={`b6-ch2-tab-${c.id}`}
              aria-selected={i === cardIndex}
              aria-controls="b6-ch2-panel"
              tabIndex={i === cardIndex ? 0 : -1}
              className={`b6-ch2-tab${i === cardIndex ? " is-active" : ""}${c.flawed ? " is-flawed" : ""}`}
              onClick={() => selectCard(i)}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              <span className="b6-ch2-tabnum">{c.num}</span>
              <CardIcon icon={c.icon} />
              <span className="b6-ch2-tabname">{c.name}</span>
              {c.flawed ? (
                <span className="b6-ch2-flag b6-hand">
                  <span className="b6-ch2-staple" aria-hidden="true" />
                  not fact-checked!
                </span>
              ) : null}
            </button>
          ))}
        </div>

        <div
          className="b6-ch2-pages"
          id="b6-ch2-panel"
          role="tabpanel"
          aria-labelledby={`b6-ch2-tab-${card.id}`}
        >
          <div className="b6-ch2-gutter" aria-hidden="true" />

          <div className="b6-ch2-left">
            <div className="b6-ch2-promptcard">
              <Tape className="b6-ch2-prompt-tape-a" />
              <Tape className="b6-ch2-prompt-tape-b" />
              <span className="b6-hand b6-ch2-slipcap">prompt</span>
              <p className="b6-ch2-prompttext">{card.prompt}</p>
            </div>
            <p className="b6-hand b6-ch2-handline">Tracing teaches the strokes.</p>
            <p className="b6-bodytext b6-ch2-prose">
              This is supervised fine-tuning, or SFT. Collect prompts paired with replies you would
              be glad to receive. Then adjust the model's weights so those replies become more
              likely, token by token. It picks up format, tone, and habits fast. It also copies
              whatever is on the cards — a polished mistake included. And it only learns from what
              the examples show.
            </p>
            <p className="b6-ch2-margin">
              In InstructGPT's first SFT step, about 13,000 demonstration prompts were used; the loss
              is usually on reply tokens.
            </p>
          </div>

          <div className="b6-ch2-right">
            <div className={`b6-ch2-replypage${complete ? " is-complete" : ""}`}>
              <span className="b6-hand b6-ch2-goldlabel">gold reply</span>
              {tracedCount > 0 && !complete ? (
                <span className="b6-hand b6-ch2-morelikely">↑ more likely</span>
              ) : null}
              {complete ? (
                <MintStamp size={62} className="b6-ch2-learned">
                  learned
                </MintStamp>
              ) : null}

              <div
                className="b6-ch2-tracearea"
                ref={areaRef}
                onPointerDown={onTraceDown}
                onPointerMove={onTraceMove}
                onPointerUp={onTraceUp}
                onPointerCancel={onTraceUp}
              >
                <div className="b6-ch2-words">
                  {words.map((w, i) => (
                    <Fragment key={`${card.id}-${i}`}>
                      <span
                        ref={(el) => {
                          wordRefs.current[i] = el;
                        }}
                        className={`b6-ch2-word${i < tracedCount ? " is-traced" : ""}`}
                        style={{ "--b6-delay": `${Math.min(Math.max(0, tracedCount - 1 - i), 3) * 40}ms` } as CSSProperties}
                      >
                        <span className="b6-ch2-wordhi" aria-hidden="true" />
                        {w}
                        <span className="b6-ch2-tick" aria-hidden="true" />
                      </span>
                      {i < words.length - 1 ? " " : null}
                    </Fragment>
                  ))}
                </div>
                <div
                  className={`b6-ch2-pencil${tracedCount === 0 ? " is-idle" : ""}`}
                  style={{ left: tip.x, top: tip.y }}
                  aria-hidden="true"
                >
                  <Pencil className="b6-ch2-pencil-svg" />
                </div>
                <span className="b6-ch2-lift" aria-hidden="true" />
              </div>

              {complete ? (
                <div className="b6-ch2-pullout">
                  <div className="b6-ch2-patterntag">
                    <span className="b6-ch2-cutline" aria-hidden="true" />
                    {card.pattern}
                  </div>
                  {card.flawed ? (
                    <p className="b6-ch2-card4note">
                      Copied! Polished and wrong. Imitation can't tell the difference on its own.
                    </p>
                  ) : null}
                </div>
              ) : null}
            </div>

            <div className="b6-ch2-controls">
              <div className="b6-ch2-sliderrow">
                <label htmlFor="b6-ch2-range" className="b6-hand b6-ch2-sliderlabel">
                  Trace position
                </label>
                <input
                  id="b6-ch2-range"
                  type="range"
                  className="b6-ch2-range"
                  min={0}
                  max={n}
                  step={1}
                  value={tracedCount}
                  aria-valuetext={`Traced ${tracedCount} of ${n} words`}
                  onChange={(e) => advanceTo(Number(e.target.value), "slider")}
                />
              </div>
              <div className="b6-ch2-btnrow">
                <button
                  type="button"
                  className="b6-ch2-nextbtn"
                  disabled={complete}
                  onClick={() => advanceTo(tracedCount + 1, "next")}
                >
                  Trace next
                </button>
                <button
                  type="button"
                  className="b6-linkbtn"
                  onClick={() => advanceTo(0, "reset")}
                >
                  Reset card
                </button>
              </div>
            </div>

            <p className="b6-status b6-ch2-status" role="status" aria-live="polite">
              {live || "\u00a0"}
            </p>
          </div>

          <div className="b6-ch2-countchip" aria-hidden="true">
            traced {tracedCount} / {n} words
          </div>
        </div>
      </div>

      <div className="b6-ch2-pocketcheck">
        <div className="b6-ch2-pockethead">
          <p className="b6-ch2-pocketprompt">Tuck each strip into a pocket.</p>
          {allTucked ? (
            <span className="b6-hand b6-ch2-pocketlog">1 helps · 2 need more than imitation.</span>
          ) : (
            <span className="b6-hand b6-ch2-pocketlog">{doneCount} of 3 tucked</span>
          )}
        </div>

        <div className="b6-ch2-strips" role="group" aria-label="Strips to sort">
          {STRIPS.filter((s) => !placements[s.id]).map((s) => (
            <button
              key={s.id}
              type="button"
              data-b6-strip={s.id}
              className={`b6-ch2-strip${selectedStrip === s.id ? " is-selected" : ""}${lip?.stripId === s.id ? " is-lipped" : ""}`}
              aria-pressed={selectedStrip === s.id}
              onClick={() => onStripClick(s.id)}
              onKeyDown={(e) => onStripKey(e, s.id)}
              onPointerDown={(e) => onStripDown(e, s.id)}
              onPointerMove={onStripMove}
              onPointerUp={onStripUp}
              onPointerCancel={onStripCancel}
            >
              {s.label}
            </button>
          ))}
          {allTucked ? <span className="b6-hand b6-ch2-alltucked">all tucked</span> : null}
        </div>

        <div className="b6-ch2-pockets">
          {POCKETS.map((p) => {
            const tucked = STRIPS.filter((s) => placements[s.id] === p.id);
            const lipStrip = lip && lip.pocket === p.id ? STRIPS.find((s) => s.id === lip.stripId) : null;
            return (
              <button
                key={p.id}
                type="button"
                className={`b6-ch2-pocket${lip?.pocket === p.id ? " is-lip" : ""}`}
                data-b6-pocket={p.id}
                onClick={() => {
                  if (selectedStrip) dropStrip(selectedStrip, p.id);
                }}
                aria-label={`Pocket: ${p.label}${selectedStrip ? " — tuck selected strip" : ""}`}
              >
                <span className="b6-ch2-pocketlabel b6-hand">{p.label}</span>
                <span className="b6-ch2-pocketlip" aria-hidden="true" />
                <span className="b6-ch2-pocketinner">
                  {tucked.map((s) => (
                    <span key={s.id} className="b6-ch2-tucked">
                      <span className="b6-ch2-ticktext" aria-hidden="true">✓</span>
                      {s.label}
                    </span>
                  ))}
                  {lipStrip ? <span className="b6-ch2-lipped">{lipStrip.label}</span> : null}
                  {tucked.length === 0 && !lipStrip ? (
                    <span className="b6-ch2-pocketempty b6-hand">drop a strip here</span>
                  ) : null}
                </span>
              </button>
            );
          })}
        </div>

        <p
          className={`b6-ch2-pocketfb${pocketFb === TUCK_NUDGE ? " is-nudge" : pocketFb ? " is-right" : ""}`}
          role="status"
          aria-live="polite"
        >
          {pocketLive || "\u00a0"}
        </p>
      </div>

      {drag ? (
        <div className="b6-ghost b6-ch2-ghost" style={{ left: drag.x, top: drag.y }} aria-hidden="true">
          {STRIPS.find((s) => s.id === drag.id)?.label}
        </div>
      ) : null}
    </div>
  );
}
