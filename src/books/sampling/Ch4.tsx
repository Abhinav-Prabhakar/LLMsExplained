import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { CANDIDATES, PROMPT_TOKENS } from "./sampler";
import { MintStamp } from "./parts";
import "./book.css";

const STATIONS = ["READ", "SCORE", "PICK", "WRITE"] as const;
const ADDED = ["drifted", "past", "the", "reeds", "."];
const ALL_TOKENS = [...PROMPT_TOKENS, ...ADDED];

interface StepDef {
  inputLen: number;
  fan: { word: string; pct: number }[];
  picked: string;
}

const STEPS: StepDef[] = [
  {
    inputLen: 4,
    fan: CANDIDATES.map((c) => ({ word: c.word, pct: c.share })),
    picked: "drifted",
  },
  {
    inputLen: 5,
    fan: [
      { word: "past", pct: 40 },
      { word: "silently", pct: 28 },
      { word: "on", pct: 22 },
      { word: ".", pct: 10 },
    ],
    picked: "past",
  },
  {
    inputLen: 6,
    fan: [
      { word: "the", pct: 55 },
      { word: "a", pct: 30 },
      { word: "some", pct: 15 },
    ],
    picked: "the",
  },
  {
    inputLen: 7,
    fan: [
      { word: "reeds", pct: 52 },
      { word: "dock", pct: 30 },
      { word: "bridge", pct: 18 },
    ],
    picked: "reeds",
  },
  {
    inputLen: 8,
    fan: [
      { word: ".", pct: 78 },
      { word: "and", pct: 22 },
    ],
    picked: ".",
  },
];

type SlipId = "score" | "pick" | "write" | "feed";
const SLIPS: Record<SlipId, { title: string; text: string }> = {
  score: { title: "Score", text: "the model ranks next-word cards" },
  pick: { title: "Pick", text: "one card comes out" },
  write: { title: "Write", text: "the word prints onto the tape's end" },
  feed: { title: "Feed back", text: "the longer tape becomes the next prompt" },
};
const INITIAL_ORDER: SlipId[] = ["write", "feed", "pick", "score"];
const CORRECT_ORDER: SlipId[] = ["score", "pick", "write", "feed"];

function StationIcon({ name }: { name: (typeof STATIONS)[number] }) {
  const common = {
    fill: "none",
    stroke: "#23201C",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <svg viewBox="0 0 30 26" className="b5-ch4-sticon" aria-hidden="true" focusable="false">
      {name === "READ" && (
        <g {...common}>
          <path d="M2 13c4-6 9-8 13-8s9 2 13 8c-4 6-9 8-13 8s-9-2-13-8Z" />
          <circle cx="15" cy="13" r="3.4" />
        </g>
      )}
      {name === "SCORE" && (
        <g {...common}>
          {[-34, -17, 0, 17, 34].map((a) => (
            <rect key={a} x="12" y="3" width="6" height="13" rx="1" transform={`rotate(${a} 15 18)`} />
          ))}
          <circle cx="15" cy="19" r="1.6" fill="#B4842C" />
        </g>
      )}
      {name === "PICK" && (
        <g {...common}>
          <rect x="7" y="6" width="13" height="18" rx="1.6" transform="rotate(-8 13 15)" fill="#F4EEE0" />
          <rect x="10" y="5" width="13" height="18" rx="1.6" fill="#F6D64A" />
          <path d="M13 11h7M13 14.5h7M13 18h4" />
        </g>
      )}
      {name === "WRITE" && (
        <g {...common}>
          <path d="M6 20 19 7l4 4L10 24l-5 1Z" fill="#F4EEE0" />
          <path d="m17 9 4 4" />
          <path d="M4 25h22" />
        </g>
      )}
    </svg>
  );
}

export default function Ch4() {
  const reduced = usePrefersReducedMotion();
  const [step, setStep] = useState(0);
  const [travel, setTravel] = useState<number | null>(null);
  const [stepNews, setStepNews] = useState("");
  const [order, setOrder] = useState<SlipId[]>(INITIAL_ORDER);
  const [held, setHeld] = useState<number | null>(null);
  const [orderNews, setOrderNews] = useState("");
  const [checkTried, setCheckTried] = useState(0);
  const [checked, setChecked] = useState(false);
  const [checkKind, setCheckKind] = useState<"none" | "correct" | "nudge">("none");
  const [checkMsg, setCheckMsg] = useState("");
  const [showOrder, setShowOrder] = useState(false);
  const [dragging, setDragging] = useState<number | null>(null);

  const timers = useRef<number[]>([]);
  const busy = useRef(false);
  const crankRef = useRef<HTMLButtonElement | null>(null);
  const orderRefs = useRef<Array<HTMLLIElement | null>>([]);
  const drag = useRef({ active: false, index: -1, y0: 0, pid: -1, moved: false, y: 0 });

  useEffect(() => {
    return () => {
      timers.current.forEach((id) => window.clearTimeout(id));
    };
  }, []);

  const advanceTo = (next: number) => {
    setStep(next);
    const s = STEPS[next - 1];
    const m = 4 + next;
    const w = Math.min(8, m);
    let msg = `Step ${next}. Input ${s.inputLen} tokens. Picked ${s.picked}. Tape now ${m} tokens. Window holds ${w} ${
      w === 1 ? "token" : "tokens"
    }.`;
    if (next === 5) msg += " Stop card picked. Tape complete.";
    setStepNews(msg);
  };

  const turn = () => {
    if (busy.current || step >= 5) return;
    const next = step + 1;
    if (reduced) {
      advanceTo(next);
      return;
    }
    busy.current = true;
    setTravel(0);
    const ids: number[] = [];
    [1, 2, 3].forEach((station) => {
      ids.push(window.setTimeout(() => setTravel(station), station * 220));
    });
    ids.push(
      window.setTimeout(() => {
        busy.current = false;
        setTravel(null);
        advanceTo(next);
        requestAnimationFrame(() => crankRef.current?.focus());
      }, 900)
    );
    timers.current = ids;
  };

  const rewind = () => {
    timers.current.forEach((id) => window.clearTimeout(id));
    timers.current = [];
    busy.current = false;
    setTravel(null);
    setStep(0);
    setStepNews("Rewound to the prompt.");
  };

  // Show the picked word on the fan as soon as a step lands (not mid-travel).
  const current = step > 0 ? STEPS[step - 1] : null;
  const tokens = ALL_TOKENS.slice(0, 4 + step);
  const dropCount = Math.max(0, tokens.length - 8);
  const dropped = tokens.slice(0, dropCount);
  const windowTokens = tokens.slice(dropCount);
  const activeStation = travel !== null ? travel : 0;
  const finished = step >= 5;
  const flying = travel !== null;

  // ----- order slips -----
  const moveItem = (from: number, to: number, focusIt: boolean) => {
    if (to < 0 || to >= order.length || to === from) return;
    setOrder((prev) => {
      const copy = prev.slice();
      const [item] = copy.splice(from, 1);
      copy.splice(to, 0, item);
      return copy;
    });
    setChecked(false);
    setCheckMsg("");
    setCheckKind("none");
    setOrderNews(`moved to slot ${to + 1} of 4`);
    if (focusIt) {
      requestAnimationFrame(() => orderRefs.current[to]?.focus());
    }
  };

  const onSlipKey = (e: KeyboardEvent<HTMLLIElement>, i: number) => {
    if (e.target !== e.currentTarget) return;
    if (e.key === " " || e.key === "Spacebar") {
      e.preventDefault();
      if (held === i) {
        setHeld(null);
        setOrderNews(`dropped in slot ${i + 1} of 4`);
      } else {
        setHeld(i);
        setOrderNews(`picked up ${SLIPS[order[i]].title}. Use arrow up or down to move.`);
      }
    } else if (held === i && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      const to = i + (e.key === "ArrowUp" ? -1 : 1);
      if (to >= 0 && to < order.length) {
        setHeld(to);
        moveItem(i, to, true);
      }
    }
  };

  const onHandleDown = (e: PointerEvent<HTMLSpanElement>, i: number) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    drag.current = { active: true, index: i, y0: e.clientY, pid: e.pointerId, moved: false, y: e.clientY };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onHandleMove = (e: PointerEvent<HTMLSpanElement>) => {
    const d = drag.current;
    if (!d.active || e.pointerId !== d.pid) return;
    d.y = e.clientY;
    if (!d.moved && Math.abs(e.clientY - d.y0) > 6) {
      d.moved = true;
      setDragging(d.index);
    }
  };

  const onHandleUp = (e: PointerEvent<HTMLSpanElement>, i: number) => {
    const d = drag.current;
    if (!d.active || e.pointerId !== d.pid) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    setDragging(null);
    if (!d.moved) return;
    let target = order.length - 1;
    orderRefs.current.forEach((el, idx) => {
      if (!el) return;
      const r = el.getBoundingClientRect();
      if (e.clientY < r.top + r.height / 2) {
        target = Math.min(target, idx);
      }
    });
    moveItem(i, target, false);
  };

  const moveCheck = (i: number) => moveItem(i, i - 1, false);
  const moveCheckDown = (i: number) => moveItem(i, i + 1, false);

  const checkOrder = () => {
    const ok = order.every((id, i) => id === CORRECT_ORDER[i]);
    let kind: "correct" | "nudge" = "correct";
    let msg = "One turn, in order: Score → Pick → Write → Feed back.";
    if (!ok) {
      kind = "nudge";
      const pos = (id: SlipId) => order.indexOf(id);
      if (pos("pick") < pos("score")) msg = "Which slip must happen before a card can be picked?";
      else if (pos("write") < pos("pick")) msg = "Pick first, then write what came out.";
      else if (pos("feed") < pos("write")) msg = "The tape needs its new word before it can go back in.";
      else msg = "Check the chain: read, rank, pick, write, feed back.";
    }
    setChecked(true);
    setCheckTried((n) => n + 1);
    setCheckKind(kind);
    setCheckMsg(msg);
  };

  const mismatch =
    checked && checkKind === "nudge" ? order.findIndex((id, i) => id !== CORRECT_ORDER[i]) : -1;
  const showNumbers = (checked && checkKind === "correct") || showOrder;

  return (
    <div className="b5-root b5-ch4">
      <p className="b5-handline b5-hand">
        Write one. Feed it all back.
        <span className="b5-handline-swipe" aria-hidden="true" />
      </p>

      <div className="b5-ch4-grid">
        <aside className="b5-ch4-order" aria-label="Put one turn in order">
          <p className="b5-ch4-order-prompt">
            Put one turn in order. Drag the four slips (or use the ↑ ↓ buttons) to list what happens in a single step.
          </p>
          <ol className="b5-ch4-slips">
            {order.map((id, i) => {
              const slip = SLIPS[id];
              return (
                <li
                  key={id}
                  ref={(el) => {
                    orderRefs.current[i] = el;
                  }}
                  tabIndex={0}
                  className={`b5-ch4-slip${held === i ? " b5-is-held" : ""}${dragging === i ? " b5-is-dragging" : ""}${
                    mismatch === i ? " b5-is-mismatch" : ""
                  }${checked && checkKind === "correct" ? " b5-is-straight" : ""}`}
                  aria-label={`${slip.title}: ${slip.text}. Slot ${i + 1} of 4.`}
                  onKeyDown={(e) => onSlipKey(e, i)}
                >
                  <span
                    className="b5-ch4-handle"
                    aria-hidden="true"
                    onPointerDown={(e) => onHandleDown(e, i)}
                    onPointerMove={onHandleMove}
                    onPointerUp={(e) => onHandleUp(e, i)}
                    onPointerCancel={(e) => {
                      drag.current.active = false;
                      setDragging(null);
                      if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
                    }}
                  >
                    <i />
                    <i />
                    <i />
                  </span>
                  <span className="b5-ch4-punch" aria-hidden="true" />
                  <span className="b5-ch4-slip-text">
                    <b className="b5-hand">{slip.title}:</b> {slip.text}
                  </span>
                  <span className="b5-ch4-movebtns">
                    <button
                      type="button"
                      aria-label={`Move ${slip.title} up`}
                      disabled={i === 0}
                      onClick={() => moveCheck(i)}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      aria-label={`Move ${slip.title} down`}
                      disabled={i === order.length - 1}
                      onClick={() => moveCheckDown(i)}
                    >
                      ↓
                    </button>
                  </span>
                  {showNumbers ? <span className="b5-ch4-slotnum b5-hand">{i + 1}</span> : null}
                  {mismatch === i ? <span className="b5-ch4-underline" aria-hidden="true" /> : null}
                </li>
              );
            })}
          </ol>
          <div className="b5-ch4-order-actions">
            <button type="button" className="b5-btn b5-ch4-checkbtn" onClick={checkOrder}>
              Check order
            </button>
            {checkTried > 0 && !(checked && checkKind === "correct") && !showOrder ? (
              <button type="button" className="b5-textbtn" onClick={() => setShowOrder(true)}>
                Show order
              </button>
            ) : null}
          </div>
          <div className="b5-ch4-order-result" aria-live="polite">
            {checked ? (
              checkKind === "correct" ? (
                <>
                  <MintStamp label="in order" size={58} className="b5-ch4-stamp" />
                  <p className="b5-ch4-yes">{checkMsg}</p>
                </>
              ) : (
                <p className="b5-ch4-nudge">{checkMsg}</p>
              )
            ) : null}
            {showNumbers ? (
              <ol className="b5-ch4-reveal b5-hand">
                <li><b>1</b> Score</li>
                <li><b>2</b> Pick</li>
                <li><b>3</b> Write</li>
                <li><b>4</b> Feed back</li>
              </ol>
            ) : null}
          </div>
          <p className="b5-sr" aria-live="polite">{orderNews}</p>
        </aside>

        <div className="b5-ch4-loop" role="group" aria-label="The generation loop: read, score, pick, write">
          <svg className="b5-ch4-oval" viewBox="0 0 240 230" preserveAspectRatio="none" aria-hidden="true">
            <ellipse cx="120" cy="115" rx="108" ry="99" fill="none" stroke="#2F5D8C" strokeWidth="2" strokeDasharray="7 7" />
          </svg>
          <p className="b5-hand b5-ch4-loop-note" aria-hidden="true">same loop, longer tape</p>
          <div className="b5-ch4-stations">
            {STATIONS.map((name, i) => {
              const isActive = activeStation === i;
              return (
                <div key={name} className={`b5-ch4-station${isActive ? " b5-is-active" : ""}`} aria-current={isActive ? "step" : undefined}>
                  <StationIcon name={name} />
                  <span className="b5-hand b5-ch4-station-name">{name}</span>
                  {isActive ? <span className="b5-hand b5-ch4-now">now</span> : null}
                </div>
              );
            })}
          </div>
          <span className="b5-ch4-return" aria-hidden="true">↺ back to READ</span>
        </div>

        <div className="b5-ch4-fanbox">
          <span className="b5-pencil-note b5-ch4-fan-label">next fan</span>
          {step === 0 || !current ? (
            <p className="b5-ch4-fan-empty">turn the crank to see the next fan</p>
          ) : (
            <>
              <div className="b5-ch4-fan" role="list" aria-label={`Step ${step} fan, pre-picked ${current.picked}`}>
                {current.fan.map((card) => {
                  const picked = card.word === current.picked;
                  return (
                    <span
                      key={card.word}
                      role="listitem"
                      className={`b5-ch4-fancard${picked ? " b5-is-picked" : ""}${
                        picked && card.word === "." ? " b5-is-stop" : ""
                      }`}
                    >
                      <span className={`${card.word === "." ? "b5-ch4-period" : "b5-hand"} b5-ch4-fanword`}>
                        {card.word === "." ? <span className="b5-ch4-stopbar" aria-hidden="true">.</span> : card.word}
                      </span>
                      <b>{card.pct}%</b>
                      {picked ? <em className="b5-hand">picked</em> : null}
                    </span>
                  );
                })}
              </div>
              {step === 5 ? (
                <span className="b5-hand b5-ch4-stop-note">
                  stop card <span className="b5-code">.</span>
                </span>
              ) : null}
            </>
          )}
          <p className="b5-pencil-note b5-ch4-demo-note">one pre-picked walk for the demo</p>
        </div>

        <div className="b5-ch4-tapewrap">
          <div className="b5-ch4-tape" aria-label="Token tape">
            {dropped.map((tok) => (
              <span key={`drop-${tok}`} className="b5-ch4-dropped">
                <span className="b5-ch4-cell b5-is-dropped">{tok}</span>
                <span className="b5-hand b5-ch4-offleft">off the left</span>
              </span>
            ))}
            <div className="b5-ch4-window">
              <ol className="b5-ch4-cells" aria-label={`Context window holds ${windowTokens.length} tokens`}>
                {windowTokens.map((tok, i) => {
                  const globalIndex = dropCount + i;
                  const newest = step > 0 && globalIndex === tokens.length - 1;
                  return (
                    <li
                      key={`${tok}-${globalIndex}`}
                      className={`b5-ch4-cell${newest ? " b5-is-new" : ""}${tok === "." ? " b5-is-period" : ""}`}
                    >
                      {tok}
                      {newest ? <span className="b5-ch4-newtag b5-hand">new</span> : null}
                    </li>
                  );
                })}
              </ol>
              <div className="b5-ch4-bracket" aria-hidden="true">
                <span className="b5-hand">context window · last 8 tokens</span>
              </div>
            </div>
          </div>
          {step > 0 ? (
            <p className="b5-ch4-line">{ALL_TOKENS.slice(0, 4 + step).join(" ").replace(/ \./g, ".")}</p>
          ) : null}
        </div>

        <div className="b5-ch4-controls">
          <button
            ref={crankRef}
            type="button"
            className={`b5-ch4-crank${flying ? " b5-is-turning" : ""}`}
            aria-disabled={flying || finished}
            aria-busy={flying}
            disabled={finished || flying}
            onClick={turn}
          >
            <span className="b5-ch4-crank-icon" style={{ transform: `rotate(${step * 180}deg)` }} aria-hidden="true">
              <svg viewBox="0 0 44 44">
                <circle cx="22" cy="22" r="15" fill="#E7C98C" stroke="#23201C" strokeWidth="2" />
                <circle cx="22" cy="22" r="5" fill="#B4842C" stroke="#23201C" strokeWidth="1.6" />
                <path d="M22 22 22 5h10" fill="none" stroke="#23201C" strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round" />
                <circle cx="35" cy="5" r="4" fill="#F4EEE0" stroke="#23201C" strokeWidth="1.8" />
              </svg>
              <span className="b5-hand b5-ch4-turnnote" aria-hidden="true">turn</span>
            </span>
            <span className="b5-hand b5-ch4-cranklabel">{finished ? "Tape complete" : "Turn: next word"}</span>
          </button>
          <button type="button" className="b5-textbtn b5-ch4-rewind" disabled={step === 0} onClick={rewind}>
            Rewind
          </button>
          <span className="b5-ch4-step-tag b5-hand">step {step} of 5</span>
          {finished ? <span className="b5-pencil-note b5-ch4-done-note">stop card picked · tape complete</span> : null}
          {flying ? <span className="b5-pencil-note b5-ch4-busy">the loop is turning…</span> : null}
        </div>

        <div className="b5-sr" aria-live="polite">{stepNews}</div>
      </div>

      <p className="b5-bodytext b5-prose">
        One pick adds one word. To keep going, the loop copies that word onto the tape's end and feeds the whole longer
        tape back in. A fresh fan appears for this new prompt; pick, write, crank again. Stop when the stop card{" "}
        <span className="b5-code">.</span> is picked. The context window is how many recent tokens the model can read at
        once; here it holds eight, so when a ninth arrives the oldest slides off the left. Real windows hold far more.
      </p>

      <p className="b5-bridge">Every turn rereads almost the whole tape. Could the model keep notes instead?</p>
    </div>
  );
}
