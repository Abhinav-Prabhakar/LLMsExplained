import { useEffect, useRef, useState } from "react";
import { usePrefersReducedMotion } from "../../home/useReducedMotion";
import { PROMPT, REPLY_M, softmax } from "./data";
import { MintStamp, Pencil } from "./parts";
import "./book.css";

const ORDER = ["system", "user1", "assistant", "user2"] as const;
type TurnId = (typeof ORDER)[number];
type Role = "system" | "user" | "assistant";

interface Turn {
  id: TurnId;
  role: Role;
  label: string;
  stub: string;
  text: string;
  tag: string;
}

const TURNS: Record<TurnId, Turn> = {
  system: {
    id: "system",
    role: "system",
    label: "system · sets the job",
    stub: "system",
    text: "You are a concise gardening assistant.",
    tag: "<|system|>",
  },
  user1: {
    id: "user1",
    role: "user",
    label: "user · asks",
    stub: "user 1",
    text: PROMPT,
    tag: "<|user|>",
  },
  assistant: {
    id: "assistant",
    role: "assistant",
    label: "assistant · replies",
    stub: "demo turn",
    text: REPLY_M,
    tag: "<|assistant|>",
  },
  user2: {
    id: "user2",
    role: "user",
    label: "user · asks",
    stub: "user 2",
    text: "So how often should I water it?",
    tag: "<|user|>",
  },
};

const TRAY_ORDER: TurnId[] = ["user2", "system", "assistant", "user1"];

const FAN_WORDS = ["Check", "Basil", "Give", "Water"];
const FAN_PROBS = softmax([1.63, 1.1, 0.69, 0]).map((p) => p.toFixed(2));

const ORDER_NUDGE = "Turns stay in order: system, user, assistant, user.";

type TagId = "system" | "user" | "assistant";
const GAP_TAGS: { id: TagId; label: string }[] = [
  { id: "system", label: "<|system|>" },
  { id: "user", label: "<|user|>" },
  { id: "assistant", label: "<|assistant|>" },
];
const GAP_WRONG = "Who is speaking in the second line? The model's turns open with the assistant tag.";
const GAP_RIGHT = "Right — that line is the model's turn.";

export default function Ch1() {
  const reduced = usePrefersReducedMotion();

  const [packed, setPacked] = useState<TurnId[]>([]);
  const [selected, setSelected] = useState<TurnId | null>(null);
  const [showTags, setShowTags] = useState(true);
  const [nudge, setNudge] = useState<string | null>(null);
  const [live, setLive] = useState("");

  const [drag, setDrag] = useState<{ id: TurnId; x: number; y: number } | null>(null);
  const dragRef = useRef({ id: "" as TurnId | "", active: false, moved: false, startX: 0, startY: 0, pid: -1 });
  const suppressClick = useRef(false);

  const [gapPick, setGapPick] = useState<TagId | null>(null);
  const [gapSolved, setGapSolved] = useState(false);
  const [gapLive, setGapLive] = useState("");
  const gapTimer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (gapTimer.current) window.clearTimeout(gapTimer.current);
    },
    []
  );

  const nextId: TurnId | null = packed.length < ORDER.length ? ORDER[packed.length] : null;
  const complete = packed.length === ORDER.length;

  const attemptPlace = (turnId: TurnId, slotIndex: number | null): boolean => {
    if (!nextId) return false;
    if (slotIndex !== null && slotIndex !== packed.length) {
      setNudge(ORDER_NUDGE);
      setLive(ORDER_NUDGE);
      setSelected(null);
      return false;
    }
    if (turnId !== nextId) {
      setNudge(ORDER_NUDGE);
      setLive(ORDER_NUDGE);
      setSelected(null);
      return false;
    }
    const nextPacked = [...packed, turnId];
    setPacked(nextPacked);
    setSelected(null);
    setNudge(null);
    setLive(
      nextPacked.length === ORDER.length
        ? "Packed 4 of 4. The next token starts the assistant's reply."
        : `Packed: ${TURNS[turnId].role} turn. ${nextPacked.length} of 4.`
    );
    return true;
  };

  const removeFrom = (index: number) => {
    const nextPacked = packed.slice(0, index);
    setPacked(nextPacked);
    setNudge(null);
    setLive(
      nextPacked.length === 0
        ? "Tape cleared. 0 of 4 packed."
        : `Removed from turn ${index + 1}. ${nextPacked.length} of 4 packed.`
    );
  };

  const onTrayClick = (id: TurnId) => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    setNudge(null);
    setSelected((prev) => (prev === id ? null : id));
  };

  const onTicketDown = (e: React.PointerEvent<HTMLButtonElement>, id: TurnId) => {
    dragRef.current = {
      id,
      active: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      pid: e.pointerId,
    };
    suppressClick.current = false;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onTicketMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d.active || !d.id) return;
    if (!d.moved && Math.hypot(e.clientX - d.startX, e.clientY - d.startY) < 9) return;
    d.moved = true;
    setDrag({ id: d.id, x: e.clientX, y: e.clientY });
  };

  const onTicketUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d.active) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (!d.moved) return;
    suppressClick.current = true;
    setDrag(null);
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const slotEl = el ? (el as Element).closest("[data-b6-slot]") : null;
    if (slotEl && d.id) {
      attemptPlace(d.id, Number(slotEl.getAttribute("data-b6-slot")));
    } else {
      setSelected(null);
    }
  };

  const onTicketCancel = () => {
    dragRef.current.active = false;
    setDrag(null);
  };

  const resetTape = () => {
    setPacked([]);
    setSelected(null);
    setNudge(null);
    setLive("Tape cleared. 0 of 4 packed.");
  };

  const pickGap = (tag: TagId) => {
    if (gapSolved || gapPick) return;
    if (tag === "assistant") {
      setGapSolved(true);
      setGapLive(GAP_RIGHT);
      return;
    }
    if (reduced) {
      setGapLive(GAP_WRONG);
      return;
    }
    setGapPick(tag);
    if (gapTimer.current) window.clearTimeout(gapTimer.current);
    gapTimer.current = window.setTimeout(() => {
      setGapPick(null);
      setGapLive(GAP_WRONG);
      gapTimer.current = null;
    }, 650);
  };

  const trayTurns = TRAY_ORDER.filter((id) => !packed.includes(id));

  const renderSlot = (i: number) => {
    const id = packed[i];
    if (id) {
      const t = TURNS[id];
      return (
        <div key={id} className={`b6-ch1-turn b6-ch1-turn-${t.role}`}>
          <button
            type="button"
            className="b6-ch1-packed"
            onClick={() => removeFrom(i)}
            onKeyDown={(e) => {
              if (e.key === "Backspace" || e.key === "Delete") {
                e.preventDefault();
                removeFrom(i);
              }
            }}
          >
            <span className="b6-hand b6-ch1-roleword">{t.role}</span>
            <span className="b6-tagchip b6-ch1-tag">{t.tag}</span>
            <span className="b6-ch1-text">{t.text}</span>
            <span className="b6-tagchip b6-ch1-tag">{`<|end|>`}</span>
            <span className="b6-ch1-removemark" aria-hidden="true">
              ×
            </span>
            <span className="b6-sr"> — remove this turn and everything after it</span>
          </button>
        </div>
      );
    }
    const isNext = i === packed.length && !complete;
    return (
      <button
        key={`slot-${i}`}
        type="button"
        className={`b6-ch1-slot${isNext ? " is-next" : ""}`}
        data-b6-slot={i}
        onClick={() => {
          if (selected) attemptPlace(selected, i);
        }}
        aria-label={`Turn slot ${i + 1}${isNext ? ", next open slot" : ""}`}
      >
        <span className="b6-hand b6-ch1-slot-num" aria-hidden="true">
          {i + 1}
        </span>
        <span className="b6-ch1-slot-empty" aria-hidden="true" />
      </button>
    );
  };

  return (
    <div className="b6-root b6-ch1">
      <div className={`b6-ch1-scene${showTags ? "" : " is-readable"}`}>
        <div className="b6-ch1-traycol">
          <div className="b6-ch1-trayhead">
            <span className="b6-hand b6-ch1-traytitle">conversation tray</span>
            <span className="b6-ch1-handline b6-hand">One tape, three roles.</span>
          </div>
          <div className="b6-ch1-tray" role="group" aria-label="Conversation tickets">
            {trayTurns.map((id) => {
              const t = TURNS[id];
              const notch = t.role === "system" ? "square" : t.role === "user" ? "round" : "point";
              return (
                <button
                  key={id}
                  type="button"
                  className={`b6-ch1-ticket b6-ch1-ticket-${t.role}${selected === id ? " is-selected" : ""}`}
                  aria-pressed={selected === id}
                  onClick={() => onTrayClick(id)}
                  onPointerDown={(e) => onTicketDown(e, id)}
                  onPointerMove={onTicketMove}
                  onPointerUp={onTicketUp}
                  onPointerCancel={onTicketCancel}
                >
                  <span className="b6-ch1-ticket-rail" aria-hidden="true">
                    <span className="b6-ch1-hole" />
                    <span className={`b6-ch1-notch b6-ch1-notch-${notch}`} />
                  </span>
                  <span className="b6-ch1-ticket-body">
                    <span className="b6-ch1-ticket-head">
                      <span className="b6-hand b6-ch1-ticket-label">{t.label}</span>
                      {t.role !== "system" ? (
                        <span className="b6-hand b6-ch1-stubtag">{t.stub}</span>
                      ) : null}
                    </span>
                    <span className="b6-ch1-ticket-text">{t.text}</span>
                  </span>
                </button>
              );
            })}
            {trayTurns.length === 0 ? (
              <p className="b6-hand b6-ch1-trayempty">tray empty — tape packed</p>
            ) : null}
          </div>
        </div>

        <div className="b6-ch1-taperight">
          <div className={`b6-ch1-tape${complete ? " is-complete" : ""}`} aria-label="Chat-template tape">
            <div className="b6-ch1-half">
              <span className="b6-ch1-pinfeeds" aria-hidden="true" />
              <span className="b6-ch1-clip" aria-hidden="true">
                <svg viewBox="0 0 22 36" className="b6-ch1-clip-svg" focusable="false">
                  <path
                    d="M6 12V26a5 5 0 0 0 10 0V8a7 7 0 0 0-14 0v16"
                    fill="none"
                    stroke="#23201c"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                  />
                </svg>
              </span>
              <span className="b6-hand b6-ch1-cliplabel">chat template</span>
              {renderSlot(0)}
              {renderSlot(1)}
            </div>

            <div className="b6-ch1-crease" aria-hidden="true">
              <span className="b6-ch1-crease-line" />
              <span className="b6-hand b6-ch1-crease-label">same tape, folded to fit the page</span>
              <svg viewBox="0 0 34 16" className="b6-ch1-crease-curl" focusable="false">
                <path d="M2 10c8-9 18-9 28 1" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" />
                <path d="m24 6 7 5-7 4" fill="none" stroke="#6e675e" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>

            <div className="b6-ch1-half b6-ch1-half-b">
              <span className="b6-ch1-pinfeeds" aria-hidden="true" />
              {renderSlot(2)}
              {renderSlot(3)}

              <div className={`b6-ch1-tail${complete ? " is-ready" : ""}`}>
                {complete ? (
                  <div className="b6-ch1-fan">
                    <span className="b6-ch1-fan-label">next-token odds after the tag (illustrative)</span>
                    <div className="b6-ch1-fan-slips">
                      {FAN_WORDS.map((word, i) => (
                        <span key={word} className={`b6-ch1-fan-slip b6-ch1-fan-slip-${i}`}>
                          <span className="b6-ch1-fan-word">{word}</span>
                          <b className="b6-ch1-fan-odd">{FAN_PROBS[i]}</b>
                        </span>
                      ))}
                    </div>
                  </div>
                ) : null}

                <div className="b6-ch1-openrow">
                  <span className={`b6-tagchip b6-ch1-trailtag${complete ? " is-stamped" : ""}`}>
                    {"<|assistant|>"}
                  </span>
                  <div className={`b6-ch1-open${complete ? " is-ready" : ""}`}>
                    <span className="b6-ch1-restpencil" aria-hidden="true">
                      <Pencil className="b6-ch1-restpencil-svg" />
                    </span>
                    <span className="b6-ch1-open-slot" aria-hidden="true" />
                    <span className="b6-hand b6-ch1-open-label">the model writes here</span>
                  </div>
                </div>

                <div className="b6-ch1-tailnotes">
                  {complete ? (
                    <>
                      <MintStamp size={72} className="b6-ch1-ready">
                        ready to continue
                      </MintStamp>
                      <p className="b6-ch1-endslip">
                        <span className="b6-tagchip">{"<|end|>"}</span> → generation stops when the model
                        writes the end-of-turn tag.
                      </p>
                    </>
                  ) : null}
                </div>
              </div>
            </div>
          </div>

          {nudge ? (
            <p className="b6-nudge b6-ch1-nudge" role="status">
              {nudge}
            </p>
          ) : (
            <p className="b6-nudge b6-ch1-nudge b6-ch1-nudge-ghost" aria-hidden="true">
              &nbsp;
            </p>
          )}

          <p className="b6-status b6-ch1-status" role="status" aria-live="polite">
            {live || "\u00a0"}
          </p>
        </div>
      </div>

      <div className="b6-ch1-controls">
        <button
          type="button"
          className="b6-ch1-placebtn"
          disabled={complete}
          onClick={() => {
            if (nextId) attemptPlace(nextId, packed.length);
          }}
        >
          Place next turn
        </button>
        <button
          type="button"
          role="switch"
          aria-checked={showTags}
          className={`b6-ch1-tagswitch${showTags ? " is-on" : ""}`}
          onClick={() => setShowTags((v) => !v)}
        >
          <svg viewBox="0 0 24 24" className="b6-ch1-switchicon" aria-hidden="true" focusable="false">
            <path
              d="M3.5 12.2 11.6 4h7.2v7.2l-8.1 8.1z"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinejoin="round"
            />
            <circle cx="14.4" cy="8.8" r="1.5" fill="currentColor" />
          </svg>
          Show tags
          <span className="b6-ch1-switchstate">{showTags ? "on" : "off"}</span>
        </button>
        <button type="button" className="b6-linkbtn b6-ch1-reset" onClick={resetTape}>
          Reset tape
        </button>
        <p className={`b6-ch1-readnote${showTags ? "" : " is-lit"}`}>
          The model never sees "roles"; it sees these tags as tokens.
        </p>
      </div>

      <div className="b6-ch1-marginalia">
        <div className="b6-ch1-convention">
          <span className="b6-tape b6-ch1-conv-tape b6-ch1-conv-tape-a" aria-hidden="true" />
          <span className="b6-tape b6-ch1-conv-tape b6-ch1-conv-tape-b" aria-hidden="true" />
          <p>
            Other models use other tags, e.g. <span className="b6-tagchip">[INST] … [/INST]</span>. What
            matters: the model was trained on this exact layout.
          </p>
        </div>

        <div className="b6-ch1-check">
          <div className="b6-ch1-check-slip">
            <span className="b6-ch1-check-tape" aria-hidden="true" />
            <p className="b6-ch1-check-prompt">One tag fell off. Tap the slip that belongs in the gap.</p>
            <div className="b6-ch1-transcript">
              <p>
                <span className="b6-tagchip">{"<|user|>"}</span> How often should I water basil?
              </p>
              <p>
                <span
                  className={`b6-ch1-gap b6-tagchip${gapSolved ? " is-solved" : ""}${gapPick ? " is-stuck" : ""}`}
                >
                  {gapSolved ? "<|assistant|>" : gapPick ? GAP_TAGS.find((t) => t.id === gapPick)?.label : "[ ? ]"}
                </span>{" "}
                Water when the top of the soil feels dry.
              </p>
            </div>
            <div className="b6-ch1-gap-tags" role="group" aria-label="Loose tags">
              {GAP_TAGS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className="b6-tagchip b6-ch1-gapslip"
                  disabled={gapSolved}
                  onClick={() => pickGap(t.id)}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <p
              className={`b6-ch1-gapfb${gapSolved ? " is-right" : ""}${gapLive === GAP_WRONG ? " is-nudge" : ""}`}
              role="status"
              aria-live="polite"
            >
              {gapSolved ? <span className="b6-ch1-tick" aria-hidden="true">✓ </span> : null}
              {gapLive}
            </p>
          </div>
        </div>
      </div>

      <p className="b6-bodytext b6-ch1-prose">
        Before the model can answer, the chat is packed into one transcript. A chat template wraps
        each turn in marker tags: system, user, assistant. The tape ends with an open assistant tag.
        Now the model does its old job — continue — and what comes next is the reply. The exact tags
        are a convention; each model is trained on one layout.
      </p>

      {drag ? (
        <div className="b6-ghost b6-ch1-ghost" style={{ left: drag.x, top: drag.y }} aria-hidden="true">
          <span className="b6-hand b6-ch1-ticket-label">{TURNS[drag.id].label}</span>
          <span className="b6-ch1-ticket-text">{TURNS[drag.id].text}</span>
        </div>
      ) : null}
    </div>
  );
}
