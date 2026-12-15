import { useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { REPLY_A, REPLY_B, headToHeadWins, pairwise } from "./data";
import { MintStamp, Tape } from "./parts";
import "./book.css";

type DraftId = "A" | "B";
type Prefer = "A" | "tie" | "B";
type TabId = "vague" | "check" | "number";
type ReplyId = "A" | "B" | "C";

const DRAFTS: Record<DraftId, string> = { A: REPLY_A, B: REPLY_B };

const TAB_DEFS: { id: TabId; label: string }[] = [
  { id: "vague", label: "vague" },
  { id: "check", label: "names what to check" },
  { id: "number", label: "gives a number to act on" },
];

const STOPS: { id: Prefer; label: string }[] = [
  { id: "A", label: "A" },
  { id: "tie", label: "tie" },
  { id: "B", label: "B" },
];

const RANKINGS: string[][] = [
  ["B", "A", "C"],
  ["B", "C", "A"],
  ["A", "B", "C"],
];

const REPLY_IDS: ReplyId[] = ["A", "B", "C"];

function groupMarks(placements: Record<TabId, DraftId | null>): Record<DraftId, string[]> {
  const groups: Record<DraftId, string[]> = { A: [], B: [] };
  for (const t of TAB_DEFS) {
    const d = placements[t.id];
    if (d) groups[d].push(t.label);
  }
  return groups;
}

function slipLines(prefer: Prefer, placements: Record<TabId, DraftId | null>) {
  const groups = groupMarks(placements);
  const parts: string[] = [];
  (["A", "B"] as DraftId[]).forEach((d) => {
    if (groups[d].length) parts.push(`${d}[${groups[d].join(", ")}]`);
  });
  const first =
    prefer === "tie"
      ? "prompt: basil wilting · chosen: tie"
      : `prompt: basil wilting · chosen: ${prefer} · other: ${prefer === "A" ? "B" : "A"}`;
  return { first, marks: parts.length ? parts.join(" · ") : "none yet" };
}

function slipAnnouncement(prefer: Prefer, placements: Record<TabId, DraftId | null>): string {
  const groups = groupMarks(placements);
  const chosen = prefer === "tie" ? "chosen tie" : `chosen ${prefer}, other ${prefer === "A" ? "B" : "A"}`;
  const marks = (["A", "B"] as DraftId[])
    .filter((d) => groups[d].length)
    .map((d) => `${d} ${groups[d].join(", ")}`)
    .join("; ");
  return `Preference slip: ${chosen}. Marks: ${marks || "none yet"}.`;
}

export default function Ch3() {
  const [placements, setPlacements] = useState<Record<TabId, DraftId | null>>({
    vague: null,
    check: null,
    number: null,
  });
  const [selectedTab, setSelectedTab] = useState<TabId | null>(null);
  const [prefer, setPrefer] = useState<Prefer | null>(null);
  const [announce, setAnnounce] = useState("");

  const [drag, setDrag] = useState<{ id: TabId; x: number; y: number } | null>(null);
  const dragRef = useRef({ id: "" as TabId | "", active: false, moved: false, startX: 0, startY: 0, pid: -1 });
  const suppressClick = useRef(false);

  const railRef = useRef<HTMLDivElement>(null);
  const stopRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const railDrag = useRef({ active: false, moved: false, pid: -1 });
  const [dragPct, setDragPct] = useState<number | null>(null);

  const [selectedReply, setSelectedReply] = useState<ReplyId | null>(null);
  const [revealed, setRevealed] = useState(false);

  const groups = groupMarks(placements);
  const clippedByDraft: Record<DraftId, { id: TabId; label: string }[]> = {
    A: TAB_DEFS.filter((t) => placements[t.id] === "A"),
    B: TAB_DEFS.filter((t) => placements[t.id] === "B"),
  };
  const trayTabs = TAB_DEFS.filter((t) => placements[t.id] === null);

  const pointerPct =
    dragPct !== null
      ? dragPct
      : prefer === "A"
        ? 16.667
        : prefer === "B"
          ? 83.333
          : 50;

  const lines = prefer ? slipLines(prefer, placements) : null;
  const markedBoth = groups.A.length > 0 && groups.B.length > 0;
  const showTick = prefer === "B" && markedBoth;
  const slipNote =
    prefer === null
      ? null
      : prefer === "B"
        ? markedBoth
          ? "One comparison, logged. Many graders, many prompts, and the pattern shows."
          : "Want to say why? Clip a tab on each draft."
        : "Your call is yours. A is friendly but hard to act on — B names light, drainage, and watering. Move the pointer if you want; every choice prints a slip.";

  const clipTab = (tabId: TabId, draft: DraftId) => {
    const tab = TAB_DEFS.find((t) => t.id === tabId);
    if (!tab) return;
    setPlacements((prev) => ({ ...prev, [tabId]: draft }));
    setSelectedTab(null);
    setAnnounce(`${tab.label} clipped to draft ${draft}.`);
  };

  const unclipTab = (tabId: TabId) => {
    const tab = TAB_DEFS.find((t) => t.id === tabId);
    if (!tab) return;
    setPlacements((prev) => ({ ...prev, [tabId]: null }));
    setAnnounce(`${tab.label} returned to the tray.`);
  };

  const choosePrefer = (next: Prefer) => {
    setPrefer(next);
    setAnnounce(slipAnnouncement(next, placements));
  };

  const onTrayKey = (e: ReactKeyboardEvent<HTMLButtonElement>, id: TabId) => {
    const k = e.key.toLowerCase();
    if (k === "a" || e.key === "ArrowLeft") {
      e.preventDefault();
      clipTab(id, "A");
    } else if (k === "b" || e.key === "ArrowRight") {
      e.preventDefault();
      clipTab(id, "B");
    }
  };

  const onTabPointerDown = (e: ReactPointerEvent<HTMLButtonElement>, id: TabId) => {
    dragRef.current = { id, active: true, moved: false, startX: e.clientX, startY: e.clientY, pid: e.pointerId };
    suppressClick.current = false;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onTabPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d.active || !d.id) return;
    if (!d.moved && Math.hypot(e.clientX - d.startX, e.clientY - d.startY) < 9) return;
    d.moved = true;
    setDrag({ id: d.id, x: e.clientX, y: e.clientY });
  };

  const onTabPointerUp = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const d = dragRef.current;
    if (!d.active) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (!d.moved) return;
    suppressClick.current = true;
    setDrag(null);
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const draftEl = el ? (el as Element).closest("[data-b6-draft]") : null;
    if (draftEl && d.id) {
      clipTab(d.id, draftEl.getAttribute("data-b6-draft") as DraftId);
    }
  };

  const onTabPointerCancel = () => {
    dragRef.current.active = false;
    setDrag(null);
  };

  /* ---------- Preference rail ---------- */

  const onStopKey = (e: ReactKeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % STOPS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (i - 1 + STOPS.length) % STOPS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = STOPS.length - 1;
    if (next >= 0) {
      e.preventDefault();
      choosePrefer(STOPS[next].id);
      stopRefs.current[next]?.focus();
    }
  };

  const pctFromClientX = (clientX: number): number => {
    const rect = railRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return 50;
    const raw = ((clientX - rect.left) / rect.width) * 100;
    const clamped = Math.max(16.667, Math.min(83.333, raw));
    return clamped;
  };

  const snapStop = (pct: number): Prefer => {
    if (pct < 33.333) return "A";
    if (pct > 66.667) return "B";
    return "tie";
  };

  const onRailDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    railDrag.current = { active: true, moved: true, pid: e.pointerId };
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragPct(pctFromClientX(e.clientX));
  };

  const onRailMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!railDrag.current.active || e.pointerId !== railDrag.current.pid) return;
    setDragPct(pctFromClientX(e.clientX));
  };

  const onRailUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!railDrag.current.active || e.pointerId !== railDrag.current.pid) return;
    railDrag.current.active = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    const next = snapStop(pctFromClientX(e.clientX));
    setDragPct(null);
    choosePrefer(next);
  };

  /* ---------- Tally check ---------- */

  const tally = useMemo(() => {
    const ids: ReplyId[] = ["A", "B", "C"];
    return {
      wins: headToHeadWins(ids, RANKINGS),
      ba: pairwise("B", "A", RANKINGS),
      bc: pairwise("B", "C", RANKINGS),
      ac: pairwise("A", "C", RANKINGS),
    };
  }, []);

  const replyFeedback =
    selectedReply === "B"
      ? "B beats A 2–1 and C 3–0. B wins every head-to-head (5 of 6 pair-picks)."
      : selectedReply === "A"
        ? "A beats C, but loses to B 1–2. Check B against both."
        : selectedReply === "C"
          ? "C only beats A once. Compare each pair one at a time."
          : "";

  const pickReply = (id: ReplyId) => {
    setSelectedReply(id);
    if (id === "B") setRevealed(true);
  };

  return (
    <div className="b6-root b6-ch3">
      <div className="b6-ch3-layout">
        <div className="b6-ch3-main">
          <div className="b6-ch3-prompt">
            <Tape className="b6-ch3-prompt-tape" />
            <span className="b6-hand b6-ch3-slipcap">prompt</span>
            <p className="b6-ch3-prompttext">
              My basil keeps wilting on the windowsill. What should I change?
            </p>
          </div>

          <div className="b6-ch3-drafts">
            {(["A", "B"] as DraftId[]).map((id) => (
              <div key={id} className={`b6-ch3-draft b6-ch3-draft-${id.toLowerCase()}`} data-b6-draft={id}>
                <div
                  className="b6-ch3-draftpaper"
                  onClick={() => {
                    if (selectedTab) clipTab(selectedTab, id);
                  }}
                >
                  <Tape className="b6-ch3-draft-tape-a" />
                  <Tape className="b6-ch3-draft-tape-b" />
                  <span className="b6-feedback-tab b6-ch3-candtab">
                    <span className="b6-feedback-clip" aria-hidden="true" />
                    candidate {id}
                  </span>
                  {id === "B" ? <span className="b6-hand b6-ch3-seconds">seconds to pick</span> : null}
                  <p className="b6-ch3-drafttext">{DRAFTS[id]}</p>

                  <div className="b6-ch3-clipped">
                    {clippedByDraft[id].map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        className="b6-feedback-tab b6-ch3-clippedtab"
                        onClick={(e) => {
                          e.stopPropagation();
                          unclipTab(t.id);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Delete" || e.key === "Backspace") {
                            e.preventDefault();
                            unclipTab(t.id);
                          }
                        }}
                      >
                        <span className="b6-feedback-clip" aria-hidden="true" />
                        {t.label}
                        <span className="b6-ch3-remove" aria-hidden="true">
                          ×
                        </span>
                        <span className="b6-sr"> — clipped to draft {id}; press Delete to return to the tray</span>
                      </button>
                    ))}
                  </div>

                  <button
                    type="button"
                    className="b6-ch3-clipbtn"
                    disabled={!selectedTab}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (selectedTab) clipTab(selectedTab, id);
                    }}
                    aria-label={
                      selectedTab
                        ? `Clip ${TAB_DEFS.find((t) => t.id === selectedTab)?.label} to draft ${id}`
                        : `Draft ${id}: pick a feedback tab first`
                    }
                  >
                    {selectedTab
                      ? `clip “${TAB_DEFS.find((t) => t.id === selectedTab)?.label}” here`
                      : "clip here"}
                  </button>
                </div>
              </div>
            ))}
          </div>

          <div className="b6-ch3-belt">
            <div className="b6-ch3-tray">
              <span className="b6-hand b6-ch3-traylabel">feedback tabs</span>
              <div className="b6-ch3-traytabs" role="group" aria-label="Feedback tabs">
                {trayTabs.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className="b6-feedback-tab b6-ch3-feedbacktab"
                    aria-pressed={selectedTab === t.id}
                    onClick={() => {
                      if (suppressClick.current) {
                        suppressClick.current = false;
                        return;
                      }
                      setSelectedTab((prev) => (prev === t.id ? null : t.id));
                    }}
                    onKeyDown={(e) => onTrayKey(e, t.id)}
                    onPointerDown={(e) => onTabPointerDown(e, t.id)}
                    onPointerMove={onTabPointerMove}
                    onPointerUp={onTabPointerUp}
                    onPointerCancel={onTabPointerCancel}
                  >
                    <span className="b6-ch3-benttop" aria-hidden="true" />
                    <span className="b6-feedback-clip" aria-hidden="true" />
                    {t.label}
                  </button>
                ))}
                {trayTabs.length === 0 ? (
                  <span className="b6-hand b6-ch3-trayempty">tin empty — tabs clipped</span>
                ) : null}
              </div>
            </div>

            <div className="b6-ch3-railcol">
              <div className="b6-ch3-railwrap">
                <span className="b6-hand b6-ch3-raillabel">prefer</span>
                <div
                  className="b6-ch3-rail"
                  ref={railRef}
                  role="radiogroup"
                  aria-label="Prefer"
                  onPointerDown={onRailDown}
                  onPointerMove={onRailMove}
                  onPointerUp={onRailUp}
                  onPointerCancel={onRailUp}
                >
                  <svg
                    className="b6-ch3-railbase"
                    viewBox="0 0 300 16"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    focusable="false"
                  >
                    <path d="M6 8h288" fill="none" stroke="#b28a48" strokeWidth="4" strokeLinecap="round" />
                    <path d="M6 6h288" fill="none" stroke="rgba(255,255,255,.45)" strokeWidth="1.2" strokeLinecap="round" />
                    <circle cx="7" cy="8" r="5" fill="#d8b878" stroke="#23201c" strokeWidth="1.6" />
                    <circle cx="293" cy="8" r="5" fill="#d8b878" stroke="#23201c" strokeWidth="1.6" />
                  </svg>
                  <div className="b6-ch3-pointer" style={{ left: `${pointerPct}%` }} aria-hidden="true">
                    <span className="b6-ch3-pointerknob" />
                    <span className="b6-ch3-pointerstem" />
                    <span className="b6-ch3-pointertip" />
                  </div>
                  {STOPS.map((s, i) => (
                    <button
                      key={s.id}
                      ref={(el) => {
                        stopRefs.current[i] = el;
                      }}
                      type="button"
                      role="radio"
                      aria-checked={prefer === s.id}
                      tabIndex={prefer === s.id || (prefer === null && i === 1) ? 0 : -1}
                      className="b6-ch3-stop"
                      onClick={() => choosePrefer(s.id)}
                      onKeyDown={(e) => onStopKey(e, i)}
                    >
                      <span className="b6-hand b6-ch3-stoplabel">{s.label}</span>
                      <span className="b6-ch3-stopdot" aria-hidden="true" />
                    </button>
                  ))}
                </div>
              </div>
              <p className="b6-hand b6-ch3-clicknote">one click = one comparison</p>
            </div>

            <div className="b6-ch3-slipzone">
              <span className="b6-hand b6-ch3-slotlabel">preference slip</span>
              <div className="b6-ch3-slot">
                {prefer && lines ? (
                  <output className="b6-ch3-slip">
                    <span className="b6-ch3-slip-hole" aria-hidden="true" />
                    <span className="b6-ch3-slipline">{lines.first}</span>
                    <span className="b6-ch3-slipline">marks: {lines.marks}</span>
                    {showTick ? <MintStamp size={30} justCheck className="b6-ch3-sliptick" /> : null}
                  </output>
                ) : (
                  <span className="b6-hand b6-ch3-slotempty">empty slit — set the pointer</span>
                )}
              </div>
              {slipNote ? (
                <p className={`b6-ch3-slipnote${showTick ? " is-right" : ""}`}>
                  {showTick ? <span className="b6-ch3-tick" aria-hidden="true">✓ </span> : null}
                  {slipNote}
                </p>
              ) : null}
            </div>
          </div>

          <p className="b6-hand b6-ch3-handline">Pick, don't write.</p>
          <p className="b6-bodytext b6-ch3-prose">
            Writing a perfect reply is slow and hard. Reading two drafts and picking the better one
            takes seconds — and a grader can do it even when they could not write the ideal answer
            themselves. So collect comparisons, lots of them, from several people. Graders will
            disagree on some pairs; that is expected. The pile of picks, not any single one, is the
            signal.
          </p>
        </div>

        <aside className="b6-ch3-tally" aria-label="Grader tally">
          <div className="b6-ch3-tallyhead">
            <span className="b6-hand b6-ch3-tallytitle">grader tally</span>
            <span className="b6-hand b6-ch3-tallynote">disagreements are normal — collect many and average</span>
          </div>
          <table className="b6-ch3-table">
            <thead>
              <tr>
                <th scope="col">grader</th>
                <th scope="col">ranking</th>
              </tr>
            </thead>
            <tbody>
              {RANKINGS.map((r, i) => (
                <tr key={i}>
                  <td>G{i + 1}</td>
                  <td className="b6-ch3-rank">{r.join(" > ")}</td>
                </tr>
              ))}
              {revealed ? (
                <>
                  <tr className="b6-ch3-pairrow">
                    <td colSpan={2}>B vs A: {tally.ba[0]}–{tally.ba[1]}</td>
                  </tr>
                  <tr className="b6-ch3-pairrow">
                    <td colSpan={2}>B vs C: {tally.bc[0]}–{tally.bc[1]}</td>
                  </tr>
                  <tr className="b6-ch3-pairrow">
                    <td colSpan={2}>A vs C: {tally.ac[0]}–{tally.ac[1]}</td>
                  </tr>
                </>
              ) : null}
            </tbody>
          </table>

          <p className="b6-ch3-checkprompt">
            Three graders ranked the same replies. Tap the one that wins the most head-to-head pairs.
          </p>
          <div className="b6-ch3-replystamps" role="group" aria-label="Reply stamps">
            {REPLY_IDS.map((id) => (
              <button
                key={id}
                type="button"
                className="b6-ch3-replystamp b6-hand"
                aria-pressed={selectedReply === id}
                aria-label={`Reply ${id}`}
                onClick={() => pickReply(id)}
              >
                {id}
              </button>
            ))}
            <span className="b6-hand b6-ch3-tallycount">
              {revealed ? `B ${tally.wins.B} · A ${tally.wins.A} · C ${tally.wins.C}` : "tap a stamp"}
            </span>
          </div>
          <p
            className={`b6-ch3-checkfb${selectedReply === "B" ? " is-right" : ""}${selectedReply && selectedReply !== "B" ? " is-nudge" : ""}`}
            role="status"
            aria-live="polite"
          >
            {selectedReply === "B" ? <span className="b6-ch3-tick" aria-hidden="true">✓ </span> : null}
            {replyFeedback || "\u00a0"}
          </p>
        </aside>
      </div>

      <p className="b6-sr" role="status" aria-live="polite">
        {announce}
      </p>

      {drag ? (
        <div className="b6-ghost b6-ch3-ghost" style={{ left: drag.x, top: drag.y }} aria-hidden="true">
          <span className="b6-feedback-clip" aria-hidden="true" />
          {TAB_DEFS.find((t) => t.id === drag.id)?.label}
        </div>
      ) : null}
    </div>
  );
}
